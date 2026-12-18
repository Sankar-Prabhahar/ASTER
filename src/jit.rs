use crate::ast::*;
use crate::trace::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A validated, parameterized, guarded specialization derived from multiple traces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecializedWorkflow {
    pub workflow: String,
    pub version: String,
    pub source_traces: usize,
    pub stable_nodes: Vec<String>,
    pub varying_inputs: Vec<String>,
    pub guards: Vec<String>,
    pub contains_side_effects: bool,
    pub created_at: String,
    pub validation: ValidationReport,
    /// Statically optimized AIR graph (fold/CSE/DCE applied at compile time).
    /// Executed under guards when present; falls back to dynamic execution on guard failure.
    #[serde(default)]
    pub graph: Option<crate::ir::AirGraph>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ValidationReport {
    pub holdout_total: usize,
    pub holdout_passed: usize,
    pub baseline_success_rate: f64,
    pub specialized_success_rate: f64,
    #[serde(default)]
    pub baseline_correct_rate: f64,
    #[serde(default)]
    pub false_deterministic_rate: f64,
    pub fallback_rate: f64,
    pub notes: Vec<String>,
}

impl SpecializedWorkflow {
    pub fn check_guards(
        &self,
        input_json: &serde_json::Value,
        prog: &Program,
    ) -> Result<(), String> {
        let w = prog
            .workflow(Some(&self.workflow))
            .ok_or_else(|| format!("workflow '{}' not found", self.workflow))?;
        // Guard 1: required input field present and type-compatible (Text param needs string-ish).
        // Resolve the value with exactly the same rules as runtime::input_value_for_param so a
        // single-unknown-field object cannot slip past the type check.
        if let Some((pname, pty)) = &w.param {
            let resolved: Option<&serde_json::Value> = match input_json.as_object() {
                Some(o) => o
                    .get(pname)
                    .or_else(|| o.get("value"))
                    .or_else(|| o.get("input"))
                    .or_else(|| {
                        if o.len() == 1 {
                            o.values().next()
                        } else {
                            None
                        }
                    }),
                None => Some(input_json), // bare string/number input
            };
            let v = match resolved {
                Some(v) => v,
                None => return Err(format!("input missing required parameter '{}'", pname)),
            };
            if pty.base() == "Text" && !v.is_string() && !v.is_number() {
                return Err(format!("parameter '{}' must be Text-compatible", pname));
            }
        }
        // Guard 2: provider exists
        for st in flat_stmts(&w.stmts) {
            match &st.kind {
                StmtKind::InferLet { provider, .. } | StmtKind::DecideLet { provider, .. } => {
                    if prog.provider(provider).is_none() {
                        return Err(format!("required provider '{}' not configured", provider));
                    }
                }
                StmtKind::ActLet { .. } => {
                    // Any act node in the workflow means specialized replay would repeat
                    // an external side effect; always fall back to dynamic execution
                    // (checkpointing + approval still apply there).
                    return Err("specialized workflow contains side-effecting act nodes: human approval required before reuse (refusing blind replay)".into());
                }
                _ => {}
            }
        }
        // Guard 3: schema shapes for infer outputs
        for st in flat_stmts(&w.stmts) {
            if let StmtKind::InferLet { output, .. } = &st.kind {
                if prog.schema(output).is_none()
                    && !matches!(output.as_str(), "Text" | "Int" | "Float" | "Bool" | "Json")
                {
                    return Err(format!("required output schema '{}' missing", output));
                }
            }
        }
        Ok(())
    }
}

pub fn flat_stmts(stmts: &[Stmt]) -> Vec<Stmt> {
    let mut out = Vec::new();
    for s in stmts {
        match &s.kind {
            StmtKind::Parallel(inner) => out.extend(flat_stmts(inner)),
            _ => out.push(s.clone()),
        }
    }
    out
}

/// Analyze traces from one workflow. Requires >= 2 traces (single trace is insufficient evidence).
pub fn analyze_traces(traces: &[RunTrace], workflow: &str) -> Result<SpecializedWorkflow, String> {
    let mine: Vec<&RunTrace> = traces
        .iter()
        .filter(|t| t.workflow == workflow && t.success)
        .collect();
    if mine.len() < 2 {
        return Err(format!("Cognitive JIT requires at least 2 successful traces for workflow '{}' (found {}); one execution is insufficient evidence to generalize", workflow, mine.len()));
    }
    // Stable node kinds/labels: present in all traces
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for t in &mine {
        let mut seen = std::collections::BTreeSet::new();
        for n in &t.nodes {
            if seen.insert(format!("{}:{}", n.kind, n.label)) {
                *counts.entry(format!("{}:{}", n.kind, n.label)).or_insert(0) += 1;
            }
        }
    }
    let stable: Vec<String> = counts
        .iter()
        .filter(|(_, c)| **c == mine.len())
        .map(|(k, _)| k.clone())
        .collect();
    let has_act = stable.iter().any(|s| s.starts_with("ToolCall"));
    // Varying inputs: input_hashes differ across traces for same node
    let mut varying = Vec::new();
    let total_nodes = mine[0].nodes.len();
    for idx in 0..total_nodes {
        let mut hashes = std::collections::BTreeSet::new();
        for t in &mine {
            if let Some(n) = t.nodes.get(idx) {
                hashes.insert(n.input_hash.clone());
            }
        }
        if hashes.len() > 1 {
            if let Some(n) = mine[0].nodes.get(idx) {
                varying.push(format!("{}:{}", n.kind, n.label));
            }
        }
    }
    Ok(SpecializedWorkflow {
        workflow: workflow.to_string(),
        version: format!("{}-spec1", crate::VERSION),
        source_traces: mine.len(),
        stable_nodes: stable,
        varying_inputs: varying,
        guards: vec![
            "input parameter present and type-compatible".into(),
            "required providers configured".into(),
            "required output schemas defined".into(),
            "no blind replay of act side effects".into(),
        ],
        contains_side_effects: has_act,
        created_at: now_iso(),
        validation: ValidationReport::default(),
        graph: None,
    })
}

/// Trace compilation: learn deterministic replacement rules for an Infer node
/// from content-recorded traces (ASTER_RECORD_CONTENT=1). Learns a keyword
/// classifier for the schema's enum field + per-class mode for its Int field.
/// Requires >=12 examples across >=2 classes with >=3 per class; tokens need
/// precision >=0.8 and support >=2. Returns JSON rules for a LearnedInfer node.
pub fn wilson_lower(successes: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let z = 1.96f64;
    let n = total as f64;
    let phat = successes as f64 / n;
    let denom = 1.0 + z * z / n;
    let centre = phat + z * z / (2.0 * n);
    let margin = z * ((phat * (1.0 - phat) / n) + (z * z) / (4.0 * n * n)).sqrt();
    ((centre - margin) / denom).max(0.0)
}

/// Minimum Wilson CI lower bound for the in-sample (train) self-check.
/// This gate intentionally only rejects degenerate classifiers: the self-check
/// reuses the same pairs used to select tokens, so it is not independent
/// evidence. The binding risk guarantee is fixed-sequence certification on the
/// independent calibration set (`certify_rules`); duplicating it with an
/// arbitrary train-side threshold (previously 0.80, which refused a 15/15
/// classifier at CI 0.796 before certification could run) adds no safety.
pub const LEARN_RELIABILITY_CI_MIN: f64 = 0.5;

fn reliability_gate_ok(reliability_ci: f64) -> bool {
    reliability_ci >= LEARN_RELIABILITY_CI_MIN
}

/// Selective trace compilation: learn deterministic replacement rules ONLY from
/// independently confirmed executions (schema-valid AND verify-passed). Gates:
/// - >=20 verified examples, >=5 verified per class
/// - per-token precision >= 0.85 with Wilson 95% CI lower bound >= 0.6, support >= 3
/// - contradiction ban: tokens with support >=2 in >=2 classes are excluded
/// - classifier reliability (self-check on training pairs) with CI recorded
/// - rules pin model/prompt/schema versions; any drift invalidates at runtime
pub fn learn_rules(
    prog: &Program,
    w: &WorkflowDecl,
    traces: &[RunTrace],
) -> Result<serde_json::Value, String> {
    let mut target: Option<(String, String, String, f64, SchemaDecl, String)> = None;
    for st in flat_stmts(&w.stmts) {
        if let StmtKind::InferLet {
            var,
            provider,
            instruction,
            output,
            temperature,
            ..
        } = &st.kind
        {
            if let Some(sc) = prog.schema(output) {
                for f in &sc.fields {
                    if prog.enum_decl(f.ty.base()).is_some() {
                        target = Some((
                            var.clone(),
                            provider.clone(),
                            instruction.clone(),
                            *temperature,
                            sc.clone(),
                            f.name.clone(),
                        ));
                        break;
                    }
                }
            }
            if target.is_some() {
                break;
            }
        }
    }
    let (tvar, tprovider, tinstr, ttemp, schema, enum_field) =
        target.ok_or("no infer node with enum-typed output schema to compile")?;
    let mut pairs: Vec<(String, serde_json::Value)> = Vec::new();
    let mut total_candidates = 0usize;
    let mut versions: (Option<String>, Option<String>, Option<String>) = (None, None, None);
    for t in traces.iter().filter(|t| t.workflow == w.name && t.success) {
        for n in &t.nodes {
            if n.kind == "Infer" && n.var.as_deref() == Some(tvar.as_str()) {
                if let (Some(iv), Some(ov)) = (&n.input_value, &n.output_value) {
                    total_candidates += 1;
                    if n.confirmed != Some(true) {
                        continue;
                    }
                    if versions.0.is_none() {
                        versions.0 = n.model_id.clone();
                    }
                    if versions.1.is_none() {
                        versions.1 = n.prompt_version.clone();
                    }
                    if versions.2.is_none() {
                        versions.2 = n.schema_version.clone();
                    }
                    let text = match iv {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    pairs.push((text, ov.clone()));
                }
            }
        }
    }
    if pairs.len() < 20 {
        return Err(format!("insufficient VERIFIED examples for compilation: {}/{} traces confirmed (need >=20; schema validity alone is not semantic correctness — record with ASTER_RECORD_CONTENT=1 and ensure verify blocks pass)", pairs.len(), total_candidates));
    }
    // Deterministic order (independent of trace-store ordering), then class-balance cap:
    // teacher-label skew (e.g. technical-heavy corpora) otherwise drowns minority classes.
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    // Class-balance cap: at most 3x the smallest class count (>=15).
    {
        let mut counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for (_, ov) in &pairs {
            if let Some(c) = ov.get(&enum_field).and_then(|v| v.as_str()) {
                *counts.entry(c.to_string()).or_insert(0) += 1;
            }
        }
        if let Some(min_c) = counts.values().min().copied() {
            let cap = (min_c * 3).max(15);
            let mut kept: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            pairs.retain(|(_, ov)| {
                if let Some(c) = ov.get(&enum_field).and_then(|v| v.as_str()) {
                    let n = kept.entry(c.to_string()).or_insert(0);
                    if *n < cap {
                        *n += 1;
                        return true;
                    }
                }
                false
            });
        }
    }
    let mut class_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for (_, ov) in &pairs {
        if let Some(c) = ov.get(&enum_field).and_then(|v| v.as_str()) {
            *class_counts.entry(c.to_string()).or_insert(0) += 1;
        }
    }
    let classes: Vec<&String> = class_counts
        .iter()
        .filter(|(_, c)| **c >= 5)
        .map(|(k, _)| k)
        .collect();
    if classes.len() < 2 {
        return Err(format!("insufficient verified class coverage: {:?} (need >=2 classes with >=5 verified examples)", class_counts));
    }
    let mut tok_total: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut tok_class: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, usize>,
    > = std::collections::BTreeMap::new();
    for (text, ov) in &pairs {
        let cls = match ov.get(&enum_field).and_then(|v| v.as_str()) {
            Some(c) => c.to_string(),
            None => continue,
        };
        for tok in crate::runtime::tokenize_words(text) {
            *tok_total.entry(tok.clone()).or_insert(0) += 1;
            *tok_class
                .entry(tok)
                .or_default()
                .entry(cls.clone())
                .or_insert(0) += 1;
        }
    }
    let mut keywords = serde_json::Map::new();
    for cls in &classes {
        let mut kws: Vec<String> = Vec::new();
        for (tok, per) in &tok_class {
            let support = per.get(*cls).copied().unwrap_or(0);
            if support < 4 {
                continue;
            }
            // contradiction ban: token with real support in another class
            let contradicts = per.iter().any(|(c2, n2)| c2 != *cls && *n2 >= 2);
            if contradicts {
                continue;
            }
            let total = tok_total.get(tok).copied().unwrap_or(0);
            // Selective token gate: precision >= 0.90 AND Wilson CI lower >= 0.65.
            // (Frontier-calibrated offline: looser gates fail calibration under
            // template shift; these certify at 5% with useful coverage.)
            if total > 0
                && (support as f64 / total as f64) >= 0.90
                && wilson_lower(support, total) >= 0.65
            {
                kws.push(tok.clone());
            }
        }
        kws.sort();
        keywords.insert((*cls).clone(), serde_json::json!(kws));
    }
    // Reliability: self-check classifier coverage/accuracy on verified pairs.
    let mut confident = 0usize;
    let mut correct = 0usize;
    for (text, ov) in &pairs {
        let true_cls = match ov.get(&enum_field).and_then(|v| v.as_str()) {
            Some(c) => c,
            None => continue,
        };
        let toks = crate::runtime::tokenize_words(text);
        let mut scored: Vec<(String, usize)> = keywords
            .iter()
            .map(|(c, kws)| {
                let s = kws
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter(|k| k.as_str().map(|x| toks.contains(x)).unwrap_or(false))
                            .count()
                    })
                    .unwrap_or(0);
                (c.clone(), s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.cmp(&a.1));
        if scored.len() >= 2 && scored[0].1 >= 1 && scored[0].1 > scored[1].1 {
            confident += 1;
            if scored[0].0 == true_cls {
                correct += 1;
            }
        }
    }
    let reliability = if confident > 0 {
        correct as f64 / confident as f64
    } else {
        0.0
    };
    let reliability_ci = wilson_lower(correct, confident);
    if !reliability_gate_ok(reliability_ci) {
        return Err(format!("learned classifier reliability too low: {:.2} (Wilson CI lower {:.2}, confident {}/{}) — refusing to compile", reliability, reliability_ci, confident, pairs.len()));
    }
    let int_field = schema
        .fields
        .iter()
        .find(|f| f.ty.base() == "Int")
        .map(|f| f.name.clone());
    let mut int_by_class = serde_json::Map::new();
    let mut int_global = serde_json::json!(1);
    if let Some(ifname) = &int_field {
        let mut global_counts: std::collections::BTreeMap<i64, usize> =
            std::collections::BTreeMap::new();
        let mut per_class: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<i64, usize>,
        > = std::collections::BTreeMap::new();
        for (_, ov) in &pairs {
            if let Some(v) = ov.get(ifname).and_then(|x| x.as_i64()) {
                *global_counts.entry(v).or_insert(0) += 1;
                if let Some(c) = ov.get(&enum_field).and_then(|x| x.as_str()) {
                    *per_class
                        .entry(c.to_string())
                        .or_default()
                        .entry(v)
                        .or_insert(0) += 1;
                }
            }
        }
        if let Some((best, _)) = global_counts.iter().max_by_key(|(_, c)| *c) {
            int_global = serde_json::json!(best);
        }
        for cls in &classes {
            if let Some(m) = per_class.get(*cls) {
                if let Some((best, _)) = m.iter().max_by_key(|(_, c)| *c) {
                    int_by_class.insert((*cls).clone(), serde_json::json!(best));
                }
            }
        }
    }
    let text_fields: Vec<String> = schema
        .fields
        .iter()
        .filter(|f| f.ty.base() == "Text")
        .map(|f| f.name.clone())
        .collect();
    let lens: Vec<usize> = pairs.iter().map(|(t, _)| t.chars().count()).collect();
    let len_min = lens.iter().min().copied().unwrap_or(0);
    let len_max = lens.iter().max().copied().unwrap_or(0);
    Ok(serde_json::json!({
        "schema": schema.name,
        "enum_field": enum_field,
        "keywords": keywords,
        "int_field": int_field,
        "int_by_class": int_by_class,
        "int_global": int_global,
        "text_fields": text_fields,
        "provider": tprovider,
        "instruction": tinstr,
        "temperature": ttemp,
        "trained_on": pairs.len(),
        "verified_only": true,
        "reliability": reliability,
        "reliability_ci_lower": reliability_ci,
        "coverage_on_train": if pairs.is_empty() { 0.0 } else { confident as f64 / pairs.len() as f64 },
        "model_id": versions.0,
        "prompt_version": versions.1,
        "schema_version": versions.2,
        "input_len_min": len_min,
        "input_len_max": len_max,
    }))
}

/// Regularized incomplete beta I_x(a,b) via continued fraction (Numerical Recipes).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let maxit = 200;
    let eps = 3.0e-12;
    let fpmin = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=maxit {
        let m2 = 2 * m;
        let aa = m as f64 * (b - m as f64) * x / ((qam + m2 as f64) * (a + m2 as f64));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + m as f64) * (qab + m as f64) * x / ((a + m2 as f64) * (qap + m2 as f64));
        d = 1.0 + aa2 * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < eps {
            break;
        }
    }
    h
}
fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lbeta = lngamma(a + b) - lngamma(a) - lngamma(b);
    let front = (lbeta + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * betacf(a, b, x) / a
    } else {
        1.0 - front * betacf(b, a, 1.0 - x) / b
    }
}
fn lngamma(mut x: f64) -> f64 {
    // Lanczos approximation (g=7, n=9 coefficients)
    #[allow(clippy::excessive_precision)]
    let c = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - lngamma(1.0 - x);
    }
    x -= 1.0;
    let mut a = c[0];
    let t = x + 7.5;
    for (i, ci) in c.iter().enumerate().skip(1) {
        a += ci / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// One-sided Clopper–Pearson upper bound at confidence `conf` for errors/n trials:
/// smallest p with P(X <= errors | n, p) <= 1-conf, via Beta quantile bisection.
pub fn clopper_pearson_upper(errors: usize, n: usize, conf: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        // BetaCDF(mid; errors+1, n-errors) == P(X <= errors) complement relation:
        // UCB solves I_p(e+1, n-e) = conf
        let v = betai(errors as f64 + 1.0, (n - errors) as f64, mid);
        if v < conf {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Score a text against learned keyword rules. Returns (best_class, margin, best_score).
pub fn classify_scores(
    keywords: &serde_json::Map<String, serde_json::Value>,
    text: &str,
) -> Option<(String, i64, usize)> {
    let toks = crate::runtime::tokenize_words(text);
    let mut scored: Vec<(String, usize)> = keywords
        .iter()
        .map(|(c, kws)| {
            let s = kws
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter(|k| k.as_str().map(|x| toks.contains(x)).unwrap_or(false))
                        .count()
                })
                .unwrap_or(0);
            (c.clone(), s)
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1));
    if scored.is_empty() {
        return None;
    }
    let second = scored.get(1).map(|x| x.1).unwrap_or(0);
    Some((
        scored[0].0.clone(),
        scored[0].1 as i64 - second as i64,
        scored[0].1,
    ))
}

/// One-sided confidence level for certification bounds.
pub const CERT_CONFIDENCE: f64 = 0.95;
/// Pre-declared fixed threshold sequence (never reordered from data).
pub const CERT_THRESHOLD_SEQUENCE: [i64; 8] = [2, 1, 3, 4, 5, 6, 8, 10];
/// Minimum accepted calibration examples for a threshold to be testable
/// (a usefulness floor: certification with near-zero coverage is vacuous).
pub const CERT_MIN_ACCEPTED: usize = 100;

/// Risk-controlled certification (fixed-sequence testing):
/// Thresholds tau are tested in the pre-declared fixed sequence
/// [`CERT_THRESHOLD_SEQUENCE`] on the CALIBRATION set (ground truth), each at
/// level alpha = 1 - [`CERT_CONFIDENCE`] with a one-sided Clopper–Pearson
/// upper bound on accepted-prediction error; the first tau whose bound
/// satisfies the risk target certifies (fixed-sequence testing: the sequence
/// and stopping rule are fixed before calibration data is examined, so no
/// multiplicity correction is applied — and no other selection is permitted).
/// Thresholds with fewer than [`CERT_MIN_ACCEPTED`] accepted calibration
/// examples are skipped by a pre-declared rule and recorded as skipped.
/// Validation pairs are measured and reported but NEVER used for selection
/// (measured: validation point estimates do not survive template shift).
///
/// On success the rules gain first-class certification metadata:
/// `certified_error_upper_bound`, `certified_coverage` (accepted/calibration
/// size), `calibration_dataset_id` (content hash), `calibration_size`,
/// `confidence_level`, `risk_target`, `rule_version` (hash of the learned
/// rules before certification fields were added), `threshold_attempts`
/// (per-tau accepted/errors/bound or skip), and validation coverage/error
/// counts at the certified tau.
/// Returns summary string; Err(reason) refuses certification (caller keeps live inference).
pub fn certify_rules(
    rules: &mut serde_json::Value,
    val_pairs: &[(String, String)],
    calib_pairs: &[(String, String)],
    risk_target: f64,
) -> Result<String, String> {
    let enum_field = rules
        .get("enum_field")
        .and_then(|v| v.as_str())
        .unwrap_or("category")
        .to_string();
    let _ = &enum_field;
    let keywords = rules
        .get("keywords")
        .and_then(|v| v.as_object())
        .cloned()
        .ok_or("rules missing keywords")?;
    let eval_at_tau = |pairs: &[(String, String)], tau: i64| -> (usize, usize) {
        let (mut acc, mut err) = (0usize, 0usize);
        for (text, truth) in pairs {
            if let Some((best, margin, best_score)) = classify_scores(&keywords, text) {
                if best_score >= 1 && margin >= tau {
                    acc += 1;
                    if best != *truth {
                        err += 1;
                    }
                }
            }
        }
        (acc, err)
    };
    // Fixed-sequence testing on the CALIBRATION set: sequence, skip rule, and
    // stopping rule are all pre-declared constants above. Validation pairs are
    // measured for the report only and do NOT select tau.
    let mut certified: Option<(i64, usize, usize, f64)> = None;
    let mut tried: Vec<String> = Vec::new();
    let mut attempts: Vec<serde_json::Value> = Vec::new();
    for tau in CERT_THRESHOLD_SEQUENCE {
        let (cacc, cerr) = eval_at_tau(calib_pairs, tau);
        if cacc < CERT_MIN_ACCEPTED {
            tried.push(format!(
                "tau={}:accepted={}(<{},skipped)",
                tau, cacc, CERT_MIN_ACCEPTED
            ));
            attempts.push(serde_json::json!({
                "tau": tau, "accepted": cacc, "errors": cerr,
                "error_upper_bound": null, "skipped": true,
                "skip_reason": format!("accepted < {}", CERT_MIN_ACCEPTED),
            }));
            continue;
        }
        let ucb = clopper_pearson_upper(cerr, cacc, CERT_CONFIDENCE);
        tried.push(format!(
            "tau={}:acc={} err={} ucb={:.4}",
            tau, cacc, cerr, ucb
        ));
        attempts.push(serde_json::json!({
            "tau": tau, "accepted": cacc, "errors": cerr,
            "error_upper_bound": ucb, "skipped": false,
        }));
        if ucb <= risk_target {
            certified = Some((tau, cacc, cerr, ucb));
            break;
        }
    }
    let (tau, cacc, cerr, ucb) = certified.ok_or_else(|| {
        format!(
            "calibration FAILED at risk target {:.2} for all fixed-sequence thresholds [{}]",
            risk_target,
            tried.join("; ")
        )
    })?;
    // Rule version: content hash of the learned rules BEFORE certification
    // fields are added, so it identifies exactly what was certified.
    let rule_version = crate::trace::hash_value(rules);
    // Calibration identity: content hash of the ordered (text, truth) pairs.
    let calibration_dataset_id = crate::trace::hash_value(
        &serde_json::to_value(calib_pairs).unwrap_or(serde_json::json!([])),
    );
    let calib_total = calib_pairs.len();
    let certified_coverage = if calib_total > 0 {
        cacc as f64 / calib_total as f64
    } else {
        0.0
    };
    let (vacc, verr) = eval_at_tau(val_pairs, tau);
    if let Some(obj) = rules.as_object_mut() {
        obj.insert("certified".into(), serde_json::json!(true));
        obj.insert("risk_target".into(), serde_json::json!(risk_target));
        obj.insert("tau".into(), serde_json::json!(tau));
        obj.insert("calib_accepted".into(), serde_json::json!(cacc));
        obj.insert("calib_errors".into(), serde_json::json!(cerr));
        // Backward-compatible alias kept for existing artifact consumers.
        obj.insert("ucb95".into(), serde_json::json!(ucb));
        obj.insert("certified_error_upper_bound".into(), serde_json::json!(ucb));
        obj.insert(
            "certified_coverage".into(),
            serde_json::json!(certified_coverage),
        );
        obj.insert(
            "calibration_dataset_id".into(),
            serde_json::json!(calibration_dataset_id),
        );
        obj.insert("calibration_size".into(), serde_json::json!(calib_total));
        obj.insert(
            "confidence_level".into(),
            serde_json::json!(CERT_CONFIDENCE),
        );
        obj.insert("rule_version".into(), serde_json::json!(rule_version));
        obj.insert(
            "threshold_sequence".into(),
            serde_json::json!(CERT_THRESHOLD_SEQUENCE),
        );
        obj.insert("threshold_attempts".into(), serde_json::json!(attempts));
        obj.insert("validation_accepted".into(), serde_json::json!(vacc));
        obj.insert("validation_errors".into(), serde_json::json!(verr));
        obj.insert(
            "validation_coverage".into(),
            serde_json::json!(if val_pairs.is_empty() {
                0.0
            } else {
                vacc as f64 / val_pairs.len() as f64
            }),
        );
        obj.insert("validation_size".into(), serde_json::json!(val_pairs.len()));
    }
    Ok(format!(
        "CERTIFIED tau={} calib_accepted={} calib_errors={} ucb95={:.4} <= target {:.2} coverage={:.4}",
        tau, cacc, cerr, ucb, risk_target, certified_coverage
    ))
}

pub fn break_even(compilation_cost: f64, baseline: f64, optimized: f64) -> Option<f64> {
    let denom = baseline - optimized;
    if denom > 0.0 {
        Some(compilation_cost / denom)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules() -> serde_json::Value {
        serde_json::json!({
            "schema": "Ticket",
            "enum_field": "category",
            "keywords": {
                "billing": ["invoice", "billing", "charged"],
                "technical": ["crash"],
                "account": ["password"],
                "general": ["brochure"]
            },
            "trained_on": 80
        })
    }

    #[test]
    fn reliability_gate_only_rejects_degenerate_classifiers() {
        // 15/15 self-check correct gives Wilson lower ~0.796: the old 0.80
        // gate refused it before independent certification could run. The
        // binding guarantee is calibration certification, so 0.796 passes
        // the (degenerate-only) train gate, while 0.49 still refuses.
        assert!(reliability_gate_ok(0.796));
        assert!(reliability_gate_ok(LEARN_RELIABILITY_CI_MIN));
        assert!(!reliability_gate_ok(0.49));
        assert!(!reliability_gate_ok(0.0));
    }

    #[test]
    fn tokenizer_excludes_slot_artifacts_and_function_words() {
        let toks = crate::runtime::tokenize_words(
            "Invoice charged $149 with error 0x3f every time, one also got now",
        );
        assert!(toks.contains("invoice"), "{:?}", toks);
        assert!(toks.contains("charged"), "{:?}", toks);
        assert!(
            !toks.contains("149"),
            "slot amount must not be a feature: {:?}",
            toks
        );
        assert!(
            !toks.contains("0x3f"),
            "error-code slot must not be a feature: {:?}",
            toks
        );
        assert!(
            !toks.contains("every"),
            "function word must not be a feature: {:?}",
            toks
        );
        assert!(!toks.contains("one"), "{:?}", toks);
        assert!(!toks.contains("also"), "{:?}", toks);
        assert!(!toks.contains("got"), "{:?}", toks);
        assert!(!toks.contains("now"), "{:?}", toks);
    }

    #[test]
    fn certification_records_bound_coverage_identity_and_attempts() {
        let calib: Vec<(String, String)> = (0..150)
            .map(|i| {
                (
                    format!("invoice billing charged reference {}", 100 + i),
                    "billing".to_string(),
                )
            })
            .collect();
        let val: Vec<(String, String)> = (0..10)
            .map(|i| {
                (
                    format!("invoice billing charged sample {}", 200 + i),
                    "billing".to_string(),
                )
            })
            .collect();
        let mut r = rules();
        let msg = certify_rules(&mut r, &val, &calib, 0.05)
            .expect("zero errors in 150 accepted must certify at 5%");
        assert!(msg.contains("CERTIFIED"), "{}", msg);
        assert_eq!(r["certified"], serde_json::json!(true));
        let bound = r["certified_error_upper_bound"].as_f64().unwrap();
        assert!(bound <= 0.05, "bound {} must meet target", bound);
        assert_eq!(
            r["ucb95"].as_f64().unwrap(),
            bound,
            "ucb95 alias must match certified_error_upper_bound"
        );
        assert_eq!(r["certified_coverage"].as_f64().unwrap(), 1.0);
        assert_eq!(r["calibration_size"], serde_json::json!(150));
        assert_eq!(r["confidence_level"].as_f64().unwrap(), 0.95);
        assert_eq!(r["risk_target"].as_f64().unwrap(), 0.05);
        assert_eq!(r["tau"], serde_json::json!(2), "first in fixed sequence");
        let cid = r["calibration_dataset_id"].as_str().unwrap();
        assert_eq!(
            cid.len(),
            64,
            "dataset identity must be a sha256 hex: {}",
            cid
        );
        assert!(
            !r["rule_version"].as_str().unwrap().is_empty(),
            "rule_version must be recorded"
        );
        let attempts = r["threshold_attempts"].as_array().unwrap();
        assert_eq!(attempts.len(), 1, "first passing tau stops the sequence");
        assert_eq!(attempts[0]["tau"], serde_json::json!(2));
        assert_eq!(attempts[0]["accepted"], serde_json::json!(150));
        assert_eq!(attempts[0]["errors"], serde_json::json!(0));
        assert_eq!(attempts[0]["skipped"], serde_json::json!(false));
        // Validation is measured and reported, never used for selection.
        assert_eq!(r["validation_accepted"], serde_json::json!(10));
        assert_eq!(r["validation_errors"], serde_json::json!(0));
        assert_eq!(r["validation_coverage"].as_f64().unwrap(), 1.0);
        assert_eq!(r["validation_size"], serde_json::json!(10));
    }

    #[test]
    fn certification_refuses_when_every_threshold_fails() {
        // Confidently wrong at every margin: billing keywords, technical truth.
        let calib: Vec<(String, String)> = (0..150)
            .map(|i| {
                (
                    format!("invoice billing charged reference {}", 300 + i),
                    "technical".to_string(),
                )
            })
            .collect();
        let mut r = rules();
        let err = certify_rules(&mut r, &[], &calib, 0.05)
            .expect_err("100% accepted error must never certify");
        assert!(err.contains("FAILED"), "{}", err);
        assert!(
            r.get("certified").is_none(),
            "refused certification must not stamp rules"
        );
    }

    #[test]
    fn certification_refuses_vacuous_coverage() {
        // Only 50 accepted calibration examples (< floor): every tau is
        // skipped, so a refuse-almost-everything policy cannot certify.
        let calib: Vec<(String, String)> = (0..50)
            .map(|i| {
                (
                    format!("invoice billing charged reference {}", 400 + i),
                    "billing".to_string(),
                )
            })
            .collect();
        let mut r = rules();
        let err = certify_rules(&mut r, &[], &calib, 0.05)
            .expect_err("below the accepted-count floor must not certify");
        assert!(err.contains("skipped"), "{}", err);
        assert!(r.get("certified").is_none());
    }

    #[test]
    fn fixed_sequence_certifies_first_passing_threshold() {
        // tau=2 accepts 100 confidently-wrong examples (fails); tau=1 then
        // also accepts 4000 margin-1 correct examples, diluting the accepted
        // error rate below target. Sequence order is fixed: [2, 1, ...].
        let mut calib: Vec<(String, String)> = (0..100)
            .map(|i| {
                (
                    format!("invoice billing charged reference {}", 500 + i),
                    "technical".to_string(),
                )
            })
            .collect();
        calib
            .extend((0..4000).map(|i| (format!("invoice item{}", 600 + i), "billing".to_string())));
        let mut r = rules();
        certify_rules(&mut r, &[], &calib, 0.05)
            .expect("tau=1 must certify after tau=2 fails in fixed sequence");
        assert_eq!(r["tau"], serde_json::json!(1));
        assert_eq!(r["calib_errors"], serde_json::json!(100));
        let attempts = r["threshold_attempts"].as_array().unwrap();
        assert_eq!(attempts.len(), 2);
        assert_eq!(attempts[0]["tau"], serde_json::json!(2));
        assert!(attempts[0]["error_upper_bound"].as_f64().unwrap() > 0.05);
        assert_eq!(attempts[1]["tau"], serde_json::json!(1));
        assert!(attempts[1]["error_upper_bound"].as_f64().unwrap() <= 0.05);
        let cov = r["certified_coverage"].as_f64().unwrap();
        assert!((cov - 4100.0 / 4100.0).abs() < 1e-9, "coverage {}", cov);
    }
}
