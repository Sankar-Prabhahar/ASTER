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
        // Guard 1: required input field present and type-compatible (Text param needs string-ish)
        if let Some((pname, pty)) = &w.param {
            let obj = input_json.as_object();
            let has = match obj {
                Some(o) => {
                    o.contains_key(pname)
                        || o.contains_key("value")
                        || o.contains_key("input")
                        || o.len() == 1
                }
                None => true, // bare string/number input
            };
            if !has {
                return Err(format!("input missing required parameter '{}'", pname));
            }
            if pty.base() == "Text" {
                let v = input_json
                    .get(pname)
                    .or_else(|| input_json.get("value"))
                    .or_else(|| input_json.get("input"));
                if let Some(v) = v {
                    if !v.is_string() && !v.is_number() {
                        return Err(format!("parameter '{}' must be Text-compatible", pname));
                    }
                }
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
                    if self.contains_side_effects {
                        return Err("specialized workflow contains side-effecting act nodes: human approval required before reuse (refusing blind replay)".into());
                    }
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
        version: "0.4.0-spec1".into(),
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
pub fn learn_rules(
    prog: &Program,
    w: &WorkflowDecl,
    traces: &[RunTrace],
) -> Result<serde_json::Value, String> {
    // Target: first InferLet whose output schema has an enum-typed field.
    let mut target: Option<(String, String, String, f64, SchemaDecl, String)> = None; // var,provider,instr,temp,schema,enum_field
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
    for t in traces.iter().filter(|t| t.workflow == w.name && t.success) {
        for n in &t.nodes {
            if n.kind == "Infer" && n.var.as_deref() == Some(tvar.as_str()) {
                if let (Some(iv), Some(ov)) = (&n.input_value, &n.output_value) {
                    let text = match iv {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    pairs.push((text, ov.clone()));
                }
            }
        }
    }
    if pairs.len() < 12 {
        return Err(format!("insufficient content-recorded traces for compilation: found {} infer examples (record with ASTER_RECORD_CONTENT=1; need >=12)", pairs.len()));
    }
    // class counts
    let mut class_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for (_, ov) in &pairs {
        if let Some(c) = ov.get(&enum_field).and_then(|v| v.as_str()) {
            *class_counts.entry(c.to_string()).or_insert(0) += 1;
        }
    }
    let classes: Vec<&String> = class_counts
        .iter()
        .filter(|(_, c)| **c >= 3)
        .map(|(k, _)| k)
        .collect();
    if classes.len() < 2 {
        return Err(format!("insufficient class coverage for compilation: classes={:?} (need >=2 classes with >=3 examples)", class_counts));
    }
    // token precision/support per class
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
            if support >= 2 {
                let total = tok_total.get(tok).copied().unwrap_or(0);
                if total > 0 && (support as f64 / total as f64) >= 0.8 {
                    kws.push(tok.clone());
                }
            }
        }
        kws.sort();
        keywords.insert((*cls).clone(), serde_json::json!(kws));
    }
    // Int field mode per class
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
    }))
}

pub fn break_even(compilation_cost: f64, baseline: f64, optimized: f64) -> Option<f64> {
    let denom = baseline - optimized;
    if denom > 0.0 {
        Some(compilation_cost / denom)
    } else {
        None
    }
}
