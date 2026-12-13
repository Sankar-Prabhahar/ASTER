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
        version: "0.3.0-spec1".into(),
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

pub fn break_even(compilation_cost: f64, baseline: f64, optimized: f64) -> Option<f64> {
    let denom = baseline - optimized;
    if denom > 0.0 {
        Some(compilation_cost / denom)
    } else {
        None
    }
}
