use crate::ast::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NodeKind {
    Input,
    Constant,
    Compute,
    Infer,
    /// Trace-compiled deterministic replacement for an Infer node (keyword rules
    /// learned from content-recorded traces; falls back to the original provider
    /// call when rules do not confidently apply).
    LearnedInfer,
    Decide,
    ToolCall,
    Verify,
    Branch,
    Parallel,
    StateRead,
    StateWrite,
    Return,
    Budget,
    Stream,
}
impl NodeKind {
    pub fn name(&self) -> String {
        format!("{:?}", self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub id: usize,
    pub kind: NodeKind,
    pub label: String,
    pub deps: Vec<usize>,
    pub out_type: String,
    pub effects: Vec<String>,
    pub span: Span,
    // payloads (one used depending on kind)
    pub expr: Option<Expr>,
    pub provider: Option<String>,
    #[serde(default)]
    pub fallback_provider: Option<String>,
    #[serde(default)]
    pub min_confidence: Option<f64>,
    #[serde(default)]
    pub learned_rules: Option<serde_json::Value>,
    pub instruction: Option<String>,
    pub output_schema: Option<String>,
    pub temperature: Option<f64>,
    /// Per-inference output token cap (overrides the workflow cap for this call).
    #[serde(default)]
    pub max_output_tokens: Option<i64>,
    pub choices: Vec<String>,
    pub tool: Option<String>,
    pub input_expr: Option<Expr>,
    pub asserts: Vec<Expr>,
    pub var: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirGraph {
    pub workflow: String,
    pub ret_type: String,
    pub param: Option<(String, String)>,
    pub budget: Budget,
    pub nodes: Vec<Node>,
    pub return_node: Option<usize>,
    pub var_node: std::collections::BTreeMap<String, usize>,
}

fn expr_vars(e: &Expr) -> Vec<String> {
    let mut v = Vec::new();
    e.vars(&mut v);
    v
}

pub fn lower(p: &Program, w: &WorkflowDecl) -> AirGraph {
    let mut nodes: Vec<Node> = Vec::new();
    let mut var_node: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut budget = Budget {
        max_model_calls: None,
        max_input_tokens: None,
        max_output_tokens: None,
        timeout_secs: None,
        max_concurrency: None,
    };
    let mut next_id = 0usize;
    let mk = |nodes: &mut Vec<Node>,
              kind: NodeKind,
              label: &str,
              deps: Vec<usize>,
              out_type: &str,
              effects: Vec<String>,
              span: Span,
              var: Option<String>|
     -> usize {
        let id = nodes.len();
        nodes.push(Node {
            id,
            kind,
            label: label.to_string(),
            deps,
            out_type: out_type.to_string(),
            effects,
            span,
            expr: None,
            provider: None,
            learned_rules: None,
            fallback_provider: None,
            min_confidence: None,
            instruction: None,
            output_schema: None,
            temperature: None,
            max_output_tokens: None,
            choices: vec![],
            tool: None,
            input_expr: None,
            asserts: vec![],
            var,
        });
        id
    };
    let _ = &mut next_id;
    // Input node
    let param_pair = w.param.clone().map(|(n, t)| (n, t.render()));
    if let Some((pn, pt)) = &w.param {
        let id = mk(
            &mut nodes,
            NodeKind::Input,
            &format!("input {}", pn),
            vec![],
            &pt.render(),
            vec!["Pure".into()],
            w.span,
            Some(pn.clone()),
        );
        var_node.insert(pn.clone(), id);
    }
    let mut return_node = None;
    fn lower_stmts(
        stmts: &[Stmt],
        nodes: &mut Vec<Node>,
        var_node: &mut std::collections::BTreeMap<String, usize>,
        budget: &mut Budget,
        return_node: &mut Option<usize>,
        in_parallel: bool,
        last_dep: &mut Option<usize>,
    ) {
        for st in stmts {
            match &st.kind {
                StmtKind::Budget(b) => {
                    *budget = b.clone();
                }
                StmtKind::Let(name, e) | StmtKind::ComputeLet(name, e) => {
                    let deps: Vec<usize> = expr_vars(e)
                        .iter()
                        .filter_map(|v| var_node.get(v).copied())
                        .collect();
                    let out = "Json";
                    let id = nodes.len();
                    let label = format!("let {} = {}", name, e.render());
                    nodes.push(Node {
                        id,
                        kind: NodeKind::Compute,
                        label,
                        deps: deps.clone(),
                        out_type: out.into(),
                        effects: vec!["Pure".into()],
                        span: st.span,
                        expr: Some(e.clone()),
                        provider: None,
                        instruction: None,
                        output_schema: None,
                        temperature: None,
                        max_output_tokens: None,
                        choices: vec![],
                        tool: None,
                        input_expr: None,
                        asserts: vec![],
                        learned_rules: None,
                        fallback_provider: None,
                        min_confidence: None,
                        var: Some(name.clone()),
                    });
                    var_node.insert(name.clone(), id);
                    if !in_parallel {
                        *last_dep = Some(id);
                    }
                }
                StmtKind::InferLet {
                    var,
                    provider,
                    input,
                    instruction,
                    output,
                    temperature,
                    max_output_tokens,
                    fallback_provider,
                    min_confidence,
                } => {
                    let deps: Vec<usize> = expr_vars(input)
                        .iter()
                        .filter_map(|v| var_node.get(v).copied())
                        .collect();
                    let id = nodes.len();
                    nodes.push(Node {
                        id,
                        kind: NodeKind::Infer,
                        label: format!("infer {} output={}", var, output),
                        deps,
                        out_type: format!("Candidate<{}>", output),
                        effects: vec!["Inference".into(), "Network".into()],
                        span: st.span,
                        expr: None,
                        provider: Some(provider.clone()),
                        instruction: Some(instruction.clone()),
                        output_schema: Some(output.clone()),
                        temperature: Some(*temperature),
                        max_output_tokens: *max_output_tokens,
                        choices: vec![],
                        tool: None,
                        input_expr: Some(input.clone()),
                        asserts: vec![],
                        learned_rules: None,
                        fallback_provider: fallback_provider.clone(),
                        min_confidence: *min_confidence,
                        var: Some(var.clone()),
                    });
                    var_node.insert(var.clone(), id);
                    if !in_parallel {
                        *last_dep = Some(id);
                    }
                }
                StmtKind::DecideLet {
                    var,
                    provider,
                    input,
                    choices,
                } => {
                    let deps: Vec<usize> = expr_vars(input)
                        .iter()
                        .filter_map(|v| var_node.get(v).copied())
                        .collect();
                    let id = nodes.len();
                    nodes.push(Node {
                        id,
                        kind: NodeKind::Decide,
                        label: format!("decide {} choices={:?}", var, choices),
                        deps,
                        out_type: "Text".into(),
                        effects: vec!["Inference".into(), "Network".into()],
                        span: st.span,
                        expr: None,
                        provider: Some(provider.clone()),
                        instruction: None,
                        output_schema: None,
                        temperature: None,
                        max_output_tokens: None,
                        choices: choices.clone(),
                        tool: None,
                        input_expr: Some(input.clone()),
                        asserts: vec![],
                        learned_rules: None,
                        fallback_provider: None,
                        min_confidence: None,
                        var: Some(var.clone()),
                    });
                    var_node.insert(var.clone(), id);
                    if !in_parallel {
                        *last_dep = Some(id);
                    }
                }
                StmtKind::ActLet {
                    var,
                    tool,
                    input,
                    approval,
                    idempotency_key,
                } => {
                    let mut deps: Vec<usize> = expr_vars(input)
                        .iter()
                        .filter_map(|v| var_node.get(v).copied())
                        .collect();
                    if let Some(k) = idempotency_key {
                        for v in expr_vars(k) {
                            if let Some(d) = var_node.get(&v) {
                                if !deps.contains(d) {
                                    deps.push(*d);
                                }
                            }
                        }
                    }
                    let id = nodes.len();
                    // ToolCall payload reuse: instruction = approval mode, expr = idempotency-key expression.
                    nodes.push(Node {
                        id,
                        kind: NodeKind::ToolCall,
                        label: format!("act {} {}", var, tool),
                        deps,
                        out_type: "Json".into(),
                        effects: vec!["ToolCall".into(), "IO".into()],
                        span: st.span,
                        expr: idempotency_key.clone(),
                        provider: None,
                        instruction: Some(approval.clone()),
                        output_schema: None,
                        temperature: None,
                        max_output_tokens: None,
                        choices: vec![],
                        tool: Some(tool.clone()),
                        input_expr: Some(input.clone()),
                        asserts: vec![],
                        learned_rules: None,
                        fallback_provider: None,
                        min_confidence: None,
                        var: Some(var.clone()),
                    });
                    var_node.insert(var.clone(), id);
                    if !in_parallel {
                        *last_dep = Some(id);
                    }
                }
                StmtKind::Verify { target, asserts } => {
                    let mut deps = vec![];
                    if let Some(d) = var_node.get(target) {
                        deps.push(*d);
                    }
                    let id = nodes.len();
                    nodes.push(Node {
                        id,
                        kind: NodeKind::Verify,
                        label: format!("verify {}", target),
                        deps,
                        out_type: "Bool".into(),
                        effects: vec!["Pure".into()],
                        span: st.span,
                        expr: None,
                        provider: None,
                        instruction: None,
                        output_schema: None,
                        temperature: None,
                        max_output_tokens: None,
                        choices: vec![],
                        tool: None,
                        input_expr: None,
                        asserts: asserts.clone(),
                        learned_rules: None,
                        fallback_provider: None,
                        min_confidence: None,
                        var: Some(target.clone()),
                    });
                    let _ = id;
                    if !in_parallel {
                        *last_dep = Some(id);
                    }
                }
                StmtKind::Parallel(inner) => {
                    // Parallel node wraps region; inner lets keep only true data deps (DAG scheduler parallelizes)
                    let start = nodes.len();
                    let pid = nodes.len();
                    nodes.push(Node {
                        id: pid,
                        kind: NodeKind::Parallel,
                        label: "parallel".into(),
                        deps: vec![],
                        out_type: "Json".into(),
                        effects: vec!["Pure".into()],
                        span: st.span,
                        expr: None,
                        provider: None,
                        instruction: None,
                        output_schema: None,
                        temperature: None,
                        max_output_tokens: None,
                        choices: vec![],
                        tool: None,
                        input_expr: None,
                        asserts: vec![],
                        learned_rules: None,
                        fallback_provider: None,
                        min_confidence: None,
                        var: None,
                    });
                    let mut dummy = None;
                    lower_stmts(
                        inner,
                        nodes,
                        var_node,
                        budget,
                        return_node,
                        true,
                        &mut dummy,
                    );
                    // parallel node depends on inner nodes produced after it
                    let inner_ids: Vec<usize> = (start + 1..nodes.len()).collect();
                    nodes[pid].deps = inner_ids;
                    *last_dep = Some(pid);
                }
                StmtKind::Return(e) => {
                    let deps: Vec<usize> = expr_vars(e)
                        .iter()
                        .filter_map(|v| var_node.get(v).copied())
                        .collect();
                    let id = nodes.len();
                    nodes.push(Node {
                        id,
                        kind: NodeKind::Return,
                        label: format!("return {}", e.render()),
                        deps,
                        out_type: "Json".into(),
                        effects: vec!["Pure".into()],
                        span: st.span,
                        expr: Some(e.clone()),
                        provider: None,
                        instruction: None,
                        output_schema: None,
                        temperature: None,
                        max_output_tokens: None,
                        choices: vec![],
                        tool: None,
                        input_expr: None,
                        asserts: vec![],
                        learned_rules: None,
                        fallback_provider: None,
                        min_confidence: None,
                        var: None,
                    });
                    *return_node = Some(id);
                    *last_dep = Some(id);
                }
            }
        }
    }
    let mut last = None;
    lower_stmts(
        &w.stmts,
        &mut nodes,
        &mut var_node,
        &mut budget,
        &mut return_node,
        false,
        &mut last,
    );
    let _ = p;
    AirGraph {
        workflow: w.name.clone(),
        ret_type: w.ret.render(),
        param: param_pair,
        budget,
        nodes,
        return_node,
        var_node,
    }
}

impl AirGraph {
    pub fn to_dot(&self) -> String {
        let mut s = String::from("digraph aster {\n  rankdir=LR;\n");
        for n in &self.nodes {
            s.push_str(&format!(
                "  n{} [label=\"{}:{} {}\"];\n",
                n.id,
                n.id,
                n.kind.name(),
                n.label.replace('"', "'")
            ));
            for d in &n.deps {
                s.push_str(&format!("  n{} -> n{};\n", d, n.id));
            }
        }
        s.push_str("}\n");
        s
    }
    pub fn to_mermaid(&self) -> String {
        let mut s = String::from("flowchart LR\n");
        for n in &self.nodes {
            s.push_str(&format!(
                "    n{}[\"{} {}\"]\n",
                n.id,
                n.kind.name(),
                n.label.replace('"', "'")
            ));
            for d in &n.deps {
                s.push_str(&format!("    n{} --> n{}\n", d, n.id));
            }
        }
        s
    }
    /// Topological levels (Kahn). Parallel nodes' deps are region members.
    pub fn levels(&self) -> Vec<Vec<usize>> {
        let mut done = std::collections::BTreeSet::new();
        let mut levels = Vec::new();
        let mut remaining: Vec<usize> = self.nodes.iter().map(|n| n.id).collect();
        while !remaining.is_empty() {
            let ready: Vec<usize> = remaining
                .iter()
                .copied()
                .filter(|id| {
                    let node = &self.nodes[*id];
                    // ignore deps on Parallel wrapper's own children ordering quirks: deps must exist
                    node.deps.iter().all(|d| done.contains(d))
                })
                .collect();
            if ready.is_empty() {
                // cycle fallback: emit rest in order
                levels.push(remaining.clone());
                break;
            }
            for id in &ready {
                done.insert(*id);
            }
            // HashSet membership for the retain: Vec::contains made this
            // O(n^3)-ish on large graphs. `ready` keeps id order, so the
            // emitted levels are identical.
            let ready_set: std::collections::HashSet<usize> = ready.iter().copied().collect();
            remaining.retain(|id| !ready_set.contains(id));
            levels.push(ready);
        }
        levels
    }
}
