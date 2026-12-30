use crate::ast::*;
use crate::ir::*;
use crate::value::{eval_expr, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Static optimizations (Path A). Effect safety contract:
/// - Pure nodes may be folded, merged (CSE), or eliminated (DCE).
/// - Inference/Decide/ToolCall/State nodes are NEVER removed, merged, or reordered,
///   even if their result is unused (model/tool decisions are observable behavior).
pub fn optimize_static(g: &AirGraph, _prog: &Program) -> (AirGraph, Vec<String>) {
    let mut notes = Vec::new();
    let mut g = g.clone();
    let (g2, fold_notes) = fold_constants(g);
    g = g2;
    notes.extend(fold_notes);
    // CSE: duplicate pure compute exprs (same rendered expr, same deps) -> reroute to first.
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
    for n in &g.nodes {
        if n.kind == NodeKind::Compute {
            if let Some(e) = &n.expr {
                let key = format!("{}|{:?}", e.render(), n.deps);
                if let Some(&prev) = seen.get(&key) {
                    remap.insert(n.id, prev);
                } else {
                    seen.insert(key, n.id);
                }
            }
        }
    }
    if !remap.is_empty() {
        notes.push(format!(
            "cse: merged {} duplicate pure compute node(s)",
            remap.len()
        ));
        for n in g.nodes.iter_mut() {
            n.deps = n
                .deps
                .iter()
                .map(|d| *remap.get(d).unwrap_or(d))
                .collect::<Vec<_>>();
            n.deps.dedup();
            if let Some(&prev) = remap.get(&n.id) {
                n.label = format!("{} (cse->n{})", n.label, prev);
            }
        }
        for (_v, nid) in g.var_node.iter_mut() {
            if let Some(&prev) = remap.get(nid) {
                *nid = prev;
            }
        }
    }
    // DCE: drop pure Compute/Constant nodes not reachable from seeds.
    let (g3, dce_notes) = eliminate_dead_pure(g);
    g = g3;
    notes.extend(dce_notes);
    (g, notes)
}

/// Partial evaluation / constant folding to a fixpoint: a pure compute node whose
/// expression depends only on literals (or already-folded values) becomes a Constant.
fn fold_constants(mut g: AirGraph) -> (AirGraph, Vec<String>) {
    let mut notes = Vec::new();
    let mut folded_total = 0usize;
    loop {
        // env of folded var values
        let mut env: BTreeMap<String, Value> = BTreeMap::new();
        for n in &g.nodes {
            if n.kind == NodeKind::Constant {
                if let (Some(var), Some(e)) = (&n.var, &n.expr) {
                    if let Ok(v) = eval_expr(e, &BTreeMap::new()) {
                        env.insert(var.clone(), v);
                    }
                }
            }
        }
        let mut folded_this_pass = 0usize;
        for n in g.nodes.iter_mut() {
            if n.kind == NodeKind::Compute {
                if let Some(e) = &n.expr {
                    // Only fold when every referenced var is a known constant
                    // (or the expr is closed over literals).
                    let mut vars = Vec::new();
                    e.vars(&mut vars);
                    if vars.iter().all(|v| env.contains_key(v)) {
                        if let Ok(v) = eval_expr(e, &env) {
                            let lit = value_to_expr(&v);
                            n.expr = Some(lit.clone());
                            n.kind = NodeKind::Constant;
                            n.label = format!("constant {}", lit.render());
                            folded_this_pass += 1;
                        }
                    }
                }
            }
        }
        folded_total += folded_this_pass;
        if folded_this_pass == 0 {
            break;
        }
    }
    if folded_total > 0 {
        notes.push(format!(
            "constant-folding: folded {} pure node(s) to constants (partial evaluation)",
            folded_total
        ));
    }
    (g, notes)
}

fn value_to_expr(v: &Value) -> Expr {
    match v {
        Value::Text(s) => Expr::Text(s.clone()),
        Value::Int(i) => Expr::Int(*i),
        Value::Float(f) => Expr::Float(*f),
        Value::Bool(b) => Expr::Bool(*b),
        other => Expr::Text(other.to_json().to_string()),
    }
}

/// Dead-code elimination for pure nodes only, with reindexing.
/// Seeds: Return + every non-pure node (their deps are live). Pure nodes reachable
/// from seeds via deps survive; others are removed.
fn eliminate_dead_pure(g: AirGraph) -> (AirGraph, Vec<String>) {
    let mut reach: BTreeSet<usize> = BTreeSet::new();
    let mut stack: Vec<usize> = Vec::new();
    for n in &g.nodes {
        let is_pure_compute = matches!(n.kind, NodeKind::Compute | NodeKind::Constant);
        if !is_pure_compute || Some(n.id) == g.return_node {
            stack.push(n.id);
        }
    }
    while let Some(id) = stack.pop() {
        if reach.insert(id) {
            for d in &g.nodes[id].deps {
                stack.push(*d);
            }
        }
    }
    let removed: Vec<usize> = g
        .nodes
        .iter()
        .filter(|n| !reach.contains(&n.id))
        .map(|n| n.id)
        .collect();
    if removed.is_empty() {
        return (g, vec![]);
    }
    let mut reindex: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes: Vec<Node> = Vec::new();
    for n in &g.nodes {
        if reach.contains(&n.id) {
            reindex.insert(n.id, nodes.len());
            let mut nn = n.clone();
            nn.id = nodes.len();
            nodes.push(nn);
        }
    }
    for nn in nodes.iter_mut() {
        nn.deps = nn
            .deps
            .iter()
            .filter_map(|d| reindex.get(d).copied())
            .collect();
    }
    let var_node = g
        .var_node
        .iter()
        .filter_map(|(k, v)| reindex.get(v).map(|nv| (k.clone(), *nv)))
        .collect();
    let return_node = g.return_node.and_then(|r| reindex.get(&r).copied());
    let out = AirGraph {
        workflow: g.workflow.clone(),
        ret_type: g.ret_type.clone(),
        param: g.param.clone(),
        budget: g.budget.clone(),
        nodes,
        return_node,
        var_node,
    };
    (
        out,
        vec![format!(
            "dce: removed {} dead pure node(s) (effect-safe: no Inference/ToolCall touched)",
            removed.len()
        )],
    )
}

pub fn reachable_from_return(g: &AirGraph) -> BTreeSet<usize> {
    let mut reach = BTreeSet::new();
    if let Some(r) = g.return_node {
        let mut stack = vec![r];
        while let Some(id) = stack.pop() {
            if reach.insert(id) {
                for d in &g.nodes[id].deps {
                    stack.push(*d);
                }
            }
        }
    }
    reach
}

/// Cache-key input for pure nodes: the rendered expression plus the values of
/// ONLY the variables the expression actually references. A pure expression's
/// result cannot depend on variables it never reads, so unrelated environment
/// changes must not invalidate the entry (and serializing the whole environment
/// per compute node was O(env) waste).
pub fn pure_key_input(e: &Expr, env: &BTreeMap<String, Value>) -> serde_json::Value {
    let mut vs = Vec::new();
    e.vars(&mut vs);
    let mut m = serde_json::Map::new();
    for v in vs {
        if let Some(vv) = env.get(&v) {
            m.insert(v, vv.to_json());
        }
    }
    serde_json::json!({"expr": e.render(), "env": m})
}

/// Cache key for pure deterministic ops (content-addressed).
pub fn pure_cache_key(node: &Node, input_json: &serde_json::Value) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"aster-pure-v1");
    h.update(node.label.as_bytes());
    h.update(
        serde_json::to_string(input_json)
            .unwrap_or_default()
            .as_bytes(),
    );
    hex::encode(h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_key_ignores_unrelated_variables_and_tracks_referenced_ones() {
        let env_a: BTreeMap<String, Value> = [
            ("a".to_string(), Value::Int(1)),
            ("b".to_string(), Value::Int(99)),
        ]
        .into_iter()
        .collect();
        let env_b: BTreeMap<String, Value> = [
            ("a".to_string(), Value::Int(1)),
            ("b".to_string(), Value::Int(-5)),
        ]
        .into_iter()
        .collect();
        let env_c: BTreeMap<String, Value> = [
            ("a".to_string(), Value::Int(2)),
            ("b".to_string(), Value::Int(99)),
        ]
        .into_iter()
        .collect();
        let e = Expr::BinOp(
            Box::new(Expr::Var("a".into())),
            "+".into(),
            Box::new(Expr::Int(1)),
        );
        // Unrelated variable b differs -> identical key (the cached result is
        // still valid: the expression never reads b).
        assert_eq!(pure_key_input(&e, &env_a), pure_key_input(&e, &env_b));
        // Referenced variable a differs -> different key.
        assert_ne!(pure_key_input(&e, &env_a), pure_key_input(&e, &env_c));
    }
}
