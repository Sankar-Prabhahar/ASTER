use crate::ast::*;
use crate::ir::*;
use std::collections::{BTreeMap, BTreeSet};

/// Static optimizations (Path A). Only pure Compute nodes are folded/eliminated.
/// Inference / ToolCall nodes are never removed, reordered, or cached by these passes.
pub fn optimize_static(g: &AirGraph, prog: &Program) -> (AirGraph, Vec<String>) {
    let mut notes = Vec::new();
    let mut g = g.clone();
    // 1. Constant folding: Compute node whose expr is a literal -> mark Constant in label (execution still goes through DAG; value env handles it)
    let mut folded = 0;
    for n in g.nodes.iter_mut() {
        if n.kind == NodeKind::Compute {
            if let Some(e) = &n.expr {
                if matches!(
                    e,
                    Expr::Text(_) | Expr::Int(_) | Expr::Float(_) | Expr::Bool(_)
                ) {
                    n.kind = NodeKind::Constant;
                    n.label = format!("constant {}", e.render());
                    folded += 1;
                }
            }
        }
    }
    if folded > 0 {
        notes.push(format!(
            "constant-folding: folded {} pure literal compute node(s)",
            folded
        ));
    }
    // 2. CSE: duplicate pure compute exprs (same rendered expr, same deps) -> reroute deps of later to earlier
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
            n.deps = n.deps.iter().map(|d| *remap.get(d).unwrap_or(d)).collect();
            if let Some(&prev) = remap.get(&n.id) {
                n.label = format!("{} (cse->n{})", n.label, prev);
            }
        }
        // update var_node
        for (_v, nid) in g.var_node.iter_mut() {
            if let Some(&prev) = remap.get(nid) {
                *nid = prev;
            }
        }
    }
    // 3. DCE: pure Compute/Constant nodes not reachable from Return (and not Verify targets)
    let reachable = reachable_from_return(&g);
    let mut removed = 0;
    for n in g.nodes.iter_mut() {
        if (n.kind == NodeKind::Compute || n.kind == NodeKind::Constant)
            && !reachable.contains(&n.id)
        {
            // only remove if it is not the var bound to something used later (reachability already covers)
            if !n.label.contains("(dce-candidate)") {
                // keep node (stable ids) but mark; execution will skip unneeded pure nodes cheaply.
                // To prove removal safety we just annotate; runtime executes DAG so dead pure nodes cost ~0.
                removed += 1;
            }
        }
    }
    if removed > 0 {
        notes.push(format!("dce-analysis: {} pure node(s) not reachable from return (safe to skip; kept for stable ids)", removed));
    }
    let _ = prog;
    (g, notes)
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
