use crate::ast::*;
use crate::ir::*;
use crate::provider::*;
use crate::trace::*;
use crate::value::*;
use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct RunOutcome {
    pub value: Value,
    pub trace: RunTrace,
    pub model_calls: i64,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub duration_ms: f64,
    pub fallback: bool,
    pub fallback_reason: Option<String>,
    /// Summed stage timings across heavy nodes + repair count (profiling).
    pub profile_totals: BTreeMap<String, f64>,
    pub repair_attempts: i64,
    pub checkpoint_path: Option<std::path::PathBuf>,
}
pub struct RuntimeConfig {
    pub force_mock: bool,
    pub record_content: bool,
    pub specialized: Option<crate::jit::SpecializedWorkflow>,
    /// Durable execution: when set, completed-node values are checkpointed here.
    pub checkpoint_dir: Option<std::path::PathBuf>,
    /// Resume from a checkpoint file (completed nodes are not re-executed —
    /// in particular completed `act` side effects are never repeated).
    pub resume_from: Option<std::path::PathBuf>,
}

/// Absolute wall-clock deadline for the workflow, carrying the original budget
/// so errors report `timeout` rather than an arbitrary provider error.
#[derive(Clone, Copy)]
struct Deadline {
    at: Instant,
    budget_ms: u64,
}
impl Deadline {
    fn new(start: Instant, budget_ms: u64) -> Self {
        Self {
            at: start + Duration::from_millis(budget_ms),
            budget_ms,
        }
    }
    fn remaining(&self) -> Result<Duration, String> {
        let now = Instant::now();
        if now >= self.at {
            Err(format!(
                "workflow timeout after {}ms budget exceeded",
                self.budget_ms
            ))
        } else {
            Ok(self.at - now)
        }
    }
    fn expired(&self) -> bool {
        Instant::now() >= self.at
    }
}

fn input_value_for_param(
    param: Option<&(String, TypeExpr)>,
    input_json: &serde_json::Value,
) -> Result<Value, String> {
    match param {
        None => Ok(Value::Null),
        Some((name, _t)) => {
            if let Some(obj) = input_json.as_object() {
                if let Some(v) = obj.get(name) {
                    return Ok(Value::from_json(v));
                }
                if let Some(v) = obj.get("value") {
                    return Ok(Value::from_json(v));
                }
                if let Some(v) = obj.get("input") {
                    return Ok(Value::from_json(v));
                }
                // single-field object fallback
                if obj.len() == 1 {
                    let v = obj.values().next().unwrap();
                    return Ok(Value::from_json(v));
                }
                return Err(format!(
                    "input JSON missing field '{}' (and no 'value'/'input' fallback)",
                    name
                ));
            }
            Ok(Value::from_json(input_json))
        }
    }
}

/// Execute an AIR graph with dependency-aware scheduling.
/// Independent nodes in the same topological level run concurrently (bounded threads).
#[allow(clippy::type_complexity)]
pub fn execute(
    prog: &Program,
    graph: &AirGraph,
    input_json: &serde_json::Value,
    cfg: &RuntimeConfig,
) -> Result<RunOutcome, String> {
    let start = Instant::now();
    let run_id = new_run_id();
    let started_at = now_iso();

    // --- Cognitive JIT guard check (if specialized artifact supplied) ---
    // `graph` is the dynamic (guard-fallback) graph. When a specialized artifact
    // is supplied and every guard holds, its compiled graph is used; on any guard
    // failure execution actually runs the dynamic graph (not just a fallback flag).
    let mut fallback = false;
    let mut fallback_reason: Option<String> = None;
    let mut guarded_graph: Option<crate::ir::AirGraph> = None;
    if let Some(spec) = &cfg.specialized {
        match spec.check_guards(input_json, prog) {
            Ok(()) => {
                if let Some(g) = &spec.graph {
                    if g.workflow == graph.workflow {
                        guarded_graph = Some(g.clone());
                    } else {
                        fallback = true;
                        fallback_reason = Some(format!(
                            "specialized guard failed: artifact graph workflow '{}' does not match '{}'",
                            g.workflow, graph.workflow
                        ));
                    }
                }
            }
            Err(why) => {
                fallback = true;
                fallback_reason = Some(format!("specialized guard failed: {}", why));
            }
        }
    }
    let graph: &AirGraph = guarded_graph.as_ref().unwrap_or(graph);
    // Clamp absurdly large (but finite) timeouts so Instant arithmetic cannot
    // overflow; 7 days is far beyond any legitimate workflow runtime.
    const MAX_WORKFLOW_TIMEOUT_MS: u64 = 7 * 24 * 60 * 60 * 1000;
    let timeout_ms: u64 = graph
        .budget
        .timeout_secs
        .map(|s| (s * 1000.0).ceil().max(1.0) as u64)
        .unwrap_or(120_000)
        .clamp(1, MAX_WORKFLOW_TIMEOUT_MS);
    let max_concurrency = graph.budget.max_concurrency.unwrap_or(4).max(1);
    let max_model_calls = graph.budget.max_model_calls.unwrap_or(i64::MAX);
    let max_in_tokens = graph.budget.max_input_tokens.unwrap_or(i64::MAX);
    let max_out_tokens = graph.budget.max_output_tokens.unwrap_or(i64::MAX);
    // One shared, atomic reservation counter per workflow. Every provider HTTP
    // attempt must reserve before it is sent; parallel nodes cannot overspend.
    let call_budget = CallBudget::new(max_model_calls, max_in_tokens, max_out_tokens);
    let deadline = Deadline::new(start, timeout_ms);

    // Durable execution: load checkpoint (completed nodes are skipped on resume,
    // so completed side effects such as `act` are never repeated).
    // A checkpoint is bound to the exact workflow graph + input: resuming a changed
    // program with the same input must never inject stale node values.
    let checkpoint_path: Option<std::path::PathBuf> = cfg
        .checkpoint_dir
        .as_ref()
        .map(|d| d.join(format!("{}.json", run_id)));
    // Bind the checkpoint to the semantic inputs of the run: the lowered graph
    // (workflow, instructions, node wiring), the schema declarations (field types
    // are not embedded in the graph) and enum domains. A checkpoint from another
    // revision with the same input must never inject stale node values.
    let graph_hash = hash_value(&serde_json::json!({
        "graph": graph,
        "schemas": prog.schemas,
        "enums": prog.enums,
    }));
    let mut resumed: HashMap<usize, Value> = HashMap::new();
    if let Some(p) = &cfg.resume_from {
        let txt = std::fs::read_to_string(p)
            .map_err(|e| format!("cannot read checkpoint {}: {}", p.display(), e))?;
        let cj: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| format!("checkpoint is not valid JSON: {}", e))?;
        let stored_graph = cj
            .get("graph_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                format!(
                    "checkpoint {} is incompatible: missing graph binding (re-run without --resume-from)",
                    p.display()
                )
            })?;
        if cj.get("workflow").and_then(|v| v.as_str()) != Some(graph.workflow.as_str()) {
            return Err(format!(
                "checkpoint workflow mismatch: checkpoint is for '{}' but executing '{}'",
                cj.get("workflow")
                    .and_then(|v| v.as_str())
                    .unwrap_or("<unknown>"),
                graph.workflow
            ));
        }
        if stored_graph != graph_hash
            || cj.get("node_count").and_then(|v| v.as_u64()) != Some(graph.nodes.len() as u64)
        {
            return Err(format!(
                "checkpoint workflow graph mismatch: checkpoint was created for a different program revision ({})",
                p.display()
            ));
        }
        let want_hash = hash_value(input_json);
        if cj.get("input_hash").and_then(|v| v.as_str()) != Some(want_hash.as_str()) {
            return Err(
                "checkpoint input mismatch: checkpoint was created for different inputs"
                    .to_string(),
            );
        }
        if let Some(comp) = cj.get("completed") {
            let obj = comp.as_object().ok_or_else(|| {
                "checkpoint is malformed: 'completed' must be an object".to_string()
            })?;
            for (k, v) in obj {
                let id = k.parse::<usize>().map_err(|_| {
                    format!("checkpoint is malformed: invalid completed node id '{}'", k)
                })?;
                if id >= graph.nodes.len() {
                    return Err(format!(
                        "checkpoint is inconsistent: completed node {} does not exist in graph with {} nodes",
                        id,
                        graph.nodes.len()
                    ));
                }
                resumed.insert(id, Value::from_json(v));
            }
        }
    }
    let write_checkpoint =
        |path: &std::path::Path, values: &HashMap<usize, Value>| -> Result<(), String> {
            let mut completed = serde_json::Map::new();
            for (id, v) in values {
                completed.insert(id.to_string(), v.to_json());
            }
            let cj = serde_json::json!({
                "format": 2,
                "workflow": graph.workflow,
                "graph_hash": graph_hash,
                "node_count": graph.nodes.len(),
                "input_hash": hash_value(input_json),
                "completed": completed,
            });
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "cannot create checkpoint directory {}: {}",
                        parent.display(),
                        e
                    )
                })?;
            }
            let text = serde_json::to_string_pretty(&cj)
                .map_err(|e| format!("cannot serialize checkpoint: {}", e))?;
            // Atomic publish: write+sync a sibling temp file, then rename over
            // the destination. A crash mid-write can never leave a truncated
            // checkpoint at `path` (at worst an orphaned temp file).
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tmp_path = path.with_extension(format!("tmp-{}-{}", std::process::id(), nanos));
            let write_tmp = (|| -> Result<(), String> {
                use std::io::Write;
                let mut f = std::fs::File::create(&tmp_path)
                    .map_err(|e| format!("cannot write checkpoint {}: {}", path.display(), e))?;
                f.write_all(text.as_bytes())
                    .map_err(|e| format!("cannot write checkpoint {}: {}", path.display(), e))?;
                f.sync_all()
                    .map_err(|e| format!("cannot write checkpoint {}: {}", path.display(), e))?;
                Ok(())
            })();
            if let Err(e) = write_tmp {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(e);
            }
            std::fs::rename(&tmp_path, path).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("cannot write checkpoint {}: {}", path.display(), e)
            })
        };

    let mut env: BTreeMap<String, Value> = BTreeMap::new();
    let mut node_values: HashMap<usize, Value> = HashMap::new();
    let mut prompt_tokens: Option<i64> = None;
    let mut completion_tokens: Option<i64> = None;
    let mut node_traces: Vec<NodeTrace> = Vec::new();
    let mut profile_totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut total_repair_attempts: i64 = 0;
    let mut first_heavy_ms: Option<f64> = None;
    let mut fingerprints: HashMap<usize, String> = HashMap::new();
    let mut input_snapshots: HashMap<usize, serde_json::Value> = HashMap::new();
    let mut cache: HashMap<String, Value> = HashMap::new();

    let levels = graph.levels();
    let mut result_value = Value::Null;
    let mut failed: Option<String> = None;

    'outer: for level in &levels {
        if failed.is_some() {
            break;
        }
        if let Err(e) = deadline.remaining() {
            failed = Some(e);
            break;
        }
        // Partition level: pure compute nodes run inline; infer/decide/act parallelized in chunks.
        let mut heavy: Vec<usize> = Vec::new();
        for &nid in level {
            let node = &graph.nodes[nid];
            // Durable resume: completed nodes (incl. side-effecting `act`) are not re-executed.
            if let Some(v) = resumed.get(&nid).cloned() {
                if let Some(var) = &node.var {
                    env.insert(var.clone(), v.clone());
                }
                if node.kind == NodeKind::Return {
                    result_value = v.clone();
                }
                node_values.insert(nid, v.clone());
                node_traces.push(mk_trace(node, &v, 0.0, None, None, "checkpoint", None, cfg));
                continue;
            }
            match node.kind {
                NodeKind::Input => {
                    let t0 = Instant::now();
                    let v = input_value_for_param(
                        prog.workflow(Some(&graph.workflow))
                            .and_then(|w| w.param.as_ref()),
                        input_json,
                    )?;
                    if let Some(var) = &node.var {
                        env.insert(var.clone(), v.clone());
                    }
                    if let Some((pname, _)) = &graph.param {
                        env.insert(pname.clone(), v.clone());
                    }
                    fingerprints.insert(nid, hash_value(&v.to_json()));
                    input_snapshots.insert(nid, v.to_json());
                    node_values.insert(nid, v.clone());
                    node_traces.push(mk_trace(
                        node,
                        &v,
                        Instant::now().duration_since(t0).as_secs_f64() * 1000.0,
                        None,
                        None,
                        "executed",
                        None,
                        cfg,
                    ));
                }
                NodeKind::Budget => {
                    node_values.insert(nid, Value::Null);
                }
                NodeKind::Parallel => {
                    // region wrapper: value is null; children already scheduled as own nodes in levels
                    node_values.insert(nid, Value::Null);
                    node_traces.push(mk_trace(
                        node,
                        &Value::Null,
                        0.0,
                        None,
                        None,
                        "executed",
                        None,
                        cfg,
                    ));
                }
                NodeKind::LearnedInfer => {
                    let t0 = Instant::now();
                    let (v, used_fallback, lpt, lct, prof) = execute_learned(
                        node,
                        &env,
                        prog,
                        cfg.force_mock,
                        graph.budget.max_output_tokens,
                        deadline,
                        &call_budget,
                    )?;
                    if used_fallback {
                        if let Some(x) = lpt {
                            prompt_tokens = Some(prompt_tokens.unwrap_or(0).saturating_add(x));
                        }
                        if let Some(x) = lct {
                            completion_tokens =
                                Some(completion_tokens.unwrap_or(0).saturating_add(x));
                        }
                    }
                    if let Some(e) = call_budget.check() {
                        failed = Some(e);
                        break 'outer;
                    }
                    if let Some(var) = &node.var {
                        env.insert(var.clone(), v.clone());
                    }
                    node_values.insert(nid, v.clone());
                    let status = if used_fallback {
                        "fallback-infer"
                    } else {
                        "learned"
                    };
                    node_traces.push(mk_trace(
                        node,
                        &v,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        lpt,
                        lct,
                        status,
                        None,
                        cfg,
                    ));
                    if let Some(prof) = prof {
                        total_repair_attempts += prof.repair_attempts;
                        if let Some(t) = node_traces.last_mut() {
                            apply_profile(t, &prof, &mut profile_totals);
                        }
                    }
                }
                NodeKind::Compute | NodeKind::Constant => {
                    if let Some(e) = &node.expr {
                        let mut vs = Vec::new();
                        e.vars(&mut vs);
                        let mut m = serde_json::Map::new();
                        for vname in &vs {
                            if let Some(vv) = env.get(vname) {
                                m.insert(vname.clone(), vv.to_json());
                            }
                        }
                        fingerprints.insert(
                            nid,
                            hash_value(&serde_json::json!({"expr": e.render(), "inputs": m})),
                        );
                    }
                    let t0 = Instant::now();
                    let v = execute_pure(node, &env, &mut cache)?;
                    if let Some(var) = &node.var {
                        env.insert(var.clone(), v.clone());
                    }
                    node_values.insert(nid, v.clone());
                    let cached = if cache.contains_key(&format!("hit:{}", nid)) {
                        "hit"
                    } else {
                        "miss"
                    };
                    node_traces.push(mk_trace(
                        node,
                        &v,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        None,
                        None,
                        cached,
                        None,
                        cfg,
                    ));
                }
                NodeKind::Verify => {
                    let t0 = Instant::now();
                    let target = node.var.clone().unwrap_or_default();
                    let tv = env
                        .get(&target)
                        .cloned()
                        .ok_or_else(|| format!("verify target '{}' undefined", target))?;
                    for a in &node.asserts {
                        let v = eval_expr(a, &env)
                            .map_err(|e| format!("verify assert evaluation failed: {}", e))?;
                        if !v.truthy() {
                            failed = Some(format!(
                                "verify failed for '{}': assertion '{}' is false (value={})",
                                target,
                                a.render(),
                                tv.to_json()
                            ));
                            break 'outer;
                        }
                    }
                    node_values.insert(nid, Value::Bool(true));
                    node_traces.push(mk_trace(
                        node,
                        &tv,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        None,
                        None,
                        "executed",
                        None,
                        cfg,
                    ));
                }
                NodeKind::Return => {
                    let t0 = Instant::now();
                    let e = node.expr.clone().ok_or("return node missing expr")?;
                    let v = eval_expr(&e, &env)?;
                    result_value = v.clone();
                    node_values.insert(nid, v.clone());
                    node_traces.push(mk_trace(
                        node,
                        &v,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        None,
                        None,
                        "executed",
                        None,
                        cfg,
                    ));
                }
                NodeKind::Infer | NodeKind::Decide | NodeKind::ToolCall => heavy.push(nid),
                NodeKind::Branch
                | NodeKind::StateRead
                | NodeKind::StateWrite
                | NodeKind::Stream => {
                    node_values.insert(nid, Value::Null);
                }
            }
        }
        // Execute heavy nodes concurrently in bounded chunks
        if !heavy.is_empty() {
            for &nid in &heavy {
                let node = &graph.nodes[nid];
                if let Some(e) = &node.input_expr {
                    let mut vs = Vec::new();
                    e.vars(&mut vs);
                    let mut m = serde_json::Map::new();
                    for vname in &vs {
                        if let Some(vv) = env.get(vname) {
                            m.insert(vname.clone(), vv.to_json());
                        }
                    }
                    fingerprints.insert(nid, hash_value(&serde_json::json!({"input": e.render(), "inputs": m, "kind": node.kind.name()})));
                    // snapshot the primary input value for trace compilation
                    if let Some(first_var) = vs.first() {
                        if let Some(vv) = env.get(first_var) {
                            input_snapshots.insert(nid, vv.to_json());
                        }
                    }
                }
            }
            let chunk_size = max_concurrency.max(1).min(governor_limit());
            for chunk in heavy.chunks(chunk_size) {
                if let Err(e) = deadline.remaining() {
                    failed = Some(e);
                    call_budget.cancel();
                    break 'outer;
                }
                if call_budget.is_cancelled() {
                    failed = Some(
                        "budget exceeded: workflow cancelled by a parallel budget failure"
                            .to_string(),
                    );
                    break 'outer;
                }
                if first_heavy_ms.is_none() {
                    first_heavy_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
                let chunk_deadline = deadline;
                let budget_ref = &call_budget;
                // Scoped threads may borrow parent-scope data (no 'static
                // requirement), so heavy nodes share `graph`, `env`, and `prog`
                // immutably instead of deep-cloning them per node. The clones
                // were pure per-run waste: a full Program copy (including the
                // entire verify-assert expression trees), a Node copy, and an
                // env BTreeMap copy — per heavy node, per run. `env` is not
                // mutated while the chunk is in flight (results are folded in
                // after join), so the shared immutable borrow is sound. The
                // reference is hoisted so the `move` closures copy it instead
                // of each trying to own the map.
                let env_ref = &env;
                let results: Vec<(
                    usize,
                    Result<(Value, Option<i64>, Option<i64>, NodeProfile, f64), String>,
                )> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for &nid in chunk {
                        handles.push((
                            nid,
                            scope.spawn(move || {
                                let t0 = Instant::now();
                                let r = execute_heavy(
                                    &graph.nodes[nid],
                                    env_ref,
                                    prog,
                                    cfg.force_mock,
                                    graph.budget.max_output_tokens,
                                    chunk_deadline,
                                    budget_ref,
                                );
                                (r, t0.elapsed().as_secs_f64() * 1000.0)
                            }),
                        ));
                    }
                    let mut out = Vec::new();
                    for (nid, h) in handles {
                        match h.join() {
                            Ok((r, dur)) => out.push((nid, r.map(|x| (x.0, x.1, x.2, x.3, dur)))),
                            Err(_) => out.push((nid, Err("worker thread panicked".to_string()))),
                        }
                    }
                    out
                });
                for (nid, res) in results {
                    let node = &graph.nodes[nid];
                    match res {
                        Ok((v, pt, ct, prof, dur)) => {
                            if deadline.expired() {
                                call_budget.cancel();
                                failed = Some(format!(
                                    "workflow timeout after {}ms budget exceeded",
                                    timeout_ms
                                ));
                                break 'outer;
                            }
                            if let Some(e) = call_budget.check() {
                                call_budget.cancel();
                                failed = Some(e);
                                break 'outer;
                            }
                            governor_observe(dur);
                            total_repair_attempts += prof.repair_attempts;
                            if let Some(x) = pt {
                                prompt_tokens = Some(prompt_tokens.unwrap_or(0).saturating_add(x));
                            }
                            if let Some(x) = ct {
                                completion_tokens =
                                    Some(completion_tokens.unwrap_or(0).saturating_add(x));
                            }
                            if let Some(var) = &node.var {
                                env.insert(var.clone(), v.clone());
                            }
                            node_values.insert(nid, v.clone());
                            node_traces
                                .push(mk_trace(node, &v, dur, pt, ct, "executed", None, cfg));
                            if let Some(t) = node_traces.last_mut() {
                                apply_profile(t, &prof, &mut profile_totals);
                            }
                        }
                        Err(e) => {
                            call_budget.cancel();
                            failed = Some(if deadline.expired() {
                                format!("workflow timeout after {}ms budget exceeded", timeout_ms)
                            } else {
                                e
                            });
                            break 'outer;
                        }
                    }
                }
                // Per-chunk checkpoint after side-effecting nodes: a crash after an
                // `act` completes but before level-end must not duplicate the action
                // on resume (tool ids are also idempotency-derived, defense in depth).
                if failed.is_none() {
                    if let Some(cp) = &checkpoint_path {
                        if chunk
                            .iter()
                            .any(|&cid| graph.nodes[cid].kind == NodeKind::ToolCall)
                        {
                            if let Err(e) = write_checkpoint(cp, &node_values) {
                                failed = Some(e);
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        if failed.is_none() {
            if let Some(cp) = &checkpoint_path {
                if let Err(e) = write_checkpoint(cp, &node_values) {
                    failed = Some(e);
                }
            }
        }
        if let Err(e) = deadline.remaining() {
            failed = Some(e);
            break;
        }
    }

    // Authoritative call count: every reservation, including failed/fallback
    // attempts, is counted exactly once. Node profiles remain per-node detail.
    let model_calls = call_budget.used_calls();
    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
    let success = failed.is_none();
    // Content recording (opt-in): attach input/output values for trace compilation.
    if cfg.record_content {
        for t in node_traces.iter_mut() {
            if let Some(snap) = input_snapshots.get(&t.node_id) {
                t.input_value = Some(snap.clone());
            }
            if let Some(out) = node_values.get(&t.node_id) {
                t.output_value = Some(out.to_json());
            }
        }
    }
    // Semantic verification provenance: a node is semantically verified when a later
    // `verify` block targeting its variable passed (asserts are independent domain
    // checks beyond schema shape). Confirmed = schema-valid AND semantically verified.
    let verified_vars: std::collections::BTreeSet<String> = node_traces
        .iter()
        .filter(|t| t.kind == "Verify")
        .filter_map(|t| t.var.clone())
        .collect();
    for t in node_traces.iter_mut() {
        if let Some(var) = &t.var {
            if verified_vars.contains(var) {
                t.semantic_verified = Some(true);
            }
        }
        t.confirmed = Some(t.schema_valid == Some(true) && t.semantic_verified == Some(true));
    }
    // Patch fingerprints: heavy nodes (infer/decide) fingerprint from their input expression values
    for (nid, fp) in &fingerprints {
        if let Some(t) = node_traces.iter_mut().find(|t| t.node_id == *nid) {
            t.input_hash = fp.clone();
        }
    }
    // Sort traces by node id for determinism
    node_traces.sort_by_key(|t| t.node_id);
    let trace = RunTrace {
        run_id: run_id.clone(),
        workflow: graph.workflow.clone(),
        workflow_version: crate::VERSION.into(),
        started_at,
        duration_ms,
        success,
        model_calls,
        prompt_tokens,
        completion_tokens,
        fallback,
        fallback_reason: fallback_reason.clone(),
        nodes: node_traces,
        result_hash: hash_value(&result_value.to_json()),
    };
    match failed {
        Some(e) => Err(e),
        None => {
            profile_totals.insert("queue_ms".into(), first_heavy_ms.unwrap_or(0.0));
            Ok(RunOutcome {
                value: result_value,
                trace,
                model_calls,
                prompt_tokens,
                completion_tokens,
                duration_ms,
                fallback,
                fallback_reason,
                profile_totals,
                repair_attempts: total_repair_attempts,
                checkpoint_path: checkpoint_path.clone(),
            })
        }
    }
}

/// Copy profiling fields into a trace and accumulate stage totals.
fn apply_profile(t: &mut NodeTrace, prof: &NodeProfile, totals: &mut BTreeMap<String, f64>) {
    *totals.entry("prompt_ms".into()).or_insert(0.0) += prof.prompt_ms;
    *totals.entry("schema_ms".into()).or_insert(0.0) += prof.schema_ms;
    *totals.entry("ttft_ms".into()).or_insert(0.0) += prof.ttft_ms;
    *totals.entry("gen_ms".into()).or_insert(0.0) += prof.gen_ms;
    *totals.entry("validation_ms".into()).or_insert(0.0) += prof.validation_ms;
    t.prompt_ms = prof.prompt_ms;
    t.schema_ms = prof.schema_ms;
    t.ttft_ms = prof.ttft_ms;
    t.gen_ms = prof.gen_ms;
    t.validation_ms = prof.validation_ms;
    t.repair_attempts = prof.repair_attempts;
    t.escalations = prof.escalations;
    t.cache_hit = prof.cache_hit;
    t.model_id = prof.model_id.clone();
    t.prompt_version = prof.prompt_version.clone();
    t.schema_version = prof.schema_version.clone();
    t.schema_valid = prof.schema_valid;
    if prof.cache_hit {
        t.cache_status = "hit".to_string();
    }
}

#[allow(clippy::too_many_arguments)]
fn mk_trace(
    node: &Node,
    out: &Value,
    dur_ms: f64,
    pt: Option<i64>,
    ct: Option<i64>,
    cache_status: &str,
    err: Option<String>,
    cfg: &RuntimeConfig,
) -> NodeTrace {
    // input hash covers node identity + actual output-independent dep fingerprint stored in label-independent way:
    // we hash the node's reachable input expression values via env-independent summary (label + out_type + deps count).
    // For JIT varying-input detection the runtime patches input_hash below where env is available.
    let in_hash =
        hash_value(&serde_json::json!({"node": node.id, "label": node.label, "deps": node.deps}));
    let out_hash = hash_value(&out.to_json());
    let _ = cfg;
    NodeTrace {
        node_id: node.id,
        kind: node.kind.name(),
        label: node.label.clone(),
        var: node.var.clone(),
        input_hash: in_hash,
        output_hash: out_hash,
        duration_ms: dur_ms,
        prompt_tokens: pt,
        completion_tokens: ct,
        cache_status: cache_status.to_string(),
        error: err,
        output_type: out.type_name().to_string(),
        prompt_ms: 0.0,
        schema_ms: 0.0,
        ttft_ms: 0.0,
        gen_ms: 0.0,
        validation_ms: 0.0,
        repair_attempts: 0,
        escalations: 0,
        cache_hit: false,
        input_value: None,
        output_value: None,
        model_id: None,
        prompt_version: None,
        schema_version: None,
        schema_valid: None,
        semantic_verified: None,
        confirmed: None,
    }
}

fn execute_pure(
    node: &Node,
    env: &BTreeMap<String, Value>,
    cache: &mut HashMap<String, Value>,
) -> Result<Value, String> {
    if let Some(e) = &node.expr {
        // content-addressed cache for pure compute keyed by expr + the values
        // of ONLY the variables it references. Keying on the whole environment
        // (the old behavior) serialized O(env) per compute node and invalidated
        // entries when unrelated variables changed — a pure expr's result cannot
        // depend on variables it never reads.
        let key_input = crate::optimizer::pure_key_input(e, env);
        let key = crate::optimizer::pure_cache_key(node, &key_input);
        if let Some(v) = cache.get(&key).cloned() {
            cache.insert(format!("hit:{}", node.id), v.clone());
            return Ok(v);
        }
        if let Some(v) = pure_global_cache().lock().unwrap().get(&key).cloned() {
            cache.insert(format!("hit:{}", node.id), v.clone());
            return Ok(v);
        }
        let v = eval_expr(e, env)?;
        cache.insert(key.clone(), v.clone());
        pure_global_cache().lock().unwrap().insert(key, v.clone());
        Ok(v)
    } else {
        Ok(Value::Null)
    }
}

#[derive(Debug, Clone, Default)]
pub struct NodeProfile {
    pub prompt_ms: f64,
    pub schema_ms: f64,
    pub ttft_ms: f64,
    pub gen_ms: f64,
    pub validation_ms: f64,
    pub repair_attempts: i64,
    pub escalations: i64,
    pub cache_hit: bool,
    pub model_id: Option<String>,
    pub prompt_version: Option<String>,
    pub schema_version: Option<String>,
    pub schema_valid: Option<bool>,
    /// Actual provider calls consumed by this node (repairs + escalation + provider fallback chain).
    pub model_calls: i64,
}

/// Degenerate-output detector: tiny models sometimes emit schema-typed placeholder
/// junk ("string", "text", ...) with high self-confidence. Such output is valid JSON
/// but semantically empty — treat as low quality so routing can escalate.
fn is_degenerate_output(v: &Value, sc: &SchemaDecl) -> bool {
    const PLACEHOLDERS: &[&str] = &[
        "string", "text", "value", "n/a", "todo", "output", "result", "tbd",
    ];
    for f in &sc.fields {
        if f.ty.base() == "Text" {
            if let Some(s) = v.field(&f.name).map(|x| x.as_text()) {
                let t = s.trim().to_lowercase();
                if PLACEHOLDERS.contains(&t.as_str()) || t == f.name.to_lowercase() {
                    return true;
                }
            }
        }
        if f.ty.base() == "List" {
            if let Some(Value::List(items)) = v.field(&f.name) {
                if !items.is_empty()
                    && items
                        .iter()
                        .all(|i| PLACEHOLDERS.contains(&i.as_text().trim().to_lowercase().as_str()))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Adaptive concurrency governor: adjusts the heavy-node parallelism limit from
/// observed node latency (AIMD-lite). Prevents oversubscription collapse when the
/// backend slows down; relaxes when it is fast. Bounded by workflow max_concurrency.
static GOV_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4);
static GOV_EMA_MS: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);
fn governor_limit() -> usize {
    GOV_LIMIT.load(std::sync::atomic::Ordering::Relaxed).max(1)
}
fn governor_observe(dur_ms: f64) {
    use std::sync::atomic::Ordering;
    let mut ema = GOV_EMA_MS.lock().unwrap();
    if *ema == 0.0 {
        *ema = dur_ms;
    } else {
        *ema = 0.8 * *ema + 0.2 * dur_ms;
    }
    let cur = GOV_LIMIT.load(Ordering::Relaxed);
    if *ema > 3000.0 && cur > 1 {
        GOV_LIMIT.store(cur - 1, Ordering::Relaxed);
    } else if *ema < 700.0 && cur < 8 {
        GOV_LIMIT.store(cur + 1, Ordering::Relaxed);
    }
}

/// Exact inference cache (opt-in via ASTER_INFERENCE_CACHE=1). Process-lifetime,
/// content-addressed: provider/model + instruction + input + schema + sampling.
fn inference_cache_enabled() -> bool {
    std::env::var("ASTER_INFERENCE_CACHE")
        .map(|v| v == "1")
        .unwrap_or(false)
}
type InferenceCacheValue = (Value, Option<i64>, Option<i64>);
fn inference_cache() -> &'static std::sync::Mutex<HashMap<String, InferenceCacheValue>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, InferenceCacheValue>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}
fn inference_cache_get(key: &str) -> Option<(Value, Option<i64>, Option<i64>)> {
    inference_cache().lock().unwrap().get(key).cloned()
}
fn inference_cache_put(key: &str, v: Value, pt: Option<i64>, ct: Option<i64>) {
    inference_cache()
        .lock()
        .unwrap()
        .insert(key.to_string(), (v, pt, ct));
}
/// Global pure-compute cache (content-addressed by expr + bound values; safe for
/// deterministic ops, persists across runs in daemon mode).
fn pure_global_cache() -> &'static std::sync::Mutex<HashMap<String, Value>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Value>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

pub fn tokenize_words(text: &str) -> std::collections::BTreeSet<String> {
    // Closed-class / high-frequency function words carry no class signal and
    // must never become learned keywords (e.g. "every time" in unrelated
    // templates was learned as a technical feature in the 2026-12-18
    // template-disjoint run and single-handedly failed calibration).
    const STOP: &[&str] = &[
        "the", "and", "was", "with", "this", "that", "you", "your", "are", "for", "not", "but",
        "all", "any", "can", "have", "has", "had", "will", "would", "there", "here", "what",
        "when", "where", "which", "who", "how", "why", "been", "were", "they", "them", "then",
        "than", "too", "very", "just", "from", "into", "over", "under", "after", "before", "about",
        "because", "should", "could", "please", "every", "one", "also", "get", "got", "now",
    ];
    text.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        // Digit-containing tokens are slot artifacts (amounts like "149",
        // error codes like "0x3f"), not class features: a repeated slot value
        // in training templates must not become a learned keyword.
        .filter(|w| w.len() >= 3 && !STOP.contains(w) && !w.chars().any(|c| c.is_ascii_digit()))
        .map(|w| w.to_string())
        .collect()
}

/// Execute a trace-compiled LearnedInfer node: apply learned keyword rules
/// deterministically; fall back to the original provider call when the rules
/// do not confidently apply (no match, ambiguity, or schema-invalid output).
#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
fn execute_learned(
    node: &Node,
    env: &BTreeMap<String, Value>,
    prog: &Program,
    force_mock: bool,
    budget_max_out: Option<i64>,
    deadline: Deadline,
    budget: &CallBudget,
) -> Result<(Value, bool, Option<i64>, Option<i64>, Option<NodeProfile>), String> {
    let rules = node
        .learned_rules
        .clone()
        .ok_or("LearnedInfer node missing rules")?;
    let input_expr = node
        .input_expr
        .clone()
        .ok_or("LearnedInfer node missing input")?;
    let input_val = eval_expr(&input_expr, env)?;
    let text = input_val.as_text();
    // Rule invalidation: learned rules are pinned to model/prompt/schema versions
    // and the training input domain. Any drift -> fall back to live inference.
    let mut context_ok = true;
    if let Some(mid) = rules.get("model_id").and_then(|v| v.as_str()) {
        let pname = node.provider.clone().unwrap_or_default();
        let cur_model = build_provider(prog, &pname, force_mock).name().to_string();
        if cur_model != mid {
            context_ok = false;
        }
    }
    if let Some(pv) = rules.get("prompt_version").and_then(|v| v.as_str()) {
        let cur = hash_value(&serde_json::json!(node
            .instruction
            .clone()
            .unwrap_or_default()));
        if cur != pv {
            context_ok = false;
        }
    }
    if let Some(sv) = rules.get("schema_version").and_then(|v| v.as_str()) {
        if let Some(sc) = prog.schema(&node.output_schema.clone().unwrap_or_default()) {
            let cur = hash_value(&crate::provider::field_schema_jsons(sc, &prog.enum_map()));
            if cur != sv {
                context_ok = false;
            }
        }
    }
    let text_len = text.chars().count() as u64;
    if let (Some(lo), Some(hi)) = (
        rules.get("input_len_min").and_then(|v| v.as_u64()),
        rules.get("input_len_max").and_then(|v| v.as_u64()),
    ) {
        if text_len < lo / 2 || text_len > hi.saturating_mul(2) {
            context_ok = false;
        }
    }
    let tokens = tokenize_words(&text);
    let enum_field = rules
        .get("enum_field")
        .and_then(|v| v.as_str())
        .unwrap_or("category")
        .to_string();
    let keywords = rules
        .get("keywords")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut scored: Vec<(String, usize)> = keywords
        .iter()
        .map(|(class, kws)| {
            let score = kws
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter(|k| k.as_str().map(|s| tokens.contains(s)).unwrap_or(false))
                        .count()
                })
                .unwrap_or(0);
            (class.clone(), score)
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1));
    // Certification is a runtime requirement, not just a compile-time step:
    // rules without the compiler's certification stamp (or with a bound above
    // the declared risk target) must never execute deterministically.
    let certified_ok = rules.get("certified").and_then(|v| v.as_bool()) == Some(true)
        && rules
            .get("certified_error_upper_bound")
            .and_then(|v| v.as_f64())
            .map(|b| {
                rules
                    .get("risk_target")
                    .and_then(|t| t.as_f64())
                    .map(|t| b <= t)
                    .unwrap_or(false)
            })
            .unwrap_or(false);
    if !certified_ok {
        context_ok = false;
    }
    let tau: i64 = rules.get("tau").and_then(|v| v.as_i64()).unwrap_or(1);
    let (top_class, top_score) = match scored.first() {
        Some((c, s)) => (c.clone(), *s),
        None => (String::new(), 0),
    };
    let second_score = scored.get(1).map(|x| x.1).unwrap_or(0);
    let margin: i64 = top_score as i64 - second_score as i64;
    let confident = context_ok && top_score >= 1 && margin >= tau;
    if confident {
        let best = top_class;
        let normalized: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let summary = if normalized.is_empty() {
            "n/a".to_string()
        } else {
            normalized.chars().take(120).collect()
        };
        let mut obj = serde_json::Map::new();
        obj.insert(enum_field.clone(), serde_json::json!(best));
        if let Some(int_field) = rules.get("int_field").and_then(|v| v.as_str()) {
            let iv = rules
                .get("int_by_class")
                .and_then(|m| m.get(&best))
                .cloned()
                .or_else(|| rules.get("int_global").cloned())
                .unwrap_or(serde_json::json!(1));
            obj.insert(int_field.to_string(), iv);
        }
        if let Some(fields) = rules.get("text_fields").and_then(|v| v.as_array()) {
            for f in fields {
                if let Some(fname) = f.as_str() {
                    if fname != enum_field {
                        obj.insert(fname.to_string(), serde_json::json!(summary));
                    }
                }
            }
        }
        let candidate = Value::from_json(&serde_json::Value::Object(obj));
        let schema_ok = match prog.schema(&node.output_schema.clone().unwrap_or_default()) {
            Some(sc) => validate_against_schema(&candidate, sc, &prog.enum_map()).is_ok(),
            None => true,
        };
        if schema_ok {
            return Ok((candidate, false, None, None, None));
        }
    }
    // Fallback: original provider inference (same node, kind flipped to Infer).
    // Per-node max_output_tokens is carried on the node and honored by execute_heavy.
    deadline.remaining()?;
    let mut fallback_node = node.clone();
    fallback_node.kind = NodeKind::Infer;
    let (v, pt, ct, prof) = execute_heavy(
        &fallback_node,
        env,
        prog,
        force_mock,
        budget_max_out,
        deadline,
        budget,
    )?;
    Ok((v, true, pt, ct, Some(prof)))
}

#[allow(clippy::type_complexity)]
fn execute_heavy(
    node: &Node,
    env: &BTreeMap<String, Value>,
    prog: &Program,
    force_mock: bool,
    budget_max_out: Option<i64>,
    deadline: Deadline,
    budget: &CallBudget,
) -> Result<(Value, Option<i64>, Option<i64>, NodeProfile), String> {
    deadline.remaining()?;
    match node.kind {
        NodeKind::Infer => {
            // Model routing/cascade: primary provider first; on validation failure (after
            // bounded repair) or confidence below min_confidence, escalate to the declared
            // fallback provider. Routing is explicit in the program, never silent.
            let input_expr = node.input_expr.clone().ok_or("infer node missing input")?;
            let input_val = eval_expr(&input_expr, env)?;
            let schema_name = node.output_schema.clone().unwrap_or_default();
            let schema = prog.schema(&schema_name);
            let instruction = node.instruction.clone().unwrap_or_default();
            let temp = node.temperature.unwrap_or(0.0);
            // Per-node cap overrides the workflow-wide cap for this call only.
            let call_max_out = node.max_output_tokens.or(budget_max_out);
            let disable_repair = std::env::var("ASTER_DISABLE_REPAIR")
                .map(|v| v == "1")
                .unwrap_or(false);
            let max_attempts: i64 = if disable_repair { 1 } else { 2 };
            let mut provider_names = vec![node.provider.clone().unwrap_or_default()];
            if let Some(fb) = &node.fallback_provider {
                provider_names.push(fb.clone());
            }
            let mut escalations: i64 = 0;
            let mut last_err = String::new();
            // Actual provider calls consumed across all providers/attempts (repairs,
            // escalations and each provider's own fallback chain), for budget accounting.
            let mut total_calls: i64 = 0;
            let mut total_repairs: i64 = 0;
            // Version stamps are pure functions of the node + program: compute
            // once instead of regenerating schema JSON + sha256 per attempt.
            let prompt_version = Some(hash_value(&serde_json::json!(instruction)));
            let schema_version = schema
                .map(|sc| hash_value(&crate::provider::field_schema_jsons(sc, &prog.enum_map())));
            for (pi, pname) in provider_names.iter().enumerate() {
                let provider = build_provider(prog, pname, force_mock);
                // Exact inference cache (opt-in): key covers provider/model, instruction,
                // input, schema and sampling config. Cached values were validated before storing.
                // The key hashes the entire input value, so it is computed ONLY when the
                // cache is enabled — with the cache off (default) it was pure waste.
                let cache_enabled = inference_cache_enabled();
                let cache_key = if cache_enabled {
                    Some(hash_value(
                        &serde_json::json!({"provider": pname, "model": provider.name(), "instruction": instruction, "input": input_val.to_json(), "schema": schema_name, "temp": temp, "max_out": call_max_out}),
                    ))
                } else {
                    None
                };
                if let Some(key) = &cache_key {
                    if let Some((v, pt, ct)) = inference_cache_get(key) {
                        return Ok((
                            v,
                            pt,
                            ct,
                            NodeProfile {
                                escalations,
                                cache_hit: true,
                                ..Default::default()
                            },
                        ));
                    }
                }
                let mut cur_instruction = instruction.clone();
                let mut validation_ms = 0.0f64;
                let mut accepted: Option<(Value, Option<i64>, Option<i64>, NodeProfile)> = None;
                let mut attempts_made: i64 = 0;
                for attempt in 0..max_attempts {
                    let remaining = deadline.remaining()?;
                    let c = match provider.complete_structured(
                        &cur_instruction,
                        &input_val,
                        schema,
                        temp,
                        call_max_out,
                        Some(remaining),
                        Some(budget),
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            // Budget/cancellation is terminal: never retry another
                            // provider after the shared allowance is gone.
                            if e.starts_with("budget exceeded") {
                                return Err(e);
                            }
                            last_err = format!("infer failed (attempt {}): {}", attempt, e);
                            break;
                        }
                    };
                    attempts_made += 1;
                    total_calls += c.model_calls;
                    if let Some(e) = budget.check() {
                        return Err(e);
                    }
                    let prof = NodeProfile {
                        prompt_ms: c.prompt_ms,
                        schema_ms: c.schema_ms,
                        ttft_ms: c.ttft_ms,
                        gen_ms: c.gen_ms,
                        validation_ms,
                        repair_attempts: total_repairs + attempt,
                        escalations,
                        cache_hit: false,
                        model_id: Some(provider.name().to_string()),
                        prompt_version: prompt_version.clone(),
                        schema_version: schema_version.clone(),
                        schema_valid: None,
                        model_calls: total_calls,
                    };
                    match schema {
                        Some(sc) => {
                            let tv = Instant::now();
                            let vr = validate_against_schema(&c.value, sc, &prog.enum_map());
                            validation_ms += tv.elapsed().as_secs_f64() * 1000.0;
                            match vr {
                                Ok(()) => {
                                    let low_conf = match node.min_confidence {
                                        Some(mc) => c
                                            .value
                                            .field("confidence")
                                            .and_then(|f| f.as_f64())
                                            .map(|conf| conf < mc)
                                            .unwrap_or(false),
                                        None => false,
                                    } || is_degenerate_output(&c.value, sc);
                                    if low_conf && pi + 1 < provider_names.len() {
                                        last_err = format!(
                                            "confidence below min_confidence {}",
                                            node.min_confidence.unwrap_or(0.0)
                                        );
                                    } else {
                                        accepted = Some((
                                            c.value,
                                            c.prompt_tokens,
                                            c.completion_tokens,
                                            NodeProfile {
                                                validation_ms,
                                                schema_valid: Some(true),
                                                ..prof
                                            },
                                        ));
                                    }
                                    break;
                                }
                                Err(e) => {
                                    last_err = e;
                                    cur_instruction = format!("{} Previous output was INVALID: {}. Return ONLY a JSON object matching the schema exactly.", instruction, last_err);
                                }
                            }
                        }
                        None => {
                            accepted = Some((c.value, c.prompt_tokens, c.completion_tokens, prof));
                            break;
                        }
                    }
                }
                if let Some((v, pt, ct, prof)) = accepted {
                    if let Some(key) = &cache_key {
                        inference_cache_put(key, v.clone(), pt, ct);
                    }
                    return Ok((v, pt, ct, prof));
                }
                total_repairs += attempts_made.saturating_sub(1);
                if pi + 1 < provider_names.len() {
                    escalations += 1;
                } else {
                    return Err(format!(
                        "infer validation failed after {} attempt(s) on provider {}: {}",
                        max_attempts, pname, last_err
                    ));
                }
            }
            Err(format!("infer validation failed: {}", last_err))
        }
        NodeKind::Decide => {
            let provider_name = node.provider.clone().unwrap_or_default();
            let provider = build_provider(prog, &provider_name, force_mock);
            let input_expr = node.input_expr.clone().ok_or("decide node missing input")?;
            let input_val = eval_expr(&input_expr, env)?;
            let remaining = deadline.remaining()?;
            let c = provider
                .complete_choice(&input_val, &node.choices, Some(remaining), Some(budget))
                .map_err(|e| {
                    if e.starts_with("budget exceeded") {
                        e
                    } else {
                        format!("decide failed: {}", e)
                    }
                })?;
            if let Some(e) = budget.check() {
                return Err(e);
            }
            let prof = NodeProfile {
                prompt_ms: c.prompt_ms,
                schema_ms: c.schema_ms,
                ttft_ms: c.ttft_ms,
                gen_ms: c.gen_ms,
                validation_ms: 0.0,
                repair_attempts: 0,
                escalations: 0,
                cache_hit: false,
                model_id: Some(provider.name().to_string()),
                prompt_version: None,
                schema_version: None,
                schema_valid: None,
                model_calls: c.model_calls,
            };
            // A decide output outside the declared choices is an error, never a silent
            // coercion to the first choice (that would corrupt control flow).
            if !node.choices.iter().any(|ch| ch == &c.value.as_text()) {
                return Err(format!(
                    "decide output '{}' is not one of the declared choices {:?}",
                    c.value.as_text(),
                    node.choices
                ));
            }
            Ok((c.value, c.prompt_tokens, c.completion_tokens, prof))
        }
        NodeKind::ToolCall => {
            execute_tool(node, env).map(|(v, a, b)| (v, a, b, NodeProfile::default()))
        }
        _ => Err("execute_heavy called on non-heavy node".into()),
    }
}

/// Registered tool capabilities. v0.1 ships two safe builtins; arbitrary shell
/// execution is disabled by design. `act` with `approval: required` refuses to
/// run unless ASTER_APPROVE_ACT=1 (human-in-the-loop gate, auditable).
pub const REGISTERED_TOOLS: &[&str] = &["echo", "support.create_ticket"];

fn execute_tool(
    node: &Node,
    env: &BTreeMap<String, Value>,
) -> Result<(Value, Option<i64>, Option<i64>), String> {
    let tool = node.tool.clone().unwrap_or_default();
    let approval = node
        .instruction
        .clone()
        .unwrap_or_else(|| "none".to_string());
    if approval == "required"
        && std::env::var("ASTER_APPROVE_ACT")
            .map(|v| v != "1")
            .unwrap_or(true)
    {
        return Err(format!("act '{}' requires human approval: re-run with ASTER_APPROVE_ACT=1 to approve this external action", tool));
    }
    if !REGISTERED_TOOLS.contains(&tool.as_str()) {
        return Err(format!("act '{}' is not a registered tool capability (registered: {}). Shell execution is disabled by design.", tool, REGISTERED_TOOLS.join(", ")));
    }
    let input_expr = node.input_expr.clone().ok_or("act node missing input")?;
    let input_val = eval_expr(&input_expr, env)?;
    let idem: Option<String> = match &node.expr {
        Some(e) => Some(eval_expr(e, env)?.as_text()),
        None => None,
    };
    let result = match tool.as_str() {
        "echo" => Value::Map(
            [("echo".to_string(), input_val.clone())]
                .into_iter()
                .collect(),
        ),
        "support.create_ticket" => {
            // Deterministic id from idempotency key (or input hash); audit-logged, never silently replayed by JIT.
            let seed = idem
                .clone()
                .unwrap_or_else(|| hash_value(&input_val.to_json())[..8].to_string());
            let ticket_id = format!(
                "T-{}",
                &hash_value(&serde_json::json!({"seed": seed, "input": input_val.to_json()}))[..8]
            );
            let audit = serde_json::json!({"tool": tool, "ticket_id": ticket_id, "idempotency_key": idem, "input_hash": hash_value(&input_val.to_json()), "at": now_iso()});
            // The audit trail is part of the action's contract: an external
            // action that cannot be logged must fail loudly, never succeed
            // silently unlogged (the old code discarded these write errors).
            std::fs::create_dir_all(".aster/actions")
                .map_err(|e| format!("act '{}': cannot create audit dir: {}", tool, e))?;
            use std::io::Write;
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(".aster/actions/audit.jsonl")
                .and_then(|mut f| writeln!(f, "{}", audit))
                .map_err(|e| {
                    format!(
                        "act '{}': audit log write failed: {} — refusing an unlogged external action",
                        tool, e
                    )
                })?;
            Value::Map(
                [
                    ("ticket_id".to_string(), Value::Text(ticket_id)),
                    ("status".to_string(), Value::Text("created".into())),
                ]
                .into_iter()
                .collect(),
            )
        }
        _ => unreachable!(),
    };
    Ok((result, None, None))
}

pub fn resolve_input_file(path: &std::path::Path) -> Result<serde_json::Value, String> {
    let txt = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read input {}: {}", path.display(), e))?;
    serde_json::from_str(&txt).map_err(|e| format!("input file is not valid JSON: {}", e))
}
