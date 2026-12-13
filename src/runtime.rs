use crate::ast::*;
use crate::ir::*;
use crate::provider::*;
use crate::trace::*;
use crate::value::*;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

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
}
pub struct RuntimeConfig {
    pub force_mock: bool,
    pub record_content: bool,
    pub specialized: Option<crate::jit::SpecializedWorkflow>,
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
    let timeout_ms: u64 = graph
        .budget
        .timeout_secs
        .map(|s| s * 1000)
        .unwrap_or(120_000);
    let max_concurrency = graph.budget.max_concurrency.unwrap_or(4).max(1);
    let max_model_calls = graph.budget.max_model_calls.unwrap_or(i64::MAX);
    let max_out_tokens = graph.budget.max_output_tokens.unwrap_or(i64::MAX);

    // --- Cognitive JIT guard check (if specialized artifact supplied) ---
    let mut fallback = false;
    let mut fallback_reason: Option<String> = None;
    if let Some(spec) = &cfg.specialized {
        match spec.check_guards(input_json, prog) {
            Ok(()) => {}
            Err(why) => {
                fallback = true;
                fallback_reason = Some(format!("specialized guard failed: {}", why));
            }
        }
    }

    let mut env: BTreeMap<String, Value> = BTreeMap::new();
    let mut node_values: HashMap<usize, Value> = HashMap::new();
    let mut model_calls: i64 = 0;
    let mut prompt_tokens: Option<i64> = None;
    let mut completion_tokens: Option<i64> = None;
    let mut node_traces: Vec<NodeTrace> = Vec::new();
    let mut profile_totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut total_repair_attempts: i64 = 0;
    let mut first_heavy_ms: Option<f64> = None;
    let mut fingerprints: HashMap<usize, String> = HashMap::new();
    let mut cache: HashMap<String, Value> = HashMap::new();

    let levels = graph.levels();
    let mut result_value = Value::Null;
    let mut failed: Option<String> = None;

    'outer: for level in &levels {
        if start.elapsed().as_millis() as u64 > timeout_ms {
            failed = Some(format!(
                "workflow timeout after {}ms budget exceeded",
                timeout_ms
            ));
            break;
        }
        // Partition level: pure compute nodes run inline; infer/decide/act parallelized in chunks.
        let mut heavy: Vec<usize> = Vec::new();
        for &nid in level {
            let node = &graph.nodes[nid];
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
            if model_calls + heavy.len() as i64 > max_model_calls {
                failed = Some(format!(
                    "budget exceeded: max_model_calls={} would be exceeded",
                    max_model_calls
                ));
                break;
            }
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
                }
            }
            let chunk_size = max_concurrency.max(1);
            for chunk in heavy.chunks(chunk_size) {
                if first_heavy_ms.is_none() {
                    first_heavy_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
                let results: Vec<(
                    usize,
                    Result<(Value, Option<i64>, Option<i64>, NodeProfile, f64), String>,
                )> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for &nid in chunk {
                        let node = graph.nodes[nid].clone();
                        let env_snapshot: BTreeMap<String, Value> = env.clone();
                        let prog_clone = prog.clone();
                        handles.push((
                            nid,
                            scope.spawn(move || {
                                let t0 = Instant::now();
                                let r = execute_heavy(
                                    &node,
                                    &env_snapshot,
                                    &prog_clone,
                                    cfg.force_mock,
                                    graph.budget.max_output_tokens,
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
                            total_repair_attempts += prof.repair_attempts;
                            *profile_totals.entry("prompt_ms".into()).or_insert(0.0) +=
                                prof.prompt_ms;
                            *profile_totals.entry("schema_ms".into()).or_insert(0.0) +=
                                prof.schema_ms;
                            *profile_totals.entry("ttft_ms".into()).or_insert(0.0) += prof.ttft_ms;
                            *profile_totals.entry("gen_ms".into()).or_insert(0.0) += prof.gen_ms;
                            *profile_totals.entry("validation_ms".into()).or_insert(0.0) +=
                                prof.validation_ms;
                            model_calls += 1;
                            if let Some(x) = pt {
                                prompt_tokens = Some(prompt_tokens.unwrap_or(0) + x);
                            }
                            if let Some(x) = ct {
                                completion_tokens = Some(completion_tokens.unwrap_or(0) + x);
                            }
                            if completion_tokens.unwrap_or(0) > max_out_tokens {
                                failed = Some(format!(
                                    "budget exceeded: max_output_tokens={} exceeded (used {})",
                                    max_out_tokens,
                                    completion_tokens.unwrap_or(0)
                                ));
                                break 'outer;
                            }
                            if let Some(var) = &node.var {
                                env.insert(var.clone(), v.clone());
                            }
                            node_values.insert(nid, v.clone());
                            node_traces
                                .push(mk_trace(node, &v, dur, pt, ct, "executed", None, cfg));
                            if let Some(t) = node_traces.last_mut() {
                                t.prompt_ms = prof.prompt_ms;
                                t.schema_ms = prof.schema_ms;
                                t.ttft_ms = prof.ttft_ms;
                                t.gen_ms = prof.gen_ms;
                                t.validation_ms = prof.validation_ms;
                                t.repair_attempts = prof.repair_attempts;
                            }
                        }
                        Err(e) => {
                            failed = Some(e);
                            break 'outer;
                        }
                    }
                }
            }
        }
        if start.elapsed().as_millis() as u64 > timeout_ms {
            failed = Some("workflow timeout exceeded".into());
            break;
        }
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
    let success = failed.is_none();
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
        workflow_version: "0.2.0".into(),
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
            })
        }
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
    }
}

fn execute_pure(
    node: &Node,
    env: &BTreeMap<String, Value>,
    cache: &mut HashMap<String, Value>,
) -> Result<Value, String> {
    if let Some(e) = &node.expr {
        // content-addressed cache for pure compute keyed by expr + dep values
        let mut dep_vals = serde_json::Map::new();
        for d in &node.deps {
            let _ = d;
        }
        for (k, v) in env.iter() {
            dep_vals.insert(k.clone(), v.to_json());
        }
        let key_input = serde_json::json!({"expr": e.render(), "env": dep_vals});
        let key = crate::optimizer::pure_cache_key(node, &key_input);
        if let Some(v) = cache.get(&key).cloned() {
            cache.insert(format!("hit:{}", node.id), v.clone());
            return Ok(v);
        }
        let v = eval_expr(e, env)?;
        cache.insert(key, v.clone());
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
}

fn execute_heavy(
    node: &Node,
    env: &BTreeMap<String, Value>,
    prog: &Program,
    force_mock: bool,
    budget_max_out: Option<i64>,
) -> Result<(Value, Option<i64>, Option<i64>, NodeProfile), String> {
    match node.kind {
        NodeKind::Infer => {
            let provider_name = node.provider.clone().unwrap_or_default();
            let provider = build_provider(prog, &provider_name, force_mock);
            let input_expr = node.input_expr.clone().ok_or("infer node missing input")?;
            let input_val = eval_expr(&input_expr, env)?;
            let schema_name = node.output_schema.clone().unwrap_or_default();
            let schema = prog.schema(&schema_name);
            let instruction = node.instruction.clone().unwrap_or_default();
            let temp = node.temperature.unwrap_or(0.0);
            // bounded repair: at most 1 retry on validation failure (ASTER_DISABLE_REPAIR=1
            // disables it — used by the ablation study to isolate repair's contribution).
            let disable_repair = std::env::var("ASTER_DISABLE_REPAIR")
                .map(|v| v == "1")
                .unwrap_or(false);
            let max_attempts: i64 = if disable_repair { 1 } else { 2 };
            let mut last_err = String::new();
            let mut cur_instruction = instruction.clone();
            let mut validation_ms = 0.0f64;
            for attempt in 0..max_attempts {
                let c = provider
                    .complete_structured(&cur_instruction, &input_val, schema, temp, budget_max_out)
                    .map_err(|e| format!("infer failed (attempt {}): {}", attempt, e))?;
                let prof = NodeProfile {
                    prompt_ms: c.prompt_ms,
                    schema_ms: c.schema_ms,
                    ttft_ms: c.ttft_ms,
                    gen_ms: c.gen_ms,
                    validation_ms,
                    repair_attempts: attempt,
                };
                match schema {
                    Some(sc) => {
                        let tv = Instant::now();
                        let vr = validate_against_schema(&c.value, sc, &prog.enum_map());
                        validation_ms += tv.elapsed().as_secs_f64() * 1000.0;
                        match vr {
                            Ok(()) => {
                                return Ok((
                                    c.value,
                                    c.prompt_tokens,
                                    c.completion_tokens,
                                    NodeProfile {
                                        validation_ms,
                                        ..prof
                                    },
                                ));
                            }
                            Err(e) => {
                                last_err = e;
                                cur_instruction = format!("{} Previous output was INVALID: {}. Return ONLY a JSON object matching the schema exactly.", instruction, last_err);
                                if attempt == max_attempts - 1 {
                                    return Err(format!("structured output validation failed after {} repair attempt(s): {}", attempt, last_err));
                                }
                            }
                        }
                    }
                    None => return Ok((c.value, c.prompt_tokens, c.completion_tokens, prof)),
                }
            }
            Err(format!("infer validation failed: {}", last_err))
        }
        NodeKind::Decide => {
            let provider_name = node.provider.clone().unwrap_or_default();
            let provider = build_provider(prog, &provider_name, force_mock);
            let input_expr = node.input_expr.clone().ok_or("decide node missing input")?;
            let input_val = eval_expr(&input_expr, env)?;
            let c = provider
                .complete_choice(&input_val, &node.choices)
                .map_err(|e| format!("decide failed: {}", e))?;
            let prof = NodeProfile {
                prompt_ms: c.prompt_ms,
                schema_ms: c.schema_ms,
                ttft_ms: c.ttft_ms,
                gen_ms: c.gen_ms,
                validation_ms: 0.0,
                repair_attempts: 0,
            };
            if !node.choices.contains(&c.value.as_text()) && !c.value.as_text().is_empty() {
                // provider returned free text; constrain to choices if possible
                return Ok((
                    Value::Text(node.choices.first().cloned().unwrap_or_default()),
                    c.prompt_tokens,
                    c.completion_tokens,
                    prof,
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
            let _ = std::fs::create_dir_all(".aster/actions");
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(".aster/actions/audit.jsonl")
                .and_then(|mut f| {
                    use std::io::Write;
                    writeln!(f, "{}", audit)
                });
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
