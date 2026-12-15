use aster_lib::checker::check_program;
use aster_lib::ir::lower;
use aster_lib::jit::analyze_traces;
use aster_lib::parser::parse;
use aster_lib::runtime::{execute, RuntimeConfig};
use aster_lib::trace::{NodeTrace, RunTrace};

const TICKET: &str = r#"
provider local = openai_compatible {
    endpoint: env("ASTER_BASE_URL")
    model: env("ASTER_MODEL")
}
schema Ticket { category: Text priority: Int summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    budget { max_output_tokens: 512 timeout: 20s }
    let normalized = compute trim(email)
    let ticket = infer local {
        input: normalized
        instruction: "Classify."
        output: Ticket
        temperature: 0.0
    }
    verify ticket { assert ticket.priority >= 1 assert ticket.priority <= 5 }
    return ticket
}
"#;

#[test]
fn parses_and_checks() {
    let p = parse(TICKET).unwrap();
    let diags = check_program(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
}

#[test]
fn rejects_unknown_field_in_verify() {
    let src = TICKET.replace("ticket.priority >= 1", "ticket.nonexistent >= 1");
    let p = parse(&src).unwrap();
    let diags = check_program(&p);
    assert!(
        diags
            .iter()
            .any(|d| d.is_error && d.message.contains("nonexistent")),
        "{:?}",
        diags
    );
}

#[test]
fn rejects_undefined_variable() {
    let src = TICKET.replace("trim(email)", "trim(missing_var)");
    let p = parse(&src).unwrap();
    let diags = check_program(&p);
    assert!(diags.iter().any(|d| d.is_error), "expected error");
}

#[test]
fn executes_with_mock_offline() {
    let p = parse(TICKET).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let out = execute(
        &p,
        &g,
        &serde_json::json!({"email": "  urgent billing invoice wrong  "}),
        &cfg,
    )
    .unwrap();
    let j = out.value.to_json();
    assert_eq!(j["category"], "billing");
    assert!(j["priority"].as_i64().unwrap() >= 1);
    assert_eq!(out.model_calls, 1);
    assert!(out.trace.success);
}

#[test]
fn formatter_roundtrip() {
    let p = parse(TICKET).unwrap();
    let formatted = p.format();
    let p2 = parse(&formatted).unwrap();
    assert_eq!(p2.workflows.len(), 1);
}

#[test]
fn jit_requires_two_traces() {
    let mut t = RunTrace {
        run_id: "r1".into(),
        workflow: "classify_ticket".into(),
        workflow_version: "0.1.0".into(),
        started_at: "unix:1".into(),
        duration_ms: 1.0,
        success: true,
        model_calls: 1,
        prompt_tokens: None,
        completion_tokens: None,
        fallback: false,
        fallback_reason: None,
        nodes: vec![NodeTrace {
            node_id: 0,
            kind: "Infer".into(),
            label: "infer".into(),
            var: Some("ticket".into()),
            input_hash: "a".into(),
            output_hash: "b".into(),
            duration_ms: 1.0,
            prompt_tokens: None,
            completion_tokens: None,
            cache_status: "executed".into(),
            error: None,
            output_type: "Json".into(),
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
        }],
        result_hash: "x".into(),
    };
    assert!(analyze_traces(&[t.clone()], "classify_ticket").is_err());
    t.run_id = "r2".into();
    let spec = analyze_traces(&[t.clone(), t], "classify_ticket").unwrap();
    assert_eq!(spec.source_traces, 2);
}

#[test]
fn verify_failure_is_error() {
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema Ticket { category: Text priority: Int summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    let ticket = infer local { input: email instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 99 }
    return ticket
}
"#;
    let p = parse(src).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let r = execute(
        &p,
        &g,
        &serde_json::json!({"email": "urgent billing"}),
        &cfg,
    );
    assert!(r.is_err(), "expected verify failure");
}

#[test]
fn learn_rules_requires_verified_traces() {
    use aster_lib::jit::{clopper_pearson_upper, learn_rules, wilson_lower};
    use aster_lib::trace::{NodeTrace, RunTrace};
    assert!(wilson_lower(0, 10) == 0.0);
    assert!(wilson_lower(19, 20) > 0.7 && wilson_lower(19, 20) < 1.0);
    assert!(wilson_lower(5, 10) < 0.5);
    // Clopper–Pearson one-sided 95% upper bounds: 0/100 -> ~0.0295; 6/55 -> ~0.21
    let u0 = clopper_pearson_upper(0, 100, 0.95);
    assert!((u0 - 0.0295).abs() < 0.002, "CP(0,100)={}", u0);
    let u6 = clopper_pearson_upper(6, 55, 0.95);
    assert!(u6 > 0.15 && u6 < 0.25, "CP(6,55)={}", u6);
    assert!(
        clopper_pearson_upper(2, 200, 0.95) <= 0.05,
        "2/200 should certify at 5%"
    );
    assert!(
        clopper_pearson_upper(6, 55, 0.95) > 0.05,
        "previous JIT error rate must NOT certify at 5%"
    );
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
enum Category { billing technical account general }
schema Ticket { category: Category priority: Int[1, 5] summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    let ticket = infer local { input: email instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 1 }
    return ticket
}
"#;
    let p = parse(src).unwrap();
    let w = p.workflow(None).unwrap().clone();
    // 12/class synthetic verified examples with strong keyword support.
    let class_texts: Vec<(&str, i64, Vec<&str>)> = vec![
        (
            "billing",
            3,
            vec!["invoice", "charged", "payment", "refund", "billing"],
        ),
        (
            "technical",
            4,
            vec!["crashes", "error", "bug", "app", "freezes"],
        ),
        (
            "account",
            3,
            vec!["password", "account", "login", "locked", "access"],
        ),
        (
            "general",
            1,
            vec!["question", "visit", "office", "hours", "thanks"],
        ),
    ];
    let mut samples: Vec<(String, &str, i64)> = Vec::new();
    for (cat, pri, kws) in &class_texts {
        for i in 0..20 {
            let fw = kws[i % kws.len()];
            let sw = kws[(i + 2) % kws.len()];
            samples.push((
                format!("case{i} {} and {} reported here", fw, sw),
                cat,
                *pri,
            ));
        }
    }
    let samples: Vec<(String, &str, i64)> = samples;
    let mk = |confirmed: Option<bool>| -> Vec<RunTrace> {
        samples
            .iter()
            .enumerate()
            .map(|(i, (text, cat, pri))| RunTrace {
                run_id: format!("r{i}"),
                workflow: "classify_ticket".into(),
                workflow_version: "0.4.0".into(),
                started_at: "unix:1".into(),
                duration_ms: 1.0,
                success: true,
                model_calls: 1,
                prompt_tokens: None,
                completion_tokens: None,
                fallback: false,
                fallback_reason: None,
                nodes: vec![NodeTrace {
                    node_id: 1,
                    kind: "Infer".into(),
                    label: "infer ticket output=Ticket".into(),
                    var: Some("ticket".into()),
                    input_hash: "a".into(),
                    output_hash: "b".into(),
                    duration_ms: 1.0,
                    prompt_tokens: None,
                    completion_tokens: None,
                    cache_status: "executed".into(),
                    error: None,
                    output_type: "Json".into(),
                    prompt_ms: 0.0,
                    schema_ms: 0.0,
                    ttft_ms: 0.0,
                    gen_ms: 0.0,
                    validation_ms: 0.0,
                    repair_attempts: 0,
                    escalations: 0,
                    cache_hit: false,
                    input_value: Some(serde_json::json!(text)),
                    output_value: Some(
                        serde_json::json!({"category": cat, "priority": pri, "summary": "x"}),
                    ),
                    model_id: Some("test-model".into()),
                    prompt_version: Some("pv1".into()),
                    schema_version: Some("sv1".into()),
                    schema_valid: Some(true),
                    semantic_verified: confirmed,
                    confirmed,
                }],
                result_hash: "x".into(),
            })
            .collect()
    };
    // Unconfirmed traces must be refused.
    let unconf = mk(None);
    let err = learn_rules(&p, &w, &unconf).unwrap_err();
    assert!(
        err.contains("VERIFIED"),
        "expected verified-only refusal, got: {}",
        err
    );
    // Confirmed traces compile.
    let conf = mk(Some(true));
    let rules = learn_rules(&p, &w, &conf).expect("verified traces should compile");
    assert_eq!(rules["verified_only"], serde_json::json!(true));
    assert_eq!(rules["trained_on"], serde_json::json!(80));
    assert!(rules["keywords"]["billing"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == "invoice"));
}

#[test]
fn checkpoint_resume_skips_completed_nodes() {
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
enum Category { billing technical account general }
schema Ticket { category: Category priority: Int[1, 5] summary: Text }
workflow file_ticket(email: Text) -> Json {
    let ticket = infer local { input: email instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 1 }
    let created = act support.create_ticket { input: ticket approval: required idempotency_key: email }
    return created
}
"#;
    std::env::set_var("ASTER_APPROVE_ACT", "1");
    let dir = std::env::temp_dir().join(format!("aster-ckpt-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = parse(src).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let input = serde_json::json!({"email": "urgent billing invoice"});
    let cfg1 = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: Some(dir.clone()),
        resume_from: None,
    };
    let out1 = execute(&p, &g, &input, &cfg1).unwrap();
    let ckpt = out1.checkpoint_path.expect("checkpoint path");
    assert!(ckpt.exists(), "checkpoint file written");
    // Resume: every node restored from checkpoint; act node must be marked checkpoint, result identical.
    let cfg2 = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: Some(ckpt.clone()),
    };
    let out2 = execute(&p, &g, &input, &cfg2).unwrap();
    assert_eq!(out1.value.to_json(), out2.value.to_json());
    assert!(
        out2.trace
            .nodes
            .iter()
            .any(|n| n.cache_status == "checkpoint"),
        "expected checkpoint-restored nodes: {:?}",
        out2.trace
            .nodes
            .iter()
            .map(|n| n.cache_status.clone())
            .collect::<Vec<_>>()
    );
    // Wrong input must be rejected
    let cfg3 = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: Some(ckpt),
    };
    let bad = execute(
        &p,
        &g,
        &serde_json::json!({"email": "different input"}),
        &cfg3,
    );
    assert!(bad.is_err());
    let _ = std::fs::remove_dir_all(&dir);
    std::env::remove_var("ASTER_APPROVE_ACT");
}

#[test]
fn routing_escalates_on_low_confidence() {
    // Mock confidence is 0.9; min_confidence 0.99 forces escalation to the fallback provider.
    let src = r#"
provider small = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL_SMALL") }
provider large = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema Analysis { summary: Text confidence: Float[0.0, 1.0] }
workflow analyze(input: Text) -> Analysis {
    let result = infer small {
        input: input
        instruction: "Analyze."
        output: Analysis
        temperature: 0.0
        fallback: large
        min_confidence: 0.99
    }
    verify result { assert result.confidence >= 0.0 }
    return result
}
"#;
    let p = parse(src).unwrap();
    let diags = check_program(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
    // formatter round-trips routing fields
    assert!(p.format().contains("fallback: large"));
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let out = execute(&p, &g, &serde_json::json!({"input": "hello world"}), &cfg).unwrap();
    assert!(
        out.trace.nodes.iter().any(|n| n.escalations >= 1),
        "expected escalation recorded: {:?}",
        out.trace.nodes
    );
}

#[test]
fn optimizer_folds_dce_and_preserves_semantics() {
    use aster_lib::ir::NodeKind;
    use aster_lib::optimizer::optimize_static;
    // Dead pure lets (unused, foldable) + a duplicated pure CSE pair + one infer.
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema Ticket { category: Text priority: Int summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    let normalized = compute trim(email)
    let dead1 = compute upper("unused")
    let dead2 = compute concat("a", "b")
    let dup_a = compute trim(email)
    let ticket = infer local { input: normalized instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 1 }
    return ticket
}
"#;
    let p = parse(src).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let (og, notes) = optimize_static(&g, &p);
    // Dead pure nodes eliminated; folding happened; infer retained.
    assert!(
        og.nodes.len() < g.nodes.len(),
        "expected node reduction: {} -> {} notes={:?}",
        g.nodes.len(),
        og.nodes.len(),
        notes
    );
    assert!(
        og.nodes.iter().any(|n| n.kind == NodeKind::Infer),
        "infer must never be eliminated"
    );
    assert!(
        notes.iter().any(|n| n.contains("dce")),
        "expected dce note: {:?}",
        notes
    );
    // Semantic equivalence under mock.
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let input = serde_json::json!({"email": "  urgent billing invoice  "});
    let base = execute(&p, &g, &input, &cfg).unwrap();
    let opt = execute(&p, &og, &input, &cfg).unwrap();
    assert_eq!(base.value.to_json(), opt.value.to_json());
}

#[test]
fn enum_and_bounds_parse_check_execute() {
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
enum Category { billing technical account general }
schema Ticket { category: Category priority: Int[1, 5] summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    let ticket = infer local { input: email instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 1 assert ticket.priority <= 5 }
    return ticket
}
"#;
    let p = parse(src).unwrap();
    let diags = check_program(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let out = execute(
        &p,
        &g,
        &serde_json::json!({"email": "my invoice billing is wrong"}),
        &cfg,
    )
    .unwrap();
    assert_eq!(out.value.to_json()["category"], "billing");
    // formatter round-trips enum + bounds
    let p2 = parse(&p.format()).unwrap();
    assert_eq!(p2.enums.len(), 1);
    assert_eq!(p2.schemas[0].fields[1].bounds, Some((1.0, 5.0)));
}

#[test]
fn invalid_bounds_rejected() {
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { priority: Int[5, 1] }
workflow w(x: Text) -> T {
    let r = infer local { input: x instruction: "x" output: T temperature: 0.0 }
    return r
}
"#;
    let p = parse(src).unwrap();
    let diags = check_program(&p);
    assert!(
        diags
            .iter()
            .any(|d| d.is_error && d.message.contains("bounds")),
        "{:?}",
        diags
    );
}

#[test]
fn validate_rejects_bad_enum_and_empty_text() {
    use aster_lib::provider::validate_against_schema;
    use aster_lib::value::Value as V;
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
enum Category { billing technical }
schema Ticket { category: Category summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    let ticket = infer local { input: email instruction: "Classify." output: Ticket temperature: 0.0 }
    return ticket
}
"#;
    let p = parse(src).unwrap();
    let sc = p.schema("Ticket").unwrap().clone();
    let enums = p.enum_map();
    let bad = V::from_json(&serde_json::json!({"category": "shipping", "summary": "x"}));
    assert!(validate_against_schema(&bad, &sc, &enums).is_err());
    let empty = V::from_json(&serde_json::json!({"category": "billing", "summary": "  "}));
    assert!(validate_against_schema(&empty, &sc, &enums).is_err());
    let good = V::from_json(&serde_json::json!({"category": "billing", "summary": "x"}));
    assert!(validate_against_schema(&good, &sc, &enums).is_ok());
}

#[test]
fn guards_pass_uses_specialized_graph_and_failure_runs_dynamic_graph() {
    use aster_lib::ast::Expr;
    use aster_lib::ir::NodeKind;
    use aster_lib::jit::SpecializedWorkflow;
    let p = parse(TICKET).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let input = serde_json::json!({"email": "urgent billing invoice wrong"});
    let base_cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let base = execute(&p, &g, &input, &base_cfg).unwrap();

    // Artifact graph returns a sentinel instead of the workflow result, so we can
    // tell unambiguously which graph actually executed.
    let mut poisoned = g.clone();
    for n in poisoned.nodes.iter_mut() {
        if n.kind == NodeKind::Return {
            n.expr = Some(Expr::Text("SPECIALIZED_GRAPH_RAN".into()));
        }
    }
    let mk_spec = |wf: &str| SpecializedWorkflow {
        workflow: wf.into(),
        version: "test".into(),
        source_traces: 2,
        stable_nodes: vec![],
        varying_inputs: vec![],
        guards: vec![],
        contains_side_effects: false,
        created_at: "unix:1".into(),
        validation: Default::default(),
        graph: Some(poisoned.clone()),
    };

    // Guards hold -> specialized graph executes.
    let spec_ok = mk_spec("classify_ticket");
    assert!(spec_ok.check_guards(&input, &p).is_ok());
    let cfg_ok = RuntimeConfig {
        specialized: Some(spec_ok),
        ..base_cfg_like()
    };
    let out_ok = execute(&p, &g, &input, &cfg_ok).unwrap();
    assert!(!out_ok.fallback);
    assert_eq!(
        out_ok.value.to_json(),
        serde_json::json!("SPECIALIZED_GRAPH_RAN")
    );

    // Guards fail (artifact refers to a missing workflow) -> the dynamic graph must
    // execute (not the artifact graph), with fallback flagged and reason recorded.
    let spec_bad = mk_spec("missing_workflow");
    assert!(spec_bad.check_guards(&input, &p).is_err());
    let cfg_bad = RuntimeConfig {
        specialized: Some(spec_bad),
        ..base_cfg_like()
    };
    let out_bad = execute(&p, &g, &input, &cfg_bad).unwrap();
    assert!(out_bad.fallback);
    assert!(out_bad
        .fallback_reason
        .as_deref()
        .unwrap_or("")
        .contains("guard failed"));
    assert_eq!(out_bad.value.to_json(), base.value.to_json());

    // Single-unknown-field objects resolve like runtime input_value_for_param, so
    // type compatibility is enforced (an arbitrary non-scalar field is not Text).
    let spec = mk_spec("classify_ticket");
    assert!(spec
        .check_guards(&serde_json::json!({"weird": [1, 2]}), &p)
        .is_err());
    assert!(spec
        .check_guards(&serde_json::json!({"weird": "text"}), &p)
        .is_ok());
}

fn base_cfg_like() -> RuntimeConfig {
    RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    }
}

#[test]
fn learned_infer_empty_keywords_falls_back_without_panic() {
    use aster_lib::ir::NodeKind;
    use aster_lib::jit::SpecializedWorkflow;
    let p = parse(TICKET).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let mut sg = g.clone();
    let mut replaced = 0;
    for n in sg.nodes.iter_mut() {
        if n.kind == NodeKind::Infer {
            n.kind = NodeKind::LearnedInfer;
            n.learned_rules = Some(serde_json::json!({
                "keywords": {},
                "enum_field": "category",
                "tau": 1
            }));
            replaced += 1;
        }
    }
    assert_eq!(replaced, 1);
    let spec = SpecializedWorkflow {
        workflow: "classify_ticket".into(),
        version: "test".into(),
        source_traces: 2,
        stable_nodes: vec![],
        varying_inputs: vec![],
        guards: vec![],
        contains_side_effects: false,
        created_at: "unix:1".into(),
        validation: Default::default(),
        graph: Some(sg),
    };
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: Some(spec),
        checkpoint_dir: None,
        resume_from: None,
    };
    let out = execute(
        &p,
        &g,
        &serde_json::json!({"email": "urgent billing invoice"}),
        &cfg,
    )
    .expect("empty keyword map must fall back to live inference, not panic");
    assert!(
        !out.fallback,
        "guards held; runtime guard-fallback flag stays false"
    );
    assert_eq!(out.value.to_json()["category"], "billing");
    assert_eq!(out.model_calls, 1, "one live fallback inference");
    assert!(
        out.trace
            .nodes
            .iter()
            .any(|n| n.kind == "LearnedInfer" && n.cache_status == "fallback-infer"),
        "{:?}",
        out.trace.nodes
    );
}

#[test]
fn decide_output_outside_choices_is_error_not_coerced() {
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
workflow route(email: Text) -> Text {
    let c = decide local { input: email choices: [] }
    return c
}
"#;
    let p = parse(src).unwrap();
    let w = p.workflow(None).unwrap();
    let g = lower(&p, w);
    let cfg = RuntimeConfig {
        force_mock: true,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    };
    let err = match execute(&p, &g, &serde_json::json!({"email": "hi"}), &cfg) {
        Ok(_) => panic!("invalid decide output must be an error, not coerced"),
        Err(e) => e,
    };
    assert!(
        err.contains("not one of the declared choices"),
        "expected decide choice rejection, got: {}",
        err
    );
}

#[test]
fn subsecond_timeout_and_per_infer_max_tokens_roundtrip() {
    use aster_lib::ir::NodeKind;
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema Ticket { category: Text priority: Int summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    budget { timeout: 500ms max_output_tokens: 512 }
    let ticket = infer local {
        input: email
        instruction: "Classify."
        output: Ticket
        temperature: 0.0
        max_output_tokens: 77
    }
    return ticket
}
"#;
    let p = parse(src).unwrap();
    let diags = check_program(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
    let budget_of = |prog: &aster_lib::ast::Program| -> aster_lib::ast::Budget {
        prog.workflows[0]
            .stmts
            .iter()
            .find_map(|s| match &s.kind {
                aster_lib::ast::StmtKind::Budget(b) => Some(b.clone()),
                _ => None,
            })
            .expect("budget statement")
    };
    assert_eq!(budget_of(&p).timeout_secs, Some(0.5));
    let f = p.format();
    assert!(f.contains("timeout: 500ms"), "{}", f);
    assert!(f.contains("max_output_tokens: 77"), "{}", f);
    let p2 = parse(&f).unwrap();
    assert_eq!(budget_of(&p2).timeout_secs, Some(0.5));
    let g = lower(&p, p.workflow(None).unwrap());
    assert_eq!(g.budget.timeout_secs, Some(0.5));
    let infer = g.nodes.iter().find(|n| n.kind == NodeKind::Infer).unwrap();
    assert_eq!(infer.max_output_tokens, Some(77));
    // Whole-second timeouts still render as integer seconds.
    let src2 = src.replace("timeout: 500ms", "timeout: 2s");
    let f2 = parse(&src2).unwrap().format();
    assert!(f2.contains("timeout: 2s"), "{}", f2);
    assert!(!f2.contains("2000ms"), "{}", f2);
}

#[test]
fn trace_store_ephemeral_isolated_and_deterministic_tie_order() {
    use aster_lib::trace::TraceStore;
    let s1 = TraceStore::in_memory().unwrap();
    let s2 = TraceStore::in_memory().unwrap();
    assert_ne!(
        s1.db_path, s2.db_path,
        "ephemeral stores must not share files"
    );
    assert!(s2.list(10).unwrap().is_empty());
    let mk = |id: &str| RunTrace {
        run_id: id.into(),
        workflow: "w".into(),
        workflow_version: "0".into(),
        started_at: "unix:100".into(),
        duration_ms: 1.0,
        success: true,
        model_calls: 0,
        prompt_tokens: None,
        completion_tokens: None,
        fallback: false,
        fallback_reason: None,
        nodes: vec![],
        result_hash: "x".into(),
    };
    s1.record(&mk("a")).unwrap();
    s1.record(&mk("b")).unwrap();
    let ids: Vec<String> = s1.list(10).unwrap().into_iter().map(|t| t.run_id).collect();
    assert_eq!(ids, vec!["b".to_string(), "a".to_string()]);
}

#[test]
fn cli_eval_and_lsp_smoke() {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    let bin = env!("CARGO_BIN_EXE_aster");
    let dir = std::env::temp_dir().join(format!(
        "aster-cli-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("t.ast");
    std::fs::write(&src, TICKET.trim_start()).unwrap();
    let data = dir.join("d.jsonl");
    std::fs::write(
        &data,
        concat!(
            "{\"input\":{\"email\":\"urgent billing invoice\"},\"label\":\"billing\"}\n",
            "{\"input\":{\"email\":\"app crashes error bug\"},\"label\":\"technical\"}\n",
            "{\"input\":{\"email\":\"password reset locked account\"},\"expected\":{\"category\":\"account\"}}\n"
        ),
    )
    .unwrap();
    let out_path = dir.join("out.json");
    let o = Command::new(bin)
        .args([
            "eval",
            src.to_str().unwrap(),
            "--dataset",
            data.to_str().unwrap(),
            "--mock",
            "--out",
            out_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "eval failed: stdout={} stderr={}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(doc["summary"]["n"], 3);
    assert_eq!(doc["summary"]["labeled"], 3);
    assert_eq!(doc["summary"]["errors"], 0);
    assert!(doc["summary"]["accuracy"].as_f64().unwrap_or(0.0) >= 1.0);
    assert_eq!(doc["rows"].as_array().unwrap().len(), 3);

    // LSP: initialize + didOpen (diagnostics) + shutdown/exit over stdio.
    let mut child = Command::new(bin)
        .arg("lsp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let send = |stdin: &mut std::process::ChildStdin, v: serde_json::Value| {
        let body = v.to_string();
        write!(stdin, "Content-Length: {}\r\n\r\n{}", body.len(), body).unwrap();
        stdin.flush().unwrap();
    };
    send(
        &mut stdin,
        serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
    );
    send(
        &mut stdin,
        serde_json::json!({"jsonrpc":"2.0","method":"initialized","params":{}}),
    );
    send(
        &mut stdin,
        serde_json::json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///broken.ast","languageId":"aster","version":1,"text":"workflow w("}}}),
    );
    send(
        &mut stdin,
        serde_json::json!({"jsonrpc":"2.0","id":2,"method":"shutdown","params":null}),
    );
    send(
        &mut stdin,
        serde_json::json!({"jsonrpc":"2.0","method":"exit","params":null}),
    );
    drop(stdin);
    let mut buf = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut buf)
        .unwrap();
    let status = child.wait().unwrap();
    assert!(status.success(), "lsp exited with {:?}", status);
    assert!(buf.contains("aster-lsp"), "{}", buf);
    assert!(buf.contains("textDocument/publishDiagnostics"), "{}", buf);
    assert!(buf.contains(aster_lib::VERSION), "{}", buf);
    let _ = std::fs::remove_dir_all(&dir);
}
