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
    let _env_lock = AUDIT_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
fn learned_infer_requires_valid_certification_stamp_at_runtime() {
    use aster_lib::ir::NodeKind;
    use aster_lib::jit::SpecializedWorkflow;
    fn run_with_rules(extra: serde_json::Value) -> aster_lib::runtime::RunOutcome {
        let p = parse(TICKET).unwrap();
        let w = p.workflow(None).unwrap();
        let g = lower(&p, w);
        let mut sg = g.clone();
        let mut rules = serde_json::json!({
            "keywords": {"billing": ["invoice", "billing"], "technical": ["crash"], "account": ["password"], "general": ["brochure"]},
            "enum_field": "category",
            "tau": 1,
            "int_field": "priority",
            "int_by_class": {"billing": 3},
            "int_global": 3,
            "text_fields": ["summary"]
        });
        if let (Some(dst), Some(src)) = (rules.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        for n in sg.nodes.iter_mut() {
            if n.kind == NodeKind::Infer {
                n.kind = NodeKind::LearnedInfer;
                n.learned_rules = Some(rules.clone());
            }
        }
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
        execute(
            &p,
            &g,
            &serde_json::json!({"email": "invoice billing problem"}),
            &cfg,
        )
        .expect("mock fallback or learned execution must succeed")
    }

    // No certification stamp: confident keywords must NOT execute learned.
    let out = run_with_rules(serde_json::json!({}));
    assert_eq!(
        out.model_calls, 1,
        "uncertified rules must fall back to live inference"
    );
    assert!(
        out.trace
            .nodes
            .iter()
            .any(|n| n.kind == "LearnedInfer" && n.cache_status == "fallback-infer"),
        "{:?}",
        out.trace.nodes
    );

    // Certified with bound at/under target: deterministic execution, 0 calls.
    let out = run_with_rules(serde_json::json!({
        "certified": true,
        "certified_error_upper_bound": 0.03,
        "risk_target": 0.05,
        "certified_coverage": 0.42,
        "confidence_level": 0.95,
        "calibration_size": 1000,
        "rule_version": "test-v1"
    }));
    assert_eq!(
        out.model_calls, 0,
        "certified rules must execute without a provider call"
    );
    assert_eq!(out.value.to_json()["category"], "billing");
    assert!(
        out.trace
            .nodes
            .iter()
            .any(|n| n.kind == "LearnedInfer" && n.cache_status == "learned"),
        "{:?}",
        out.trace.nodes
    );

    // Certified stamp but bound above the declared target: must fall back.
    let out = run_with_rules(serde_json::json!({
        "certified": true,
        "certified_error_upper_bound": 0.09,
        "risk_target": 0.05
    }));
    assert_eq!(
        out.model_calls, 1,
        "over-target bound must fall back to live inference"
    );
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

// ---------------------------------------------------------------------------
// Audit 2026-12 regression tests (hardening: budgets, checkpoints, JSON, types)
// ---------------------------------------------------------------------------
use aster_lib::checker::check_program as audit_check;
use aster_lib::ir::lower as audit_lower;
use aster_lib::parser::parse as audit_parse;
use aster_lib::runtime::{execute as audit_execute, RuntimeConfig as AuditCfg};

static AUDIT_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct RealEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev: Vec<(&'static str, Option<String>)>,
}
impl RealEnvGuard {
    fn new(port: u16) -> Self {
        let lock = AUDIT_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = [
            "ASTER_USE_REAL_PROVIDER",
            "ASTER_BASE_URL",
            "ASTER_MODEL",
            "ASTER_API_KEY",
        ]
        .into_iter()
        .map(|k| (k, std::env::var(k).ok()))
        .collect();
        std::env::set_var("ASTER_USE_REAL_PROVIDER", "1");
        std::env::set_var("ASTER_BASE_URL", format!("http://127.0.0.1:{}/v1", port));
        std::env::set_var("ASTER_MODEL", "mock-http-model");
        std::env::remove_var("ASTER_API_KEY");
        Self { _lock: lock, prev }
    }
}
impl Drop for RealEnvGuard {
    fn drop(&mut self) {
        for (k, v) in &self.prev {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
}

fn audit_tmp(tag: &str) -> std::path::PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("aster-audit-{}-{}-{}", tag, std::process::id(), n));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn audit_cfg(mock: bool) -> AuditCfg {
    AuditCfg {
        force_mock: mock,
        record_content: false,
        specialized: None,
        checkpoint_dir: None,
        resume_from: None,
    }
}

fn spawn_http(responses: Vec<(u16, String)>) -> (u16, std::thread::JoinHandle<()>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        for (status, body) in responses {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .ok();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    Err(_) => break,
                }
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                    let cl = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + cl {
                        break;
                    }
                }
            }
            let reason = if status == 200 { "OK" } else { "Error" };
            let resp = format!(
                "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status,
                reason,
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });
    (port, handle)
}

/// HTTP stub that counts requests and records each JSON request body. It keeps
/// running until `finish` flips the stop flag, so a test can prove that zero
/// requests were made without depending on a blocking accept/join.
struct CountingHttp {
    port: u16,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: std::thread::JoinHandle<usize>,
    bodies: std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
}

fn spawn_counting_http(delay_ms: u64, response: serde_json::Value) -> CountingHttp {
    spawn_counting_http_raw(delay_ms, response.to_string())
}

fn spawn_counting_http_raw(delay_ms: u64, body: String) -> CountingHttp {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let bodies2 = bodies.clone();
    let handle = std::thread::spawn(move || {
        use std::sync::atomic::Ordering;
        let mut count = 0usize;
        while !stop2.load(Ordering::SeqCst) {
            let (mut stream, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                Err(_) => break,
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .ok();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    Err(_) => break,
                }
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                    let cl = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + cl {
                        break;
                    }
                }
            }
            // Count only connections that actually completed an HTTP request
            // (request headers seen). Stray bare-TCP connects — port races,
            // probes, scanners — must not inflate request counts in the
            // zero-request proofs (e.g. budget rejection before dispatch).
            // Real requests (valid or malformed JSON) still count exactly as
            // before; the security assertions are unchanged in strength.
            let complete_request = buf.windows(4).position(|w| w == b"\r\n\r\n").is_some();
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let payload = String::from_utf8_lossy(&buf[pos + 4..]).to_string();
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&payload) {
                    bodies2.lock().unwrap().push(v);
                }
            }
            if delay_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
            if complete_request {
                count += 1;
            }
        }
        count
    });
    CountingHttp {
        port,
        stop,
        handle,
        bodies,
    }
}

impl CountingHttp {
    fn finish(self) -> (usize, Vec<serde_json::Value>) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let n = self.handle.join().unwrap();
        let bodies = self.bodies.lock().unwrap().clone();
        (n, bodies)
    }
}

#[test]
fn audit_tool_only_workflow_uses_zero_model_calls_budget() {
    let src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
workflow w(x: Text) -> Json {
    budget { max_model_calls: 0 }
    let a = act echo { input: x }
    return a
}
"#;
    let p = audit_parse(src).unwrap();
    let diags = audit_check(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
    let w = p.workflow(None).unwrap();
    let g = audit_lower(&p, w);
    let out = audit_execute(&p, &g, &serde_json::json!({"x": "hi"}), &audit_cfg(true)).unwrap();
    assert_eq!(
        out.model_calls, 0,
        "act must not be charged as a model call"
    );
    assert_eq!(out.value.field("echo").unwrap().as_text(), "hi");
}

#[test]
fn audit_model_call_budget_counts_escalation() {
    let mk = |budget: &str| {
        format!(
            r#"
provider small = openai_compatible {{ endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL_SMALL") }}
provider large = openai_compatible {{ endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }}
schema Analysis {{ summary: Text confidence: Float[0.0, 1.0] }}
workflow analyze(input: Text) -> Analysis {{
    budget {{ max_model_calls: {} }}
    let result = infer small {{
        input: input
        instruction: "Analyze."
        output: Analysis
        temperature: 0.0
        fallback: large
        min_confidence: 0.99
    }}
    verify result {{ assert result.confidence >= 0.0 }}
    return result
}}
"#,
            budget
        )
    };
    // Primary call is rejected on confidence (0.9 < 0.99) and escalates: 2 real calls.
    let p = audit_parse(&mk("2")).unwrap();
    assert!(audit_check(&p).iter().all(|d| !d.is_error));
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let ok = audit_execute(
        &p,
        &g,
        &serde_json::json!({"input": "hello"}),
        &audit_cfg(true),
    )
    .expect("two calls fit max_model_calls=2");
    assert_eq!(ok.model_calls, 2);
    assert!(ok.trace.nodes.iter().any(|n| n.escalations >= 1));

    let p1 = audit_parse(&mk("1")).unwrap();
    let g1 = audit_lower(&p1, p1.workflow(None).unwrap());
    let err = audit_execute(
        &p1,
        &g1,
        &serde_json::json!({"input": "hello"}),
        &audit_cfg(true),
    )
    .expect_err("escalated call must exceed max_model_calls=1");
    assert!(err.contains("max_model_calls"), "{}", err);
}

#[test]
fn audit_provider_fallback_chain_counts_each_http_attempt() {
    let src = |budget: i64| {
        format!(
            r#"
provider local = openai_compatible {{ endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }}
schema T {{ a: Text }}
workflow w(x: Text) -> T {{
    budget {{ max_model_calls: {} }}
    let t = infer local {{ input: x instruction: "Return a." output: T temperature: 0.0 }}
    verify t {{ assert length(t.a) > 0 }}
    return t
}}
"#,
            budget
        )
    };
    let ok_content = serde_json::json!({"a": "ok"}).to_string();
    let ok_body = serde_json::json!({
        "choices": [{"message": {"role": "assistant", "content": ok_content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3}
    })
    .to_string();
    let make_responses = |n: usize| {
        let mut v = vec![
            (500u16, "grammar failed".to_string()),
            (500u16, "grammar failed".to_string()),
            (500u16, "json_object failed".to_string()),
            (200u16, ok_body.clone()),
        ];
        v.truncate(n);
        v
    };

    // Budgets are reserved before each HTTP attempt: budget 3 can send exactly
    // 3 requests and must stop before the 4th (the server sees no 4th request).
    // Budget 4 lets the whole chain run and must report all 4 attempts.
    let (port, handle) = spawn_http(make_responses(3));
    {
        let _env = RealEnvGuard::new(port);
        let p = audit_parse(&src(3)).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect_err("reserving a 4th HTTP attempt must exceed max_model_calls=3");
        assert!(err.contains("max_model_calls=3"), "{}", err);
        assert!(err.contains("used 3"), "{}", err);
    }
    handle.join().unwrap();

    let (port2, handle2) = spawn_http(make_responses(4));
    {
        let _env = RealEnvGuard::new(port2);
        let p = audit_parse(&src(4)).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let out = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect("4 HTTP attempts fit max_model_calls=4");
        assert_eq!(out.model_calls, 4);
        assert_eq!(out.prompt_tokens, Some(10));
        assert_eq!(out.value.field("a").unwrap().as_text(), "ok");
    }
    handle2.join().unwrap();
}

#[test]
fn audit_workflow_timeout_bounds_inflight_provider_call() {
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut tmp = [0u8; 1024];
            let _ = stream.read(&mut tmp);
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
    });
    let _env = RealEnvGuard::new(port);
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { timeout: 300ms }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let p = audit_parse(src).unwrap();
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let t0 = std::time::Instant::now();
    let err = audit_execute(
        &p,
        &g,
        &serde_json::json!({"x": "hello"}),
        &audit_cfg(false),
    )
    .expect_err("slow provider must hit workflow timeout");
    let elapsed = t0.elapsed();
    assert!(
        err.contains("timeout"),
        "expected timeout error, got: {}",
        err
    );
    assert!(
        elapsed < std::time::Duration::from_millis(1800),
        "in-flight call was not bounded by workflow timeout: {:?}",
        elapsed
    );
}

#[test]
fn audit_max_input_tokens_is_enforced() {
    let src = |limit: i64| {
        format!(
            r#"
provider p = openai_compatible {{ endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }}
schema T {{ a: Text }}
workflow w(x: Text) -> T {{
    budget {{ max_input_tokens: {} }}
    let t = infer p {{ input: x instruction: "i" output: T }}
    verify t {{ assert length(t.a) > 0 }}
    return t
}}
"#,
            limit
        )
    };
    let p = audit_parse(&src(1)).unwrap();
    assert!(audit_check(&p).iter().all(|d| !d.is_error));
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let err = audit_execute(
        &p,
        &g,
        &serde_json::json!({"x": "hello world hello"}),
        &audit_cfg(true),
    )
    .expect_err("mock prompt tokens exceed max_input_tokens=1");
    assert!(err.contains("max_input_tokens=1"), "{}", err);

    let p_ok = audit_parse(&src(100)).unwrap();
    let g_ok = audit_lower(&p_ok, p_ok.workflow(None).unwrap());
    assert!(audit_execute(
        &p_ok,
        &g_ok,
        &serde_json::json!({"x": "hello world hello"}),
        &audit_cfg(true)
    )
    .is_ok());
}

#[test]
fn audit_checkpoint_is_bound_to_graph_and_write_errors_surface() {
    let dir = audit_tmp("ckpt");
    let src_a = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let t = infer p { input: x instruction: "A" output: T }
    verify t { assert count_words(t.a) >= 1 }
    return t
}
"#;
    let src_b = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text b: Int }
workflow w(x: Text) -> T {
    let t = infer p { input: x instruction: "COMPLETELY DIFFERENT" output: T }
    verify t { assert count_words(t.a) >= 1 }
    return t
}
"#;
    let input = serde_json::json!({"x": "hello world"});
    let cpdir = dir.join("cp");
    let pa = audit_parse(src_a).unwrap();
    let ga = audit_lower(&pa, pa.workflow(None).unwrap());
    let mut cfg = audit_cfg(true);
    cfg.checkpoint_dir = Some(cpdir.clone());
    let out = audit_execute(&pa, &ga, &input, &cfg).unwrap();
    assert_eq!(out.model_calls, 1);
    let cp = std::fs::read_dir(&cpdir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .expect("checkpoint file written");

    // Same workflow + input resumes without re-running the infer.
    let mut resume_same = audit_cfg(true);
    resume_same.resume_from = Some(cp.clone());
    let resumed = audit_execute(&pa, &ga, &input, &resume_same).unwrap();
    assert_eq!(resumed.model_calls, 0);
    assert_eq!(resumed.value.field("a").unwrap().as_text(), "hello world");

    // Different program graph with same input must be rejected, not silently reused.
    let pb = audit_parse(src_b).unwrap();
    let gb = audit_lower(&pb, pb.workflow(None).unwrap());
    let mut resume_bad = audit_cfg(true);
    resume_bad.resume_from = Some(cp.clone());
    let err = audit_execute(&pb, &gb, &input, &resume_bad)
        .expect_err("changed workflow must not resume stale node values");
    assert!(err.contains("checkpoint"), "{}", err);

    // Checkpoint write failures are surfaced (not swallowed).
    let blocker = dir.join("not-a-dir");
    std::fs::write(&blocker, "x").unwrap();
    let mut broken_cp = audit_cfg(true);
    broken_cp.checkpoint_dir = Some(blocker.join("cp"));
    let werr = audit_execute(&pa, &ga, &input, &broken_cp).unwrap_err();
    assert!(werr.contains("checkpoint"), "{}", werr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit_checker_validates_budgets_min_confidence_and_unverified_returns() {
    let budget_src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_input_tokens: 0 max_output_tokens: 0 max_concurrency: 0 max_model_calls: 0 }
    let t = infer p { input: x instruction: "i" output: T max_output_tokens: 0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let p = audit_parse(budget_src).unwrap();
    let codes: Vec<String> = audit_check(&p)
        .into_iter()
        .filter(|d| d.is_error)
        .map(|d| d.code)
        .collect();
    for want in ["TYPE051", "TYPE052", "TYPE054", "TYPE056"] {
        assert!(
            codes.iter().any(|c| c == want),
            "missing {} in {:?}",
            want,
            codes
        );
    }
    assert!(
        !codes.iter().any(|c| c == "TYPE053"),
        "max_model_calls: 0 must stay valid"
    );

    let minconf_src = r#"
provider p1 = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
provider p2 = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let t = infer p1 { input: x instruction: "i" output: T min_confidence: 0.9 }
    return t
}
"#;
    let p = audit_parse(minconf_src).unwrap();
    let codes: Vec<String> = audit_check(&p)
        .into_iter()
        .filter(|d| d.is_error)
        .map(|d| d.code)
        .collect();
    assert!(codes.iter().any(|c| c == "TYPE057"), "{:?}", codes);
    assert!(codes.iter().any(|c| c == "TYPE058"), "{:?}", codes);

    let good_minconf = r#"
provider p1 = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
provider p2 = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema A { summary: Text confidence: Float[0.0, 1.0] }
workflow w(x: Text) -> A {
    let r = infer p1 { input: x instruction: "i" output: A fallback: p2 min_confidence: 0.9 }
    verify r { assert r.confidence >= 0.0 }
    return r
}
"#;
    let p = audit_parse(good_minconf).unwrap();
    let diags = audit_check(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );

    // Returning a schema field is type-checked by field type (previously rejected as Candidate<T>).
    let field_src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { priority: Int }
workflow w(x: Text) -> Int {
    let t = infer p { input: x instruction: "i" output: T }
    return t.priority
}
"#;
    let p = audit_parse(field_src).unwrap();
    let diags = audit_check(&p);
    assert!(
        diags.iter().all(|d| !d.is_error),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let out = audit_execute(&p, &g, &serde_json::json!({"x": "hello"}), &audit_cfg(true)).unwrap();
    // Mock assigns priority 2 to inputs without urgency keywords.
    assert_eq!(out.value.as_i64(), Some(2));

    // Whole unverified Candidate return stays compatible but warns.
    let warn_src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let t = infer p { input: x instruction: "i" output: T }
    return t
}
"#;
    let p = audit_parse(warn_src).unwrap();
    let diags = audit_check(&p);
    assert!(diags.iter().all(|d| !d.is_error));
    assert!(
        diags.iter().any(|d| d.code == "WARN003"),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
}

#[test]
fn audit_checkpoint_rejects_schema_change_even_with_identical_workflow() {
    let dir = audit_tmp("ckpt-schema");
    let src = |schema: &str| {
        format!(
            r#"
provider p = openai_compatible {{ endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }}
schema T {{ {} }}
workflow w(x: Text) -> T {{
    let t = infer p {{ input: x instruction: "A" output: T }}
    verify t {{ assert count_words(t.a) >= 1 }}
    return t
}}
"#,
            schema
        )
    };
    let input = serde_json::json!({"x": "hello"});
    let cpdir = dir.join("cp");
    let pa = audit_parse(&src("a: Text")).unwrap();
    let ga = audit_lower(&pa, pa.workflow(None).unwrap());
    let mut cfg = audit_cfg(true);
    cfg.checkpoint_dir = Some(cpdir.clone());
    audit_execute(&pa, &ga, &input, &cfg).unwrap();
    let cp = std::fs::read_dir(&cpdir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .unwrap();

    // The lowered graph is identical (node stores only the schema name), but the
    // schema contract changed: resuming would inject a value missing `b`.
    let pb = audit_parse(&src("a: Text b: Text")).unwrap();
    let gb = audit_lower(&pb, pb.workflow(None).unwrap());
    assert_eq!(
        serde_json::to_value(&ga).unwrap(),
        serde_json::to_value(&gb).unwrap(),
        "test precondition: graph unchanged"
    );
    let mut resume = audit_cfg(true);
    resume.resume_from = Some(cp.clone());
    let err = audit_execute(&pb, &gb, &input, &resume)
        .expect_err("schema change must invalidate checkpoint despite identical graph");
    assert!(err.contains("checkpoint"), "{}", err);

    // Legacy checkpoints (pre-audit format without graph binding) are rejected.
    let legacy = dir.join("legacy.json");
    std::fs::write(
        &legacy,
        serde_json::json!({
            "workflow": "w",
            "input_hash": aster_lib::trace::hash_value(&input),
            "completed": {"0": {"a": "stale"}}
        })
        .to_string(),
    )
    .unwrap();
    let mut resume_legacy = audit_cfg(true);
    resume_legacy.resume_from = Some(legacy);
    let err = audit_execute(&pa, &ga, &input, &resume_legacy)
        .expect_err("checkpoint without graph binding must be rejected");
    assert!(err.contains("graph binding"), "{}", err);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit_huge_timeout_is_clamped_and_checker_rejects_it() {
    let src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { timeout: 100000000s }
    let t = infer p { input: x instruction: "i" output: T }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let p = audit_parse(src).unwrap();
    let diags = audit_check(&p);
    assert!(
        diags.iter().any(|d| d.is_error && d.code == "TYPE055"),
        "{:?}",
        diags.iter().map(|d| d.render()).collect::<Vec<_>>()
    );
    // Runtime (unchecked execute) must not panic on Instant overflow.
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let out = audit_execute(&p, &g, &serde_json::json!({"x": "hello"}), &audit_cfg(true)).unwrap();
    assert_eq!(out.value.field("a").unwrap().as_text(), "hello");
}

#[test]
fn audit_daemon_rejects_oversized_request_body() {
    use std::io::{Read, Write};
    use std::process::Command;
    let bin = env!("CARGO_BIN_EXE_aster");
    // The port can be taken between the probe and the daemon bind (the race
    // documented in the bearer-token test): retry with a fresh port and a
    // health probe instead of failing the security suite on an unrelated bind
    // race. The assertion strength is unchanged: an aster daemon must answer
    // 413 to a declared-huge body.
    let mut attempts = 0;
    let (mut child, port) = loop {
        attempts += 1;
        assert!(attempts <= 5, "daemon never became healthy on 5 attempts");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = Command::new(bin)
            .args(["serve", "--port", &port.to_string(), "--mock"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let healthy = (0..100).any(|_| {
            let mut stream = match std::net::TcpStream::connect(("127.0.0.1", port)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .ok();
            if stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
                .is_err()
            {
                return false;
            }
            let _ = stream.flush();
            let mut resp = String::new();
            let _ = stream.read_to_string(&mut resp);
            resp.contains("200")
        });
        if healthy {
            break (child, port);
        }
        let _ = child.kill();
        let _ = child.wait();
    };
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .ok();
    stream
        .write_all(b"POST /run HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999\r\n\r\n")
        .unwrap();
    stream.flush().unwrap();
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let _ = child.kill();
    let _ = child.wait();
    assert!(resp.contains("413"), "expected 413 response, got: {}", resp);
    assert!(resp.contains("too large"), "{}", resp);
}

#[test]
fn audit_input_budget_rejects_before_http_attempt() {
    let server = spawn_counting_http(
        0,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}
        }),
    );
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_input_tokens: 8 }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello world, this prompt is longer than eight tokens"}),
            &audit_cfg(false),
        )
        .expect_err("prompt estimate must be rejected before sending");
        assert!(err.contains("max_input_tokens=8"), "{}", err);
    }
    let (n, _) = server.finish();
    assert_eq!(
        n, 0,
        "no HTTP request may be sent when the prompt estimate cannot be reserved"
    );
}

#[test]
fn audit_parallel_nodes_cannot_overspend_call_budget() {
    let server = spawn_counting_http(
        150,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}
        }),
    );
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_model_calls: 1 max_concurrency: 2 timeout: 20s }
    let t1 = infer local { input: x instruction: "Return a." output: T temperature: 0.0 max_output_tokens: 8 }
    let t2 = infer local { input: x instruction: "Return a too." output: T temperature: 0.0 max_output_tokens: 8 }
    verify t1 { assert length(t1.a) > 0 }
    verify t2 { assert length(t2.a) > 0 }
    return t1
}
"#;
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "node one"}),
            &audit_cfg(false),
        )
        .expect_err("two parallel calls cannot fit max_model_calls=1");
        assert!(err.contains("max_model_calls=1"), "{}", err);
    }
    let (n, _) = server.finish();
    assert_eq!(
        n, 1,
        "exactly one request may be sent; the parallel sibling must be cancelled before sending"
    );
}

#[test]
fn audit_output_cap_is_sent_to_provider() {
    let server = spawn_counting_http(
        0,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}
        }),
    );
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_output_tokens: 7 }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 max_output_tokens: 100 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect("output stays within max_output_tokens=7");
    }
    let (n, bodies) = server.finish();
    assert_eq!(n, 1);
    assert_eq!(
        bodies[0].get("max_tokens").and_then(|v| v.as_i64()),
        Some(7),
        "provider-side max_tokens must be capped by the workflow budget: {:?}",
        bodies[0]
    );
}

#[test]
fn audit_parallel_output_reservation_blocks_sibling_before_dispatch() {
    // Slow stub keeps the first request in flight while the sibling starts.
    // The first attempt atomically reserves the whole 8-token output budget,
    // so the sibling must fail BEFORE sending anything (regression: both
    // siblings previously read the same remaining allowance and both sent
    // requests carrying max_tokens=8 against one 8-token budget).
    let server = spawn_counting_http(
        150,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}
        }),
    );
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_output_tokens: 8 max_concurrency: 2 timeout: 20s }
    let t1 = infer local { input: x instruction: "Return a." output: T temperature: 0.0 max_output_tokens: 8 }
    let t2 = infer local { input: x instruction: "Return a too." output: T temperature: 0.0 max_output_tokens: 8 }
    verify t1 { assert length(t1.a) > 0 }
    verify t2 { assert length(t2.a) > 0 }
    return t1
}
"#;
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "node one"}),
            &audit_cfg(false),
        )
        .expect_err("the 8-token output budget can be reserved by only one parallel attempt");
        assert!(err.contains("max_output_tokens=8"), "{}", err);
    }
    let (n, bodies) = server.finish();
    assert_eq!(
        n, 1,
        "exactly one request may be sent; the sibling must be blocked at reservation"
    );
    let caps: Vec<Option<i64>> = bodies
        .iter()
        .map(|b| b.get("max_tokens").and_then(|v| v.as_i64()))
        .collect();
    assert_eq!(
        caps,
        vec![Some(8)],
        "the single sent request carries the reserved cap"
    );
}

#[test]
fn audit_failed_dispatched_attempt_keeps_output_reservation() {
    // A dispatched request that fails without usage keeps its full output
    // reservation charged: the fallback-chain retry must stop at reservation
    // instead of sending a second request against the same allowance.
    let (port, handle) = spawn_http(vec![(500u16, "grammar failed".to_string())]);
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_output_tokens: 8 timeout: 20s }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 max_output_tokens: 8 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    {
        let _env = RealEnvGuard::new(port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect_err("retry must not reuse the failed attempt's output reservation");
        assert!(err.contains("max_output_tokens=8"), "{}", err);
    }
    handle.join().unwrap(); // exactly one connection was ever made
}

#[test]
fn audit_actual_prompt_tokens_over_budget_fail_after_call() {
    let server = spawn_counting_http(
        0,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 1}
        }),
    );
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_input_tokens: 200 }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect_err("provider-reported prompt usage over the budget must fail");
        assert!(err.contains("max_input_tokens=200 exceeded"), "{}", err);
        assert!(err.contains("used 500"), "{}", err);
    }
    let (n, _) = server.finish();
    assert_eq!(n, 1, "the request is sent, then actual usage is reconciled");
}

#[test]
fn audit_hostile_usage_cannot_wrap_or_refund_tokens() {
    let huge = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_input_tokens: 200 max_output_tokens: 50 }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let server = spawn_counting_http(
        0,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": i64::MAX, "completion_tokens": 1}
        }),
    );
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(huge).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let err = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect_err("absurd prompt usage must fail the budget, not wrap it");
        assert!(err.contains("max_input_tokens=200 exceeded"), "{}", err);
    }
    let (n, _) = server.finish();
    assert_eq!(n, 1);

    let negative = server_workflow_with_budget(100, 10);
    let server = spawn_counting_http(
        0,
        serde_json::json!({
            "choices": [{"message": {"content": "{\"a\":\"ok\"}"}}],
            "usage": {"prompt_tokens": -5, "completion_tokens": -5}
        }),
    );
    {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(&negative).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        let out = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
        .expect("negative usage is clamped, not refunded");
        assert_eq!(out.prompt_tokens, Some(0));
        assert_eq!(out.completion_tokens, Some(0));
    }
    let (n, _) = server.finish();
    assert_eq!(n, 1);
}

fn server_workflow_with_budget(max_in: i64, max_out: i64) -> String {
    format!(
        r#"
provider local = openai_compatible {{ endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }}
schema T {{ a: Text }}
workflow w(x: Text) -> T {{
    budget {{ max_input_tokens: {} max_output_tokens: {} }}
    let t = infer local {{ input: x instruction: "Return a." output: T temperature: 0.0 }}
    verify t {{ assert length(t.a) > 0 }}
    return t
}}
"#,
        max_in, max_out
    )
}

#[test]
fn security_parser_and_checker_survive_mutated_sources() {
    let bases = [
        TICKET,
        r#"workflow w(x: Int) -> Int {
    let y = compute x + 1
    return y
}"#,
        r#"provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
enum E { a b }
schema S { e: E n: Int[0, 10] }
workflow w(x: Text) -> S {
    let s = infer p { input: x instruction: "Return." output: S temperature: 0.0 }
    verify s { assert s.n >= 0 }
    return s
}"#,
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    let alphabet = b"{}()[]<>=:,.!&|+-*/\"' abcdef0123456789\n\t";
    let mut parsed = 0usize;
    for i in 0..300 {
        let base = bases[i % bases.len()];
        let mut s: Vec<char> = base.chars().collect();
        for _ in 0..(1 + next() % 4) {
            if s.is_empty() {
                break;
            }
            let pos = (next() as usize) % s.len();
            match next() % 4 {
                0 => {
                    s.remove(pos);
                }
                1 => {
                    s.insert(pos, alphabet[(next() as usize) % alphabet.len()] as char);
                }
                2 => {
                    s[pos] = alphabet[(next() as usize) % alphabet.len()] as char;
                }
                _ => {
                    let end = (pos + 1 + (next() as usize % 20)).min(s.len());
                    let seg: Vec<char> = s[pos..end].to_vec();
                    s.splice(pos..pos, seg);
                }
            }
        }
        let mutated: String = s.into_iter().collect();
        let outcome = std::panic::catch_unwind(|| {
            if let Ok(p) = parse(&mutated) {
                let _ = check_program(&p);
            }
        });
        assert!(
            outcome.is_ok(),
            "parser/checker panicked on mutation {}: {:?}",
            i,
            mutated
        );
        if parse(&mutated).is_ok() {
            parsed += 1;
        }
    }
    assert!(
        parsed > 0,
        "no mutation parsed; the property test never reached the checker"
    );
}

#[test]
fn security_malformed_provider_responses_fail_cleanly() {
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_model_calls: 4 timeout: 10s }
    let t = infer local { input: x instruction: "Return a." output: T temperature: 0.0 max_output_tokens: 32 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let huge = format!(
        r#"{{"choices":[{{"message":{{"content":"{}"}}}}]}}"#,
        "x".repeat(100_000)
    );
    let cases: Vec<(&str, String)> = vec![
        ("not-json", "not json at all".to_string()),
        ("html", "<html>gateway error</html>".to_string()),
        ("empty-object", "{}".to_string()),
        ("empty-choices", r#"{"choices":[]}"#.to_string()),
        ("missing-message", r#"{"choices":[{}]}"#.to_string()),
        (
            "non-json-content",
            r#"{"choices":[{"message":{"content":"definitely not json"}}]}"#.to_string(),
        ),
        (
            "null-content",
            r#"{"choices":[{"message":{"content":null}}]}"#.to_string(),
        ),
        ("choices-not-array", r#"{"choices":{}}"#.to_string()),
        ("huge-content", huge),
    ];
    for (name, body) in cases {
        let server = spawn_counting_http_raw(0, body);
        let outcome = {
            let _env = RealEnvGuard::new(server.port);
            let p = audit_parse(src).unwrap();
            let g = audit_lower(&p, p.workflow(None).unwrap());
            audit_execute(
                &p,
                &g,
                &serde_json::json!({"x": "hello"}),
                &audit_cfg(false),
            )
        };
        let (requests, _) = server.finish();
        let err = outcome.expect_err(&format!("malformed response '{}' must fail", name));
        assert!(!err.is_empty(), "case '{}' produced an empty error", name);
        assert!(requests >= 1, "case '{}' made no HTTP request", name);
        assert!(
            !err.contains("panicked"),
            "case '{}' surfaced a panic: {}",
            name,
            err
        );
    }

    // Documented leniency: a wrong-typed usage field is treated as missing
    // usage (the prompt estimate stays charged); the valid content succeeds.
    let server = spawn_counting_http_raw(
        0,
        r#"{"choices":[{"message":{"content":"{\"a\":\"ok\"}"}}],"usage":{"prompt_tokens":"lots"}}"#
            .to_string(),
    );
    let outcome = {
        let _env = RealEnvGuard::new(server.port);
        let p = audit_parse(src).unwrap();
        let g = audit_lower(&p, p.workflow(None).unwrap());
        audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": "hello"}),
            &audit_cfg(false),
        )
    };
    let (requests, _) = server.finish();
    let out = outcome.expect("wrong-typed usage metadata must be tolerated");
    assert_eq!(out.value.field("a").unwrap().as_text(), "ok");
    assert_eq!(requests, 1);
    assert_eq!(
        out.prompt_tokens, None,
        "unparseable usage must report None, not a fabricated number"
    );
}

#[test]
fn security_tool_registry_rejects_unregistered_and_unapproved_actions() {
    let unknown = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
workflow w(x: Text) -> Json {
    let a = act unknown_tool { input: x }
    return a
}
"#;
    let p = audit_parse(unknown).unwrap();
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let err = audit_execute(&p, &g, &serde_json::json!({"x": "hi"}), &audit_cfg(true))
        .expect_err("unregistered tools must be refused");
    assert!(err.contains("not a registered tool"), "{}", err);
    assert!(err.contains("Shell execution is disabled"), "{}", err);

    let approval = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
workflow w(x: Text) -> Json {
    let a = act echo { input: x approval: required }
    return a
}
"#;
    let p = audit_parse(approval).unwrap();
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let _env_lock = AUDIT_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::remove_var("ASTER_APPROVE_ACT");
    let err = audit_execute(&p, &g, &serde_json::json!({"x": "hi"}), &audit_cfg(true))
        .expect_err("approval: required must fail closed without ASTER_APPROVE_ACT=1");
    assert!(err.contains("requires human approval"), "{}", err);

    std::env::set_var("ASTER_APPROVE_ACT", "1");
    let out = audit_execute(&p, &g, &serde_json::json!({"x": "hi"}), &audit_cfg(true))
        .expect("approved echo must run");
    std::env::remove_var("ASTER_APPROVE_ACT");
    assert_eq!(out.value.field("echo").unwrap().as_text(), "hi");
}

#[test]
fn security_checkpoint_rejects_truncated_and_tampered_files() {
    let dir = audit_tmp("ckpt-tamper");
    let src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let t = infer p { input: x instruction: "A" output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let p = audit_parse(src).unwrap();
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let input = serde_json::json!({"x": "hello"});
    let write_cfg = AuditCfg {
        checkpoint_dir: Some(dir.clone()),
        ..audit_cfg(true)
    };
    let out = audit_execute(&p, &g, &input, &write_cfg).unwrap();
    let ckpt = out.checkpoint_path.expect("checkpoint path");
    let original = std::fs::read_to_string(&ckpt).unwrap();
    let resume = |path: &std::path::Path| {
        let cfg = AuditCfg {
            resume_from: Some(path.to_path_buf()),
            ..audit_cfg(true)
        };
        audit_execute(&p, &g, &input, &cfg)
    };

    std::fs::write(&ckpt, &original[..original.len() / 2]).unwrap();
    let err = resume(&ckpt).expect_err("truncated checkpoint must be rejected");
    assert!(err.contains("not valid JSON"), "{}", err);

    let mut tampered: serde_json::Value = serde_json::from_str(&original).unwrap();
    tampered["graph_hash"] = serde_json::json!("bogus");
    std::fs::write(&ckpt, tampered.to_string()).unwrap();
    let err = resume(&ckpt).expect_err("graph mismatch must be rejected");
    assert!(err.contains("graph mismatch"), "{}", err);

    let mut tampered: serde_json::Value = serde_json::from_str(&original).unwrap();
    tampered["completed"] = serde_json::json!({"9999": "stale"});
    std::fs::write(&ckpt, tampered.to_string()).unwrap();
    let err = resume(&ckpt).expect_err("unknown completed node must be rejected");
    assert!(err.contains("does not exist in graph"), "{}", err);

    std::fs::write(&ckpt, &original).unwrap();
    let resumed = resume(&ckpt).expect("restored checkpoint must resume");
    assert_eq!(resumed.value.to_json(), out.value.to_json());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn security_concurrent_checkpoint_writes_remain_valid() {
    let dir = audit_tmp("ckpt-concurrent");
    let src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let t = infer p { input: x instruction: "A" output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let p = audit_parse(src).unwrap();
    let g = audit_lower(&p, p.workflow(None).unwrap());
    let outputs: Vec<_> = std::thread::scope(|scope| {
        let dir_ref = &dir;
        let p_ref = &p;
        let g_ref = &g;
        let handles: Vec<_> = (0..8)
            .map(|i| {
                scope.spawn(move || {
                    let cfg = AuditCfg {
                        checkpoint_dir: Some(dir_ref.to_path_buf()),
                        ..audit_cfg(true)
                    };
                    audit_execute(
                        p_ref,
                        g_ref,
                        &serde_json::json!({"x": format!("thread {}", i)}),
                        &cfg,
                    )
                    .expect("concurrent mock run must succeed")
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut paths = std::collections::HashSet::new();
    for out in &outputs {
        let path = out.checkpoint_path.clone().expect("checkpoint path");
        assert!(
            paths.insert(path.clone()),
            "checkpoint paths must be unique"
        );
        let value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(value["format"], serde_json::json!(2));
        assert_eq!(value["workflow"], serde_json::json!("w"));
        assert!(
            value["completed"]
                .as_object()
                .is_some_and(|m| !m.is_empty()),
            "checkpoint must contain completed nodes: {}",
            value
        );
    }
    assert_eq!(paths.len(), 8);
    // Atomic publish: no temp files remain after successful checkpoint writes.
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(
            !name.contains(".tmp-"),
            "leftover atomic-write temp file: {}",
            name
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn security_short_soak_repeats_mock_runs() {
    let src = r#"
provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let t = infer p { input: x instruction: "A" output: T temperature: 0.0 }
    verify t { assert length(t.a) > 0 }
    return t
}
"#;
    let p = audit_parse(src).unwrap();
    let g = audit_lower(&p, p.workflow(None).unwrap());
    for i in 0..100 {
        let out = audit_execute(
            &p,
            &g,
            &serde_json::json!({"x": format!("soak {}", i)}),
            &audit_cfg(true),
        )
        .unwrap_or_else(|e| panic!("soak iteration {} failed: {}", i, e));
        assert_eq!(
            out.model_calls, 1,
            "the mock provider counts one call but makes no HTTP request"
        );
        assert!(
            out.value.field("a").is_some(),
            "soak iteration {} returned an invalid value",
            i
        );
    }
}

#[test]
fn security_daemon_limits_concurrent_connections() {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let bin = env!("CARGO_BIN_EXE_aster");
    let mut child = Command::new(bin)
        .args(["serve", "--port", &port.to_string(), "--mock"])
        .env("ASTER_DAEMON_MAX_CONNECTIONS", "2")
        .env_remove("ASTER_DAEMON_TOKEN")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let health = |port: u16| -> Option<String> {
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
        s.set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .ok()?;
        s.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            .ok()?;
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        Some(resp)
    };
    let mut up = false;
    for _ in 0..100 {
        if health(port).is_some_and(|h| h.contains("200")) {
            up = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    assert!(up, "daemon did not become healthy");

    // Hold both handler slots with stalled partial requests.
    let mut held = Vec::new();
    for _ in 0..2 {
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
        s.flush().unwrap();
        held.push(s);
    }
    // Poll instead of a fixed sleep: under full-suite parallel load the
    // accept loop can take longer than any safe fixed delay to pick up the
    // two stalled connections. Each non-503 probe is a completed /health
    // request that releases its own slot again (harmless); the assertion
    // strength is unchanged — while both slots are held, an extra connection
    // MUST be refused with 503. (A fixed 300ms window raced thread scheduling
    // and flaked under load; the property under test is unaffected.)
    let mut third = String::new();
    let mut got_503 = false;
    for _ in 0..100 {
        third = health(port).unwrap_or_default();
        if third.contains("503") {
            got_503 = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    assert!(
        got_503,
        "third concurrent connection must be refused with 503, got: {}",
        third
    );

    // Releasing held connections frees slots again.
    drop(held);
    let mut recovered = false;
    for _ in 0..60 {
        if health(port).is_some_and(|h| h.contains("200") && !h.contains("503")) {
            recovered = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(
        recovered,
        "daemon must accept connections again after slots free up"
    );
}

#[test]
fn security_daemon_requires_bearer_token_when_configured() {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    fn request(port: u16, raw: &str) -> Option<String> {
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .ok()?;
        stream.write_all(raw.as_bytes()).ok()?;
        stream.flush().ok()?;
        let mut resp = String::new();
        let _ = stream.read_to_string(&mut resp);
        Some(resp)
    }

    let bin = env!("CARGO_BIN_EXE_aster");
    // The port can be taken between the probe and the daemon bind; retry a few
    // times instead of failing the security suite on an unrelated race.
    let mut attempts = 0;
    let (mut child, port) = loop {
        attempts += 1;
        assert!(attempts <= 5, "daemon never became healthy on 5 attempts");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let child = Command::new(bin)
            .args(["serve", "--port", &port.to_string(), "--mock"])
            .env("ASTER_DAEMON_TOKEN", "s3cret-token")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let healthy = (0..100).any(|_| {
            let ok = request(port, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
                .is_some_and(|h| h.contains("200"));
            if !ok {
                std::thread::sleep(std::time::Duration::from_millis(30));
            }
            ok
        });
        if healthy {
            break (child, port);
        }
        let mut child = child;
        let _ = child.kill();
        let _ = child.wait();
    };

    let source = r#"provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
workflow w(x: Text) -> Json {
    let a = act echo { input: x }
    return a
}"#;
    let body = serde_json::json!({"source": source, "input": {"x": "hi"}}).to_string();
    let run = |auth: Option<&str>| {
        let auth_line = auth
            .map(|t| format!("Authorization: Bearer {}\r\n", t))
            .unwrap_or_default();
        request(
            port,
            &format!(
                "POST /run HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\n\r\n{}",
                auth_line,
                body.len(),
                body
            ),
        )
        .unwrap_or_default()
    };
    let missing = run(None);
    let wrong = run(Some("wrong-token"));
    let correct = run(Some("s3cret-token"));
    let _ = child.kill();
    let _ = child.wait();

    assert!(missing.contains("401"), "missing token: {}", missing);
    assert!(missing.contains("unauthorized"), "{}", missing);
    assert!(wrong.contains("401"), "wrong token: {}", wrong);
    assert!(correct.contains("200"), "correct token: {}", correct);
    assert!(correct.contains("\"ok\":true"), "{}", correct);
    assert!(
        !missing.contains("panic") && !wrong.contains("panic"),
        "an unauthenticated request must not reach execution"
    );

    // An empty token is a startup error, never a silent downgrade to open mode.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let status = Command::new(bin)
        .args(["serve", "--port", &port.to_string(), "--mock"])
        .env("ASTER_DAEMON_TOKEN", "")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(
        !status.success(),
        "empty ASTER_DAEMON_TOKEN must fail closed"
    );
}

#[test]
fn checker_warns_when_parallel_output_caps_exceed_budget() {
    // WARN004: concurrent siblings reserve their per-call output cap before
    // dispatch (atomic-reservation security semantics), so a parallel block
    // whose caps sum above max_output_tokens fails loudly at runtime. The
    // checker must surface this class before runtime.
    let src = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_output_tokens: 100 timeout: 20s max_concurrency: 2 }
    parallel {
        let t1 = infer local { input: x instruction: "one" output: T temperature: 0.0 }
        let t2 = infer local { input: x instruction: "two" output: T temperature: 0.0 }
    }
    verify t1 { assert length(t1.a) > 0 }
    return t1
}
"#;
    let p = audit_parse(src).unwrap();
    let codes: Vec<String> = audit_check(&p).iter().map(|d| d.code.clone()).collect();
    assert!(
        codes.contains(&"WARN004".to_string()),
        "expected WARN004 for 2x100 > 100 budget, got {:?}",
        codes
    );

    // With per-infer caps fitting the budget (2x50 <= 100): no WARN004.
    let src_ok =
        src.replace("output: T temperature: 0.0 }", "output: T temperature: 0.0 max_output_tokens: 50 }");
    let p2 = audit_parse(&src_ok).unwrap();
    let codes2: Vec<String> = audit_check(&p2).iter().map(|d| d.code.clone()).collect();
    assert!(
        !codes2.contains(&"WARN004".to_string()),
        "WARN004 must not fire when caps fit the budget: {:?}",
        codes2
    );

    // decide caps count too: 4 decides x 64 = 256 > 100 budget.
    let src_decide = r#"
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
workflow w(x: Text) -> Text {
    budget { max_output_tokens: 100 timeout: 20s max_concurrency: 4 }
    parallel {
        let a = decide local { input: x choices: ["one", "two"] }
        let b = decide local { input: x choices: ["one", "two"] }
    }
    return a
}
"#;
    let p3 = audit_parse(src_decide).unwrap();
    let codes3: Vec<String> = audit_check(&p3).iter().map(|d| d.code.clone()).collect();
    assert!(
        codes3.contains(&"WARN004".to_string()),
        "expected WARN004 for 2x64 decides > 100 budget, got {:?}",
        codes3
    );

    // The shipped parallel examples must be warning-free for this class.
    for f in [
        "examples/ticket.ast",
        "examples/parallel.ast",
        "examples/parallel_decide.ast",
    ] {
        let txt = std::fs::read_to_string(format!(
            "{}/{}",
            env!("CARGO_MANIFEST_DIR"),
            f
        ))
        .unwrap();
        let p4 = audit_parse(&txt).unwrap();
        let codes4: Vec<String> = audit_check(&p4).iter().map(|d| d.code.clone()).collect();
        assert!(
            !codes4.contains(&"WARN004".to_string()),
            "{} must not trigger WARN004: {:?}",
            f,
            codes4
        );
    }
}

#[test]
fn fmt_roundtrip_preserves_backslashes_and_quotes() {
    // Regression: Expr::Text/instruction rendering escaped `"` but not `\`,
    // so `aster fmt` on a literal containing a backslash silently changed its
    // value (the lexer treats `\x` as escape-x: `"a\b"` re-parsed as `"ab"`).
    let src = r#"provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let r = infer local { input: x instruction: "Classify \"quoted\" and \\ backslash." output: T temperature: 0.0 }
    return r
}
"#;
    let p = audit_parse(src).unwrap();
    let fmted = p.format();
    let p2 = audit_parse(&fmted).unwrap();
    let instr = |prog: &aster_lib::ast::Program| -> String {
        for st in &prog.workflows[0].stmts {
            if let aster_lib::ast::StmtKind::InferLet { instruction, .. } = &st.kind {
                return instruction.clone();
            }
        }
        String::new()
    };
    assert!(
        instr(&p).contains('\\'),
        "test premise: the instruction contains a backslash"
    );
    assert_eq!(
        instr(&p),
        instr(&p2),
        "instruction changed across fmt round-trip"
    );
    assert_eq!(
        p.format(),
        p2.format(),
        "fmt must be idempotent once the round-trip is lossless"
    );
}

#[test]
fn parser_strips_leading_bom() {
    // Regression: Windows editors/PowerShell routinely write .ast files with a
    // UTF-8 BOM; it used to lex as Sym("\u{feff}") -> PARSE005 at 1:1.
    let src = std::fs::read_to_string(format!(
        "{}/examples/ticket.ast",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let with_bom = format!("\u{feff}{}", src);
    let p = audit_parse(&with_bom).expect("BOM-prefixed source must parse");
    assert_eq!(p.workflows.len(), 1);
    let p2 = audit_parse(&src).unwrap();
    assert_eq!(p.format(), p2.format(), "BOM must not affect the parsed program");
}

#[test]
fn daemon_stats_endpoint_reports_counters() {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let bin = env!("CARGO_BIN_EXE_aster");
    let mut child = Command::new(bin)
        .args(["serve", "--port", &port.to_string(), "--mock"])
        .env_remove("ASTER_DAEMON_TOKEN")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    fn request(port: u16, raw: &str) -> Option<String> {
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .ok()?;
        stream.write_all(raw.as_bytes()).ok()?;
        stream.flush().ok()?;
        let mut resp = String::new();
        let _ = stream.read_to_string(&mut resp);
        Some(resp)
    }
    let head = |s: String, n: usize| -> String { s.chars().take(n).collect() };
    let mut up = false;
    for _ in 0..100 {
        if request(port, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            .is_some_and(|h| h.contains("200"))
        {
            up = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    assert!(up, "daemon did not become healthy");

    let source = r#"provider p = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { a: Text }
workflow w(x: Text) -> T {
    let r = infer p { input: x instruction: "x" output: T temperature: 0.0 }
    return r
}
"#;
    let body = serde_json::json!({"source": source, "input": {"x": "hi"}, "mock": true}).to_string();
    let post = format!(
        "POST /run HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let r1 = request(port, &post).expect("run 1 response");
    assert!(r1.contains("200"), "run 1: {}", head(r1, 200));
    let r2 = request(port, &post).expect("run 2 response");
    assert!(r2.contains("200"), "run 2: {}", head(r2, 200));
    let stats = request(port, "GET /stats HTTP/1.1\r\nHost: x\r\n\r\n").expect("stats response");
    let _ = child.kill();
    let _ = child.wait();
    assert!(stats.contains("200"), "stats must be 200: {}", head(stats, 200));
    assert!(
        stats.contains("\"requests\":2"),
        "both /run requests must be counted: {}",
        head(stats, 300)
    );
    assert!(
        stats.contains("\"compiled_cache_hits\":1"),
        "the identical second run must hit the compiled-program cache: {}",
        head(stats, 300)
    );
    assert!(stats.contains("\"uptime_secs\""), "uptime must be present");
    assert!(
        stats.contains("\"coalesced_requests\":0"),
        "sequential requests are not coalesced: {}",
        head(stats, 300)
    );
    assert!(stats.contains("\"errors\":0"), "no errors in this run");
}
