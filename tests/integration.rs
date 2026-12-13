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
