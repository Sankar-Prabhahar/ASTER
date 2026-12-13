use anyhow::{anyhow, Context, Result};
use aster_lib::ast::*;
use aster_lib::checker::*;
use aster_lib::jit::*;
use aster_lib::optimizer::*;
use aster_lib::parser::*;
use aster_lib::runtime::*;
use aster_lib::trace::*;
use clap::{Parser as ClapParser, Subcommand};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(ClapParser)]
#[command(
    name = "aster",
    version = "0.5.0",
    about = "ASTER — AI-native typed workflow language, compiler and Cognitive JIT runtime (v0.1)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Scaffold a new ASTER project
    Init { name: String },
    /// Parse + type/effect check a program (no execution)
    Check {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Pretty-print (format) a program in place, or to stdout with --stdout
    Fmt {
        file: PathBuf,
        #[arg(long)]
        stdout: bool,
    },
    /// Execute a workflow
    Run {
        file: PathBuf,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        workflow: Option<String>,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        traces: Option<PathBuf>,
        #[arg(long)]
        specialized: Option<PathBuf>,
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        #[arg(long)]
        resume_from: Option<PathBuf>,
    },
    /// Compile to AIR JSON artifact
    Build {
        file: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        optimize: bool,
    },
    /// Show typed IR graph (JSON)
    Inspect { file: PathBuf },
    /// Show execution plan (DOT/Mermaid + levels)
    Plan {
        file: PathBuf,
        #[arg(long)]
        format: Option<String>,
        #[arg(long)]
        optimize: bool,
        #[arg(long)]
        explain: bool,
    },
    /// Trace inspection
    Trace {
        #[command(subcommand)]
        sub: TraceCmd,
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Cognitive JIT: analyze traces, validate on holdout, emit specialized artifact
    Optimize {
        file: PathBuf,
        #[arg(long)]
        traces: PathBuf,
        #[arg(long)]
        eval: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Benchmark baseline vs optimized (mock by default)
    Bench {
        file: PathBuf,
        #[arg(long, default_value = "10")]
        runs: usize,
        #[arg(long)]
        compare: Option<String>,
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Environment / toolchain diagnostics
    Doctor,
    /// Persistent daemon: eliminates per-run process spawn; caches compiled programs.
    /// HTTP JSON API: GET /health, POST /run {source|file, input, mock?}
    Serve {
        #[arg(long, default_value = "8787")]
        port: u16,
        #[arg(long)]
        mock: bool,
    },
}

#[derive(Subcommand)]
enum TraceCmd {
    List {
        #[arg(long, default_value = "20")]
        limit: usize,
    },
    Show {
        run_id: String,
    },
    /// Export a run as OpenTelemetry (OTLP JSON) spans for external observability tools
    Export {
        run_id: String,
        #[arg(long, default_value = "otel")]
        format: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn parse_json_file(p: &Path) -> Result<serde_json::Value> {
    let s = std::fs::read_to_string(p)?;
    Ok(serde_json::from_str(s.trim_start_matches('\u{feff}'))?)
}

fn load_program(file: &Path) -> Result<Program> {
    let src =
        std::fs::read_to_string(file).with_context(|| format!("cannot read {}", file.display()))?;
    parse(&src).with_context(|| format!("parse failed for {}", file.display()))
}
fn check_or_die(prog: &Program, json: bool) -> Result<()> {
    let diags = check_program(prog);
    for d in &diags {
        if json {
            println!("{}", d.json());
        } else {
            println!("{}", d.render());
        }
    }
    if diags.iter().any(|d| d.is_error) {
        return Err(anyhow!(
            "type/effect checking failed with {} error(s)",
            diags.iter().filter(|d| d.is_error).count()
        ));
    }
    Ok(())
}
fn trace_dir(cli: Option<&Path>) -> PathBuf {
    cli.map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from(".aster/traces"))
}
fn open_store(dir: &Path) -> Result<TraceStore> {
    TraceStore::open(dir).context("open trace store")
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("aster: error: {:#}", e);
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Result<u8> {
    match cli.cmd {
        Cmd::Init { name } => {
            let base = PathBuf::from(&name);
            std::fs::create_dir_all(base.join("examples"))?;
            std::fs::create_dir_all(base.join("fixtures"))?;
            std::fs::create_dir_all(base.join(".aster/traces"))?;
            std::fs::write(base.join("examples/main.ast"), EXAMPLE_HELLO)?;
            std::fs::write(
                base.join("fixtures/ticket.json"),
                "{\"email\": \"My invoice total looks wrong, urgent please help\"}",
            )?;
            std::fs::write(
                base.join("Cargo.toml"),
                "[package]\nname = \"aster-project\"\nversion = \"0.5.0\"\nedition = \"2021\"\n",
            )?;
            println!(
                "Initialized ASTER project '{}' with examples/main.ast",
                name
            );
            println!("Try: aster check examples/main.ast && aster run examples/main.ast --input fixtures/ticket.json");
            Ok(0)
        }
        Cmd::Check { file, json } => {
            let prog = load_program(&file)?;
            let diags = check_program(&prog);
            if json {
                for d in &diags {
                    println!("{}", d.json());
                }
                if diags.iter().any(|d| d.is_error) {
                    return Ok(2);
                }
                println!(
                    "{}",
                    serde_json::json!({"ok": true, "diagnostics": diags.len()})
                );
                return Ok(0);
            }
            for d in &diags {
                println!("{}", d.render());
            }
            if diags.iter().any(|d| d.is_error) {
                println!(
                    "aster check: FAILED ({} error(s))",
                    diags.iter().filter(|d| d.is_error).count()
                );
                return Ok(2);
            }
            println!(
                "aster check: OK ({} workflow(s), {} schema(s), {} provider(s))",
                prog.workflows.len(),
                prog.schemas.len(),
                prog.providers.len()
            );
            Ok(0)
        }
        Cmd::Fmt { file, stdout } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let out = prog.format();
            if stdout {
                print!("{}", out);
            } else {
                std::fs::write(&file, &out)?;
                println!("formatted {}", file.display());
            }
            Ok(0)
        }
        Cmd::Run {
            file,
            input,
            workflow,
            mock,
            traces,
            specialized,
            checkpoint_dir,
            resume_from,
        } => {
            let t_parse = Instant::now();
            let prog = load_program(&file)?;
            let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            let t_check = Instant::now();
            check_or_die(&prog, false)?;
            let check_ms = t_check.elapsed().as_secs_f64() * 1000.0;
            let w = prog
                .workflow(workflow.as_deref())
                .ok_or_else(|| anyhow!("workflow not found"))?;
            let spec: Option<SpecializedWorkflow> = match specialized {
                Some(p) => {
                    let txt = std::fs::read_to_string(&p)?;
                    Some(serde_json::from_str(&txt).context("parse specialized artifact")?)
                }
                None => None,
            };
            let t_lower = Instant::now();
            // Specialized runs execute the artifact's optimized graph (guards still enforced in execute()).
            let graph = match &spec {
                Some(s) if s.graph.is_some() => s.graph.clone().unwrap(),
                _ => aster_lib::ir::lower(&prog, w),
            };
            let lower_ms = t_lower.elapsed().as_secs_f64() * 1000.0;
            let input_json: serde_json::Value = match input {
                Some(p) => parse_json_file(&p)?,
                None => serde_json::json!({"value": ""}),
            };
            let cfg = RuntimeConfig {
                force_mock: mock
                    || !std::env::var("ASTER_USE_REAL_PROVIDER")
                        .map(|v| v == "1")
                        .unwrap_or(false),
                record_content: std::env::var("ASTER_RECORD_CONTENT")
                    .map(|v| v == "1")
                    .unwrap_or(false),
                specialized: spec,
                checkpoint_dir: checkpoint_dir.clone(),
                resume_from: resume_from.clone(),
            };
            let t0 = Instant::now();
            let outcome =
                execute(&prog, &graph, &input_json, &cfg).map_err(|e| anyhow!("{}", e))?;
            let dir = trace_dir(traces.as_deref());
            if let Ok(store) = open_store(&dir) {
                let _ = store.record(&outcome.trace);
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&outcome.value.to_json())?
            );
            println!(
                "--- run {} workflow={} duration={:.1}ms model_calls={} fallback={} ---",
                outcome.trace.run_id,
                w.name,
                t0.elapsed().as_secs_f64() * 1000.0,
                outcome.model_calls,
                outcome.fallback
            );
            if let Some(r) = &outcome.fallback_reason {
                println!("fallback: {}", r);
            }
            if let Some(cp) = &outcome.checkpoint_path {
                println!("checkpoint: {}", cp.display());
            }
            if std::env::var("ASTER_PROFILE")
                .map(|v| v == "1")
                .unwrap_or(false)
            {
                let mut prof = outcome.profile_totals.clone();
                prof.insert("parse_ms".into(), parse_ms);
                prof.insert("check_ms".into(), check_ms);
                prof.insert("lower_ms".into(), lower_ms);
                prof.insert("execute_total_ms".into(), outcome.duration_ms);
                let ser_t = Instant::now();
                let _ = serde_json::to_string(&outcome.value.to_json());
                prof.insert(
                    "serialization_ms".into(),
                    ser_t.elapsed().as_secs_f64() * 1000.0,
                );
                eprintln!(
                    "[profile] {}",
                    serde_json::json!({"stages_ms": prof, "repair_attempts": outcome.repair_attempts, "model_calls": outcome.model_calls, "prompt_tokens": outcome.prompt_tokens, "completion_tokens": outcome.completion_tokens})
                );
            }
            Ok(0)
        }
        Cmd::Build {
            file,
            out,
            optimize,
        } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let w = prog.workflow(None).ok_or_else(|| anyhow!("no workflow"))?;
            let mut graph = aster_lib::ir::lower(&prog, w);
            let mut notes = Vec::new();
            if optimize {
                let (g2, n) = optimize_static(&graph, &prog);
                graph = g2;
                notes = n;
            }
            let artifact = serde_json::json!({"format": "aster-air-v1", "optimized": optimize, "notes": notes, "graph": graph});
            let text = serde_json::to_string_pretty(&artifact)?;
            match out {
                Some(p) => {
                    std::fs::write(&p, &text)?;
                    println!("wrote {} ({} bytes)", p.display(), text.len());
                }
                None => println!("{}", text),
            }
            Ok(0)
        }
        Cmd::Inspect { file } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let w = prog.workflow(None).ok_or_else(|| anyhow!("no workflow"))?;
            let graph = aster_lib::ir::lower(&prog, w);
            println!("{}", serde_json::to_string_pretty(&graph)?);
            Ok(0)
        }
        Cmd::Plan {
            file,
            format,
            optimize,
            explain,
        } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let w = prog.workflow(None).ok_or_else(|| anyhow!("no workflow"))?;
            let mut graph = aster_lib::ir::lower(&prog, w);
            if optimize {
                let (g2, n) = optimize_static(&graph, &prog);
                graph = g2;
                for x in n {
                    println!("// {}", x);
                }
            }
            if explain {
                println!("Explain-plan (effect-aware optimization eligibility):");
                for n in &graph.nodes {
                    let elig = match n.kind {
                        aster_lib::ir::NodeKind::Compute | aster_lib::ir::NodeKind::Constant => {
                            "Pure: fold/CSE/cache/DCE-safe"
                        }
                        aster_lib::ir::NodeKind::Infer => {
                            if n.fallback_provider.is_some() {
                                "Model: repair + cascade route (fallback declared)"
                            } else {
                                "Model: repair; no blind reuse/removal"
                            }
                        }
                        aster_lib::ir::NodeKind::Decide => "Model: bounded choice; no blind reuse",
                        aster_lib::ir::NodeKind::ToolCall => {
                            "Write/Irreversible: approval-gated; checkpointed; never merged/reordered"
                        }
                        aster_lib::ir::NodeKind::Verify => "Contract: executed, never optimized away",
                        _ => "structural",
                    };
                    println!(
                        "  n{} {} effects={:?} deps={:?} :: {}",
                        n.id,
                        n.kind.name(),
                        n.effects,
                        n.deps,
                        elig
                    );
                }
            }
            match format.as_deref() {
                Some("mermaid") => print!("{}", graph.to_mermaid()),
                Some("dot") => print!("{}", graph.to_dot()),
                _ => {
                    print!("{}", graph.to_mermaid());
                    println!("\nLevels (parallel groups):");
                    for (i, lvl) in graph.levels().iter().enumerate() {
                        println!("  L{}: {:?}", i, lvl);
                    }
                    println!(
                        "Effects (workflow): {:?}",
                        workflow_effects(w)
                            .iter()
                            .map(|e| effect_name(*e))
                            .collect::<Vec<_>>()
                    );
                }
            }
            Ok(0)
        }
        Cmd::Trace { sub, db } => {
            let dir = trace_dir(db.as_deref());
            let store = open_store(&dir)?;
            match sub {
                TraceCmd::List { limit } => {
                    let runs = store.list(limit)?;
                    if runs.is_empty() {
                        println!("(no traces yet — run a workflow first: aster run main.ast --input input.json)");
                    }
                    for r in &runs {
                        println!("{} workflow={} success={} duration={:.1}ms model_calls={} tokens={:?}/{:?} fallback={}", r.run_id, r.workflow, r.success, r.duration_ms, r.model_calls, r.prompt_tokens, r.completion_tokens, r.fallback);
                    }
                    Ok(0)
                }
                TraceCmd::Show { run_id } => match store.get(&run_id)? {
                    Some(t) => {
                        println!("{}", t.to_json_pretty());
                        Ok(0)
                    }
                    None => {
                        println!("run '{}' not found (db: {})", run_id, store.db_file());
                        Ok(2)
                    }
                },
                TraceCmd::Export {
                    run_id,
                    format,
                    out,
                } => {
                    if format != "otel" {
                        println!("unsupported export format '{}' (only otel)", format);
                        return Ok(2);
                    }
                    match store.get(&run_id)? {
                        Some(t) => {
                            // OTLP JSON: one span per node. Start offsets are cumulative
                            // durations in node order (traces store durations, not wall clocks).
                            let trace_id =
                                aster_lib::trace::hash_value(&serde_json::json!(t.run_id))[..32]
                                    .to_string();
                            let mut spans = Vec::new();
                            let mut offset_ns: u64 = 0;
                            for n in &t.nodes {
                                let dur_ns = (n.duration_ms * 1_000_000.0) as u64;
                                spans.push(serde_json::json!({
                                    "traceId": trace_id,
                                    "spanId": format!("{:016x}", n.node_id as u64 + 1),
                                    "name": format!("{}.{}", n.kind, n.label),
                                    "kind": 1,
                                    "startTimeUnixNano": offset_ns.to_string(),
                                    "endTimeUnixNano": (offset_ns + dur_ns).to_string(),
                                    "attributes": [
                                        {"key": "aster.workflow", "value": {"stringValue": t.workflow}},
                                        {"key": "aster.node_id", "value": {"intValue": n.node_id.to_string()}},
                                        {"key": "aster.duration_ms", "value": {"doubleValue": n.duration_ms}},
                                        {"key": "aster.prompt_tokens", "value": {"intValue": n.prompt_tokens.unwrap_or(0).to_string()}},
                                        {"key": "aster.completion_tokens", "value": {"intValue": n.completion_tokens.unwrap_or(0).to_string()}},
                                        {"key": "aster.cache_status", "value": {"stringValue": n.cache_status}},
                                        {"key": "aster.cache_hit", "value": {"boolValue": n.cache_hit}},
                                        {"key": "aster.repair_attempts", "value": {"intValue": n.repair_attempts.to_string()}},
                                        {"key": "aster.escalations", "value": {"intValue": n.escalations.to_string()}},
                                        {"key": "aster.ttft_ms", "value": {"doubleValue": n.ttft_ms}},
                                        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": n.prompt_tokens.unwrap_or(0).to_string()}},
                                        {"key": "gen_ai.usage.output_tokens", "value": {"intValue": n.completion_tokens.unwrap_or(0).to_string()}},
                                    ],
                                }));
                                offset_ns += dur_ns;
                            }
                            let doc = serde_json::json!({
                                "resourceSpans": [{
                                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "aster"}}]},
                                    "scopeSpans": [{"scope": {"name": "aster.runtime", "version": "0.5.0"}, "spans": spans}],
                                }],
                            });
                            let text = serde_json::to_string_pretty(&doc)?;
                            match out {
                                Some(p) => {
                                    std::fs::write(&p, &text)?;
                                    println!("wrote {} ({} spans)", p.display(), t.nodes.len());
                                }
                                None => println!("{}", text),
                            }
                            Ok(0)
                        }
                        None => {
                            println!("run '{}' not found (db: {})", run_id, store.db_file());
                            Ok(2)
                        }
                    }
                }
            }
        }
        Cmd::Optimize {
            file,
            traces,
            eval,
            out,
        } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let w = prog.workflow(None).ok_or_else(|| anyhow!("no workflow"))?;
            let graph = aster_lib::ir::lower(&prog, w);
            let all_traces = load_traces_from_dir(&traces);
            let mut spec = analyze_traces(&all_traces, &w.name).map_err(|e| anyhow!("{}", e))?;
            // Embed the statically optimized graph: specialized runs execute the
            // folded/DCE'd IR (under guards), falling back to dynamic execution on mismatch.
            let (opt_graph, _notes) = optimize_static(&graph, &prog);
            spec.graph = Some(opt_graph);
            // Trace compilation: learn deterministic rules replacing model calls where safe.
            match learn_rules(&prog, w, &all_traces) {
                Ok(rules) => {
                    let schema_name = rules
                        .get("schema")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let trained = rules
                        .get("trained_on")
                        .cloned()
                        .unwrap_or(serde_json::json!(0));
                    if let Some(g) = &mut spec.graph {
                        let mut replaced = 0usize;
                        for n in g.nodes.iter_mut() {
                            if n.kind == aster_lib::ir::NodeKind::Infer
                                && n.output_schema.as_deref() == Some(schema_name.as_str())
                            {
                                n.kind = aster_lib::ir::NodeKind::LearnedInfer;
                                n.learned_rules = Some(rules.clone());
                                n.label = format!("{} [trace-compiled]", n.label);
                                replaced += 1;
                            }
                        }
                        println!("trace compilation: replaced {} infer node(s) with learned deterministic rules (trained_on={})", replaced, trained);
                    }
                }
                Err(e) => {
                    println!("trace compilation skipped: {}", e);
                }
            }
            if spec.contains_side_effects {
                println!("WARNING: traces contain act side effects; specialized artifact will refuse blind replay (guards enforce fallback). Human approval required before any side-effect reuse.");
            }
            // Holdout validation
            let mut report = ValidationReport::default();
            if let Some(eval_path) = &eval {
                let lines = std::fs::read_to_string(eval_path)?;
                let mut total = 0usize;
                let mut passed = 0usize;
                let mut base_ok = 0usize;
                let mut base_correct = 0usize;
                let mut fb = 0usize;
                let mut learned_n = 0usize;
                let mut false_det_n = 0usize;
                for line in lines.lines() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let v: serde_json::Value = serde_json::from_str(line)?;
                    let input_json = v.get("input").cloned().unwrap_or(v.clone());
                    let expected = v.get("expected").cloned();
                    total += 1;
                    // baseline
                    let cfg_b = RuntimeConfig {
                        force_mock: true,
                        record_content: false,
                        specialized: None,
                        checkpoint_dir: None,
                        resume_from: None,
                    };
                    let base = execute(&prog, &graph, &input_json, &cfg_b);
                    if let Ok(bo) = &base {
                        base_ok += 1;
                        let bok = match &expected {
                            Some(exp) => {
                                &bo.value.to_json() == exp || subset_match(&bo.value.to_json(), exp)
                            }
                            None => true,
                        };
                        if bok {
                            base_correct += 1;
                        }
                    }
                    // specialized (guarded)
                    let cfg_s = RuntimeConfig {
                        force_mock: true,
                        record_content: false,
                        specialized: Some(spec.clone()),
                        checkpoint_dir: None,
                        resume_from: None,
                    };
                    let got = execute(&prog, &graph, &input_json, &cfg_s);
                    match got {
                        Ok(o) => {
                            if o.fallback {
                                fb += 1;
                            }
                            let ok = match &expected {
                                Some(exp) => {
                                    &o.value.to_json() == exp
                                        || subset_match(&o.value.to_json(), exp)
                                }
                                None => true,
                            };
                            let used_learned =
                                o.trace.nodes.iter().any(|n| {
                                    n.kind == "LearnedInfer" && n.cache_status == "learned"
                                });
                            if used_learned {
                                learned_n += 1;
                                if !ok {
                                    false_det_n += 1;
                                }
                            }
                            if ok {
                                passed += 1;
                            } else {
                                report.notes.push(format!(
                                    "holdout mismatch: got {} expected {}",
                                    o.value.to_json(),
                                    expected.unwrap()
                                ));
                            }
                        }
                        Err(_) => {
                            fb += 1;
                        }
                    }
                }
                report.holdout_total = total;
                report.holdout_passed = passed;
                report.baseline_success_rate = if total > 0 {
                    base_ok as f64 / total as f64
                } else {
                    0.0
                };
                report.baseline_correct_rate = if total > 0 {
                    base_correct as f64 / total as f64
                } else {
                    0.0
                };
                report.false_deterministic_rate = if learned_n > 0 {
                    false_det_n as f64 / learned_n as f64
                } else {
                    0.0
                };
                report.specialized_success_rate = if total > 0 {
                    passed as f64 / total as f64
                } else {
                    0.0
                };
                report.fallback_rate = if total > 0 {
                    fb as f64 / total as f64
                } else {
                    0.0
                };
                if spec.contains_side_effects {
                    report.notes.push(
                        "contains side effects: requires human approval before promotion".into(),
                    );
                }
            } else {
                report.notes.push("no --eval holdout supplied; validation skipped (artifact NOT trusted for side effects)".into());
            }
            spec.validation = report.clone();
            // Pre-set accuracy-loss margin gate (ASTER_JIT_ACCURACY_MARGIN, default 0.05):
            // if the compiled (specialized) path loses more than the margin vs baseline
            // correctness on held-out data, trace compilation is REJECTED (rules reverted).
            let margin: f64 = std::env::var("ASTER_JIT_ACCURACY_MARGIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.05);
            let v = &spec.validation;
            if v.holdout_total > 0 && v.specialized_success_rate < v.baseline_correct_rate - margin
            {
                let msg = format!(
                    "JIT REJECTED by pre-set margin {:.2}: specialized {:.3} vs baseline correct {:.3} on {} holdout cases; learned rules reverted to live inference",
                    margin, v.specialized_success_rate, v.baseline_correct_rate, v.holdout_total
                );
                println!("{}", msg);
                spec.validation.notes.push(msg);
                if let Some(g) = &mut spec.graph {
                    for n in g.nodes.iter_mut() {
                        if n.kind == aster_lib::ir::NodeKind::LearnedInfer {
                            n.kind = aster_lib::ir::NodeKind::Infer;
                            n.learned_rules = None;
                        }
                    }
                }
            }
            let out_path =
                out.unwrap_or_else(|| PathBuf::from(format!(".aster/optimized/{}.json", w.name)));
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&out_path, serde_json::to_string_pretty(&spec)?)?;
            println!(
                "Cognitive JIT: workflow={} traces={}",
                spec.workflow, spec.source_traces
            );
            println!("  stable nodes: {}", spec.stable_nodes.len());
            println!("  varying inputs: {:?}", spec.varying_inputs);
            println!(
                "  holdout: {}/{} passed, specialized_rate={:.2}, fallback_rate={:.2}",
                report.holdout_passed,
                report.holdout_total,
                report.specialized_success_rate,
                report.fallback_rate
            );
            println!("  artifact: {}", out_path.display());
            for n in &report.notes {
                println!("  note: {}", n);
            }
            Ok(0)
        }
        Cmd::Bench {
            file,
            runs,
            compare: _,
            input,
        } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let w = prog.workflow(None).ok_or_else(|| anyhow!("no workflow"))?;
            let graph = aster_lib::ir::lower(&prog, w);
            let (opt_graph, notes) = optimize_static(&graph, &prog);
            let input_json: serde_json::Value = match input {
                Some(p) => parse_json_file(&p)?,
                None => {
                    serde_json::json!({"value": "My invoice is wrong and urgent, please fix my billing account"})
                }
            };
            let real_bench = std::env::var("ASTER_USE_REAL_PROVIDER")
                .map(|v| v == "1")
                .unwrap_or(false);
            let cfg = RuntimeConfig {
                force_mock: !real_bench,
                record_content: false,
                specialized: None,
                checkpoint_dir: None,
                resume_from: None,
            };
            let run_n = |g: &aster_lib::ir::AirGraph, label: &str| -> (Vec<f64>, i64, i64) {
                let mut times = Vec::new();
                let mut calls = 0i64;
                let mut toks = 0i64;
                let mut failures: Vec<String> = Vec::new();
                for _ in 0..runs.max(1) {
                    let t0 = Instant::now();
                    match execute(&prog, g, &input_json, &cfg) {
                        Ok(o) => {
                            calls += o.model_calls;
                            toks += o.completion_tokens.unwrap_or(0);
                        }
                        Err(e) => failures.push(e),
                    }
                    times.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("{}: n={} failures={}/{} avg={:.2}ms p50={:.2}ms p95={:.2}ms model_calls/run={:.1} completion_tokens/run={:.1}", label, times.len(), failures.len(), times.len(), times.iter().sum::<f64>() / times.len() as f64, pct(&times, 50), pct(&times, 95), calls as f64 / times.len() as f64, toks as f64 / times.len() as f64);
                if let Some(first) = failures.first() {
                    println!("{}: first failure: {}", label, first);
                }
                (times, calls, toks)
            };
            let (base_t, _, _) = run_n(&graph, "baseline");
            let (opt_t, _, _) = run_n(&opt_graph, "optimized");
            for n in &notes {
                println!("optimizer: {}", n);
            }
            let base_avg = base_t.iter().sum::<f64>() / base_t.len() as f64;
            let opt_avg = opt_t.iter().sum::<f64>() / opt_t.len() as f64;
            // compile cost measured once
            let t0 = Instant::now();
            let _ = optimize_static(&graph, &prog);
            let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match break_even(compile_ms, base_avg, opt_avg) {
                Some(n) => println!("break-even: ~{:.1} runs (compile={:.2}ms, baseline={:.2}ms, optimized={:.2}ms) — only valid if denominator > 0", n, compile_ms, base_avg, opt_avg),
                None => println!("break-even: not reached (optimized not faster per-run under mock; compile={:.2}ms baseline={:.2}ms optimized={:.2}ms). No speedup claimed.", compile_ms, base_avg, opt_avg),
            }
            if real_bench {
                println!("NOTE: REAL OpenAI-compatible endpoint measured (ASTER_USE_REAL_PROVIDER=1). Baseline vs optimized differ only by static optimizer passes; inference cost identical per call.");
            } else {
                println!("NOTE: mock provider — measures ASTER overhead, not real inference. Use ASTER_USE_REAL_PROVIDER=1 for real endpoint measurements.");
            }
            // machine-readable results
            println!(
                "{}",
                serde_json::json!({"benchmark": w.name, "runs": runs, "baseline_ms": base_avg, "optimized_ms": opt_avg, "compile_ms": compile_ms, "notes": notes})
            );
            Ok(0)
        }
        Cmd::Doctor => {
            println!("ASTER v0.5.0 doctor");
            println!(
                "  rustc: {}",
                std::process::Command::new("rustc")
                    .arg("--version")
                    .output()
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_else(|_| "unknown".into())
            );
            println!("  ASTER_USE_REAL_PROVIDER={}", std::env::var("ASTER_USE_REAL_PROVIDER").unwrap_or("<unset: mock provider> (set =1 to use OpenAI-compatible endpoint from provider decl)".into()));
            println!(
                "  ASTER_BASE_URL={}",
                std::env::var("ASTER_BASE_URL").unwrap_or("<unset>".into())
            );
            println!(
                "  ASTER_MODEL={}",
                std::env::var("ASTER_MODEL").unwrap_or("<unset>".into())
            );
            println!(
                "  ASTER_API_KEY={}",
                if std::env::var("ASTER_API_KEY").is_ok()
                    && !std::env::var("ASTER_API_KEY").unwrap().is_empty()
                {
                    "<set, redacted>"
                } else {
                    "<unset>"
                }
            );
            println!("  cwd traces: .aster/traces");
            // Backend capability probe: discover what the configured endpoint offers
            // (ASTER delegates batching/prefix-cache/grammar to the backend and adapts).
            let probe_base =
                std::env::var("ASTER_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
            let probe_url = format!("{}/v1/models", probe_base.trim_end_matches('/'));
            match ureq::get(&probe_url)
                .timeout(std::time::Duration::from_secs(3))
                .call()
            {
                Ok(resp) => {
                    let txt = resp.into_string().unwrap_or_default();
                    let flavor = if txt.contains(".gguf") {
                        "llama.cpp-style (parallel slots, grammar json_schema; dev-build grammar bug possible)"
                    } else {
                        "OpenAI-compatible (check backend docs for grammar/batching)"
                    };
                    println!(
                        "  backend probe {}: reachable; flavor: {}",
                        probe_url, flavor
                    );
                    println!("  capabilities: grammar_constraints=json_schema, streaming=measured-via-ttft, parallel_slots=backend-dependent, prefix_caching=backend-dependent");
                }
                Err(e) => println!(
                    "  backend probe {}: unreachable ({}) — mock/offline mode unaffected",
                    probe_url, e
                ),
            }
            println!("  ok — offline mock mode works without network.");
            Ok(0)
        }
        Cmd::Serve { port, mock } => serve(port, mock),
    }
}

// ---- Persistent daemon (aster serve) ----
// Eliminates per-run process spawn (~50 ms measured) and caches compiled
// programs (parse+check+lower) keyed by source hash across requests.
type ProgramCache = Arc<Mutex<HashMap<String, (Program, aster_lib::ir::AirGraph)>>>;

struct SemanticEntry {
    tokens: std::collections::BTreeSet<String>,
    result: serde_json::Value,
}
struct DaemonState {
    cache: ProgramCache,
    store: Arc<TraceStore>,
    flights: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    semantic: Arc<Mutex<HashMap<String, Vec<SemanticEntry>>>>,
}

fn serve(port: u16, mock_default: bool) -> Result<u8> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let state = Arc::new(DaemonState {
        cache: Arc::new(Mutex::new(HashMap::new())),
        store: Arc::new(open_store(&PathBuf::from(".aster/traces"))?),
        flights: Arc::new(Mutex::new(HashMap::new())),
        semantic: Arc::new(Mutex::new(HashMap::new())),
    });
    println!(
        "aster daemon listening on http://127.0.0.1:{} (mock_default={})",
        port, mock_default
    );
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let state = state.clone();
                std::thread::spawn(move || {
                    let _ = handle_conn(s, state, mock_default);
                });
            }
            Err(_) => continue,
        }
    }
    Ok(0)
}

fn respond(stream: &mut TcpStream, status: u16, body: &serde_json::Value) -> std::io::Result<()> {
    let text = body.to_string();
    let reason = if status == 200 { "OK" } else { "Bad Request" };
    write!(stream, "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", status, reason, text.len(), text)
}

fn collect_input_tokens(v: &serde_json::Value, out: &mut std::collections::BTreeSet<String>) {
    match v {
        serde_json::Value::String(s) => out.extend(aster_lib::runtime::tokenize_words(s)),
        serde_json::Value::Array(a) => {
            for x in a {
                collect_input_tokens(x, out);
            }
        }
        serde_json::Value::Object(o) => {
            for x in o.values() {
                collect_input_tokens(x, out);
            }
        }
        _ => {}
    }
}

fn process_run(
    req: &serde_json::Value,
    state: &Arc<DaemonState>,
    mock_default: bool,
) -> (u16, serde_json::Value) {
    let t_all = Instant::now();
    let source: String = match req.get("source").and_then(|v| v.as_str()) {
        Some(s) => s.to_string(),
        None => match req.get("file").and_then(|v| v.as_str()) {
            Some(f) => match std::fs::read_to_string(f) {
                Ok(s) => s,
                Err(e) => {
                    return (
                        400,
                        serde_json::json!({"ok": false, "error": format!("cannot read file: {}", e)}),
                    )
                }
            },
            None => {
                return (
                    400,
                    serde_json::json!({"ok": false, "error": "missing source or file"}),
                )
            }
        },
    };
    let wf_name: Option<String> = req
        .get("workflow")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let key = aster_lib::trace::hash_value(&serde_json::json!(source))
        + "@"
        + wf_name.as_deref().unwrap_or("");
    let (prog, graph, cache_hit, compile_ms) = {
        let guard = state.cache.lock().unwrap();
        if let Some(hit) = guard.get(&key) {
            (hit.0.clone(), hit.1.clone(), true, 0.0)
        } else {
            drop(guard);
            let t_c = Instant::now();
            let prog = match parse(&source) {
                Ok(p) => p,
                Err(e) => {
                    return (
                        400,
                        serde_json::json!({"ok": false, "stage": "parse", "error": format!("{}", e)}),
                    )
                }
            };
            let diags = check_program(&prog);
            if diags.iter().any(|d| d.is_error) {
                return (
                    400,
                    serde_json::json!({"ok": false, "stage": "check", "diagnostics": diags.iter().map(|d| d.json()).collect::<Vec<_>>()}),
                );
            }
            let w = match prog.workflow(wf_name.as_deref()) {
                Some(w) => w.clone(),
                None => {
                    return (
                        400,
                        serde_json::json!({"ok": false, "stage": "lower", "error": "workflow not found"}),
                    )
                }
            };
            let graph = aster_lib::ir::lower(&prog, &w);
            let cms = t_c.elapsed().as_secs_f64() * 1000.0;
            state
                .cache
                .lock()
                .unwrap()
                .insert(key.clone(), (prog.clone(), graph.clone()));
            (prog, graph, false, cms)
        }
    };
    let input_json: serde_json::Value = req
        .get("input")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({"value": ""}));
    // Verified semantic cache (opt-in): lexical similarity + schema validation of the
    // cached result before reuse. Similarity alone never suffices.
    let semantic_enabled = std::env::var("ASTER_SEMANTIC_CACHE")
        .map(|v| v == "1")
        .unwrap_or(false);
    let mut in_tokens = std::collections::BTreeSet::new();
    if semantic_enabled {
        collect_input_tokens(&input_json, &mut in_tokens);
        let threshold: f64 = std::env::var("ASTER_SEMANTIC_THRESHOLD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.85);
        let ret_schema = prog
            .workflow(wf_name.as_deref())
            .and_then(|w| prog.schema(w.ret.base()))
            .cloned();
        let hit = {
            let map = state.semantic.lock().unwrap();
            map.get(&key).and_then(|entries| {
                let mut best: Option<(f64, serde_json::Value)> = None;
                for e in entries {
                    let inter = e.tokens.intersection(&in_tokens).count() as f64;
                    let union = e.tokens.union(&in_tokens).count() as f64;
                    let sim = if union == 0.0 { 0.0 } else { inter / union };
                    if sim >= threshold && best.as_ref().map(|(bs, _)| sim > *bs).unwrap_or(true) {
                        best = Some((sim, e.result.clone()));
                    }
                }
                best
            })
        };
        if let Some((sim, result)) = hit {
            let valid = match &ret_schema {
                Some(sc) => aster_lib::provider::validate_against_schema(
                    &aster_lib::value::Value::from_json(&result),
                    sc,
                    &prog.enum_map(),
                )
                .is_ok(),
                None => result.is_object(),
            };
            if valid {
                return (
                    200,
                    serde_json::json!({"ok": true, "result": result, "cache_hit_kind": "semantic", "similarity": sim, "cache_hit": true}),
                );
            }
        }
    }
    let mock_req = req
        .get("mock")
        .and_then(|v| v.as_bool())
        .unwrap_or(mock_default);
    let spec: Option<SpecializedWorkflow> = req
        .get("specialized_path")
        .and_then(|v| v.as_str())
        .and_then(|p| {
            std::fs::read_to_string(p)
                .ok()
                .and_then(|t| serde_json::from_str::<SpecializedWorkflow>(&t).ok())
        });
    let exec_graph = match &spec {
        Some(s) if s.graph.is_some() => s.graph.clone().unwrap(),
        _ => graph.clone(),
    };
    let cfg = RuntimeConfig {
        force_mock: mock_req,
        record_content: std::env::var("ASTER_RECORD_CONTENT")
            .map(|v| v == "1")
            .unwrap_or(false),
        specialized: spec,
        checkpoint_dir: None,
        resume_from: None,
    };
    match execute(&prog, &exec_graph, &input_json, &cfg) {
        Ok(outcome) => {
            let _ = state.store.record(&outcome.trace);
            if semantic_enabled {
                let result_json = outcome.value.to_json();
                state
                    .semantic
                    .lock()
                    .unwrap()
                    .entry(key.clone())
                    .or_default()
                    .push(SemanticEntry {
                        tokens: in_tokens,
                        result: result_json,
                    });
            }
            let mut timings = outcome.profile_totals.clone();
            timings.insert("compile_ms".into(), compile_ms);
            timings.insert("total_ms".into(), t_all.elapsed().as_secs_f64() * 1000.0);
            (
                200,
                serde_json::json!({
                    "ok": true,
                    "result": outcome.value.to_json(),
                    "run_id": outcome.trace.run_id,
                    "cache_hit": cache_hit,
                    "cache_hit_kind": if cache_hit { "compiled" } else { "none" },
                    "fallback": outcome.fallback,
                    "fallback_reason": outcome.fallback_reason,
                    "model_calls": outcome.model_calls,
                    "prompt_tokens": outcome.prompt_tokens,
                    "completion_tokens": outcome.completion_tokens,
                    "repair_attempts": outcome.repair_attempts,
                    "timings_ms": timings,
                }),
            )
        }
        Err(e) => (
            400,
            serde_json::json!({"ok": false, "stage": "execute", "error": e, "cache_hit": cache_hit}),
        ),
    }
}

fn handle_conn(
    mut stream: TcpStream,
    state: Arc<DaemonState>,
    mock_default: bool,
) -> std::io::Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break Some(pos + 4);
        }
        if buf.len() > 1_000_000 {
            break None;
        }
    };
    let header_end = match header_end {
        Some(p) => p,
        None => {
            return respond(
                &mut stream,
                400,
                &serde_json::json!({"ok": false, "error": "bad request"}),
            )
        }
    };
    let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = headers.lines();
    let first = lines.next().unwrap_or("");
    let mut method = "";
    let mut path = "";
    for tok in first.split_whitespace() {
        if method.is_empty() {
            method = tok;
        } else if path.is_empty() {
            path = tok;
        }
    }
    let content_length: usize = headers
        .lines()
        .find_map(|l| {
            let lower = l.to_lowercase();
            lower
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_length {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body_bytes = &buf[header_end..(header_end + content_length).min(buf.len())];
    if method == "GET" && path == "/health" {
        return respond(
            &mut stream,
            200,
            &serde_json::json!({"ok": true, "version": "0.5.0", "service": "aster-daemon"}),
        );
    }
    if method != "POST" || path != "/run" {
        return respond(
            &mut stream,
            400,
            &serde_json::json!({"ok": false, "error": "use POST /run or GET /health"}),
        );
    }
    let req: serde_json::Value = match serde_json::from_slice(body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return respond(
                &mut stream,
                400,
                &serde_json::json!({"ok": false, "error": format!("invalid JSON body: {}", e)}),
            )
        }
    };
    // Single-flight coalescing: identical concurrent requests share one execution.
    // Followers block on the flight lock, then hit the exact inference cache.
    let flight_key = aster_lib::trace::hash_value(&req);
    let flight_arc = {
        let mut map = state.flights.lock().unwrap();
        map.entry(flight_key.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    };
    let _flight_guard = flight_arc.lock().unwrap();
    let (status, body) = process_run(&req, &state, mock_default);
    drop(_flight_guard);
    state.flights.lock().unwrap().remove(&flight_key);
    respond(&mut stream, status, &body)
}

fn pct(sorted: &[f64], p: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p as f64 / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[idx.saturating_sub(1).min(sorted.len() - 1)]
}
fn subset_match(got: &serde_json::Value, exp: &serde_json::Value) -> bool {
    match (got, exp) {
        (serde_json::Value::Object(g), serde_json::Value::Object(e)) => e
            .iter()
            .all(|(k, v)| g.get(k).map(|gv| gv == v).unwrap_or(false)),
        _ => got == exp,
    }
}

const EXAMPLE_HELLO: &str = r#"provider local = openai_compatible {
    endpoint: env("ASTER_BASE_URL")
    model: env("ASTER_MODEL")
    api_key: env_optional("ASTER_API_KEY")
}

schema Ticket {
    category: Text
    priority: Int
    summary: Text
}

workflow classify_ticket(email: Text) -> Ticket {
    budget {
        max_output_tokens: 512
        timeout: 20s
    }
    let normalized = compute trim(email)
    let ticket = infer local {
        input: normalized
        instruction: "Classify this support email."
        output: Ticket
        temperature: 0.0
    }
    verify ticket {
        assert ticket.priority >= 1
        assert ticket.priority <= 5
    }
    return ticket
}
"#;
