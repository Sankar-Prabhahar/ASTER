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
    version = env!("CARGO_PKG_VERSION"),
    about = "ASTER — AI-native typed workflow language, compiler and Cognitive JIT runtime"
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
        calibration: Option<PathBuf>,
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
    /// HTTP JSON API: GET /health, GET /stats, POST /run {source|file, input, mock?}
    /// HTTP daemon (binds 127.0.0.1; set ASTER_DAEMON_TOKEN to require Bearer auth on /run)
    Serve {
        #[arg(long, default_value = "8787")]
        port: u16,
        #[arg(long)]
        mock: bool,
    },
    /// Language Server (LSP over stdio): diagnostics, formatting, hover, completion, symbols
    Lsp,
    /// Evaluate a workflow over a JSONL dataset (accuracy, validity, latency, tokens, JIT coverage)
    Eval {
        file: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        workflow: Option<String>,
        /// Field in dataset rows to pass as workflow input (defaults to workflow parameter name)
        #[arg(long)]
        input_field: Option<String>,
        /// Field in dataset rows holding the expected label (default: "label")
        #[arg(long)]
        label_field: Option<String>,
        /// Optional specialized artifact to execute (guards + fallback still apply)
        #[arg(long)]
        specialized: Option<PathBuf>,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        limit: Option<usize>,
        /// Write full JSON results (summary + per-row outcomes) to this path
        #[arg(long)]
        out: Option<PathBuf>,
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
                format!(
                    "[package]\nname = \"aster-project\"\nversion = \"{}\"\nedition = \"2021\"\n",
                    aster_lib::VERSION
                ),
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
            // Always lower the dynamic graph: execute() selects the specialized
            // artifact's compiled graph only when all guards hold, and actually
            // executes this dynamic graph on guard failure (true fallback).
            let graph = aster_lib::ir::lower(&prog, w);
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
            // Trace loss must be visible: JIT learning silently starves when
            // traces fail to record (the old code swallowed both errors).
            match open_store(&dir).and_then(|store| store.record(&outcome.trace)) {
                Ok(()) => {}
                Err(e) => eprintln!(
                    "warning: trace NOT recorded ({}): {} — `optimize`/JIT will not see this run",
                    dir.display(),
                    e
                ),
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
                                    "scopeSpans": [{"scope": {"name": "aster.runtime", "version": aster_lib::VERSION}, "spans": spans}],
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
            calibration,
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
                Ok(mut rules) => {
                    // Risk-controlled certification: tune tau on validation (--eval),
                    // certify error bound on calibration (--calibration) BEFORE embedding.
                    // Uncertified rules are never embedded — live inference is kept.
                    if std::env::var("ASTER_JIT_DEBUG_RULES")
                        .map(|v| v == "1")
                        .unwrap_or(false)
                    {
                        println!(
                            "DEBUG rules: {}",
                            serde_json::to_string(&rules).unwrap_or_default()
                        );
                    }
                    let risk_target: f64 = std::env::var("ASTER_JIT_RISK_TARGET")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.05);
                    let mut certified = false;
                    match (&eval, &calibration) {
                        (Some(eval_path), Some(cal_path)) => {
                            let load_pairs = |path: &PathBuf, is_eval: bool| -> Vec<(String, String)> {
                                let mut out = Vec::new();
                                if let Ok(txt) = std::fs::read_to_string(path) {
                                    for line in txt.lines() {
                                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                                            let (text, truth) = if is_eval {
                                                let t = v.get("input").and_then(|i| i.get("email")).and_then(|x| x.as_str()).unwrap_or("").to_string();
                                                let l = v.get("expected").and_then(|e| e.get("category")).and_then(|x| x.as_str()).unwrap_or("").to_string();
                                                (t, l)
                                            } else {
                                                let t = v.get("email").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                                let l = v.get("label").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                                (t, l)
                                            };
                                            if !text.is_empty() && !truth.is_empty() {
                                                out.push((text, truth));
                                            }
                                        }
                                    }
                                }
                                out
                            };
                            let val_pairs = load_pairs(eval_path, true);
                            let calib_pairs = load_pairs(cal_path, false);
                            match certify_rules(&mut rules, &val_pairs, &calib_pairs, risk_target) {
                                Ok(msg) => {
                                    println!("trace compilation certification: {}", msg);
                                    certified = true;
                                }
                                Err(e) => println!("trace compilation REFUSED (risk certification): {}", e),
                            }
                        }
                        _ => println!("trace compilation: no --calibration/--eval supplied — rules uncertified, keeping live inference (supply both for risk-controlled certification)"),
                    }
                    let schema_name = rules
                        .get("schema")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let trained = rules
                        .get("trained_on")
                        .cloned()
                        .unwrap_or(serde_json::json!(0));
                    if certified {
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
                // Validate on the same backend as real runs when configured; a mock
                // provider here would make correctness/margin gates meaningless.
                let val_mock = !std::env::var("ASTER_USE_REAL_PROVIDER")
                    .map(|v| v == "1")
                    .unwrap_or(false);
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
                        force_mock: val_mock,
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
                        force_mock: val_mock,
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
            // Interleaved measurement: arms run as adjacent pairs per iteration
            // and the order alternates. A sequential baseline-then-optimized
            // layout biases the comparison — the first arm pays cold-start costs
            // (page cache, governor warm-up, pure-cache fill) and hands the
            // second arm a warmed process. Pairing cancels drift; alternating
            // the order cancels first-mover advantage. No arm gets a warmer
            // process than the other.
            let n_runs = runs.max(1);
            let mut base_t: Vec<f64> = Vec::new();
            let mut opt_t: Vec<f64> = Vec::new();
            let mut base_calls = 0i64;
            let mut opt_calls = 0i64;
            let mut base_toks = 0i64;
            let mut opt_toks = 0i64;
            let mut base_fail: Vec<String> = Vec::new();
            let mut opt_fail: Vec<String> = Vec::new();
            for i in 0..n_runs {
                let first_is_base = i % 2 == 0;
                for slot in 0..2 {
                    let is_base = if first_is_base { slot == 0 } else { slot == 1 };
                    let g = if is_base { &graph } else { &opt_graph };
                    let t0 = Instant::now();
                    let r = execute(&prog, g, &input_json, &cfg);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    match r {
                        Ok(o) => {
                            if is_base {
                                base_calls += o.model_calls;
                                base_toks += o.completion_tokens.unwrap_or(0);
                            } else {
                                opt_calls += o.model_calls;
                                opt_toks += o.completion_tokens.unwrap_or(0);
                            }
                        }
                        Err(e) => {
                            if is_base {
                                base_fail.push(e)
                            } else {
                                opt_fail.push(e)
                            }
                        }
                    }
                    if is_base {
                        base_t.push(ms)
                    } else {
                        opt_t.push(ms)
                    }
                }
            }
            let report = |label: &str,
                          mut times: Vec<f64>,
                          calls: i64,
                          toks: i64,
                          failures: &[String]| -> Vec<f64> {
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("{}: n={} failures={}/{} avg={:.2}ms p50={:.2}ms p95={:.2}ms model_calls/run={:.1} completion_tokens/run={:.1}", label, times.len(), failures.len(), times.len(), times.iter().sum::<f64>() / times.len() as f64, pct(&times, 50), pct(&times, 95), calls as f64 / times.len() as f64, toks as f64 / times.len() as f64);
                if let Some(first) = failures.first() {
                    println!("{}: first failure: {}", label, first);
                }
                times
            };
            println!("method: arms interleaved per run, order alternating (cancels cold-start and first-mover cache bias)");
            let base_t = report("baseline", base_t, base_calls, base_toks, &base_fail);
            let opt_t = report("optimized", opt_t, opt_calls, opt_toks, &opt_fail);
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
            println!("ASTER v{} doctor", aster_lib::VERSION);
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
        Cmd::Eval {
            file,
            dataset,
            workflow,
            input_field,
            label_field,
            specialized,
            mock,
            limit,
            out,
        } => cmd_eval(
            &file,
            &dataset,
            workflow.as_deref(),
            input_field.as_deref(),
            label_field.as_deref(),
            specialized.as_deref(),
            mock,
            limit,
            out.as_deref(),
        ),
        Cmd::Lsp => cmd_lsp(),
    }
}

// ---- Dataset evaluation (`aster eval`) ----
#[allow(clippy::too_many_arguments)]
fn cmd_eval(
    file: &Path,
    dataset: &Path,
    workflow: Option<&str>,
    input_field: Option<&str>,
    label_field: Option<&str>,
    specialized: Option<&Path>,
    mock: bool,
    limit: Option<usize>,
    out: Option<&Path>,
) -> Result<u8> {
    let prog = load_program(file)?;
    check_or_die(&prog, false)?;
    let w = prog
        .workflow(workflow)
        .ok_or_else(|| anyhow!("workflow not found"))?
        .clone();
    let graph = aster_lib::ir::lower(&prog, &w);
    let spec: Option<SpecializedWorkflow> = match specialized {
        Some(p) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        None => None,
    };
    let force_mock = mock
        || !std::env::var("ASTER_USE_REAL_PROVIDER")
            .map(|v| v == "1")
            .unwrap_or(false);
    let param_name = w
        .param
        .as_ref()
        .map(|(n, _)| n.clone())
        .unwrap_or_else(|| "value".into());
    let label_key = label_field.unwrap_or("label");
    let ret_schema = prog.schema(w.ret.base()).cloned();
    let enum_field: Option<String> = ret_schema.as_ref().and_then(|sc| {
        sc.fields
            .iter()
            .find(|f| prog.enum_decl(f.ty.base()).is_some())
            .map(|f| f.name.clone())
    });
    // Prediction field: enum field if present, otherwise a conventional label-like
    // Text field, otherwise a field matching the dataset's label column name.
    // Without this, object-shaped results are never compared and accuracy is 0.
    let pred_field: Option<String> = enum_field.clone().or_else(|| {
        let sc = ret_schema.as_ref()?;
        let conventional = [
            "category",
            "label",
            "class",
            "sentiment",
            "intent",
            "route",
            "decision",
            "answer",
        ];
        conventional
            .iter()
            .find_map(|name| {
                sc.fields
                    .iter()
                    .find(|f| f.name == *name && f.ty.base() == "Text")
                    .map(|f| f.name.clone())
            })
            .or_else(|| {
                sc.fields
                    .iter()
                    .find(|f| f.name == label_key && f.ty.base() == "Text")
                    .map(|f| f.name.clone())
            })
    });
    let txt = std::fs::read_to_string(dataset)
        .with_context(|| format!("cannot read dataset {}", dataset.display()))?;
    // Enum domains are fixed for the whole eval: build once, not per row.
    let prog_enums = prog.enum_map();
    let mut rows_out: Vec<serde_json::Value> = Vec::new();
    let mut errors = 0usize;
    let mut valid = 0usize;
    let mut labeled = 0usize;
    let mut correct = 0usize;
    let mut learned_n = 0usize;
    let mut false_det_n = 0usize;
    let mut fallback_n = 0usize;
    let mut model_calls = 0i64;
    let mut prompt_tokens = 0i64;
    let mut completion_tokens = 0i64;
    let mut times: Vec<f64> = Vec::new();
    for line in txt.lines() {
        if let Some(l) = limit {
            if rows_out.len() >= l {
                break;
            }
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(line)?;
        let input_json = if let Some(f) = input_field {
            let mut m = serde_json::Map::new();
            m.insert(
                param_name.clone(),
                row.get(f).cloned().unwrap_or(serde_json::Value::Null),
            );
            serde_json::Value::Object(m)
        } else if let Some(v) = row.get("input") {
            v.clone()
        } else if let Some(v) = row.get(&param_name) {
            let mut m = serde_json::Map::new();
            m.insert(param_name.clone(), v.clone());
            serde_json::Value::Object(m)
        } else if let Some(v) = row.get("value") {
            serde_json::json!({"value": v.clone()})
        } else {
            row.clone()
        };
        // Expected label: top-level column, or nested under "expected"
        // (the fixture format: {"input": {...}, "expected": {"category": ...}}).
        let expected_label = row
            .get(label_key)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| {
                row.get("expected").and_then(|e| {
                    let pick = pred_field
                        .as_ref()
                        .and_then(|f| e.get(f))
                        .or_else(|| e.get(label_key))
                        .or_else(|| {
                            if e.as_object().map(|o| o.len() == 1).unwrap_or(false) {
                                e.as_object().and_then(|o| o.values().next())
                            } else {
                                None
                            }
                        });
                    pick.and_then(|v| v.as_str()).map(|s| s.to_string())
                })
            })
            .or_else(|| {
                // bare string expected value
                row.get("expected")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            });
        let cfg = RuntimeConfig {
            force_mock,
            record_content: false,
            specialized: spec.clone(),
            checkpoint_dir: None,
            resume_from: None,
        };
        let t0 = Instant::now();
        let res = execute(&prog, &graph, &input_json, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        times.push(ms);
        match res {
            Ok(o) => {
                let result_json = o.value.to_json();
                let is_valid = match &ret_schema {
                    Some(sc) => aster_lib::provider::validate_against_schema(
                        &aster_lib::value::Value::from_json(&result_json),
                        sc,
                        &prog_enums,
                    )
                    .is_ok(),
                    None => true,
                };
                if is_valid {
                    valid += 1;
                }
                if o.fallback {
                    fallback_n += 1;
                }
                model_calls += o.model_calls;
                prompt_tokens = prompt_tokens.saturating_add(o.prompt_tokens.unwrap_or(0));
                completion_tokens += o.completion_tokens.unwrap_or(0);
                let learned = o
                    .trace
                    .nodes
                    .iter()
                    .any(|n| n.kind == "LearnedInfer" && n.cache_status == "learned");
                if learned {
                    learned_n += 1;
                }
                let predicted = match &pred_field {
                    Some(f) => result_json
                        .get(f)
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    None => result_json.as_str().map(|s| s.to_string()),
                };
                let is_correct = expected_label
                    .as_ref()
                    .map(|l| predicted.as_deref() == Some(l.as_str()));
                if expected_label.is_some() {
                    labeled += 1;
                    if is_correct == Some(true) {
                        correct += 1;
                    }
                    if learned && is_correct != Some(true) {
                        false_det_n += 1;
                    }
                }
                rows_out.push(serde_json::json!({
                    "ok": true, "result": result_json, "valid": is_valid,
                    "expected": expected_label, "correct": is_correct,
                    "learned": learned, "fallback": o.fallback, "duration_ms": ms,
                    "model_calls": o.model_calls, "prompt_tokens": o.prompt_tokens,
                    "completion_tokens": o.completion_tokens,
                }));
            }
            Err(e) => {
                errors += 1;
                if expected_label.is_some() {
                    labeled += 1;
                }
                rows_out.push(serde_json::json!({
                    "ok": false, "error": e, "valid": false,
                    "expected": expected_label, "correct": if expected_label.is_some() { Some(false) } else { None },
                    "duration_ms": ms,
                }));
            }
        }
    }
    let n = rows_out.len();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let summary = serde_json::json!({
        "workflow": w.name,
        "dataset": dataset.display().to_string(),
        "n": n,
        "ok": n - errors,
        "errors": errors,
        "valid": valid,
        "labeled": labeled,
        "correct": correct,
        "accuracy": if labeled > 0 { Some(correct as f64 / labeled as f64) } else { None },
        "deterministic_coverage": learned_n,
        "false_deterministic": false_det_n,
        "fallback_rate": if n > 0 { fallback_n as f64 / n as f64 } else { 0.0 },
        "model_calls": model_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "median_ms": pct(&times, 50),
        "p95_ms": pct(&times, 95),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    if let Some(p) = out {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let doc = serde_json::json!({"summary": summary, "rows": rows_out});
        std::fs::write(p, serde_json::to_string_pretty(&doc)?)?;
    }
    Ok(if n > 0 && errors == n { 1 } else { 0 })
}

// ---- Language Server (`aster lsp`, JSON-RPC 2.0 over stdio) ----
struct LspDoc {
    text: String,
}
fn lsp_read_message<R: std::io::BufRead>(r: &mut R) -> std::io::Result<Option<serde_json::Value>> {
    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = r.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some(v) = t.strip_prefix("Content-Length:") {
            content_len = v.trim().parse::<usize>().ok();
        }
    }
    let len = match content_len {
        Some(l) => l,
        None => return Ok(None),
    };
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    serde_json::from_slice::<serde_json::Value>(&buf)
        .map(Some)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}
fn lsp_write_message<W: Write>(w: &mut W, msg: &serde_json::Value) -> std::io::Result<()> {
    let body = msg.to_string();
    write!(w, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    w.flush()
}
fn lsp_diagnostics_for(src: &str) -> (Vec<serde_json::Value>, Option<Program>) {
    let mut out = Vec::new();
    match parse(src) {
        Err(e) => {
            let msg = format!("{:#}", e);
            // parse errors are formatted as "CODE:line:col: message"
            let mut line = 1usize;
            let mut col = 1usize;
            let parts: Vec<&str> = msg.splitn(4, ':').collect();
            if parts.len() >= 3 {
                if let (Ok(l), Ok(c)) = (
                    parts[1].trim().parse::<usize>(),
                    parts[2].trim().parse::<usize>(),
                ) {
                    line = l.max(1);
                    col = c.max(1);
                }
            }
            out.push(serde_json::json!({
                "range": {"start": {"line": line - 1, "character": col - 1}, "end": {"line": line - 1, "character": col + 40}},
                "severity": 1, "source": "aster", "code": parts.first().copied().unwrap_or("PARSE"), "message": msg,
            }));
            (out, None)
        }
        Ok(prog) => {
            for d in check_program(&prog) {
                out.push(serde_json::json!({
                    "range": {"start": {"line": d.line.saturating_sub(1), "character": d.col.saturating_sub(1)}, "end": {"line": d.line.saturating_sub(1), "character": d.col.saturating_sub(1) + 1}},
                    "severity": if d.is_error { 1 } else { 2 }, "source": "aster", "code": d.code, "message": d.message,
                }));
            }
            (out, Some(prog))
        }
    }
}
fn lsp_position(line_col_text: &str, line: usize, character: usize) -> Option<String> {
    let l = line_col_text.lines().nth(line)?;
    let chars: Vec<char> = l.chars().collect();
    if character >= chars.len() {
        return None;
    }
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    if !is_word(chars[character]) {
        return None;
    }
    let mut a = character;
    while a > 0 && is_word(chars[a - 1]) {
        a -= 1;
    }
    let mut b = character;
    while b + 1 < chars.len() && is_word(chars[b + 1]) {
        b += 1;
    }
    Some(chars[a..=b].iter().collect())
}
fn cmd_lsp() -> Result<u8> {
    let stdin = std::io::stdin();
    let mut reader = std::io::BufReader::new(stdin.lock());
    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    let mut docs: HashMap<String, LspDoc> = HashMap::new();
    while let Some(msg) = lsp_read_message(&mut reader)? {
        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let id = msg.get("id").cloned();
        let params = msg
            .get("params")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let respond =
            |writer: &mut std::io::StdoutLock, result: serde_json::Value| -> std::io::Result<()> {
                if let Some(id) = &id {
                    lsp_write_message(
                        writer,
                        &serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result}),
                    )?;
                }
                Ok(())
            };
        let respond_err = |writer: &mut std::io::StdoutLock,
                           code: i64,
                           message: &str|
         -> std::io::Result<()> {
            if let Some(id) = &id {
                lsp_write_message(
                    writer,
                    &serde_json::json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}),
                )?;
            }
            Ok(())
        };
        match method {
            "initialize" => {
                respond(
                    &mut writer,
                    serde_json::json!({
                        "capabilities": {
                            "textDocumentSync": 1,
                            "hoverProvider": true,
                            "completionProvider": {"triggerCharacters": [".", " "]},
                            "documentFormattingProvider": true,
                            "documentSymbolProvider": true,
                        },
                        "serverInfo": {"name": "aster-lsp", "version": aster_lib::VERSION},
                    }),
                )?;
            }
            "initialized" => {}
            "shutdown" => {
                respond(&mut writer, serde_json::Value::Null)?;
            }
            "exit" => break,
            "textDocument/didOpen" | "textDocument/didChange" => {
                let uri = params
                    .pointer("/textDocument/uri")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let text = if method == "textDocument/didOpen" {
                    params
                        .pointer("/textDocument/text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string()
                } else {
                    params
                        .pointer("/contentChanges/0/text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string()
                };
                let (diags, _) = lsp_diagnostics_for(&text);
                docs.insert(uri.clone(), LspDoc { text });
                lsp_write_message(
                    &mut writer,
                    &serde_json::json!({
                        "jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
                        "params": {"uri": uri, "diagnostics": diags},
                    }),
                )?;
            }
            "textDocument/formatting" => {
                let uri = params
                    .pointer("/textDocument/uri")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let result = docs.get(uri).and_then(|d| {
                    let prog = parse(&d.text).ok()?;
                    if check_program(&prog).iter().any(|x| x.is_error) {
                        return None;
                    }
                    let formatted = prog.format();
                    let lines: Vec<&str> = d.text.split('\n').collect();
                    let last_line = lines.len().saturating_sub(1);
                    let last_char = lines.last().map(|l| l.trim_end_matches('\r').chars().count()).unwrap_or(0);
                    Some(serde_json::json!([{
                        "range": {"start": {"line": 0, "character": 0}, "end": {"line": last_line, "character": last_char}},
                        "newText": formatted,
                    }]))
                });
                respond(&mut writer, result.unwrap_or(serde_json::Value::Null))?;
            }
            "textDocument/hover" => {
                let uri = params
                    .pointer("/textDocument/uri")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let line = params
                    .pointer("/position/line")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let ch = params
                    .pointer("/position/character")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let word = docs.get(uri).and_then(|d| lsp_position(&d.text, line, ch));
                let doc = word.as_deref().and_then(|w| match w {
                    "workflow" => Some("`workflow name(param: Type) -> ReturnType { ... }` — declares an executable ASTER workflow."),
                    "schema" => Some("`schema Name { field: Type }` — declares a typed structured-output schema validated at runtime."),
                    "enum" => Some("`enum Name { value1 value2 }` — declares allowed values; fields typed with it are validated against the enum."),
                    "provider" => Some("`provider name = openai_compatible { endpoint: ... model: ... }` — declares an inference backend."),
                    "infer" => Some("`let x = infer provider { input: expr instruction: \"...\" output: Schema temperature: 0.0 }` — schema-validated inference with repair + optional fallback/min_confidence routing."),
                    "decide" => Some("`let x = decide provider { input: expr choices: [\"a\", \"b\"] }` — bounded choice; output must be one of the declared choices."),
                    "act" => Some("`let x = act tool { input: expr approval: required idempotency_key: expr }` — effectful tool call, approval-gated and checkpointed."),
                    "verify" => Some("`verify x { assert x.field >= 1 }` — runtime invariant; passing asserts mark the producing node semantically verified."),
                    "budget" => Some("`budget { max_output_tokens: N max_model_calls: N timeout: Ns max_concurrency: N }` — runtime resource limits."),
                    "parallel" => Some("`parallel { ... }` — independent effectful statements run concurrently (bounded by scheduler/governor)."),
                    "compute" => Some("`compute` — pure deterministic expression (foldable/CSE/DCE-safe by the optimizer)."),
                    "trim" | "lower" | "upper" | "length" | "concat" | "contains" | "parse_int" | "parse_float" | "to_text" | "clamp_int" | "count_words" | "abs" | "min" | "max" => Some("Pure deterministic compute builtin."),
                    _ => None,
                });
                let result = match (word.clone(), doc) {
                    (Some(w), Some(d)) => {
                        serde_json::json!({"contents": {"kind": "markdown", "value": format!("**{}**\n\n{}", w, d)}})
                    }
                    _ => serde_json::Value::Null,
                };
                respond(&mut writer, result)?;
            }
            "textDocument/completion" => {
                let items = [
                    ("workflow", "workflow ${1:name}(${2:input}: Text) -> ${3:Schema} {$0}"),
                    ("schema", "schema ${1:Name} {\n    ${2:field}: ${3:Text}\n}"),
                    ("enum", "enum ${1:Name} { ${2:value} }"),
                    ("provider", "provider ${1:local} = openai_compatible {\n    endpoint: env(\"ASTER_BASE_URL\")\n    model: env(\"ASTER_MODEL\")\n}"),
                    ("infer", "let ${1:result} = infer ${2:local} {\n    input: ${3:input}\n    instruction: \"${4:...}\"\n    output: ${5:Schema}\n    temperature: 0.0\n}"),
                    ("decide", "let ${1:choice} = decide ${2:local} {\n    input: ${3:input}\n    choices: [\"${4:a}\", \"${5:b}\"]\n}"),
                    ("act", "let ${1:result} = act ${2:tool} {\n    input: ${3:input}\n    approval: required\n}"),
                    ("verify", "verify ${1:result} {\n    assert ${2:result.field} >= 1\n}"),
                    ("budget", "budget {\n    max_output_tokens: 512\n    timeout: 20s\n}"),
                    ("parallel", "parallel {\n    $0\n}"),
                    ("compute", "compute ${1:trim(input)}"),
                    ("let", "let ${1:name} = ${2:expr}"),
                    ("return", "return ${1:result}"),
                ]
                .iter()
                .map(|(label, snip)| serde_json::json!({
                    "label": label, "kind": 14, "detail": "ASTER keyword",
                    "insertText": snip, "insertTextFormat": 2,
                }))
                .collect::<Vec<_>>();
                respond(&mut writer, serde_json::json!(items))?;
            }
            "textDocument/documentSymbol" => {
                let uri = params
                    .pointer("/textDocument/uri")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let mut syms = Vec::new();
                if let Some(d) = docs.get(uri) {
                    if let Ok(prog) = parse(&d.text) {
                        let mk = |name: &str, kind: u32, line: usize| {
                            serde_json::json!({
                                "name": name, "kind": kind,
                                "range": {"start": {"line": line.saturating_sub(1), "character": 0}, "end": {"line": line.saturating_sub(1), "character": 0}},
                                "selectionRange": {"start": {"line": line.saturating_sub(1), "character": 0}, "end": {"line": line.saturating_sub(1), "character": 0}},
                            })
                        };
                        for p in &prog.providers {
                            syms.push(mk(&p.name, 2, p.span.line));
                        }
                        for e in &prog.enums {
                            syms.push(mk(&e.name, 10, e.span.line));
                        }
                        for s in &prog.schemas {
                            syms.push(mk(&s.name, 23, s.span.line));
                        }
                        for w in &prog.workflows {
                            syms.push(mk(&w.name, 12, w.span.line));
                        }
                    }
                }
                respond(&mut writer, serde_json::json!(syms))?;
            }
            _ => {
                if id.is_some() {
                    respond_err(
                        &mut writer,
                        -32601,
                        &format!("method not found: {}", method),
                    )?;
                }
            }
        }
    }
    Ok(0)
}

// ---- Persistent daemon (aster serve) ----
// Eliminates per-run process spawn (~50 ms measured) and caches compiled
// programs (parse+check+lower) keyed by source hash across requests.
// Entries are Arc'd: a cache hit is a refcount bump, not a deep clone of the
// whole program per request.
type ProgramCache = Arc<Mutex<HashMap<String, Arc<(Program, aster_lib::ir::AirGraph)>>>>;

/// Process-wide cache of parsed specialized artifacts keyed by path, invalidated
/// by (mtime, size). Without it the daemon re-reads and re-parses the artifact
/// JSON (graph + learned rules, often tens of KB) on EVERY request — measured
/// waste in JIT eval loops that pass the same artifact hundreds of times.
fn load_specialized_cached(path: &Path) -> Option<SpecializedWorkflow> {
    use std::sync::OnceLock;
    static CACHE: OnceLock<
        Mutex<HashMap<PathBuf, (std::time::SystemTime, u64, SpecializedWorkflow)>>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta.modified().ok()?;
    let size = meta.len();
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.get(path) {
            if hit.0 == mtime && hit.1 == size {
                return Some(hit.2.clone());
            }
        }
    }
    let txt = std::fs::read_to_string(path).ok()?;
    let spec: SpecializedWorkflow = serde_json::from_str(&txt).ok()?;
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(path.to_path_buf(), (mtime, size, spec.clone()));
    Some(spec)
}

struct SemanticEntry {
    tokens: std::collections::BTreeSet<String>,
    result: serde_json::Value,
    /// Per-entry adaptive threshold (vCache-style): loosened after sampled
    /// verifications confirm hits, entry evicted on the first verified mismatch.
    threshold: f64,
    hits_since_verify: usize,
    verified_hits: usize,
}
/// In-flight request coalescing: followers wait on `gate`, then reuse the leader's
/// result directly (independent of whether the exact inference cache is enabled).
#[derive(Default)]
struct Flight {
    gate: Mutex<()>,
    result: Mutex<Option<(u16, serde_json::Value)>>,
}
/// Maximum cached semantic entries per (source, workflow) key (FIFO eviction).
const MAX_SEMANTIC_ENTRIES_PER_KEY: usize = 64;
/// Counters for GET /stats (the endpoint the CLI help has always documented).
/// Atomics: connection handler threads increment concurrently.
struct DaemonStats {
    requests: std::sync::atomic::AtomicU64,
    cache_hits: std::sync::atomic::AtomicU64,
    semantic_hits: std::sync::atomic::AtomicU64,
    coalesced: std::sync::atomic::AtomicU64,
    errors: std::sync::atomic::AtomicU64,
    started: Instant,
}
impl DaemonStats {
    fn new() -> Self {
        Self {
            requests: std::sync::atomic::AtomicU64::new(0),
            cache_hits: std::sync::atomic::AtomicU64::new(0),
            semantic_hits: std::sync::atomic::AtomicU64::new(0),
            coalesced: std::sync::atomic::AtomicU64::new(0),
            errors: std::sync::atomic::AtomicU64::new(0),
            started: Instant::now(),
        }
    }
    fn snapshot(&self) -> serde_json::Value {
        use std::sync::atomic::Ordering::Relaxed;
        serde_json::json!({
            "ok": true,
            "version": aster_lib::VERSION,
            "uptime_secs": self.started.elapsed().as_secs_f64(),
            "requests": self.requests.load(Relaxed),
            "compiled_cache_hits": self.cache_hits.load(Relaxed),
            "semantic_cache_hits": self.semantic_hits.load(Relaxed),
            "coalesced_requests": self.coalesced.load(Relaxed),
            "errors": self.errors.load(Relaxed),
        })
    }
}

struct DaemonState {
    cache: ProgramCache,
    store: Arc<TraceStore>,
    flights: Arc<Mutex<HashMap<String, Arc<Flight>>>>,
    semantic: Arc<Mutex<HashMap<String, Vec<SemanticEntry>>>>,
    /// Bearer token required for POST /run when ASTER_DAEMON_TOKEN is set.
    auth_token: Option<String>,
    stats: Arc<DaemonStats>,
}

struct ConnGuard(std::sync::Arc<std::sync::atomic::AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

fn serve(port: u16, mock_default: bool) -> Result<u8> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // Bound concurrent connection handlers (one OS thread each): a flood of
    // stalled local clients must not grow threads without limit. Excess
    // connections get an immediate 503 instead of a handler thread.
    let max_connections: usize = match std::env::var("ASTER_DAEMON_MAX_CONNECTIONS") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(0) | Err(_) => anyhow::bail!(
                "ASTER_DAEMON_MAX_CONNECTIONS must be a positive integer, got {:?}",
                v
            ),
            Ok(n) => n,
        },
        Err(_) => 64,
    };
    let active = Arc::new(AtomicUsize::new(0));
    let auth_token = match std::env::var("ASTER_DAEMON_TOKEN") {
        Ok(t) if t.is_empty() => {
            anyhow::bail!(
                "ASTER_DAEMON_TOKEN is set but empty; unset it to disable auth or provide a non-empty token"
            )
        }
        Ok(t) => Some(t),
        Err(_) => None,
    };
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let state = Arc::new(DaemonState {
        cache: Arc::new(Mutex::new(HashMap::new())),
        store: Arc::new(open_store(&PathBuf::from(".aster/traces"))?),
        flights: Arc::new(Mutex::new(HashMap::new())),
        semantic: Arc::new(Mutex::new(HashMap::new())),
        auth_token,
        stats: Arc::new(DaemonStats::new()),
    });
    println!(
        "aster daemon listening on http://127.0.0.1:{} (mock_default={}, auth={}, max_connections={})",
        port,
        mock_default,
        if state.auth_token.is_some() {
            "bearer-token"
        } else {
            "none"
        },
        max_connections
    );
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                if active.fetch_add(1, Ordering::SeqCst) + 1 > max_connections {
                    active.fetch_sub(1, Ordering::SeqCst);
                    let _ = write!(
                        s,
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    continue;
                }
                // A stalled local client must not hold a handler thread forever.
                // These are per-read/write timeouts, not a total request budget.
                s.set_read_timeout(Some(std::time::Duration::from_secs(15)))
                    .ok();
                s.set_write_timeout(Some(std::time::Duration::from_secs(15)))
                    .ok();
                let state = state.clone();
                let guard = ConnGuard(active.clone());
                std::thread::spawn(move || {
                    let _guard = guard;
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
    let reason = match status {
        200 => "OK",
        401 => "Unauthorized",
        413 => "Payload Too Large",
        _ => "Bad Request",
    };
    write!(stream, "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", status, reason, text.len(), text)
}

/// Compare two byte strings without an early exit on the first mismatch.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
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
    let cached: Arc<(Program, aster_lib::ir::AirGraph)>;
    let cache_hit: bool;
    let compile_ms: f64;
    {
        let guard = state.cache.lock().unwrap();
        if let Some(hit) = guard.get(&key) {
            cached = hit.clone();
            cache_hit = true;
            compile_ms = 0.0;
            state
                .stats
                .cache_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
            let arc = Arc::new((prog, graph));
            state.cache.lock().unwrap().insert(key.clone(), arc.clone());
            cached = arc;
            cache_hit = false;
            compile_ms = cms;
        }
    }
    let prog = &cached.0;
    let graph = &cached.1;
    let input_json: serde_json::Value = req
        .get("input")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({"value": ""}));
    // Verified semantic cache (opt-in): lexical similarity + schema validation +
    // per-entry adaptive thresholds with sampled full verification (vCache-style).
    // Similarity alone never suffices; uncertain matches execute and verify.
    let semantic_enabled = std::env::var("ASTER_SEMANTIC_CACHE")
        .map(|v| v == "1")
        .unwrap_or(false);
    let global_threshold: f64 = std::env::var("ASTER_SEMANTIC_THRESHOLD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.85);
    let verify_every: usize = std::env::var("ASTER_SEMANTIC_VERIFY_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let mut in_tokens = std::collections::BTreeSet::new();
    let mut pending_verify: Option<(usize, serde_json::Value)> = None; // (entry idx, cached result)
    if semantic_enabled {
        collect_input_tokens(&input_json, &mut in_tokens);
        let ret_schema = prog
            .workflow(wf_name.as_deref())
            .and_then(|w| prog.schema(w.ret.base()))
            .cloned();
        let hit = {
            let mut map = state.semantic.lock().unwrap();
            map.get_mut(&key).and_then(|entries| {
                let mut best: Option<(usize, f64)> = None;
                for (idx, e) in entries.iter().enumerate() {
                    let inter = e.tokens.intersection(&in_tokens).count() as f64;
                    let union = e.tokens.union(&in_tokens).count() as f64;
                    let sim = if union == 0.0 { 0.0 } else { inter / union };
                    if sim >= e.threshold && best.as_ref().map(|(_, bs)| sim > *bs).unwrap_or(true)
                    {
                        best = Some((idx, sim));
                    }
                }
                best.map(|(idx, sim)| {
                    entries[idx].hits_since_verify += 1;
                    (
                        idx,
                        sim,
                        entries[idx].result.clone(),
                        entries[idx].threshold,
                    )
                })
            })
        };
        if let Some((idx, sim, result, entry_thr)) = hit {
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
                let due_verify = {
                    let map = state.semantic.lock().unwrap();
                    map.get(&key)
                        .and_then(|es| es.get(idx))
                        .map(|e| e.hits_since_verify >= verify_every.max(1))
                        .unwrap_or(false)
                };
                if due_verify {
                    // Sampled verification: execute normally, compare after (below).
                    pending_verify = Some((idx, result));
                } else {
                    state
                        .stats
                        .semantic_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return (
                        200,
                        serde_json::json!({"ok": true, "result": result, "cache_hit_kind": "semantic", "similarity": sim, "entry_threshold": entry_thr, "cache_hit": true}),
                    );
                }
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
        .and_then(|p| load_specialized_cached(std::path::Path::new(p)));
    let cfg = RuntimeConfig {
        force_mock: mock_req,
        record_content: std::env::var("ASTER_RECORD_CONTENT")
            .map(|v| v == "1")
            .unwrap_or(false),
        specialized: spec,
        checkpoint_dir: None,
        resume_from: None,
    };
    // Pass the dynamic graph; execute() selects a specialized artifact's graph
    // only when guards hold and falls back to this graph otherwise.
    match execute(&prog, &graph, &input_json, &cfg) {
        Ok(outcome) => {
            let _ = state.store.record(&outcome.trace);
            if semantic_enabled {
                let result_json = outcome.value.to_json();
                // Sampled verification outcome: compare enum-typed fields with the cached
                // result (full-JSON comparison when the schema has no enum fields, so the
                // check is never vacuous). On agreement update the existing entry in
                // place; never append a duplicate. On disagreement evict and store fresh.
                let mut verified_agreement = false;
                if let Some((idx, cached)) = &pending_verify {
                    let enum_fields: Vec<String> = prog
                        .workflow(wf_name.as_deref())
                        .and_then(|w| prog.schema(w.ret.base()))
                        .map(|sc| {
                            sc.fields
                                .iter()
                                .filter(|f| prog.enum_decl(f.ty.base()).is_some())
                                .map(|f| f.name.clone())
                                .collect()
                        })
                        .unwrap_or_default();
                    let agree = if enum_fields.is_empty() {
                        result_json == *cached
                    } else {
                        enum_fields
                            .iter()
                            .all(|f| result_json.get(f) == cached.get(f))
                    };
                    verified_agreement = agree;
                    let mut map = state.semantic.lock().unwrap();
                    if let Some(entries) = map.get_mut(&key) {
                        if *idx < entries.len() && entries[*idx].result == *cached {
                            if agree {
                                entries[*idx].threshold = (entries[*idx].threshold * 0.98).max(0.5);
                                entries[*idx].verified_hits += 1;
                                entries[*idx].hits_since_verify = 0;
                            } else {
                                entries.remove(*idx);
                            }
                        }
                    }
                }
                if !verified_agreement {
                    let mut map = state.semantic.lock().unwrap();
                    let entries = map.entry(key.clone()).or_default();
                    if entries.len() >= MAX_SEMANTIC_ENTRIES_PER_KEY {
                        entries.remove(0);
                    }
                    entries.push(SemanticEntry {
                        tokens: in_tokens,
                        result: result_json,
                        threshold: global_threshold,
                        hits_since_verify: 0,
                        verified_hits: 0,
                    });
                }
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
        Err(e) => {
            state
                .stats
                .errors
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (
                400,
                serde_json::json!({"ok": false, "stage": "execute", "error": e, "cache_hit": cache_hit}),
            )
        }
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
    if method == "POST" && path == "/run" {
        if let Some(expected) = state.auth_token.as_deref() {
            let header = headers.lines().find_map(|l| {
                let lower = l.to_ascii_lowercase();
                lower
                    .strip_prefix("authorization:")
                    .map(|v| v.trim().to_string())
            });
            let supplied = header.as_deref().and_then(|h| {
                if h.len() >= 7 && h[..7].eq_ignore_ascii_case("bearer ") {
                    Some(h[7..].trim())
                } else {
                    None
                }
            });
            let authorized = supplied
                .map(|t| constant_time_eq(t.as_bytes(), expected.as_bytes()))
                .unwrap_or(false);
            if !authorized {
                return respond(
                    &mut stream,
                    401,
                    &serde_json::json!({
                        "ok": false,
                        "error": "unauthorized: send Authorization: Bearer <ASTER_DAEMON_TOKEN>"
                    }),
                );
            }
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
    // Bound request bodies: a local client declaring a huge Content-Length must
    // not be able to grow daemon memory without limit.
    const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
    if content_length > MAX_BODY_BYTES {
        return respond(
            &mut stream,
            413,
            &serde_json::json!({
                "ok": false,
                "error": format!(
                    "request body too large: {} bytes declared, limit is {} bytes",
                    content_length, MAX_BODY_BYTES
                )
            }),
        );
    }
    let total_needed = match header_end.checked_add(content_length) {
        Some(t) => t,
        None => {
            return respond(
                &mut stream,
                400,
                &serde_json::json!({"ok": false, "error": "invalid Content-Length"}),
            )
        }
    };
    while buf.len() < total_needed {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body_bytes = &buf[header_end..total_needed.min(buf.len())];
    if method == "GET" && path == "/health" {
        return respond(
            &mut stream,
            200,
            &serde_json::json!({"ok": true, "version": aster_lib::VERSION, "service": "aster-daemon"}),
        );
    }
    if method == "GET" && path == "/stats" {
        return respond(&mut stream, 200, &state.stats.snapshot());
    }
    if method != "POST" || path != "/run" {
        return respond(
            &mut stream,
            400,
            &serde_json::json!({"ok": false, "error": "use POST /run, GET /health, or GET /stats"}),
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
    // Count every well-formed /run request (leaders AND coalesced followers).
    state
        .stats
        .requests
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Single-flight coalescing: identical concurrent requests share one execution.
    // Followers wait on the gate and return the leader's exact response, whether or
    // not ASTER_INFERENCE_CACHE is enabled.
    let flight_key = aster_lib::trace::hash_value(&req);
    let flight = {
        let mut map = state.flights.lock().unwrap();
        map.entry(flight_key.clone())
            .or_insert_with(|| Arc::new(Flight::default()))
            .clone()
    };
    let gate = flight.gate.lock().unwrap();
    let cached = flight.result.lock().unwrap().clone();
    let (status, body) = match cached {
        Some(done) => {
            state
                .stats
                .coalesced
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            done
        }
        None => {
            let outcome = process_run(&req, &state, mock_default);
            *flight.result.lock().unwrap() = Some(outcome.clone());
            // Leader removes the flight entry so later requests start a fresh flight
            // (and can hit the exact cache if enabled).
            let mut map = state.flights.lock().unwrap();
            if let Some(cur) = map.get(&flight_key) {
                if Arc::ptr_eq(cur, &flight) {
                    map.remove(&flight_key);
                }
            }
            outcome
        }
    };
    drop(gate);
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
