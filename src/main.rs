use anyhow::{anyhow, Context, Result};
use aster_lib::ast::*;
use aster_lib::checker::*;
use aster_lib::jit::*;
use aster_lib::optimizer::*;
use aster_lib::parser::*;
use aster_lib::runtime::*;
use aster_lib::trace::*;
use clap::{Parser as ClapParser, Subcommand};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[derive(ClapParser)]
#[command(
    name = "aster",
    version = "0.1.1",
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
                "[package]\nname = \"aster-project\"\nversion = \"0.1.1\"\nedition = \"2021\"\n",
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
        } => {
            let prog = load_program(&file)?;
            check_or_die(&prog, false)?;
            let w = prog
                .workflow(workflow.as_deref())
                .ok_or_else(|| anyhow!("workflow not found"))?;
            let graph = aster_lib::ir::lower(&prog, w);
            let input_json: serde_json::Value = match input {
                Some(p) => parse_json_file(&p)?,
                None => serde_json::json!({"value": ""}),
            };
            let spec: Option<SpecializedWorkflow> = match specialized {
                Some(p) => {
                    let txt = std::fs::read_to_string(&p)?;
                    Some(serde_json::from_str(&txt).context("parse specialized artifact")?)
                }
                None => None,
            };
            let cfg = RuntimeConfig {
                force_mock: mock
                    || !std::env::var("ASTER_USE_REAL_PROVIDER")
                        .map(|v| v == "1")
                        .unwrap_or(false),
                record_content: false,
                specialized: spec,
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
                let mut fb = 0usize;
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
                    };
                    let base = execute(&prog, &graph, &input_json, &cfg_b);
                    if base.is_ok() {
                        base_ok += 1;
                    }
                    // specialized (guarded)
                    let cfg_s = RuntimeConfig {
                        force_mock: true,
                        record_content: false,
                        specialized: Some(spec.clone()),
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
            println!("ASTER v0.1 doctor");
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
            println!("  ok — offline mock mode works without network.");
            Ok(0)
        }
    }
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
