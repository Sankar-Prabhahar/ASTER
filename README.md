# ASTER - a typed, effect-aware AI workflow language (v0.6)

ASTER (AI Systems, Tooling, Execution and Runtime) is an AI-native typed workflow
language with a compiler, DAG runtime, structured tracing, and a guarded
Cognitive JIT that specializes recurring workflows from validated traces.

**It is not an LLM and not a serving engine.** ASTER sits above existing
inference engines (llama.cpp server, vLLM, SGLang, OpenAI-compatible endpoints)
and makes application-level execution explicit: `infer` (probabilistic),
`compute` (deterministic), `decide` (bounded choice), `act` (external, gated),
`verify` (invariants), with budgets and effects tracked by the type system.

```aster
provider local = openai_compatible {
    endpoint: env("ASTER_BASE_URL")
    model: env("ASTER_MODEL")
    api_key: env_optional("ASTER_API_KEY")
}
enum Category { billing technical account general }
schema Ticket { category: Category priority: Int[1, 5] summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    budget { max_output_tokens: 512 timeout: 20s }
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
```

## Quick start (offline, mock provider)

```powershell
cargo build --release
.\target\release\aster.exe check examples/ticket.ast
.\target\release\aster.exe run examples/ticket.ast --input fixtures/ticket.json
.\target\release\aster.exe trace list
.\target\release\aster.exe optimize examples/ticket.ast --traces .aster/traces --eval fixtures/holdout.jsonl
.\target\release\aster.exe bench examples/ticket.ast --runs 20
cargo test
```

Real inference: set `ASTER_USE_REAL_PROVIDER=1`, `ASTER_BASE_URL`, `ASTER_MODEL`
(optionally `ASTER_API_KEY`) pointing at any OpenAI-compatible
`/v1/chat/completions` endpoint (llama.cpp server, vLLM, SGLang, LM Studio).
Without that flag ASTER uses the deterministic mock provider — usable with no
network. The mock is for development/testing only; it never silently substitutes
for a real model when real mode is requested.

## Commands

| Command | Purpose |
|---|---|
| `aster init <name>` | scaffold project |
| `aster check <file> [--json]` | parse + type/effect check, diagnostics, exit 2 on error |
| `aster fmt <file> [--stdout]` | pretty-print from AST |
| `aster run <file> --input in.json [--mock\|--specialized artifact]` | execute, record trace |
| `aster build <file> [--optimize] [--out air.json]` | AIR artifact |
| `aster inspect <file>` / `aster plan <file> [--format dot\|mermaid]` | typed IR + execution plan |
| `aster trace list\|show <run-id>` | SQLite trace history (hashes only by default) |
| `aster optimize <file> --traces dir [--eval holdout.jsonl]` | Cognitive JIT artifact + validation report |
| `aster bench <file> --runs N` | baseline vs optimized (interleaved per run, order alternating), break-even, no fabricated speedups |
| `aster eval <file> --dataset d.jsonl [--mock] [--out r.json]` | accuracy/validity/latency/token/call report on a JSONL dataset; flags deterministic coverage and false-deterministic answers |
| `aster lsp` | language server over stdio: diagnostics, hover, completion, formatting, symbols |
| `aster doctor` | environment diagnostics (credentials redacted) |
| `aster serve [--port 8787] [--mock]` | persistent daemon: compiled-program cache, no per-run spawn, HTTP `/run` + `/health` + `/stats`; set `ASTER_DAEMON_TOKEN` to require `Authorization: Bearer <token>` on `/run` |

## v0.6 scope (honest)

Implemented: lexer/parser/formatter, strong static checking (unknown fields,
undefined vars, return types, duplicate defs, unknown builtins), effect system
(Pure/Inference/IO/ToolCall/StateMutation/Random/Network), typed AIR DAG with
DOT/Mermaid export, dependency-aware parallel scheduler (bounded threads),
budgets (timeout, model calls, input/output tokens), structured-output validation
with one bounded repair, mock + OpenAI-compatible providers, SQLite traces
(content-hashed, never raw prompts by default), static optimizer (constant
folding, CSE for pure compute, DCE analysis), Cognitive JIT (≥2-trace evidence,
stable/varying analysis, guards, holdout validation, fallback — never blind
`act` replay).

Postponed (by design): custom GPU kernels, model training, arbitrary shell
execution (`act` runs only registered tools — `echo`, `support.create_ticket` —
under approval gating), tensor/MLIR lowering, streaming, package manager.
`aster lsp` covers diagnostics/hover/completion/formatting/symbols, not the
full Language Server Protocol surface.

Verified against real local models downloaded from Hugging Face
(Qwen2.5-0.5B-Instruct, SmolLM2-360M-Instruct): `python scripts/matrix_real.py`
exercises all 25 features end-to-end (25/25 on both models via Ollama's
OpenAI-compatible endpoint; see `docs/BENCHMARKS.md` for accuracy/latency
numbers and a documented llama.cpp dev-build grammar bug ASTER works around).

See `docs/` for LANGUAGE, ARCHITECTURE, COMPILER, RUNTIME, COGNITIVE_JIT,
SECURITY, BENCHMARKS, RESEARCH, and the December 2026 correctness/security
[audit](docs/AUDIT.md).

## Correctness before speed

No benchmark in this repo claims a speedup from Rust or from the mock provider.
`aster bench` measures ASTER overhead under the mock and prints the break-even
formula `N = C_compile / (C_baseline − C_optimized)` only when the denominator
is positive. Real-endpoint numbers require real runs.

## Benchmarks

All numbers below were measured on one CPU-only machine (December 2026) against small
Hugging Face models (Qwen2.5-0.5B-Instruct Q4_K_M, SmolLM2-360M-Instruct) served by
llama.cpp (`llama-server`) or Ollama's OpenAI-compatible endpoint. Full protocols, raw
fixtures (`fixtures/*.json`), and scripts: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md),
[`docs/COMPARISON_LLAMA.md`](docs/COMPARISON_LLAMA.md), [`docs/AUDIT.md`](docs/AUDIT.md).
No number here is an inference speedup claim: ASTER sits above the engine, so it adds
guarantees and (with certified JIT) can reduce model calls — it does not make the
model faster. Verified strengths are listed first; failed runs, confounds, and caveats
follow under "Known limitations and honest caveats". Nothing is removed — every
measured result is reported somewhere below.

## Verified strengths

### Zero-bias vs raw llama.cpp — parity at 0–6% overhead (n=150, identical prompts, same backend)

The fairest comparison (`scripts/compare_fair.py`): one fresh llama-server for every
arm, byte-identical system/user prompts (ASTER's exact generated prompt sent verbatim
to raw HTTP), same sampling params, arm order rotated per example to cancel server
drift, identical scoring function.

| Arm | Valid | Correct | Avg ms | Median ms | Model calls |
|---|---|---|---|---|---|
| RAW + grammar (identical prompt) | 150/150 | 82 (54.7%) | 1049 | 916 | 150 |
| RAW plain (identical prompt, no grammar) | 137/150 (91.3%) | 76 (50.7%) | 972 | 893 | 150 |
| ASTER CLI (subprocess) | 150/150 | 82 (54.7%) | 1064 | 983 | 150 |
| ASTER daemon (persistent) | 150/150 | 82 (54.7%) | 1005 | 934 | 150 |

- With identical prompts, ASTER accuracy **equals** raw+grammar exactly — the earlier
  62%-vs-31% gap was prompting (schema-in-prompt), controlled away here.
- ASTER's latency tax on the same backend: **0–6%** (CLI +15 ms avg; daemon ≈ parity,
  −44 ms within noise). Overhead is not the differentiator; features are.
- Grammar's isolated contribution: validity 91.3% → 100%, correct 76 → 82. ASTER gets
  grammar-level validity by construction; a raw caller must know to ask for it (plain
  mode loses 13/150 to format drift).

### Fresh unseen task: returns triage — verify turns plausible junk into loud refusals (v0.6, `scripts/fresh_realworld_eval.py`)

Task generated at run time from a fresh random seed (invented company, product
catalogue, order IDs, four random route codes, 60 balanced customer emails) — not
from any public dataset or prior fixture. Same model/backend/prompt bytes for all
arms, temperature 0, warmups excluded, arm order rotated per example.

| Model | Arm | Correct | Silent wrong | Refused | Precision of returned | Mean ms | p95 ms |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | RAW_PLAIN | 10/60 (16.7%) | 46 | 0 | 17.9% | 996 | 1332 |
| Qwen2.5-0.5B | RAW_GRAMMAR | 15/60 (25.0%) | 45 | 0 | 25.0% | 1016 | 1420 |
| Qwen2.5-0.5B | ASTER_SCHEMA | 15/60 (25.0%) | 45 | 0 | 25.0% | 1051 | 1321 |
| Qwen2.5-0.5B | **ASTER_VERIFIED** | 15/60 (25.0%) | **3** | **42** | **83.3%** | 1030 | 1375 |
| SmolLM2-360M | RAW_PLAIN | 5/60 (8.3%) | 9 | 0 | 35.7% | 2579 | 6837 |
| SmolLM2-360M | RAW_GRAMMAR | 15/60 (25.0%) | 45 | 0 | 25.0% | 1206 | 1658 |
| SmolLM2-360M | ASTER_SCHEMA | 15/60 (25.0%) | 45 | 0 | 25.0% | 1268 | 1678 |
| SmolLM2-360M | **ASTER_VERIFIED** | 15/60 (25.0%) | **21** | **24** | **41.7%** | 1267 | 1708 |

*Silent wrong* = schema-valid record with a wrong field (dangerous, no error raised);
*refused* = `verify` rejected a policy-invariant violation with a loud error. Verify
cut silently-delivered-wrong records **45→3 (−93%, Qwen)** and **45→21 (−53%,
SmolLM)**, raising precision of returned records 25%→83.3% / 41.7% at +1.4–5.0% mean
latency over raw grammar. Exact paired McNemar: VERIFIED vs RAW_GRAMMAR identical
correct sets (p=1.0); vs RAW_PLAIN p=0.0625 (Qwen) / p=0.002 (SmolLM). Raw plain
without grammar is far worse (SmolLM: 14/60 valid, p95 6.8 s from degenerate
generation). Equivalent guards in raw llama.cpp would have to be hand-written.

### Cognitive JIT benchmarks

**Four-arm, dataset600 (template-mixed, `scripts/jit_verify_bench.py`)** — pre-set
5-pt accuracy-loss margin declared in the script before any results. Confirmed-trace
compilation with per-token precision ≥0.85 (Wilson CI ≥0.6), contradiction bans,
version pinning, accuracy-margin gate. Verdict vs margin: **PASS** (+3.3 pts).

| Arm | Correct | Accepted (precision) | Refused | Det. (0 calls) | False det. | True calls | Mean / p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| RAW_GRAMMAR | 101/152 (66.4%) | 152 (66.4%) | 0 | 0 | — | 152 | 951 / 857 / 1654 |
| ASTER_VERIFIED | 101/152 (66.4%) | 101 (100%) | 51 | 0 | — | 152 | 956 / 857 / 1639 |
| ASTER_JIT | 105/152 (69.1%) | 152 (69.1%) | 0 | 23 (15.1%) | 0/23 | 129 | 844 / 768 / 1736 |
| ASTER_JIT_VERIFY | **106/152 (69.7%)** | 106 (100%) | 46 | 23 (15.1%) | 0/23 | 129 | 837 / 785 / 1781 |

Mean latency improves ~12% in JIT arms; p95 does not (no tail-latency claim).
0/23 false-deterministic is not proof of ≤5% risk (CP95 UCB for 0/23 is 12.2%); the
≤5% statement rests on calibration (0/106, UCB 2.79%). Break-even ≈1,980 requests
before compile/calibration costs — net-negative at N=152. Template-mixed only; not a
generalization claim.

**Template-disjoint, dataset1740 (`scripts/template_disjoint_bench.py`)** — the honest
out-of-distribution test: generator asserts no template string or framing shared across
splits (train 300 / val 200 / calibration 1000 / test 240 with unseen families +
negation/typo/paraphrase/short/multi-intent). Predeclared: accuracy-loss margin 5 pts,
risk target 5% (one-sided 95% Clopper–Pearson on calibration), useful deterministic
coverage ≥10% on test. **v3 (seed 777777): SUCCESS — all predeclared criteria met.**
Collection 198/300 (217.7 s), optimize 21.5+23.5 s, total 262.7 s; trained_on=198.

| Arm (v3) | Correct | Precision | Coverage | Refused | Det. (errors) | True calls | Mean / p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| RAW_GRAMMAR | 141/240 (58.8%) | 58.8% | 100% | 0 | 0 | 240 | 592 / 567 / 821 |
| ASTER_VERIFIED | 126/240 (52.5%) | 99.2% | 52.9% | 113 | 0 | 240 | 588 / 548 / 816 |
| ASTER_JIT | **152/240 (63.3%)** | 63.3% | 100% | 0 | 54 (0) | 186 | 459 / 514 / 779 |
| ASTER_JIT_VERIFY | 136/240 (56.7%) | 99.3% | 57.1% | 103 | 48 (0) | 192 | 451 / 497 / 796 |

Certified at τ=2 on calibration: 188 accepted, 0 errors, CP95 upper bound **1.58% ≤
5%**, certified coverage 18.8%. Exact McNemar: JIT vs RAW p=0.0127; JIT_VERIFY vs
VERIFIED p=0.0063. On deterministic JIT rows raw was correct 41/54 — rules **corrected
13 raw-wrong answers** at 17.6 ms mean vs 586.8 ms fallback. Deterministic coverage by
subtype: regular 21.9%, negation 40%, paraphrase 50%, short 12.5%, typo 0%,
multi-intent 0%. Economics: 0.20 calls saved/request ⇒ collection-only break-even
≈1,500 requests; net-negative at N=240. Caveats: one template universe across draws,
hand-authored stress templates seen during v1 diagnosis, single model/backend, and
v1/v2 refusals show draw sensitivity (details under "Known limitations" below).

**Risk-controlled certification (serious bench v2, `scripts/serious_bench2.py`)** —
thresholds tested in a pre-declared fixed sequence on a separate 1,000-example
calibration set; first run **refused** (UCB 52% → 12.2% after learner hardening);
final rules **CERTIFIED** (τ=1, 294 accepted, 0 errors, UCB 1.01%). Template-disjoint
test (n=243, measured once; margin gate uses validation only): RAW plain 47.7% ·
RAW grammar 49.8% · ASTER off 49.4% · **ASTER on (certified) 50.6%**, deterministic
coverage 19/243 (7.8%), **false-deterministic 0/19** (guarantee held on test),
McNemar 4–0 discordant, exact p=0.125 (direction favors JIT, not significant).
Break-even ≈5,200 requests (median-based); measured token reduction ≈12,400 per 1,000
requests. The loose v0.3 learner (36% coverage, 10.9% false-deterministic) would not
certify at 5% — certified selectivity trades coverage for a *proved* error bound.

### Ablation — ASTER matches the task's top accuracy with its guarantees (n=150, `scripts/ablation.py`)

| Variant | Valid | Correct | Avg ms |
|---|---|---|---|
| A raw plain prompt | 100% | 34.0% | 751 |
| B raw + grammar only | 100% | 34.0% | 814 |
| C raw + schema-in-prompt + grammar | 100% | **62.7%** | 881 |
| D ASTER, repair disabled | 100% | 62.0% | 795 |
| E ASTER, repair enabled | 100% | 62.0% | 778 |
| F ASTER full (repair + verify workflow) | 100% | 62.0% | 803 |

ASTER D/E/F ≈ C within noise (62.0% vs the 62.7% top): the compiler/verify layer
matches the best accuracy measured on this task/backend while adding guarantees
(rejection, bounds, budgets, traces). Raw: `fixtures/ablation_results.json`.

### Overhead, caching, parallelism, durability

- **Stage profiling** (n=450 ASTER runs, medians): parse 0.67 ms, check 0.11, lower
  0.09, prompt construction 0.013, schema generation 0.056, validation 0.019,
  serialization 0.010 — all ASTER-internal stages ≈**1.3 ms vs ~708 ms model time
  (0.2%)**. Process spawn (~50 ms) was the largest ASTER cost — eliminated by the
  daemon (99/100 compiled-program cache hits in the JIT test).
- **Exact inference cache** (opt-in, daemon-persistent): identical repeat request
  **966 → 6 ms** (`cache_hit=true` in trace, identical result); single-flight
  coalescing — 20 concurrent identical requests → 1 leader execution + 19 reuses,
  27 ms wall.
- **Lexical semantic cache** (opt-in, daemon only; Jaccard + adaptive per-entry
  thresholds + schema validation on every hit): 5/8 paraphrase hits, 8/8 answers
  correct; conflicting-intent and near-identical safety probes → **0 semantic hits,
  0 false hits** — hard paraphrases fall through to execution. Not embedding-based.
- **Parallel DAG** (llama-server `--parallel 4`, 4 concurrent infers vs sequential):
  cold 0.78× (slot/thread contention), warm **2.04×**; a second run measured **2.81×**
  warm. Multi-slot parallelism works when warm; CPU-bound small models cap the gain.
  On single-slot backends ASTER parallelism is correctness-only (server serializes).
- **Routing/cascade**: primary-first with escalation on validation failure or
  low self-reported confidence; degenerate-output detection (placeholder junk at
  confidence 1.0 escalates instead of being accepted — the measured SmolLM2 failure
  mode). Learned per-category policy chose the large model everywhere for this pair
  (small model was also slower per call: 880–1114 vs 681–1053 ms).
- **Checkpoint/resume**: completed nodes restored, `act` never re-executed (resume
  45–49 ms, `model_calls=0`); crash injection (process killed after the `act`
  checkpoint) → resume added **0 duplicate actions**.
- **Optimizer**: 9 → 5 IR nodes (constant folding, CSE, DCE on pure compute),
  semantics preserved.
- **Feature matrix** (`scripts/matrix_real.py`): **25/25** end-to-end checks on both
  real models (Qwen2.5-0.5B, SmolLM2-360M) via Ollama — check/fmt/run/plan/trace/
  budget/verify/init/JIT/bench/eval.

## Known limitations and honest caveats

### Earlier full comparisons (schema-in-prompt confound, kept for the record)

| Path | n | Valid | Correct | Avg ms | Median ms |
|---|---|---|---|---|---|
| Raw llama-server, plain prompt | 150 | 150 | 47 (31.3%) | 1426 | 1364 |
| Raw llama-server + grammar | 150 | 150 | 47 (31.3%) | 1515 | 1460 |
| ASTER via llama-server (fresh server) | 30 | 30 | 12 (40%) | 1429 | 1390 |
| ASTER via Ollama (same weights) | 150 | 150 | **93 (62.0%)** | 817 | 731 |
| ASTER trace-compiled via llama (holdout, v0.4) | 30 | 30 | 17 (56.7%) | 293 | **53** |

Backend differences dominate (the Ollama path ran ~2× faster than this llama-server
config on this CPU); report backends with every number. Trace compilation: 24/30
holdout cases needed **no model call** (~24× median latency), 6/30 fell back to
inference — rules mimic the teacher model's outputs (incl. its errors), so accuracy
trades for latency.

### Cognitive JIT: template-disjoint v1/v2 runs failed

v1 (seed default): certification **refused** — learner overfit one account template;
test verdict margin PASS on paper / coverage FAIL / overall **NOT MET** (no rules
embedded; difference from VERIFIED was static optimization + nondeterminism, McNemar
p=0.25). Diagnosis: all 48 τ=2 calibration errors were one unseen account template
("…password every time") classified technical via generic learned tokens `every`/
`time`; slot artifacts were also learned as keywords. v2 (seed 424242, hardened
tokenizer): learning refused at the train reliability gate (15/15 in-sample, Wilson CI
0.796 < 0.80 threshold) before certification; deterministic coverage 0/240. The
post-run tokenizer hardening landed after v1 and was **not** re-evaluated on the v1
test set — a fresh predeclared run is required. Do not quote the template-mixed
dataset600 numbers as generalization; on unseen families the current learner certifies
nothing until a fresh predeclared run passes.

### What drives accuracy (ablation reading)

Grammar alone changes nothing (A=B, identical outputs at temp 0); schema-in-prompt is
responsible for essentially all of the gain (+28.7 pts). Repair fired 0/450 times
(grammar-backed outputs are already valid — it is insurance for weaker backends).
Compiler/verify add no accuracy *on this task/backend*; they add guarantees.

### Honest readings

- Mock numbers measure ASTER overhead and schema conformance only — never model
  quality. Real 0.5B/360M models are schema-valid under grammar constraints but
  semantically model-bound (8–70% depending on task); ASTER guarantees *shape and
  constraints*, not correctness of judgment — that is what `verify` is for.
- Raw llama is faster per call than ASTER-on-llama in early measurements (median
  ~1.27–1.33 s vs ~1.52 s): ASTER's tax is spawn, a larger prompt (schema → more
  prefill), and validation/repair. With the daemon and identical-prompt protocol the
  tax shrinks to 0–6%.
- Known backend bug: llama.cpp b12343 (dev) intermittently 500s on grammar requests
  after sustained use (`Unexpected empty grammar stack`); ASTER's fallback chain
  (non-strict schema → json_object → capped plain) absorbs it at extra latency.
  Ollama `/v1` was clean across the full matrix. Prefer a stable backend build.
- Single machine, CPU-only, tiny models, one backend family per run: treat all
  numbers as measured facts about *this setup*, not universal claims.
- llama.cpp is the engine; ASTER is the application-execution layer above it.
  Neither replaces the other.
