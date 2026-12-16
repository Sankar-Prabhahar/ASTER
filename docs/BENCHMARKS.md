# Benchmarks

Run: `aster bench examples/ticket.ast --runs 20` (mock) or with
`ASTER_USE_REAL_PROVIDER=1` + `ASTER_BASE_URL`/`ASTER_MODEL` (real endpoint).
Bench reports failures explicitly (`failures=n/N`) and never averages them away.

## Measured results (2026-12-13, this machine, CPU-only, small HF models)

Feature matrix: `python scripts/matrix_real.py` — 25 checks (doctor, check valid/invalid/JSON,
fmt round-trip, run ticket/hello/parallel/decide, act gate + approved run, build/inspect/plan
(dot+mermaid), trace list/show, budget enforcement, verify rejection, init, JIT optimize +
specialized run, bench, labeled accuracy).

| Backend | Matrix | Accuracy (6 labeled emails) | Bench ticket (avg) |
|---|---|---|---|
| MockProvider (offline) | 24/24 | 6/6 correct (heuristic) | 0.3–1.2 ms (ASTER overhead only) |
| Qwen2.5-0.5B-Instruct Q4_K_M via Ollama `/v1` | **25/25** | 5/6 correct, 6/6 schema-valid | 575 ms (n=3, failures 0/3) |
| SmolLM2-360M-Instruct Q8_0 via Ollama `/v1` | **25/25** | 2/6 correct, 6/6 schema-valid | 1350 ms (n=3, failures 0/3) |
| Qwen2.5-0.5B via llama-server b12343 (dev) | 19–24/25, degrading | n/a (backend grammar bug, below) | dominated by backend 500/retry loops |

Honest readings:
- Mock accuracy is meaningless as model quality (keywords hand-tuned); it measures
  ASTER overhead and schema conformance only.
- Real 0.5B/360M models produce schema-valid output under enum/bounds grammar
  constraints, but semantic accuracy is model-bound (2–5/6). ASTER guarantees
  *shape and constraints*, not correctness of judgment — that is what `verify` is for.
- SmolLM2 parallel output was schema-valid but semantically empty
  (`findings: ["string",...]`): shape ≠ substance, again model-bound.

## Known backend bug (llama.cpp b12343 dev build)

Grammar-constrained decoding intermittently returns HTTP 500
(`Unexpected empty grammar stack after accepting piece: G`) — deterministically
with `strict: true`, float bounds on integer fields (`"minimum": 1.0`), long or
pretty-printed prompts (>~600 chars), and increasingly after repeated requests
(slot/KV-prefix state). ASTER mitigations shipped: non-strict json_schema,
integer-valued bounds for `Int`, compact schema + lean prompt, retry-grammar →
json_object → capped-plain fallback chain, robust JSON extraction. Ollama's
`/v1` structured output did not exhibit the bug in the same matrix. Prefer a
stable backend build for production grammar decoding; restart the server to
clear a poisoned slot state.

## Ablation study (2026-12-13, n=150 labeled, Ollama/Qwen2.5-0.5B, `scripts/ablation.py`)

| Variant | Valid | Correct | Avg ms |
|---|---|---|---|
| A raw plain prompt | 100% | 34.0% | 751 |
| B raw + grammar only | 100% | 34.0% | 814 |
| C raw + schema-in-prompt + grammar | 100% | **62.7%** | 881 |
| D ASTER, repair disabled | 100% | 62.0% | 795 |
| E ASTER, repair enabled | 100% | 62.0% | 778 |
| F ASTER full (repair + verify workflow) | 100% | 62.0% | 803 |

**Isolation result:** grammar alone changes nothing (A=B, identical outputs at temp 0);
schema-in-prompt is responsible for essentially all of the accuracy gain (+28.7 pts);
repair fired 0/450 times (grammar-backed outputs are already valid — repair is insurance
for weaker backends, cf. llama.cpp plain-mode degeneration); compiler/verify add no
accuracy *on this task/backend* — they add guarantees (rejection, bounds, budgets, traces).
ASTER D/E/F ≈ C within noise. Raw results: `fixtures/ablation_results.json`.

## Stage profiling (n=450 ASTER runs, `ASTER_PROFILE=1`, medians)

| Stage | Median ms |
|---|---|
| parse | 0.67 |
| check | 0.11 |
| lower (IR) | 0.09 |
| queue (to first heavy dispatch) | 0.31 |
| prompt construction | 0.013 |
| schema generation | 0.056 |
| TTFT (grammar backends buffer: ≈ total) | 707.9 |
| generation after first byte | ~0.002 |
| validation | 0.019 |
| serialization | 0.010 |

All ASTER-internal stages total ≈1.3 ms vs ~708 ms model time (0.2%). Optimization
worthwhile only at model/backend level; process spawn (~50 ms) was the largest ASTER
cost — addressed by the daemon (below).

## Cognitive JIT independent test (n=100 changing inputs, `scripts/jit_eval.py`)

- Cold subprocess baseline: 100/100 ok, avg 823 ms (median 769 ms), total 82.3 s.
- Daemon (`aster serve`, compiled-program cache + guarded specialized artifact):
  100/100 ok, avg 816 ms (median 785 ms), cache hits 99/100, 0 fallbacks on valid inputs.
- Compile (optimize) cost: 210 ms analysis-only. Paper break-even from avg saving
  (7 ms/run): ~28 runs — but the median saving is negative, so this is **not** a robust
  speedup at n=100. Honest conclusion: v0.2.0 JIT specialization buys validation,
  guards, and compiled reuse; it does **not** yet reduce per-run model cost (same graph
  executes). Cost reduction requires deterministic fast-paths / inference caching,
  which needs content in traces (hashes only today, by privacy design).
- Guard probes (wrong-typed inputs): fallback correctly detected for object/list/bool
  email (dynamic execution still succeeded); numeric email accepted by design;
  single unknown field falls back to the single-field input mapping (known guard gap).

## Parallel throughput (llama-server `--parallel 4`, `scripts/parallel_eval.py`)

4 concurrent `decide` infers in one DAG vs 4 sequential single runs:
trial 1 (cold): 17.3 s vs 13.5 s (**0.78×** — slot/thread contention); trial 2 (warm):
7.5 s vs 15.3 s (**2.04×**). Multi-slot parallelism works when warm; CPU-bound small
models cap the gain. On single-slot backends (Ollama, 1-slot llama-server) ASTER
parallelism is correctness-only (requests serialize server-side).

## Daemon

`aster serve --port 8787 [--mock]` — persistent HTTP process (GET /health, POST /run
with {source|file, input, mock?, specialized_path?}). Caches compiled programs by
source hash (99/100 hits in the JIT test), holds one SQLite connection, records traces,
supports guarded specialized artifacts per request. Eliminates process spawn (~50 ms)
and recompilation (~1 ms) per run; end-to-end saving measured ≈7 ms/run avg at
~800 ms model latency (HTTP + trace-write overhead offsets most of the spawn saving).

## Routing, caching, durability (v0.3.0 additions)

- **Model routing/cascade** (`infer … { fallback: large; min_confidence: 0.9 }`):
  primary provider first; escalates on validation failure (after repair) or
  self-reported `confidence` below threshold. Mechanism unit-tested (mock
  escalation recorded). Caveat measured: SmolLM2-360M reports confidence 1.0 on
  garbage output (`findings: ["string",…]`) — self-confidence is a weak routing
  signal for tiny models; validation-failure escalation is the robust trigger.
- **Exact inference cache** (opt-in `ASTER_INFERENCE_CACHE=1`, daemon-persistent,
  key = provider/model + instruction + input + schema + sampling): identical
  repeat request measured **966 ms → 6 ms**, `cache_hit=true` in trace, identical
  result. A separate opt-in **lexical semantic cache** (`ASTER_SEMANTIC_CACHE=1`)
  exists in the daemon only: Jaccard token similarity + per-entry adaptive
  thresholds + schema validation on every hit + sampled full verification. It is
  not embedding-based and has no standalone accuracy benchmark here.
- **Durable checkpoint/resume** (`aster run --checkpoint-dir`, `--resume-from`):
  completed nodes restored, `act` never re-executed (resume run: `model_calls=0`,
  checkpoint-marked trace nodes; input, workflow, graph, schema and enum changes
  rejected). Unit-tested.
- **Observability**: `aster trace export <run> --format otel` emits OTLP JSON spans
  (verified: 5 spans/run with token/cache/repair/escalation attributes);
  `aster plan --explain` prints effect-aware optimization eligibility per node.

## Prompt optimization experiment (`scripts/prompt_opt.py`, 120 train / 30 holdout)

| Variant | Train correct | Holdout correct |
|---|---|---|
| V0 short instruction | 49.2% | — |
| V1 enriched (current ASTER instruction) | 61.7% | 66.7% (20/30) |
| V2 few-shot | 52.5% | — |
| V3 keyword hints | 54.2% | — |
| V4 reversed category order | **68.3%** (selected) | 66.7% (20/30) |

Instruction wording swings train accuracy by ~19 pts — but the train-selected
variant **tied** the baseline on untouched holdout. Selection overfit; current
instruction kept. Lesson recorded: optimize prompts offline, confirm on holdout,
ship the baseline unless the win generalizes. Raw: `fixtures/prompt_opt_results.json`.

## Trace compilation, routing v2, intelligent caching (v0.4.0)

**Trace compilation** (`scripts/trace_compile_eval.py`): 60 content-recorded training
traces → learned keyword rules replace the ticket Infer node with a deterministic
`LearnedInfer` (provider fallback when rules don't confidently apply). Holdout (30):
baseline 20/30 correct, median 594 ms · compiled **17/30 correct, median 51 ms**,
24/30 solved with **no model call**, 6/30 fell back to inference. Trade-off quantified:
−10 pts accuracy for ~12× median latency on this task/model. Rules mimic the teacher
model's outputs (incl. its errors) — compilation preserves behavior, it doesn't improve judgment.

**Adaptive routing** (`scripts/router_eval.py`, learned policy in `fixtures/route_policy.json`):
SmolLM2-360M vs Qwen2.5-0.5B per category — billing 21% vs 68%, technical 92% vs 100%,
account 0% vs 63%, general 0% vs 16%; the small model was also *slower* per call
(880–1114 ms vs 681–1053 ms). Learned policy: **large model everywhere** for this pair;
routing to small would lose accuracy and gain nothing. Runtime escalation hardened with
degenerate-output detection (placeholder junk like `"string"` at confidence 1.0 now
escalates instead of being accepted — the SmolLM2 failure mode measured earlier).

**Caching tiers** (`scripts/semantic_eval.py`, daemon): exact cache repeat 639→19 ms
(prior round); single-flight coalescing — 20 concurrent identical requests → 1 leader
execution + 19 reuses, 27 ms wall; verified semantic cache (lexical Jaccard ≥0.5 in the
eval + schema validation before reuse): **5/8 paraphrase hits, 8/8 answers correct**,
misses fall through to execution. Semantic reuse remains lexical, not embedding-based.

**Scheduler**: adaptive concurrency governor (latency-EMA AIMD-lite over heavy nodes,
daemon-lifetime) bounds oversubscription; `aster doctor` now probes backend
capabilities. Streaming remains TTFT-measured, not token-streamed to callers.

**Durability hardening**: checkpoints now written per-chunk after ToolCall completion
(crash between action and level-end no longer risks duplication on resume; tool ids
are additionally idempotency-derived).

## Verified selective JIT + serious benchmark (v0.5.0, `scripts/serious_bench.py`)

Traces now record model/prompt/schema versions, schema-validity, semantic verification
(passed `verify` asserts), and `confirmed = schema-valid ∧ verified`. The learner compiles
**only from confirmed traces** with: ≥20 verified examples (≥5/class), per-token precision
≥0.85 with Wilson CI lower ≥0.6, contradiction bans, classifier reliability gate
(Wilson CI ≥0.8), input-domain guards, and model/prompt/schema version pinning
(any drift → live-inference fallback at runtime). `aster optimize` additionally applies a
**pre-set accuracy-loss margin** (default 5 pts, `ASTER_JIT_ACCURACY_MARGIN`, overridable):
if specialized correctness on held-out eval falls beyond the margin vs baseline, compilation
is rejected and rules reverted.

Serious benchmark: 600-example stratified set (train 300 / val 150 / test 152; rules learned
from train only, test untouched by learning). **Margin pre-declared in the script header
(5 pts) before any results.** Test-set arms (llama-server, identical prompts, interleaved):

| Arm | Correct | Valid | Avg ms | Median ms | Model calls* |
|---|---|---|---|---|---|
| RAW plain | 83/152 (54.6%) | 138 | 1041 | 1005 | 152 |
| RAW grammar | 91/152 (59.9%) | 152 | 1279 | 1025 | 152 |
| ASTER JIT off | 91/152 (59.9%) | 152 | 1178 | 1094 | 152 |
| ASTER JIT on | **92/152 (60.5%)** | 152 | **770** | 962 | 97 (55 deterministic) |

Verdict vs pre-set margin: **PASS** (loss −0.6 pts, i.e. a small gain, within the 5-pt budget).
Deterministic coverage 55/152 (36%), false-deterministic rate 6/55 (10.9%).
*JIT-on model-call counting in traces excludes LearnedInfer fallbacks (known artifact);
true count = 152 − 55 = 97. Note coverage is lower than the loose v0.3 learner (80%)
because verified-only + CI gates are stricter — selectivity working as intended.
Raw: `fixtures/serious_bench_results.json`.

## Semantic-cache safety / crash consistency / scheduler (v0.5.0 evals)

- **Semantic safety** (`scripts/semantic_safety_eval.py`, threshold 0.5): conflicting-intent
  and near-identical probes produced **0 semantic hits and 0 false hits** — hard paraphrases
  fall through to execution. Lexical cache is conservative by construction.
- **Crash injection** (`scripts/crash_eval.py`): process killed after the `act` checkpoint
  (audit 19→20); resume added **0 duplicate actions** (20→20), completed successfully.
- **Scheduler** (`scripts/scheduler_bench.py`, concurrency 1/2/4/8 on 4-slot llama-server):
  no monotonic scaling on this CPU-bound setup (trial speedups conc4-vs-conc1: 0.80× cold,
  1.48× warm; conc8 erratic). The adaptive governor is daemon-lifetime and cannot be
  measured by cold subprocess trials — its effect requires sustained daemon load (future work).

## Risk-controlled certification + serious benchmark v2 (v0.6.0, `scripts/serious_bench2.py`)

Certification: thresholds tested in a **pre-declared fixed sequence** [2,1,3,4,5,6,8,10] on a
separate 1,000-example calibration set; first τ whose one-sided 95% Clopper–Pearson upper
bound ≤ 5% certifies. (Validation point-estimates were measured NOT to survive template
shift — val 0% error while calibration was 9.6% — hence selection moved to calibration
with fixed-sequence control.) Learner hardened: stopword-filtered tokens, deterministic
pair ordering, class-balance cap (3× smallest class), token gates (support ≥4,
precision ≥0.90, Wilson ≥0.65), contradiction bans. First run **refused** (UCB 52% →
12.2% after fixes); final rules **CERTIFIED**: τ=1, 294 accepted, 0 errors, UCB 1.01%.

Template-disjoint test (243, measured once; margin gate uses validation only):
RAW plain 47.7% · RAW grammar 49.8% · ASTER off 49.4% · **ASTER on (certified) 50.6%**,
deterministic coverage 19/243 (7.8%), **false-deterministic 0/19** (guarantee held on test),
McNemar JIT-on vs off: discordant 4–0, exact p=0.125 (not significant; direction favors JIT).

Economics (full collection measured once at ~412 s for the 300 real llama-server training
traces; the saved fixture reused those traces, so its incremental `collect_ms` is null/0 and
its economics block is re-annotated with the full cost): learning = 412 s collection + 0.24 s
optimize; saving 79 ms/request at the median (112 ms at the mean) over 7.8% deterministic
coverage → break-even ≈ **5,200 requests** (median-based; ≈3,700 mean-based); measured token
reduction ≈12,400 per 1,000 requests. Net benefit is **negative at N=1,000** (−333 s
median-based) and turns positive only past ~5.2k requests — certified selectivity trades
coverage for a *proved* error bound; the loose v0.3 learner (36% coverage, 10.9%
false-deterministic) would not certify at 5% (its UCB at n=55 is ~21%).

Semantic cache v2 (per-entry adaptive thresholds + sampled verification): paraphrase hits
8/8 correct at evaluation threshold 0.5; conflicting-intent safety probes (threshold 0.5)
produced **0 semantic hits and 0 false hits** (the conservative lexical gate refuses
under-similar probes rather than guessing; only 4/8 safety probes were answered correctly
by the mock baseline).

## Fresh unseen real-world task: returns triage (v0.6.0, 2026-12-15, `scripts/fresh_realworld_eval.py`)

Task generated at run time from a fresh random seed: invented company (Dresdeav
Outfitters), product catalogue, order IDs (`XZ-####`), four random route codes
(damaged→CBZ, wrong_item→X5R, late→XGU, other→QVL), policy and 60 balanced customer
emails; not from any public dataset or prior fixture (`fixtures/fresh_realworld_dataset.json`,
scenario `fresh-20261215T155503Z-cfa6`). Ground truth comes from the generator. Same
model/backend/prompt bytes for all arms (Ollama `/v1/chat/completions`, temperature 0,
max_tokens 256, repeat_penalty 1.1), warmups excluded, arm order rotated per example.

| Model | Arm | Correct | Valid / returned | Silent wrong | Refused | Invalid | Precision of returned | Mean ms | Median ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | RAW_PLAIN | 10/60 (16.7%) | 56/60 | 46 | 0 | 4 | 17.9% | 995.9 | 919.9 | 1332.0 |
| Qwen2.5-0.5B-Instruct | RAW_GRAMMAR | 15/60 (25.0%) | 60/60 | 45 | 0 | 0 | 25.0% | 1015.5 | 932.6 | 1420.1 |
| Qwen2.5-0.5B-Instruct | ASTER_SCHEMA | 15/60 (25.0%) | 60/60 | 45 | 0 | 0 | 25.0% | 1051.2 | 957.1 | 1320.5 |
| Qwen2.5-0.5B-Instruct | **ASTER_VERIFIED** | 15/60 (25.0%) | 18/60 | **3** | **42** | 0 | **83.3%** | 1029.9 | 944.1 | 1374.9 |
| SmolLM2-360M (`smol-aster`) | RAW_PLAIN | 5/60 (8.3%) | 14/60 | 9 | 0 | 46 | 35.7% | 2578.7 | 2792.2 | 6837.4 |
| SmolLM2-360M (`smol-aster`) | RAW_GRAMMAR | 15/60 (25.0%) | 60/60 | 45 | 0 | 0 | 25.0% | 1206.4 | 1102.6 | 1657.7 |
| SmolLM2-360M (`smol-aster`) | ASTER_SCHEMA | 15/60 (25.0%) | 60/60 | 45 | 0 | 0 | 25.0% | 1267.6 | 1174.6 | 1677.5 |
| SmolLM2-360M (`smol-aster`) | **ASTER_VERIFIED** | 15/60 (25.0%) | 36/60 | **21** | **24** | 0 | **41.7%** | 1267.2 | 1171.2 | 1707.6 |

- Definitions: *valid/returned* = schema-valid records delivered; *silent wrong* =
  schema-valid record with a wrong field (dangerous, no error raised); *refused* =
  ASTER `verify` rejected a policy-invariant violation with a loud error; *invalid* =
  unparseable/schema-invalid raw output. *Precision of returned* = correct / returned.
- RAW_GRAMMAR vs ASTER_SCHEMA: identical model outputs on 59/60 (Qwen) and 52/60
  (SmolLM) examples (Ollama slot nondeterminism); repair fired 0 times. ASTER_SCHEMA
  adds +3.5% / +5.1% mean latency and matches raw grammar's accuracy exactly.
- ASTER_VERIFIED runs the same 60 inference calls as ASTER_SCHEMA (verify is
  post-inference); daemon error responses omit usage, so token totals are captured only
  for returned rows (Qwen 5,742/493; SmolLM 12,717/1,346). Returned/refused: 18/42
  (Qwen), 36/24 (SmolLM).
- Verify caught: Qwen 36 route/issue mismatches (`route CBZ` on non-damaged issues),
  3 late-route mismatches, 3 wrong_item-priority mismatches. Remaining 3 silent wrong
  were internally consistent `other`→`wrong_item` misclassifications. SmolLM: 21
  wrong_item-priority + 3 route mismatches refused; 21 silent wrong were internally
  consistent (expected classes: `late` 14, `other` 7).
- Exact paired McNemar on correctness, ASTER_VERIFIED vs RAW_GRAMMAR: 15 both / 0 only
  ASTER / 0 only raw / 45 neither, p=1.0 (same 15 correct answers; all 15 survive
  verify). ASTER_VERIFIED vs RAW_PLAIN: 5 only ASTER / 0 only raw on Qwen (both 10,
  neither 45, p=0.0625) and 10 only ASTER / 0 only raw on SmolLM (both 5, neither 45,
  p=0.002); RAW_GRAMMAR vs RAW_PLAIN has the same discordant counts.
- Reading: on this fresh task the tiny models are weak (25% accuracy). Raw
  llama+grammar and ASTER deliver the same correct answers; ASTER's verify cuts silently
  delivered wrong records 45→3 (−93%, Qwen) and 45→21 (−53%, SmolLM), raising precision
  of returned records from 25% to 83.3% / 41.7% at +1.4–5.0% mean latency over raw
  grammar, at the cost of explicit refusals that need fallback. Raw plain without
  grammar is far worse (especially SmolLM: 14/60 valid, p95 6.8 s from degenerate
  generation). ASTER is the better execution layer; equivalent guards in raw llama.cpp
  would have to be hand-written.

## Four-arm Cognitive JIT, dataset600 (2026-12-16, `scripts/jit_verify_bench.py`)

Pre-set acceptable accuracy-loss margin: **5 percentage points**, declared in the
script before any results. Protocol: dataset600 train 300 → content-recorded
`confirmed` traces only (189/300 succeeded); val 148 → 20-example holdout gate +
calibration (106 accepted, 0 errors, one-sided 95% Clopper–Pearson UCB 2.79% ≤ 5%,
τ=2, trained_on=80); test 152 measured once, never used for learning. Arms rotated per
example; identical model (Qwen2.5-0.5B-Instruct via Ollama `/v1`), prompt, schema,
temperature 0. This is a **template-mixed** split and is not combined with the
60-task returns-triage numbers above: different task, labels, and protocol.

| Arm | Correct | Accepted (precision) | Refused | Deterministic (0 calls) | False deterministic | True calls* | Mean / median / p95 ms |
|---|---|---|---|---|---|---|---|
| RAW_GRAMMAR | 101/152 (66.4%) | 152 (66.4%) | 0 | 0 | — | 152 | 951 / 857 / 1654 |
| ASTER_VERIFIED | 101/152 (66.4%) | 101 (100%) | 51 | 0 | — | 152 | 956 / 857 / 1639 |
| ASTER_JIT | 105/152 (69.1%) | 152 (69.1%) | 0 | 23 (15.1%) | 0/23 | 129 | 844 / 768 / 1736 |
| ASTER_JIT_VERIFY | 106/152 (69.7%) | 106 (100%) | 46 | 23 (15.1%) | 0/23 | 129 | 837 / 785 / 1781 |

\* The raw fixture (`fixtures/jit_verify_bench_results.json`) reports VERIFIED=101 and
JIT_VERIFY=83 `model_calls` because daemon error rows carry `model_calls: None`. A
verify refusal occurs *after* its inference call, so true call counts are 152 and 129.
Do not quote the fixture's raw sums for those arms.

- **Verdict vs pre-set margin: PASS.** JIT+verify 69.7% vs ASTER verified 66.4% is
  +3.3 pts, inside the 5-pt loss allowance. Holdout gate: 14/20 passed, fallback
  0.30, false-deterministic 0.0 (both artifacts, certified).
- Exact paired McNemar on correctness: JIT vs VERIFIED 100 both / 5 only-JIT / 1
  only-verified / 46 neither, p=0.109; JIT_VERIFY vs VERIFIED 101/5/0/46, p=0.03125
  uncorrected (not significant after Bonferroni over 3 comparisons, α=0.0167; only 5
  discordant pairs); RAW vs VERIFIED 101/0/0/51, p=1.0 — verified mode's correct set
  is identical to raw grammar's (verify turns wrong answers into refusals).
- **0/23 false-deterministic is not proof of ≤5% risk:** the one-sided 95%
  Clopper–Pearson upper bound for 0/23 is 12.2%. The ≤5% statement rests on the
  calibration sample (0/106, UCB 2.79%).
- **Economics:** deterministic execution saved 23 calls per 152 requests (0.151
  calls/request). Collection alone cost 300 train inferences, so break-even is
  ≈300/0.151 ≈ 1,980 requests — before the 49 s compile and calibration calls. At
  N=152 this run is net-negative by ≈277 calls. Never report collection as 0.
- Mean latency improves ~12% in JIT arms; p95 does not (1736–1781 vs 1639–1654 ms),
  so no tail-latency claim.
- Template-mixed, not template-disjoint, and a single run on one backend: the
  certified v2 numbers in section 6 of `docs/AUDIT.md` (19/243 deterministic,
  50.6% vs 49.4%, p=0.125) remain the honest out-of-distribution ceiling.

## Protocol for future claims

Same model/version, prompts, temperature, dataset, hardware; report task +
verified success, p50/p95 latency, tokens, calls, failures, compile cost
amortized over N runs (break-even `N = C_compile/(C_baseline−C_optimized)`,
only when denominator > 0), fallback rate, cost per success, raw JSON retained.
No numbers in this file may be quoted as inference speedups: mock numbers measure
ASTER overhead; real numbers measure one tiny CPU model on one machine.
