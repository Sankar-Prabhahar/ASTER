# ASTER vs raw llama.cpp (llama-server) — measured comparison

Same weights (Qwen2.5-0.5B-Instruct Q4_K_M), same machine (CPU-only), 2026-12-13.
Script: `scripts/compare_llama.py`. Temperature 0 throughout.

## Results

| Path | n | Valid JSON | Correct category | Median latency | Total |
|---|---|---|---|---|---|
| ASTER via llama-server (grammar+validation+repair) | 6 | 6/6 | **5/6** | 1523 ms | 18.4 s (incl. 7.0 s + 5.4 s cold first calls) |
| Raw llama-server, plain prompt | 10 | 10/10 (lenient extract) | 5/10 | 1332 ms | 14.2 s |
| Raw llama-server + json_schema grammar | 6 | 6/6 | 3/6 | 1270 ms | 7.8 s |
| ASTER via Ollama (same weights) | 6 | 6/6 | 5/6 | 560 ms steady-state | 14.4 s (incl. 11.6 s cold load) |
| ASTER overhead (mock, incl. process spawn) | 6 | 6/6 | 6/6 heuristic | 49 ms | 0.3 s |

## Reading

- **Raw llama is faster per call** (median ~1.27–1.33 s vs ASTER-on-llama ~1.52 s):
  ASTER's tax is process spawn (~50 ms end-to-end with mock), a larger prompt
  (schema included → more prefill), and validation/repair. In-process pipeline
  overhead measured by `aster bench` (mock) is ~1 ms.
- **ASTER is more correct on these cases** (5/6 vs raw-grammar 3/6, same 6 emails,
  same model): the schema is visible in ASTER's prompt and enum membership is
  enforced+repaired. Small n — treat as suggestive, not proof.
- **Validity guarantees differ in kind**: raw plain mode has no contract (in earlier
  testing with longer prompts this model degenerated to `GGGG…`); ASTER rejects
  empty/out-of-enum/out-of-bounds output and repairs once with feedback, then fails
  loudly instead of returning plausible junk.
- **Parallel DAG ≠ faster on a single-model CPU server**: ASTER `parallel.ast`
  (2 infers) took 3.7 s vs 1.1 s for two short sequential singles (different output
  sizes; the server serializes anyway). DAG parallelism pays off with multi-slot /
  multi-model backends, not here.
- **Backend caveat**: llama-server b12343 (dev) intermittently 500s on grammar
  requests after repeated use (see BENCHMARKS.md); this run's first 6 ASTER calls
  were clean. Ollama `/v1` was clean across the full matrix.

## v0.3.0 full comparison (2026-12-13, `scripts/compare_full.py`, n=150 unless noted)

| Path | Valid | Correct | Avg ms | Median ms |
|---|---|---|---|---|
| Raw llama-server, plain prompt | 150/150 | 47 (31.3%) | 1426 | 1364 |
| Raw llama-server + grammar | 150/150 | 47 (31.3%) | 1515 | 1460 |
| ASTER via llama-server (first 30, fresh server) | 30/30 | 12/30 (40%) | 1429 | 1390 |
| ASTER via Ollama (same weights) | 150/150 | **93 (62.0%)** | 817 | 731 |

Timed capability demos (same run):
- Optimizer: 9 → 5 IR nodes (dead pure eliminated, fold+CSE+DCE), semantics preserved.
- Routing: low-confidence escalation recorded in trace (`escalations=1`, mock-verified mechanism).
- Checkpoint/resume: resume 49 ms, `model_calls=0`, completed `act` not re-executed.
- Daemon exact cache: repeat request **639 ms → 19 ms**, identical result.
- ASTER overhead on the *same* backend (llama): avg parity with raw (1429 vs 1426 ms);
  median +26 ms. ASTER does not slow inference down materially; it also does not speed
  the model up. Backend differences dominate (Ollama path ~2× faster than this
  llama-server config on this CPU).
- Caveat: ASTER@llama subset is the first 30 dataset rows (shuffled, so roughly
  representative) on a fresh server; the b12343 grammar degradation appears after
  sustained mixed-schema load (previous sessions), ASTER's fallback chain absorbs it
  at extra latency. Raw grammar accuracy (31.3%) < ASTER/Ollama (62%) confounds
  backend with prompting — the ablation (`docs/BENCHMARKS.md`) isolates prompting
  (schema-in-prompt) as the cause on a single backend.

## v0.4.0 full comparison (2026-12-13, `scripts/compare_v04.py`)

| Path | n | Valid | Correct | Avg ms | Median ms |
|---|---|---|---|---|---|
| Raw llama, plain | 150 | 150 | 47 (31.3%) | 1424 | 1346 |
| Raw llama, grammar | 150 | 150 | 47 (31.3%) | 1375 | 1351 |
| ASTER via llama (fresh server) | 30 | 30 | 12 (40%) | 1264 | 1250 |
| ASTER via Ollama (same weights) | 150 | 150 | **93 (62.0%)** | 757 | 667 |
| ASTER trace-compiled via llama (holdout) | 30 | 30 | 17 (56.7%) | 293 | **53** |

Live demos this run:
- **Routing:** SmolLM2's degenerate output (confidence 1.0, findings `["string",…]`)
  was detected and escalated to Qwen (`escalations=1`), returning a real analysis in 13.5 s total.
- **Trace compilation:** 24/30 holdout cases needed **no model call** (median 53 ms vs
  ~1250 ms uncompiled on the same backend — ~24× median latency), 6/30 fell back to inference.
- **Optimizer:** 9 → 5 IR nodes (fold/CSE/DCE). **Checkpoint resume:** 45 ms, `model_calls=0`.
- **Parallel (4 slots):** trial 1 (cold) 1.31×, trial 2 (warm) **2.81×** vs sequential.
- ASTER@llama showed no grammar-500 degradation in the first 30 calls on a fresh server
  (compact prompt + fallback chain); sustained-load degradation remains a backend property.

## Zero-bias comparison (2026-12-13, `scripts/compare_fair.py`, n=150/all arms)

Protocol: single fresh llama-server for every arm; **byte-identical system/user prompts**
(ASTER's exact generated prompt sent verbatim to raw HTTP); same temp/max_tokens/
repeat_penalty; arm order rotated per example to cancel server drift; identical strict
scoring function; errors counted on all arms.

| Arm | Valid | Correct | Avg ms | Median ms | Model calls |
|---|---|---|---|---|---|
| RAW + grammar (identical prompt) | 150/150 | 82 (54.7%) | 1049 | 916 | 150 |
| RAW plain (identical prompt, no grammar) | 137/150 (91.3%) | 76 (50.7%) | 972 | 893 | 150 |
| ASTER CLI (subprocess) | 150/150 | 82 (54.7%) | 1064 | 983 | 150 |
| ASTER daemon (persistent) | 150/150 | 82 (54.7%) | 1005 | 934 | 150 |

**Zero-bias conclusions:**
1. With identical prompts, ASTER accuracy **equals** raw+grammar exactly (82/150).
   The earlier 62%-vs-31% gap was prompting (schema-in-prompt), now controlled away —
   confirmed independently by the ablation (grammar-only = plain; +schema-in-prompt = jump).
2. ASTER's runtime (validation/repair/verify) adds **zero** accuracy on top of identical
   prompt+grammar here; repair fired 0 times (grammar outputs were already valid).
3. Grammar's isolated contribution under identical prompt: validity 91.3% → 100%,
   correct 76 → 82. ASTER obtains grammar-level validity by construction; a raw caller
   must know to ask for it (and on plain mode loses 13/150 to format drift).
4. ASTER latency tax on the same backend: CLI +15 ms avg (spawn partially offset by
   rotation noise), daemon ≈ parity (−44 ms avg vs raw-grammar, within noise).
   ASTER overhead is 0–6% — not the differentiator; features are.
5. Cross-backend note: identical-prompt accuracy here (54.7% on llama.cpp) vs 62.7%
   on Ollama in the ablation — backend grammar/slot behavior shifts outputs even at
   temp 0. Report backends with every number.

## What ASTER adds beyond llama.cpp

Typed language/checker (unknown fields, undefined vars rejected pre-flight),
effects + budgets (timeout/model-calls/tokens enforced), verify invariants,
guarded Cognitive JIT with fallback, hashed trace/audit history, approval-gated
tools, one CLI for check/run/trace/optimize/bench. llama.cpp is the engine;
ASTER is the application-execution layer above it. Neither replaces the other.
