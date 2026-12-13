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

## What ASTER adds beyond llama.cpp

Typed language/checker (unknown fields, undefined vars rejected pre-flight),
effects + budgets (timeout/model-calls/tokens enforced), verify invariants,
guarded Cognitive JIT with fallback, hashed trace/audit history, approval-gated
tools, one CLI for check/run/trace/optimize/bench. llama.cpp is the engine;
ASTER is the application-execution layer above it. Neither replaces the other.
