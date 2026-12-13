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

## Protocol for future claims

Same model/version, prompts, temperature, dataset, hardware; report task +
verified success, p50/p95 latency, tokens, calls, failures, compile cost
amortized over N runs (break-even `N = C_compile/(C_baseline−C_optimized)`,
only when denominator > 0), fallback rate, cost per success, raw JSON retained.
No numbers in this file may be quoted as inference speedups: mock numbers measure
ASTER overhead; real numbers measure one tiny CPU model on one machine.
