# Benchmarks

Run: `aster bench examples/ticket.ast --runs 20` (mock provider).

What it measures: ASTER overhead only (parse→check→IR→schedule→mock complete),
baseline vs statically-optimized graph, per-run model calls, provider-reported
tokens, compile cost, break-even N (only if denominator > 0), plus a
machine-readable JSON line. Mock numbers say nothing about real inference
latency and must never be quoted as model speedups.

Protocol for real claims (required before any performance statement):
same model/version, prompts, temperature, dataset, hardware; report task
success + verified success, p50/p95 latency, tokens, calls, compile cost
amortized over N runs, fallback rate, and cost per success. All raw results
in machine-readable form.

Benchmark suites planned (see blueprint Part XII): A structured classification,
B recurring analysis, C multi-step research, D parallel scheduling, E
specialization with negative (must-fallback) cases, F cache correctness.
v0.1 ships the harness + D/E primitives (levels, parallel example, holdout
validation); full datasets are future work. No numbers are fabricated in this repo.
