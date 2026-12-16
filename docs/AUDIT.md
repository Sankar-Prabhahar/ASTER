# ASTER Audit — December 2026

**Scope:** correctness, robustness, safety, performance, and real-world readiness of
ASTER at commit `ff5a00c` (v0.6.0 plus the fresh real-world benchmark).
**Method:** source review, targeted black-box probes against a release build of the
baseline commit and of the fixed tree, plus new unit/integration tests. No claim here
comes from a single run without a reproduction command or test.

**Verdict in one paragraph:** ASTER's type/effect layer and workflow mechanics are
real, but the audit found three high-severity correctness/safety defects: stale-value
injection through checkpoint resume, a UTF-8 panic in model-output extraction, and
model-call budgets that both over-counted tool calls and under-counted real provider
HTTP attempts. It also found workflow timeouts that did not bound in-flight calls,
an unenforced `max_input_tokens`, silently ignored `min_confidence`, unsafe arithmetic,
and documentation that overstated several guarantees. All of the above are fixed and
covered by regression tests. The remaining large caveat is unchanged: on the fresh
unseen 60-task benchmark, ASTER did not beat raw grammar-constrained inference on
accuracy; its verified mode trades coverage for precision. A follow-up (section 7) moved
budget enforcement to pre-call reservation and tested a stronger lexical verifier: it
removed the measured false accepts on a fresh scenario by refusing them, without changing
the model's underlying accuracy, and it is not yet evidence of generalization to unseen
phrasing. A third follow-up (7.3) ran the four-arm JIT comparison on dataset600 under a
pre-set 5-point margin: JIT+verify passed the margin with 15.1% deterministic coverage
and 0/23 false-deterministic on test, but collection cost makes it net-negative below
≈2,000 requests and the split is template-mixed. A fourth (7.4) added daemon token
auth and deterministic security regression tests. ASTER is a runtime with useful safety
and determinism features, not a model-accuracy improvement.

---

## 1. Baseline and verification

Environment: Windows, Rust release build, 7.8 GB RAM. Baseline worktree at `ff5a00c`
was built separately; both binaries were exercised with identical inputs.

| Check | Baseline (`ff5a00c`) | After audit |
|---|---|---|
| `cargo fmt --check` | pass | pass |
| `cargo clippy --all-targets -- -D warnings` | pass | pass |
| `cargo test --release` | 20 integration tests, 0 unit | 42 integration + 3 unit = 45, all pass |
| Release build | pass | pass |

The fresh real-model benchmark committed at `ff5a00c` was **not** rerun for this audit:
the fixes do not change model prompts, decoding, or validation semantics, and rerunning
it would require loading models on a 7.8 GB machine without adding evidence about the
fixed defects. Its results are reported in section 6 as the current real-world ceiling.

---

## 2. Findings fixed in this audit

### F1 — Critical: checkpoint resume injected stale values from a different program

**Evidence (baseline):** run workflow A (`schema T { a: Text }`, instruction `A`) with
`--checkpoint-dir`, then run workflow B (same workflow name/input, instruction `A`,
`schema T { a: Text b: Text }`) with `--resume-from A.json`. Baseline exited 0,
reported `model_calls=0`, and returned A's value `{"a":"hello"}` — a value that does
not satisfy B's schema. Resume only compared `input_hash`; the stored `workflow` field
was never checked. Checkpoint writes also discarded I/O errors with `let _ =`.

**Fix:** checkpoints now bind and validate `input_hash`, workflow name, a graph hash
covering the lowered graph, schema declarations and enum domains, and node count.
Malformed/legacy checkpoints are rejected with a clear error; completed node ids are
validated against the graph; checkpoint write failures fail the run. Format version 2.

**After:** the same probe exits 1 with
`checkpoint workflow graph mismatch: checkpoint was created for a different program revision`.
Regression tests: `audit_checkpoint_is_bound_to_graph_and_write_errors_surface`,
`audit_checkpoint_rejects_schema_change_even_with_identical_workflow` (the latter
changes only a schema, keeping the lowered graph identical, to prove schema binding).

### F2 — Critical: `extract_json` panicked on trailing non-ASCII prose

**Evidence (code + unit reproduction):** the extractor tried every byte suffix
`&text[start..end]`; when `end` landed inside a multi-byte UTF-8 character (for example
`{"a":1} 中`), Rust panicked on the non-char-boundary slice. It was also O(n²).

**Fix:** parse the first JSON value with `serde_json::Deserializer::from_str(...)
.into_iter()`; the fallback trims only on UTF-8 character boundaries. Fences and prose
are still tolerated.

**After:** unit test `extract_json_is_utf8_safe_and_handles_prose_and_fences` covers
trailing Chinese text, fenced JSON, surrounding prose, malformed input, and returns an
error rather than panicking.

### F3 — High: model-call budgets were wrong in both directions

**Evidence (baseline):**
- A workflow containing only `act echo` with `budget { max_model_calls: 0 }` failed with
  `budget exceeded: max_model_calls=0 would be exceeded`, although no model is called.
- A workflow with `max_model_calls: 1` whose single `infer` made **4 HTTP requests**
  (grammar attempt, grammar retry, `json_object`, capped plain) exited 0 and reported
  `model_calls=1`. Repair attempts and fallback-provider escalation were also counted
  as one call.

**Fix:** `Completion`/`RawCompletion` carry the number of actual provider HTTP attempts;
runtime accounting sums them per node (including repair retries, escalation, and each
provider's internal fallback chain). Pre-checks count only `infer`/`decide` as at least
one call; tool calls are not charged. Post-call checks fail the run when the actual
count exceeds the budget. The chunk-level pre-check failure now stops the workflow
instead of only the chunk loop.

**After:** the same 4-request probe fails with
`budget exceeded: max_model_calls=1 exceeded (used 4)`; a tool-only workflow with
`max_model_calls: 0` succeeds with `model_calls=0`. Regression tests:
`audit_tool_only_workflow_uses_zero_model_calls_budget`,
`audit_model_call_budget_counts_escalation`,
`audit_provider_fallback_chain_counts_each_http_attempt`.

**Residual (follow-up hardening):** this audit originally only counted attempts after
the fact. A follow-up change (section 7) moves enforcement into the provider: a shared
`CallBudget` reserves one call **before each HTTP attempt**, reserves a prompt-token
estimate per attempt, caps the request's `max_tokens` by the remaining output allowance,
and cancels parallel siblings before their next call. Missing `usage` keeps the estimate
charged rather than freeing it. The remaining limitation is estimate quality, not
accounting: the prompt charge is `chars/4` (there is no tokenizer in the runtime), so an
adversarial backend can still receive a prompt larger than the estimated charge; it just
cannot make additional calls after the budget is exhausted.

### F4 — High: workflow timeout did not bound an in-flight provider call

**Evidence (baseline):** with `budget { timeout: 300ms }` and a local endpoint that
sleeps 3 s, baseline blocked for **3.10 s** and only then reported
`workflow timeout exceeded`. The provider used a fixed 180 s `ureq` timeout; the runtime
checked elapsed time only between levels/chunks.

**Fix:** a monotonic `Deadline` is created from the workflow budget and passed through
`execute_heavy`/`execute_learned` into `complete_structured`/`complete_choice`. Each
provider HTTP attempt gets the remaining budget (clamped to ≥1 ms); the fallback chain
stops when the remaining budget is exhausted. Timeouts are clamped to a 7-day maximum
at runtime, and the checker rejects non-positive, non-finite, or >7-day timeouts.

**After:** the same probe fails in **0.39 s**. Regression test:
`audit_workflow_timeout_bounds_inflight_provider_call` (slow local TCP listener;
asserts <1.8 s).

### F5 — High: `max_input_tokens` was parsed, documented, and never enforced

**Evidence (baseline):** `budget { max_input_tokens: 1 }` with a long input exited 0 and
reported a successful model call.

**Fix:** provider-reported prompt tokens are accumulated and checked against the budget.
The checker rejects `max_input_tokens <= 0`. Follow-up hardening (section 7) reserves an
estimated prompt charge before each HTTP attempt, so a prompt that cannot fit is rejected
before any request is sent; the estimate is reconciled with actual usage afterwards.

**After:** the same probe fails with
`budget exceeded: max_input_tokens=1 exceeded (used 4)`. The preemptive test
`audit_input_budget_rejects_before_http_attempt` uses a counting HTTP stub and asserts
that **zero** requests are sent; `audit_actual_prompt_tokens_over_budget_fail_after_call`
covers the case where actual usage exceeds the per-attempt estimate.

### F6 — High: invalid budgets and no-op `min_confidence` passed the checker

**Evidence (baseline):** a workflow with
`budget { max_input_tokens: 0 max_output_tokens: 0 max_concurrency: 0 max_model_calls: 0 }`
and `infer ... max_output_tokens: 0` returned `check: OK`. A single-provider
`min_confidence: 0.999` whose schema had no numeric `confidence` field also checked OK
and silently did nothing: the runtime only acts on the threshold when a fallback
provider exists and a numeric `confidence` field is present.

**Fix:** new diagnostics:
`TYPE051` (`max_input_tokens <= 0`), `TYPE052` (`max_output_tokens <= 0`),
`TYPE053` (`max_model_calls < 0`), `TYPE054` (`max_concurrency == 0`),
`TYPE055` (timeout not positive/finite/≤7 days), `TYPE056` (infer-level
`max_output_tokens <= 0`), `TYPE057` (`min_confidence` without fallback),
`TYPE058` (`min_confidence` without a numeric `confidence` field). `max_model_calls: 0`
remains valid (tool-only/compute-only workflows).

**After:** the invalid-budget probe returns 4 errors and exit 2; the `min_confidence`
probe returns `TYPE057` + `TYPE058`. Regression test:
`audit_checker_validates_budgets_min_confidence_and_unverified_returns`.

### F7 — Medium: arithmetic silently produced wrong values or panicked

**Evidence (baseline):** `7.0 / 2.0` evaluated to integer `3`; `7 / 0` returned `0`;
`Float - Float` and `Float * Float` truncated to Int; non-numeric operands became `0`;
Int overflow wrapped in release/panicked in debug; `abs(i64::MIN)` panicked;
`clamp_int(5, 10, 1)` panicked. Type inference also typed every `+ - * /` as Int, so a
`Float` division could not type-check at all (`TYPE050`).

**Fix:** `eval_binop` returns `Result`; integer operations use `checked_add/sub/mul/div`;
division by zero, non-finite float results, inverted `clamp_int` bounds, and `abs`
overflow are errors; Float arithmetic preserves fractional results; `+` keeps Text
concatenation (including Text + Float); type inference uses operand types for `+ - * /`
and resolves schema field types (for example `ticket.priority` is Int).

**After:** baseline `check` of `let y = compute x / 2.0; return y` (`-> Float`) fails
`TYPE050`; fixed tree checks OK and runs `{"x":7.0}` to `3.5`. Baseline `x / 0` prints
`0`; fixed tree exits 1 with `division by zero`. Unit test
`arithmetic_is_checked_and_float_aware` covers the rest.

### F8 — Medium: daemon accepted unbounded request bodies

**Evidence (code):** `handle_conn` trusted `Content-Length` and read until that many
bytes arrived, with no upper bound, allowing a local client to grow daemon memory.

**Fix:** 8 MiB body cap (413 response), `checked_add` for header+body length, and a
correct reason phrase for 413. Regression test:
`audit_daemon_rejects_oversized_request_body` starts the real `aster serve --mock`
binary, sends a 999,999,999-byte declared body, and asserts a 413 response.

### F9 — Medium: unverified `Candidate<T>` return was silent

**Evidence (baseline):** `let t = infer ...; return t` with no `verify` checked OK with
no warning, despite the language docs claiming nothing silently converts generated data
into a verified result. `types_compatible` still intentionally accepts
`Candidate<T>`/`Verified<T>` → `T`.

**Fix:** `WARN003` is emitted when a returned expression is still
`Candidate<T>`: schema shape was checked, domain semantics were not, and the trace cannot
teach the JIT. The compatibility hole is retained deliberately (breaking it would reject
existing programs and benchmark scripts), and the docs now state this explicitly.

**After:** `aster check` returns exit 0 with `WARN003`. This is a mitigation, not a
type-safety fix; see section 4.

### F10 — Documentation/version drift

`Cargo.toml` still described v0.1; README, LANGUAGE, ARCHITECTURE, SECURITY,
COGNITIVE_JIT, COMPILER and RESEARCH carried v0.1 labels; LANGUAGE said semantic caching
was “not shipped” while v0.6 ships an opt-in daemon cache; budget and checkpoint
documentation overstated guarantees. These are corrected in the same commit, including
the honest limitations above. This audit report is linked from the README.

---

## 3. Before/after summary

| Probe | Baseline | After |
|---|---|---|
| Tool-only workflow, `max_model_calls: 0` | rc 1, false budget error | rc 0, `model_calls=0` |
| Invalid/zero budgets (`check`) | rc 0, OK | rc 2, 4 errors (TYPE051/052/054/056) |
| `max_input_tokens: 1` with long input | rc 0, success | rc 1, exceeded (used 4) |
| `min_confidence` without fallback/field | rc 0, OK (silent no-op) | rc 2, TYPE057 + TYPE058 |
| Unverified Candidate return | rc 0, no warning | rc 0, WARN003 |
| `x / 0` | prints `0` | rc 1, `division by zero` |
| `7.0 / 2.0` typed `Float` | check fails TYPE050 | check OK, runs `3.5` |
| Changed schema, same graph, resume | rc 0, stale `{"a":"hello"}` | rc 1, graph mismatch |
| 300 ms budget vs 3 s provider | 3.10 s, timeout at boundary | 0.39 s, deadline enforced |
| 4 HTTP attempts, `max_model_calls: 1` | rc 0, reported 1 call | rc 1, used 4 |
| Prompt exceeds `max_input_tokens` | request sent, then rc 1 | rc 1, **0** requests sent |
| Two parallel infers, `max_model_calls: 2` | both could spend | exactly 2 requests, then stop |
| Output cap sent to provider | workflow cap not applied | `max_tokens = min(remaining, cap)` |
| Provider response without `usage` | uncharged | prompt estimate stays charged |
| 1 GB declared daemon body | unbounded read | 413 at 8 MiB cap |
| Tests | 20 | 45 (42 integration + 3 unit) |

---

## 4. Remaining gaps (not silently fixed)

These are real and should stay on the roadmap. None of them invalidates the fixes above.

1. **Candidate return compatibility hole (highest remaining type-safety issue).**
   `return t` on an unverified `Candidate<T>` still compiles, now with `WARN003`. A
   breaking release should require `verify` or an explicit `unsafe`/`assume_validated`
   construct. This audit chose compatibility because existing examples and external
   scripts rely on compiling unverified workflows.
2. **Budgets are preemptive but estimate-based.** Calls and prompt tokens are reserved
   before each HTTP attempt (section 7), so a fallback chain or parallel siblings cannot
   make unbounded additional calls. Two limits remain: the pre-call token charge is
   `chars/4` with no tokenizer, and `max_tokens` is only a request parameter — a backend
   may ignore it. Actual usage is reconciled when present; when absent, the estimate stays
   charged. There is no monetary-cost budget, and cancellation stops siblings before their
   next call but cannot interrupt a request already in flight.
3. **`min_confidence` is only as good as the model's self-report.** The fresh benchmark
   showed SmolLM2-360M reporting confidence 1.0 on garbage; validation-failure
   escalation is the reliable trigger. `min_confidence` now fails loudly at compile time
   when it cannot work, but it does not make a weak model trustworthy.
4. **JIT/learned execution remains evidence-limited.** Rules are learned only from
   `confirmed` traces, but the fresh benchmark produced very few verified/confirmed
   examples and the JIT path was not re-benchmarked here. The certification statistics
   (Clopper–Pearson UCB) are only as meaningful as the trace sample and its
   distribution; template-disjoint and distribution-shift evaluation remains necessary.
5. **Semantic cache is lexical, daemon-only, and unbenchmarked in this audit.** It uses
   Jaccard token similarity with adaptive thresholds, schema validation, and sampled
   verification; it is not embedding-based. No accuracy claim is made here.
6. **Smaller confirmed rough edges:** `parse_int`/`parse_float` still return 0 on bad
   input; `min`/`max` coerce via `as_i64` (truncating Floats); comparisons on
   non-numeric operands return false rather than an error; `&&`/`||` behavior was not
   audited; the daemon has no authentication/TLS and is local-only by design.
7. **Security testing is not a pentest.** Section 7.4 adds deterministic regression
   tests (300 parser/checker mutants, ten malformed-provider classes, tampered
   checkpoints, a 100-run mock soak), but there is still no coverage-guided fuzzing,
   no long-duration soak, no adversarial tool-output testing, and no multi-user
   cache isolation analysis.
8. **Model accuracy ceiling is unchanged.** See section 6.

---

## 5. Reproduction

From the repository root:

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

The audit regression tests are in `tests/integration.rs` (prefix `audit_`) and unit
tests in `src/provider.rs` / `src/value.rs`. The black-box probes used a baseline
worktree at `ff5a00c` and the fixed build; representative commands:

```powershell
aster check badbudget.ast
aster run tool.ast --mock --input in_text.json
aster run intokens.ast --mock --input in_tokens.json
aster run divzero.ast --mock --input in_int.json
aster run ckpt_b.ast --mock --input in_ckpt.json --resume-from <checkpoint.json>
```

Timeout and provider-chain probes used a local Python HTTP server and
`ASTER_USE_REAL_PROVIDER=1`; the regression versions are self-contained in
`tests/integration.rs` and do not require Ollama.

---

## 6. Real-world status (unchanged, from `ff5a00c`)

Fresh unseen task (60 examples, 15 per class, template-disjoint), local models,
temperature 0, same prompts/backend for all arms:

| Model / arm | Correct | Schema-valid | Silent wrong | Refused | Precision | p50 / mean / p95 ms |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B RAW_PLAIN | 10/60 | 56/60 | 46 | 0 | 17.9% | 995.9 / 919.9 / 1332.0 |
| Qwen2.5-0.5B RAW_GRAMMAR | 15/60 | 60/60 | 45 | 0 | 25.0% | 1015.5 / 932.6 / 1420.1 |
| Qwen2.5-0.5B ASTER_SCHEMA | 15/60 | 60/60 | 45 | 0 | 25.0% | 1051.2 / 957.1 / 1320.5 |
| Qwen2.5-0.5B ASTER_VERIFIED | 15/60 | 18/60 | 3 | 42 | 83.3% | 1029.9 / 944.1 / 1374.9 |
| SmolLM2-360M RAW_PLAIN | 5/60 | 14/60 | 9 | 0 | 35.7% | 2578.7 / 2792.2 / 6837.4 |
| SmolLM2-360M RAW_GRAMMAR | 15/60 | 60/60 | 45 | 0 | 25.0% | 1206.4 / 1102.6 / 1657.7 |
| SmolLM2-360M ASTER_SCHEMA | 15/60 | 60/60 | 45 | 0 | 25.0% | 1267.6 / 1174.6 / 1677.5 |
| SmolLM2-360M ASTER_VERIFIED | 15/60 | 36/60 | 21 | 24 | 41.7% | 1267.2 / 1171.2 / 1707.6 |

McNemar correctness, ASTER_VERIFIED vs RAW_GRAMMAR: both 15, only-A 0, only-B 0,
neither 45, exact p=1.0 on both models. ASTER_SCHEMA was effectively identical to
RAW_GRAMMAR (59/60 agreement on Qwen, 52/60 on SmolLM) with +3.5%/+5.1% latency; zero
repairs fired. ASTER_VERIFIED does not reduce inference calls in this design: it runs
the model first and verifies afterward, so it saves errors, not calls. On Qwen it
converts 45 silent-wrong outputs into 42 refusals and 3 silent-wrong outputs; on SmolLM
it converts 45 into 24 refusals and 21 silent-wrong outputs. That is a precision/coverage
trade, not an accuracy gain.

**Practical conclusion:** raw llama.cpp/Ollama plus grammar-constrained decoding plus
application validation remains the responsible production choice today for plain
classification/extraction. ASTER is worth using when you need typed workflows,
`verify` gates, durable checkpoints, explicit budgets/timeouts, audit traces, or
certified deterministic JIT behavior. The audit fixed defects that made those guarantees
weaker than advertised; it did not turn a 0.5B model into a reliable classifier.

---

## 7. Follow-up hardening (P1–P4)

### 7.1 Preemptive budget enforcement

`CallBudget` is a single atomic budget shared by every node in a workflow run. Before each
provider HTTP attempt the provider reserves one call and an estimated prompt charge
(`chars/4`, minimum 1); if either reservation would exceed the limit, the attempt is
rejected **without sending a request**. Retries reserve the prompt again because they
resend it. The remaining output allowance is sent as the request's `max_tokens` (workflow
cap wins over per-node cap). Provider-reported usage reconciles the prompt reservation
after the response; a response without `usage` keeps the estimate charged. A budget error
is terminal: it does not escalate to a fallback provider. Parallel nodes share the same
counter; when one fails, siblings are cancelled before their next call, and the reported
`model_calls` is the authoritative counter, not a per-node sum.

| Probe | Result |
|---|---|
| Prompt estimate exceeds `max_input_tokens` | rc 1, **0** HTTP connections (`CountingHttp`) |
| Two parallel infers, `max_model_calls: 2` | exactly 2 requests, then terminal error |
| Workflow `max_output_tokens: 7` | request carries `max_tokens: 7` |
| Provider reports actual prompt tokens over budget | fails after that call; cannot unsend |
| Fallback chain, budget 3 | sends exactly 3 requests, then stops; budget 4 succeeds and reports 4 |
| Provider omits `usage` | estimate stays charged |
| Hostile usage (`prompt_tokens = i64::MAX`, or negative) | clamped/saturated: fails the budget or reports 0, never wraps or refunds |

Regression tests: `audit_input_budget_rejects_before_http_attempt`,
`audit_parallel_nodes_cannot_overspend_call_budget`,
`audit_output_cap_is_sent_to_provider`,
`audit_actual_prompt_tokens_over_budget_fail_after_call`,
`audit_provider_fallback_chain_counts_each_http_attempt`,
`audit_hostile_usage_cannot_wrap_or_refund_tokens`, and the unit test
`negative_or_missing_usage_never_refunds_budget`.

**Residual:** the estimate is not a tokenizer; a prompt can cost more than `chars/4`.
`max_tokens` is a request parameter that a backend may ignore. Cancellation cannot
interrupt a request already in flight. No monetary-cost budget exists.

### 7.2 False accepts and lexical verification

Two studies, both on the ticket-triage task.

**Offline re-scoring** (`scripts/verification_analysis.py`) applies verifier policies to
the predictions already recorded in the `ff5a00c` fresh 60-task run:

| Model / policy | Accepted | Correct | False accepts | Precision | Coverage |
|---|---|---|---|---|---|
| Qwen current verify | 18 | 15 | 3 | 83.3% | 30.0% |
| Qwen + keyword support | 15 | 15 | 0 | 100% | 25.0% |
| Qwen + keyword + normalization | 41 | 41 | 0 | 100% | 68.3% |
| Qwen normalization only | 60 | 41 | 19 | 68.3% | 100% |
| SmolLM current verify | 36 | 15 | 21 | 41.7% | 60.0% |
| SmolLM + keyword support | 15 | 15 | 0 | 100% | 25.0% |
| SmolLM + keyword + normalization | 30 | 30 | 0 | 100% | 50.0% |
| SmolLM normalization only | 60 | 30 | 30 | 50.0% | 100% |

The keyword policy is the implementable part and was added to the workflow's `verify`
block (`examples/ticket.ast`): a predicted issue needs lexical support in the email, and
`other` is rejected when concrete-issue wording is present. The normalization policy
requires conditionals/record update, which the current language does not express; it
remains offline evidence only. **All of these lists were chosen after looking at the same
60 rows, so the 100% figures are retrospective, not out-of-sample.**

**End-to-end on a new scenario** (fresh generator draw, same 60-task templates, 15 per
issue; one model at a time; identical prompt/backend):

| Model / arm | Correct | Accepted | False accepts | Refused | Precision | Mean ms |
|---|---|---|---|---|---|---|
| Qwen RAW_GRAMMAR | 18/60 | 60 | 42 | 0 | 30.0% | 950 |
| Qwen ASTER_VERIFIED | 18/60 | 22 | 4 | 38 | 81.8% | 967 |
| Qwen ASTER_STRICT | 19/60 | 19 | 0 | 41 | 100% | 940 |
| SmolLM RAW_GRAMMAR | 15/60 | 60 | 45 | 0 | 25.0% | 1197 |
| SmolLM ASTER_VERIFIED | 15/60 | 40 | 25 | 20 | 37.5% | 1218 |
| SmolLM ASTER_STRICT | 15/60 | 15 | 0 | 45 | 100% | 1241 |

Strict vs verified correctness was 18/1/0/41 (both/only-strict/only-verified/neither,
exact p=1.0) on Qwen and 15/0/0/45 (p=1.0) on SmolLM. Strict vs verified false accepts
was 0/0/4/56 (p=0.125) on Qwen and 0/0/25/35 (p<0.001) on SmolLM. In plain terms: strict
verification did not make the model reliably right more often: it added one correct row on
Qwen (18→19) and none on SmolLM, with exact McNemar p=1.0 in both cases, while converting
silent wrong answers into loud refusals. The SmolLM reduction is statistically clear but is entirely a
coverage-for-precision trade. Refused requests still perform one inference call, so no
call saving is claimed.

**Honesty limits.** The strict keyword lists come from the same generator's issue
templates, and the new scenario is a fresh random draw from those templates, not a
template-disjoint or distribution-shift test. With 0 errors in 19 accepted rows the
one-sided 95% Clopper–Pearson upper bound is about 14.6% (15 accepted: about 18.1%), well
above the pre-set 5% risk target. The result therefore supports a narrow claim: lexical
support checks can eliminate the measured false accepts when the domain vocabulary is
known, at the cost of coverage. It does not support a general accuracy or safety claim on
unseen phrasing. Section 6 remains the honest out-of-distribution ceiling.

### 7.3 Four-arm Cognitive JIT benchmark (dataset600)

Script: `scripts/jit_verify_bench.py`. Pre-set acceptable accuracy-loss margin: 5
percentage points (declared in the script before any results). Protocol: dataset600
train 300 → content-recorded `confirmed` traces only (189/300 succeeded); val 148 →
20-example holdout gate + calibration (106 accepted, 0 errors, one-sided 95%
Clopper–Pearson UCB 2.79% ≤ 5% target, τ=2, trained_on=80); test 152 measured once,
never used for learning. Arms rotated per example; identical model
(Qwen2.5-0.5B-Instruct via Ollama), prompt, schema, temperature 0. This is a
**template-mixed** split — train/val/test share templates — and is deliberately not
combined with section 6 or the 60-task benchmark.

| Arm | Correct /152 | Accepted | Refused | Deterministic (0 calls) | False deterministic | True calls* | Mean ms |
|---|---|---|---|---|---|---|---|
| RAW_GRAMMAR | 101 (66.4%) | 152 | 0 | 0 | — | 152 | 951 |
| ASTER_VERIFIED | 101 (66.4%) | 101 (100% precision) | 51 | 0 | — | 152 | 956 |
| ASTER_JIT | 105 (69.1%) | 152 | 0 | 23 (15.1%) | 0/23 | 129 | 844 |
| ASTER_JIT_VERIFY | 106 (69.7%) | 106 (100% precision) | 46 | 23 (15.1%) | 0/23 | 129 | 837 |

\* The raw fixture (`fixtures/jit_verify_bench_results.json`) reports VERIFIED=101 and
JIT_VERIFY=83 because daemon error rows carry `model_calls: None`. A verify refusal
happened *after* its inference call, so true calls are 152 and 129 respectively.

Exact paired McNemar on correctness: JIT vs VERIFIED 100/5/1/46, p=0.109; JIT_VERIFY
vs VERIFIED 101/5/0/46, p=0.03125 uncorrected (not significant after Bonferroni over
the three comparisons, α=0.0167, and based on only 5 discordant pairs); RAW vs
VERIFIED 101/0/0/51, p=1.0 (verified mode's correct set is identical to raw: verify
converts wrong answers into refusals, it does not fix them). Verdict vs the pre-set
margin: **PASS** — JIT+verify 69.7% vs verified 66.4% is +3.3 pts, inside the 5-pt
loss allowance. Holdout gate (val, 20 examples): 14/20 passed, fallback rate 0.30,
false-deterministic 0.0 for both artifacts.

Honest limits:

- **0/23 false-deterministic on test is not proof of ≤5% risk.** The one-sided 95%
  Clopper–Pearson upper bound for 0/23 is 12.2%. The ≤5% statement rests on the
  separate calibration sample (0/106, UCB 2.79%), not on the test rows.
- **Economics are negative at this scale.** Deterministic execution saved 23 calls per
  152 requests (0.151 calls/request). Collection alone cost 300 train inferences, so
  break-even is ≈300/0.151 ≈ 1,980 requests — before the 49 s compile and calibration
  calls. At N=152 the measured run is net-negative by ≈277 calls. The saving is a
  per-request rate, not a demonstrated net saving.
- **Template-mixed, not template-disjoint.** Section 6's certified v2 result (19/243
  deterministic, 50.6% vs 49.4%, p=0.125) remains the out-of-distribution ceiling; do
  not quote the 69.7% figure as generalization.
- Mean latency improves ~12% in JIT arms; p95 does not (1736–1781 ms vs 1639–1654 ms),
  so no tail-latency claim is made.

### 7.4 Security and production testing

Code changes: the daemon accepts `ASTER_DAEMON_TOKEN`; when set (non-empty), `POST
/run` requires `Authorization: Bearer <token>` (length-checked, constant-time
comparison, 401 before the body is parsed or executed; `/health` stays open and
returns only version/service). An empty token is a startup error, not a silent
downgrade. Accepted sockets get 15 s read/write timeouts so a stalled client cannot
hold a handler thread indefinitely. Native TLS is **not** implemented: the daemon
binds `127.0.0.1` only and must sit behind a TLS-terminating reverse proxy if reached
beyond the local machine (`docs/SECURITY.md`).

Regression tests (all `security_*` in `tests/integration.rs`, deterministic, no
network beyond loopback stubs):

| Test | Coverage |
|---|---|
| `security_parser_and_checker_survive_mutated_sources` | 300 seeded mutants of three programs; parser/checker must not panic |
| `security_malformed_provider_responses_fail_cleanly` | invalid JSON, HTML, `{}`, empty/missing choices, non-JSON content, null content, non-array choices, 100 KB content — each fails with a non-empty error; wrong-typed `usage` is the one documented leniency (treated as missing, estimate kept charged) |
| `security_tool_registry_rejects_unregistered_and_unapproved_actions` | unknown tool refused; `approval: required` refuses without `ASTER_APPROVE_ACT=1`, runs with it |
| `security_checkpoint_rejects_truncated_and_tampered_files` | truncated JSON, forged `graph_hash`, unknown completed node id all rejected; restored file resumes |
| `security_concurrent_checkpoint_writes_remain_valid` | 8 threads write checkpoints in one directory; 8 unique, valid format-2 files |
| `security_short_soak_repeats_mock_runs` | 100 sequential mock runs, each returns a schema-valid value |
| `security_daemon_requires_bearer_token_when_configured` | real daemon process: `/health` 200 open; `/run` 401 with missing and wrong tokens; 200 with the correct token; empty token fails startup |

Residual gaps (unchanged in kind, narrowed in degree): no coverage-guided fuzzing
(mutants are seeded and local), no long-duration soak, no connection-count or rate
limiting (one OS thread per connection), no native TLS, and the authenticated `/run`
`file` field still reads a local path — only token holders may use it.

---

## 8. Recommendation

Ship the fixes as a patch release (they are backward compatible except that invalid
programs now fail the checker, over-budget runs now fail, and checkpoints from older
builds are rejected). Before a 1.0 claim:

1. Make unverified `Candidate<T>` returns a hard error or an explicit opt-in.
2. ~~Add per-call budget reservation so a provider chain cannot overspend.~~ Done
   (section 7.1), including hostile-usage clamping.
3. Run a template-disjoint, distribution-shift JIT evaluation with enough confirmed
   traces for the certification bound, and report refusals/coverage alongside accuracy.
   The four-arm run in 7.3 is template-mixed and does not discharge this.
4. ~~Fuzz the lexer/parser and add a daemon auth story~~ Deterministic mutation tests,
   malformed-provider tests, and Bearer-token daemon auth landed (7.4); coverage-guided
   fuzzing, a long soak, connection limiting, and native TLS remain open.
5. Keep the real-world benchmark honest: report model-bound accuracy, refusals, and
   paired discordant counts, never a speedup that the data does not support.
