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
auth and deterministic security regression tests. A fifth (7.5) ran the controlling
template-disjoint evaluation (dataset1740, unseen families + stress subtypes, predeclared
criteria) across three fresh draws: certification correctly refused the learned rules in
v1 (45% calibration error, generic-token overfit) and the redundant train gate refused in
v2; after tokenizer hardening and making independent calibration the single binding gate,
**v3 met all predeclared criteria** (certified bound 1.58%, 20.0% deterministic coverage on
unseen families, 0/48 false-deterministic, accuracy within margin) — while also correcting
the earlier McNemar p-values to exact two-sided form. Output budgets became fully atomic
per-attempt reservations (7.1), certification metadata/runtime enforcement became
first-class, and numeric/checkpoint/daemon rough edges were fixed. ASTER is a runtime with
useful safety and determinism features, not a model-accuracy improvement; its deterministic
acceleration is real but draw-sensitive and net-negative below ≈1,500 requests.

---

## 1. Baseline and verification

Environment: Windows, Rust release build, 7.8 GB RAM. Baseline worktree at `ff5a00c`
was built separately; both binaries were exercised with identical inputs.

| Check | Baseline (`ff5a00c`) | After audit |
|---|---|---|
| `cargo fmt --check` | pass | pass |
| `cargo clippy --all-targets -- -D warnings` | pass | pass |
| `cargo test --release` | 20 integration tests, 0 unit | 46 integration + 11 unit = 57, all pass |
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
| Tests | 20 | 57 (46 integration + 11 unit) |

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
4. **JIT/learned execution is draw-sensitive (7.5).** Rules are learned only from
   `confirmed` traces. Across three fresh template-disjoint draws with identical
   predeclared criteria: v1 refused at certification (45% calibration error at τ=2,
   generic-token overfit), v2 refused at the learn gate (15/15 in-sample, Wilson CI
   0.796 < old 0.80 gate), v3 certified (bound 1.58%, 20.0% deterministic coverage on
   unseen test families, 0/48 false-deterministic). The certification statistics
   (Clopper–Pearson UCB) are only as meaningful as the calibration sample and its
   distribution; a passing bound on one draw does not guarantee the next.
5. **Semantic cache is lexical, daemon-only, and unbenchmarked in this audit.** It uses
   Jaccard token similarity with adaptive thresholds, schema validation, and sampled
   verification; it is not embedding-based. No accuracy claim is made here.
6. **Smaller confirmed rough edges (fixed in the improvement pass):**
   `parse_int`/`parse_float` now fail loudly on invalid/non-finite input instead of
   returning 0; `min`/`max`/`abs` preserve Float (checker and runtime agree) instead of
   truncating through `as_i64`, and reject non-numeric/empty arguments; ordering
   comparisons error on non-numeric operands (==/!= stay total) and compare integers
   exactly beyond 2^53; `&&`/`||` were verified to short-circuit and are now pinned by
   tests; checkpoint writes are atomic (temp+sync+rename). The daemon still has no
   TLS and is local-only by design, but now bounds concurrent handlers
   (`ASTER_DAEMON_MAX_CONNECTIONS`, default 64, excess → 503).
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
provider HTTP attempt the provider reserves, in order, one call, the attempt's maximum
permitted output tokens, and an estimated prompt charge (`chars/4`, minimum 1 — **estimate-
based input enforcement**, because there is no backend tokenizer; actual provider-reported
prompt usage reconciles afterward). If any part cannot be reserved, earlier parts roll back
and the attempt is rejected **without sending a request**. This closes the concurrency hole
in the first P1 cut, where `output_cap` merely *read* the remaining allowance: four parallel
attempts could each receive a cap assuming the others had spent nothing. Now the output
allowance itself is reserved atomically before dispatch; the reserved amount (per-attempt
cap bounded by remaining workflow allowance) is sent as `max_tokens`. Retries reserve all
three again because they resend the prompt and may generate again. After dispatch,
provider-reported usage reconciles both reservations and unused output is released; a
response without `usage`, or a dispatched attempt that fails, keeps the conservative charges.
A budget error is terminal: it does not escalate to a fallback provider. Parallel nodes share
the same counters; when one fails, siblings are cancelled before their next call/reservation,
and the reported `model_calls` is the authoritative counter, not a per-node sum. Enforcement
scope is one workflow run; cross-process/delegated-agent shared budgets (run-scoped budget
attribution across an agent tree) are future work and are not claimed.

| Probe | Result |
|---|---|
| Prompt estimate exceeds `max_input_tokens` | rc 1, **0** HTTP connections (`CountingHttp`) |
| Two parallel infers, `max_model_calls: 2` | exactly 2 requests, then terminal error |
| Workflow `max_output_tokens: 7` | request carries `max_tokens: 7` |
| Provider reports actual prompt tokens over budget | fails after that call; cannot unsend |
| Fallback chain, budget 3 | sends exactly 3 requests, then stops; budget 4 succeeds and reports 4 |
| Provider omits `usage` | estimate stays charged |
| Hostile usage (`prompt_tokens = i64::MAX`, or negative) | clamped/saturated: fails the budget or reports 0, never wraps or refunds |
| Two parallel infers, workflow `max_output_tokens: 8`, slow provider | exactly **1** request sent with `max_tokens: 8`; sibling blocked at output reservation (previously both read allowance 8 and both sent) |
| Dispatched attempt fails (HTTP 500), workflow `max_output_tokens: 8` | retry stops at reservation — exactly 1 connection; reservation stays charged |

Regression tests: `audit_input_budget_rejects_before_http_attempt`,
`audit_parallel_nodes_cannot_overspend_call_budget`,
`audit_output_cap_is_sent_to_provider`,
`audit_actual_prompt_tokens_over_budget_fail_after_call`,
`audit_provider_fallback_chain_counts_each_http_attempt`,
`audit_hostile_usage_cannot_wrap_or_refund_tokens`,
`audit_parallel_output_reservation_blocks_sibling_before_dispatch`,
`audit_failed_dispatched_attempt_keeps_output_reservation`, and unit tests
`negative_or_missing_usage_never_refunds_budget`,
`output_reservation_is_atomic_and_rolls_back_when_undispatched`,
`concurrent_attempts_cannot_overspend_output_budget` (4 threads, exactly 1 holds a
100-token output budget).

**Residual:** prompt-token enforcement is estimate-based (`chars/4` is not a tokenizer; the
reserved estimate can under- or over-count — actual usage reconciles after the call, and an
over-budget actual fails the run but cannot unsend the request). `max_tokens` is a request
parameter a backend may ignore, and a backend that ignores it can exceed the output
reservation; reconciliation then drives the remainder negative and fails the run.
Reserving the full per-attempt maximum is conservative: a dispatched failure keeps its output
reservation, so finite output budgets can exhaust earlier under a flaky provider instead of
retrying freely. Cancellation cannot interrupt a request already in flight. No
monetary-cost budget and no cross-process shared budget exist.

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

Exact two-sided McNemar (binomial on discordant pairs, doubled one-sided tail
capped at 1) on correctness — **corrected 2026-12-18**: the original script stored
one-sided tails under an ambiguous `p_exact` key. JIT vs VERIFIED: both 100,
only-JIT **5**, only-verified **1**, neither 46, two-sided p=0.21875 (one-sided
favoring JIT 0.109). JIT_VERIFY vs VERIFIED: both 101, only-JIT_VERIFY **5**,
only-verified **0**, neither 46, two-sided p=0.0625 (one-sided 0.03125; 0.0625 is
the smallest two-sided value attainable with 5 discordant pairs, and it is not
significant at 0.05 even before multiplicity). RAW vs VERIFIED 101/0/0/51,
p=1.0 (verified mode's correct set is identical to raw: verify converts wrong
answers into refusals, it does not fix them). The fixture's p-values were
recomputed from its unchanged rows; see `mcnemar_correction` there. Verdict vs the pre-set
margin: **PASS** — JIT+verify 69.7% vs verified 66.4% is +3.3 pts, inside the 5-pt
loss allowance. Holdout gate (val, 20 examples): 14/20 passed, fallback rate 0.30,
false-deterministic 0.0 for both artifacts.

Honest limits:

- **Validity was not reported for this run and is not inferred.** Accuracy (over
  all 152), accepted precision, coverage (accepted/all) and refusals are separate
  quantities above; the fixture's `schema_valid` counts conflate refusals with
  invalid returns, so no validity rate is claimed here. Section 7.5 reports
  validity-among-returned separately for every arm.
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

### 7.5 Template-disjoint benchmark (dataset1740) — success condition NOT met

Script: `scripts/template_disjoint_bench.py`; generator: `scripts/gen_dataset1740.py`;
fixture: `fixtures/dataset1740.jsonl` (1740 rows) and
`fixtures/template_disjoint_bench_results.json`. Predeclared before running: accuracy-loss
margin 5 pts (JIT+verify vs verified), risk target 5% (one-sided 95% Clopper–Pearson on
calibration), useful deterministic coverage ≥10% on test. Splits share **no template string
and no opener/closer framing** (asserted in the generator and re-audited):
train 300 (10 families/label) → confirmed traces only (209/300 succeeded, trained_on=140);
val 200 (5/label) → 20-row holdout gate (10/20 passed); calibration 1000 (5/label) →
certification; test 240 measured once (4 unseen families/label + negation/typo/paraphrase/
short/multi-intent stress families). Identical model (Qwen2.5-0.5B via Ollama), prompt,
schema, temperature 0; arms rotated.

**Certification refused both artifacts.** Fixed-sequence calibration:
τ=2 accepted 106, errors 48, UCB 0.537; τ=1 accepted 402, errors 101, UCB 0.289;
τ=3 accepted 8 and τ≥4 accepted 0 (below the 100-accepted floor, skipped). No threshold
met the 5% target, so **no LearnedInfer rules were embedded** and deterministic coverage
is 0% by construction. Compilation cost: collection 300 requests / 246.9 s wall +
optimize 25.7 s + 25.5 s = **298.2 s total wall** (never counted as 0).

| Arm | Correct /240 | Returned (valid) | Precision | Coverage | Refused | Mean/p50/p95 ms | True calls |
|---|---|---|---|---|---|---|---|
| RAW_GRAMMAR | 141 (58.8%) | 240 (240) | 58.8% | 100% | 0 | 684/633/1023 | 240 |
| ASTER_VERIFIED | 112 (46.7%) | 114 (114) | 98.2% | 47.5% | 126 (52.5%) | 703/649/1045 | 240 |
| ASTER_JIT | 141 (58.8%) | 240 (240) | 58.8% | 100% | 0 | 691/644/979 | 240 |
| ASTER_JIT_VERIFY | 115 (47.9%) | 117 (117) | 98.3% | 48.8% | 123 (51.2%) | 705/654/1058 | 240 |

Validity among returned was measured for every arm: 100% in all four (grammar decoding
plus ASTER schema validation return only valid records; invalid-returned = 0 everywhere).
ASTER_VERIFIED/JIT_VERIFY each still returned 2 false accepts (114 accepted/112 correct;
117/115). Deterministic coverage 0/240 and false-deterministic rate undefined (0/0) in
both JIT arms. Artifact graphs contain no `LearnedInfer` node
(verify: Input/Compute/Infer/Verify/Return; noverify: Input/Compute/Infer/Return).

Exact two-sided McNemar on correctness: JIT_VERIFY vs VERIFIED both 112, only-JIT_VERIFY
**3**, only-verified **0**, neither 125, p=0.25 (one-sided 0.125); JIT vs VERIFIED
both 112, only-JIT **29**, only-verified **0**, neither 99, p≈3.7e-9 (this is a *verify
ablation*, not a JIT effect — the JIT arms contained no learned rules); JIT_VERIFY vs
RAW both 111, only-JIT_VERIFY **4**, only-raw **30**, neither 95, p≈6.2e-6.

By subtype (correct/n): regular 160 — RAW 101, VERIFIED 90, JIT_VERIFY 93; negation 20 —
8/7/7; typo 20 — 11/6/6; paraphrase 20 — 11/2/2 (strict lexical verify refuses most
paraphrases whose wording is outside its keyword lists); short 8 — 3/3/3; multi-intent
12 — 7/4/4 (first-intent convention) .

**Verdicts vs predeclared criteria:** accuracy margin PASS on paper (47.9% vs 46.7%) but
**not attributable to JIT** — with no learned rules embedded, JIT_VERIFY is just the
statically optimized graph plus run-to-run nondeterminism (3 discordant rows). Useful
coverage **FAIL** (0% < 10%). False-deterministic risk **undefined** (no deterministic
predictions were made). **Overall success condition: NOT MET.** ASTER does not retain
useful deterministic coverage on unseen template families with the current learner.

The earlier dataset1800 v2 run (section 6) certified under the then-current verify, a
different template partition, and shared framing pools; it does not transfer to this
protocol. That sensitivity to trace selection and framing is itself evidence that
template-mixed or loosely-disjoint certification overstates generalization — this 7.5
protocol (current verify, asserted template+framing disjointness) is the controlling
measurement.

**Diagnosis (offline, from the refused rules and calibration labels).** All 48 τ=2
calibration errors came from one unseen account template — “The login page rejects my
correct password **every time**” — classified technical because the learner had acquired
the generic tokens `every`/`time` as technical keywords (technical list also contained
the slot artifact `0x3f`; billing contained `149`/`one`). The general class learned **no**
keywords at all. Train self-check reliability was 1.0 — pure template overfit. Had the
refused rules been executed anyway (they were not; diagnostic only), τ=1 would have
accepted 94 test rows with 10 errors and τ=2 would have accepted 44 with 3: still above
the 5% risk target. Certification refusing was the system working as designed.

**Post-run hardening (not re-evaluated here).** `tokenize_words` now excludes
digit-containing tokens (slot amounts/codes are not class features) and adds closed-class
words (`every`, `one`, `also`, `get`, `got`, `now`) to the stop list, with a unit test.
This change was made **after** the measured run and was deliberately **not** evaluated on
this test set (measured-once protocol); even with those tokens removed, calibration would
still have refused (τ=1 error rate remains ≈15%). Whether the hardened learner retains
useful coverage requires a fresh predeclared run on a new test draw.

**Fresh draw v2 (seed 424242, `fixtures/dataset1740_v2.jsonl`, hardened tokenizer +
provider pooling + provider cache):** same predeclared criteria, new partition (disjointness
re-verified). Collection 171/300 succeeded (192.2 s; total compile 233.3 s). This time
learning itself refused before certification: the train self-check was 15/15 correct but
its Wilson CI lower bound (0.796) fell just under the arbitrary 0.80 train-gate threshold,
so no rules were produced and deterministic coverage was again 0/240. Test arms (for the
record): RAW 149/240 (62.1%, mean 509 ms), VERIFIED 137 (57.1%, 98.6% precision, 101
refused), JIT 148 (61.7%, 520 ms), JIT_VERIFY 138 (57.5%, 98.6% precision, 100 refused);
all validity-of-returned 100%. ASTER_JIT was +2.1% mean latency vs RAW in the same run —
connection pooling did not overcome generation-dominated latency, and no speed claim over
raw llama.cpp is made from either draw.

**Gate redesign (before v3).** The train reliability gate duplicated certification with an
uncalibrated threshold on in-sample data. It is now a degenerate-only guard (Wilson CI
lower ≥ 0.50); the binding guarantee remains fixed-sequence certification on independent
calibration. A third fresh draw (seed 777777) under identical criteria evaluates this
design; its result is reported in BENCHMARKS.md and does not alter the v1/v2 records.

**Fresh draw v3 (seed 777777, `fixtures/dataset1740_v3.jsonl`) — SUCCESS CONDITION MET.**
Collection 198/300 (217.7 s; total compile 262.7 s), trained_on=198. Certification passed at
the first fixed-sequence threshold: τ=2, calibration accepted 188, errors 0,
`certified_error_upper_bound`=1.58%, `certified_coverage`=18.8% (n=1000, 95% confidence level,
rule/calibration hashes recorded in the fixture). Test 240:

| Arm | Correct | Precision/cov./refused | Deterministic | True calls | Mean/p50/p95 ms |
|---|---|---|---|---|---|
| RAW_GRAMMAR | 141 (58.8%) | 58.8% / 100% / 0 | 0 | 240 | 592/567/821 |
| ASTER_VERIFIED | 126 (52.5%) | 99.2% / 52.9% / 113 | 0 | 240 | 588/548/816 |
| ASTER_JIT | 152 (63.3%) | 63.3% / 100% / 0 | 54 (22.5%), 0 errors | 186 | 459/514/779 |
| ASTER_JIT_VERIFY | 136 (56.7%) | 99.3% / 57.1% / 103 | 48 (20.0%), 0 errors | 192 | 451/497/796 |

Validity of returned was 100% in all arms (0 invalid returns); VERIFIED/JIT_VERIFY each
returned 1 false accept. Exact two-sided McNemar: JIT_VERIFY vs VERIFIED both 125,
only-JIT_VERIFY **11**, only-verified **1**, neither 103, p=0.0063; JIT vs RAW both 138,
only-JIT **14**, only-raw **3**, neither 85, p=0.0127; JIT_VERIFY vs RAW both 124,
only-JIT_VERIFY **12**, only-raw **17**, neither 87, p=0.458. Attribution: on the 54
deterministic JIT rows (mean 17.6 ms vs 586.8 ms fallback), raw grammar was correct on 41
and verified mode returned only 37 (17 deterministic-correct rows had been refused) — the
certified rules both avoided calls and corrected 13 raw-wrong answers. Deterministic
coverage by subtype (JIT): regular 21.9%, negation 40%, paraphrase 50%, short 12.5%,
typo/multi-intent 0%.

Economics remain negative at benchmark scale: 48–54 calls saved against 300 collection
requests (collection-only break-even ≈1,500 requests at 0.20 calls saved/request; wall-clock
break-even vs raw ≈1,900 requests at the measured mean saving). The test-set descriptive
CP95 upper bound for 0/48 false-deterministic is 6.05% (the ≤5% claim rests on calibration
0/188, bound 1.58%). Caveats: same finite template universe across draws (partitions differ;
stress templates are hand-authored and were seen by the developer during diagnosis of v1),
single backend/model, and draw sensitivity is itself a finding — v1 refused at
certification, v2 at the learn gate, v3 certified. Generalization evidence is therefore
“possible under this protocol with the hardened learner”, not a blanket guarantee.

### 7.6 Research positioning (what is and is not novel)

**Source caveat.** The works named by the requester — an October 2026 EMNLP survey on
dynamic runtime graphs, an October 2026 fixed-sequence selective-risk paper, Microsoft's
August 2026 TokenOps article, and the August 2026 TraceCompiler paper — were supplied as
summaries in the task input. They were **not** independently fetched or read for this audit
(web search was unavailable in this environment), so nothing below asserts their detailed
contents. The comparison is limited to (a) capabilities verified in this repository and
(b) the one TraceCompiler property stated in the supplied summary: its authors explicitly
report that offline compilation costs were not included in their efficiency results.

**Concession.** Compiling repeated agent traces into mostly-deterministic workflows is not
original to ASTER. TraceCompiler (per the supplied summary) demonstrates mining repeated
traces into deterministic replacements, and ASTER's Cognitive JIT is one member of that
family. ASTER must not be presented as inventing trace compilation.

| Component | ASTER (verified in this repo) | TraceCompiler (supplied summary only) | Plain grammar decoding + app validation |
|---|---|---|---|
| Learns deterministic replacements from traces | Yes — selective keyword rules per enum field, from **`confirmed` traces only** (schema-valid **and** verify-passed); schema validity alone never teaches | Yes — skill-guided mining/compilation of repeated traces into mostly-deterministic workflows | No learning; hand-written guards only |
| Statistical risk certification before deterministic execution | Yes — fixed-sequence thresholds on an **independent calibration set**, one-sided Clopper–Pearson bound ≤ predeclared target; first passing threshold in the predeclared sequence certifies | Not described in the supplied summary (unverified either way) | No |
| Certification metadata on the rule | `certified_error_upper_bound`, `certified_coverage`, `calibration_dataset_id` (content hash), `calibration_size`, `confidence_level`, `rule_version`, per-threshold attempts | Not described in the supplied summary | n/a |
| Runtime enforcement of certification | Uncertified or over-target rules fall back to live inference at execution time | Not described in the supplied summary | n/a |
| Typed / effect-aware compilation | Typed IR; `act` side effects refuse blind replay in specialized artifacts; approval gates | Workflows are the mined artifact; effect typing not described in summary | Application code only |
| Runtime fallback + version pinning | Guards on input/provider; model/prompt/schema hash pins invalidate rules on drift | Not described in the supplied summary | n/a |
| Shared execution budgets | Run-scoped atomic per-attempt reservations (call + max output + prompt estimate), parallel-safe (7.1) | Not a compilation result; not described in summary | Provider-side limits only, if configured |
| Durable recovery + audit | Hash-bound checkpoints (format 2), content-hash traces without raw prompts | Not described in the supplied summary | None |
| Offline cost accounting | Collection + compile wall time/calls and break-even **reported** (7.3/7.5); collection never counted as 0 | Authors explicitly did **not** include offline compilation costs in efficiency results (per summary) | No compilation cost; per-request cost only |

**Positioning statement ASTER can defend:** the differentiation is the *integration* —
verified-only trace learning + fixed-sequence statistical certification with machine-checked
runtime enforcement + typed/effect-aware compilation + guarded fallback with version pinning
+ run-scoped atomic budgets + durable recovery/auditability — evaluated with offline costs
included and with template-disjoint generalization measured separately (7.5). Any stronger
novelty claim ("first to compile traces", "certified" without naming the bound, dataset, and
confidence level) is explicitly disclaimed.

**Evaluation dimensions adopted from the supplied survey summary:** beyond task accuracy,
ASTER's benchmarks now report graph structure (artifact node kinds/counts), execution cost
(calls, tokens, p50/p95, compilation wall time), robustness (stress subtypes: negation,
typos, paraphrase, short fragments, multi-intent), and structural variation across inputs
(per-subtype coverage/accuracy). Whether the final test retains useful deterministic
coverage is an empirical question answered in 7.5, not asserted here.

---

## 8. Recommendation

Ship the fixes as a patch release (they are backward compatible except that invalid
programs now fail the checker, over-budget runs now fail, and checkpoints from older
builds are rejected). Before a 1.0 claim:

1. Make unverified `Candidate<T>` returns a hard error or an explicit opt-in.
2. ~~Add per-call budget reservation so a provider chain cannot overspend.~~ Done
   (section 7.1), including atomic output reservations under concurrency, rollback,
   reconciliation, and hostile-usage clamping. Cross-process shared budgets remain future work.
3. ~~Run a template-disjoint JIT evaluation~~ Done (7.5): v1/v2 refused (certification /
   learn gate), v3 met all predeclared criteria on a fresh draw (20.0% deterministic
   coverage, 0/48 false-deterministic). Remaining: larger and truly external template
   universes (current draws share one hand-authored pool), break-even below ≈1,500
   requests, and draw-sensitivity monitoring; never tune on a measured test set.
4. ~~Fuzz the lexer/parser and add a daemon auth story~~ Deterministic mutation tests,
   malformed-provider tests, and Bearer-token daemon auth landed (7.4); coverage-guided
   fuzzing, a long soak, connection limiting, and native TLS remain open.
5. Keep the real-world benchmark honest: report model-bound accuracy, refusals, and
   paired discordant counts, never a speedup that the data does not support.
