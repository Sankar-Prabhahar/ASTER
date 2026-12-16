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
accuracy; its verified mode trades coverage for precision. ASTER is a runtime with
useful safety and determinism features, not a model-accuracy improvement.

---

## 1. Baseline and verification

Environment: Windows, Rust release build, 7.8 GB RAM. Baseline worktree at `ff5a00c`
was built separately; both binaries were exercised with identical inputs.

| Check | Baseline (`ff5a00c`) | After audit |
|---|---|---|
| `cargo fmt --check` | pass | pass |
| `cargo clippy --all-targets -- -D warnings` | pass | pass |
| `cargo test --release` | 20 integration tests, 0 unit | 30 integration + 2 unit = 32, all pass |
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

**Residual:** budget enforcement is accounting, not pre-reservation. A single
completion can spend its provider fallback chain before the post-check detects the
overflow; in-flight parallel nodes can also spend calls before a sibling's overflow is
seen. Pre-checks treat each infer/decide as one call. This is documented in
`docs/LANGUAGE.md`; hard per-attempt reservations need a budget token plumbed into the
provider trait.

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

**Fix:** provider-reported prompt tokens are accumulated and checked against the budget
after each node, exactly like output tokens. The checker rejects `max_input_tokens <= 0`.

**After:** the same probe fails with
`budget exceeded: max_input_tokens=1 exceeded (used 4)`. Regression test:
`audit_max_input_tokens_is_enforced`.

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
| 1 GB declared daemon body | unbounded read | 413 at 8 MiB cap |
| Tests | 20 | 32 (30 integration + 2 unit) |

---

## 4. Remaining gaps (not silently fixed)

These are real and should stay on the roadmap. None of them invalidates the fixes above.

1. **Candidate return compatibility hole (highest remaining type-safety issue).**
   `return t` on an unverified `Candidate<T>` still compiles, now with `WARN003`. A
   breaking release should require `verify` or an explicit `unsafe`/`assume_validated`
   construct. This audit chose compatibility because existing examples and external
   scripts rely on compiling unverified workflows.
2. **Budget enforcement is post-hoc per completion.** A provider fallback chain or
   escalation can overspend the remaining allowance before detection. True reservation
   requires passing a per-call allowance into `ModelProvider` and coordinating parallel
   nodes. Also, token budgets rely on provider-reported usage; a backend that omits
   `usage` cannot be charged, and the fresh benchmark's daemon error rows demonstrated
   that missing usage is possible.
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
7. **Security testing is not a pentest.** No fuzzing of lexer/parser, no long soak, no
   adversarial tool-output testing, no multi-user cache isolation analysis.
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

## 7. Recommendation

Ship the fixes as a patch release (they are backward compatible except that invalid
programs now fail the checker, over-budget runs now fail, and checkpoints from older
builds are rejected). Before a 1.0 claim:

1. Make unverified `Candidate<T>` returns a hard error or an explicit opt-in.
2. Add per-call budget reservation so a provider chain cannot overspend.
3. Run a template-disjoint, distribution-shift JIT evaluation with enough confirmed
   traces for the certification bound, and report refusals/coverage alongside accuracy.
4. Fuzz the lexer/parser and model-output extractor; add a daemon auth story if it ever
   leaves localhost.
5. Keep the real-world benchmark honest: report model-bound accuracy, refusals, and
   paired discordant counts, never a speedup that the data does not support.
