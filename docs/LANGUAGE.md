# ASTER Language (v0.6)

## Grammar (EBNF, implemented subset)

```
Program    := Item*
Item       := Provider | Schema | Workflow
Provider   := "provider" IDENT "=" "openai_compatible" "{" (IDENT ":" Expr)* "}"
Schema     := "schema" IDENT "{" (IDENT ":" Type)* "}"
Workflow   := "workflow" IDENT "(" [IDENT ":" Type] ")" "->" Type "{" Stmt* "}"
Stmt       := Budget | Let | InferLet | DecideLet | ActLet | Verify | Parallel | Return
Budget     := "budget" "{" BudgetField* "}"
Let        := "let" IDENT "=" ["compute"] Expr
InferLet   := "let" IDENT "=" "infer" IDENT "{" InferField* "}"
DecideLet  := "let" IDENT "=" "decide" IDENT "{" "input" ":" Expr "choices" ":" "[" StrList "]" "}"
ActLet     := "let" IDENT "=" "act" IDENT ("." IDENT)* "{" ActField* "}"
Verify     := "verify" IDENT "{" ("assert" Expr)* "}"
Parallel   := "parallel" "{" Stmt* "}"
Return     := "return" Expr
Expr       := OrExpr with || && comparisons(>= <= == != > <) + - * / atoms
Atom       := Str | Int | Float | Bool | Var ("." Ident)* | Call "(" Args ")" | "[" Elems "]"
            | "env" "(" Str ")" | "env_optional" "(" Str ")" | "(" Expr ")" | "-" Number
Type       := IDENT ["<" Type ("," Type)* ">"]
```

## Types

Primitives: `Text Int Float Bool Bytes Json Duration Path`.
Generic: `List<T> Map<K,V> Option<T> Result<T,E> Candidate<T> Verified<T> Schema<T>`
plus reserved-for-later `Tensor`, `Embedding`, `Stream`, `Tokens`.
Schemas are nominal record types from `schema` declarations.

## Enums and field bounds (verified against a real local model)

```
enum Category { billing technical account general }
schema Ticket {
    category: Category
    priority: Int[1, 5]
    summary: Text
}
```

- An `enum`-typed field is grammar-constrained (JSON-schema `enum`) where the
  backend supports it and membership-validated locally otherwise. This fixes
  the observed 0.5B failure mode of inventing values (`"shipping"`).
- `Int[lo, hi]` / `Float[lo, hi]` bounds become JSON-schema
  `minimum`/`maximum` and are locally validated (repair loop gets feedback
  on violation). Bounds on non-numeric fields are compile errors.
- `Text` fields must be non-empty (local validation; schema carries
  `minLength: 1`).

**Key rule:** `infer` produces `Candidate<T>` (unverified). A successful
`verify` promotes the binding to `Verified<T>` at the type level. For backward
compatibility the checker still allows `return`ing an unverified `Candidate<T>`
where `T` is declared, but it emits `WARN003`: only schema shape was checked,
not domain correctness, and such traces cannot teach the JIT. Prefer `verify`
before returning generated data.

## Effects

`Pure` (compute/verify), `Inference`+`Network` (infer/decide), `ToolCall`+`IO`
(act). The optimizer never removes/reorders/caches Inference or ToolCall nodes.
Full effect set reserved: `StateMutation`, `Random`.

## Compute builtins (pure, deterministic)

`trim lower upper length concat abs min max contains parse_int parse_float
to_text clamp_int count_words`. Unknown builtins are compile errors.
Arithmetic is checked: integer overflow, division by zero, non-finite float
results and inverted `clamp_int` bounds are runtime errors, not silent zeros.
`+` on `Text` concatenates; `- * /` require numeric operands. Ordering
comparisons (`< <= > >=`) also require numeric operands (integers compare
exactly, beyond f64 precision); `==`/`!=` are total. `&&`/`||` short-circuit.
`parse_int`/`parse_float` error on invalid or non-finite input (never silently
0). `min`/`max`/`abs` preserve `Float` for float arguments (the checker types
them accordingly) and error on non-numeric arguments.

## Routing and caching (v0.3.0; daemon cache v0.6)

`infer` accepts two optional fields:

```
let result = infer small {
    input: input
    instruction: "Analyze."
    output: Analysis
    temperature: 0.0
    fallback: large
    min_confidence: 0.9
}
```

The primary provider runs first (with bounded repair). If validation still fails
or the result's numeric `confidence` field is below `min_confidence`, execution
escalates to the declared fallback provider. Escalations are recorded per node
in traces. Routing is explicit in the program: the runtime never silently
switches models. The checker requires `min_confidence` to declare a `fallback`
provider and an output schema with a numeric `confidence` field, otherwise the
threshold would silently never trigger.

Exact-match inference caching is opt-in (`ASTER_INFERENCE_CACHE=1`): validated
results are cached process-wide keyed by provider/model + instruction + input +
schema + sampling config. Deterministic pure computations are always cached
(content-addressed, effect-safe). The HTTP daemon also has an opt-in **lexical**
semantic cache (`ASTER_SEMANTIC_CACHE=1`; Jaccard token similarity, default
threshold 0.85, per-entry adaptive thresholds, schema validation on every hit,
sampled full verification every N hits, daemon-only, FIFO bounded). It is not
embedding-based and has no measured accuracy claim outside the daemon.

## Durable execution (v0.3.0)

`aster run --checkpoint-dir .aster/checkpoints` writes per-level checkpoints;
`--resume-from <file>` restores completed nodes (marked `checkpoint` in traces)
without re-executing side effects. Checkpoints are bound to the input hash, the
workflow name, the lowered graph hash, the schema declarations and enum domains;
mismatched or legacy checkpoints are rejected. Checkpoint write failures fail
the run instead of being silently ignored. Delivery semantics remain
at-least-once for in-flight steps; completion is what checkpointing guarantees.

## Budgets

`max_input_tokens max_output_tokens max_model_calls timeout: Ns max_concurrency`.
Zero/negative token and concurrency budgets are compile errors. `timeout` is a
wall-clock deadline passed down into in-flight provider HTTP calls (default
120s, 7-day maximum). `max_model_calls` counts actual provider HTTP attempts,
including repair retries, fallback-provider escalation, each provider's
internal grammar -> json_object -> plain fallback chain, and concurrent sibling
nodes; `act` tool calls are not model calls.

Token budgets are enforced preemptively, before each HTTP attempt, as one
atomic per-attempt reservation in this order: (1) one model call, (2) the
attempt's maximum permitted output tokens, (3) an estimated prompt-token
charge (chars/4, at least 1 — an estimate, not a tokenizer count, because the
runtime has no access to the backend tokenizer). If any part cannot be
reserved, the request is not sent and earlier parts roll back. Parallel
siblings therefore cannot each assume the same remaining output allowance is
unspent: the first attempt to reserve holds it. The reserved output amount
(min(per-attempt cap, remaining workflow allowance)) is sent to the provider
as `max_tokens`; the workflow-level `max_output_tokens` bounds every attempt.
Retries resend the prompt, so every attempt reserves the prompt estimate
again. After dispatch, provider-reported usage reconciles both reservations
and any unused output reservation is released; when a dispatched attempt
fails or carries no usage, the conservative charges stay in place, so an
unaccountable provider cannot spend budget silently. (Consequence: with a
finite output budget, a flaky provider whose first attempt fails after
dispatch can exhaust the output allowance before a retry — the retry stops at
reservation rather than risking overspend.) Budget exhaustion is terminal and
does not escalate to a fallback provider. Enforcement is run-scoped (one
workflow execution); shared budgets across processes/delegated agents are
future work, not claimed here.

## Examples

`examples/ticket.ast`, `examples/hello.ast`, `examples/parallel.ast` (explicit
parallel block; inner infers run concurrently, verify consumes one branch).
