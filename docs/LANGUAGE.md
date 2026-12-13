# ASTER Language v0.1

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

## Enums and field bounds (v0.1.1, verified against a real local model)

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
`verify` promotes the binding to `Verified<T>` at the type level. Nothing
silently converts generated data into a verified result.

## Effects

`Pure` (compute/verify), `Inference`+`Network` (infer/decide), `ToolCall`+`IO`
(act). The optimizer never removes/reorders/caches Inference or ToolCall nodes.
Full effect set reserved: `StateMutation`, `Random`.

## Compute builtins (pure, deterministic)

`trim lower upper length concat abs min max contains parse_int parse_float
to_text clamp_int count_words`. Unknown builtins are compile errors.

## Routing and caching (v0.3.0)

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
in traces. Routing is explicit in the program — the runtime never silently
switches models.

Exact-match inference caching is opt-in (`ASTER_INFERENCE_CACHE=1`): validated
results are cached process-wide keyed by provider/model + instruction + input +
schema + sampling config. Deterministic pure computations are always cached
(content-addressed, effect-safe). Semantic similarity caching is not shipped.

## Durable execution (v0.3.0)

`aster run --checkpoint-dir .aster/checkpoints` writes per-level checkpoints;
`--resume-from <file>` restores completed nodes (marked `checkpoint` in traces)
without re-executing side effects. Checkpoints are bound to the input hash;
mismatched resumes are rejected. Delivery semantics remain at-least-once for
in-flight steps — completion is what checkpointing guarantees.

## Budgets

`max_input_tokens max_output_tokens max_model_calls timeout: Ns max_concurrency`.
Enforced at runtime (timeout wall-clock, model-call count, provider-reported
output tokens; unknown → reported as unknown, never estimated from characters).

## Examples

`examples/ticket.ast`, `examples/hello.ast`, `examples/parallel.ast` (explicit
parallel block; inner infers run concurrently, verify consumes one branch).
