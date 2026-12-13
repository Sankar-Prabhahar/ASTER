# ASTER Architecture v0.1

Two compilation paths over one typed IR (AIR):

```
source ──▶ Lexer → Parser → AST → Semantic checker (types+effects)
                                      │
                          AIR (typed DAG) ──▶ Static optimizer (Path A)
                                      │              constant fold / CSE / DCE-analysis
              ┌───────────────────────┴───────────────────────┐
              ▼                                               ▼
   Runtime: dependency scheduler (parallel levels,       Cognitive JIT (Path B):
   bounded threads), budgets, providers, verify,         trace analysis → parameterized
   pure-op cache, SQLite traces                          specialization → guards →
                                                         holdout validation → fallback
```

Modules (`src/`): `ast` (program types + formatter), `lexer`, `parser`,
`checker` (types/effects/diagnostics), `ir` (AIR lowering, DOT/Mermaid, levels),
`optimizer` (Path A, pure-only passes), `value` (runtime values + pure eval),
`provider` (trait, MockProvider, OpenAiProvider, schema validation),
`runtime` (DAG scheduler, budgets, verify, tracing hooks), `trace` (SQLite +
JSONL), `jit` (analysis, guards, break-even), `main` (clap CLI).

Why one crate in v0.1: the blueprint's 15-crate split is the long-term layout;
a single crate with strict module boundaries compiles fast, tests fast, and
keeps dependency direction obvious (frontend → IR → runtime/jit). Splitting
into workspace crates is mechanical once interfaces stabilize.

Execution model: nodes form a DAG; Kahn topological levels are the parallel
groups. Pure nodes run inline (with content-addressed cache); Infer/Decide
nodes run on bounded worker threads within a level. Dependencies are never
violated. `act` nodes execute only registered tools under approval gating
(see SECURITY.md).

Providers are injected per-provider-name from the program's provider decl:
endpoint/model/key resolved from `env()`/`env_optional()` at runtime. Default
is the offline mock; real HTTP only under `ASTER_USE_REAL_PROVIDER=1`.
