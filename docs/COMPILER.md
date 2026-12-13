# Compiler

Pipeline: `lexer → parser → AST → checker (types, effects, scopes) → AIR lowering
→ static optimizer (Path A) → runtime scheduler`.

Diagnostics: `CODE:line:col`, e.g. `TYPE033` unknown schema field in verify,
`TYPE030` undefined variable, `TYPE032` unknown compute builtin,
`PARSE0xx` syntax. `--json` emits machine-readable diagnostics for LLM/tool use.

AIR nodes: Input, Constant, Compute, Infer, Decide, ToolCall, Verify, Branch,
Parallel, StateRead, StateWrite, Return, Budget, Stream (subset lowered in v0.1;
rest reserved in the enum). Every node carries id, deps, output type, effects,
source span, payload. Inspect/export: `aster inspect`, `aster plan --format dot|mermaid`,
`aster build`. Static passes (pure-only): constant folding, CSE, DCE analysis.
Inference/ToolCall nodes are never folded, eliminated, or reordered.
