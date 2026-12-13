# Research foundations

ASTER builds on prior work; it does not claim to invent trace specialization,
prefix caching, or attention kernels. Differentiation target: integrated typed
language + effect system + guarded runtime + resource planning.

| Work | Lesson for ASTER | Status in v0.1 |
|---|---|---|
| SGLang (NeurIPS) | language/runtime co-design, prefix reuse, structured generation, parallel ops | parallel DAG + structured output; prefix-cache depends on backend (reported, not faked) |
| DSPy (ICLR) | declarative pipelines, metric-driven optimization | typed workflows + holdout metrics; optimizer is trace-based, not prompt-search |
| FlashScript (arXiv) | successful traces → reusable programs | Cognitive JIT generalized from same idea; ≥2-trace evidence + guards added |
| Typed Workflow Compilation (Nov 2026) | separate deterministic / bounded-decision / open-ended generation | `compute` / `decide` / `infer` split is exactly this; reported AppWorld gains are eval-specific, not claimed here |
| PagedAttention (SOSP) | KV-cache as virtual memory | ASTER uses serving engines; does not reimplement paging |
| FlashAttention (NeurIPS) | reduce memory movement, not just FLOPs | deferred to backends (vLLM/SGLang/Triton); no fake GPU allocator |
| MLIR / StableHLO | dialects, SSA, reusable compiler infra | AIR is ASTER's own typed DAG for v0.1; MLIR lowering is Phase 9 |
| LLMCompiler (ICML) | parallel tool-call scheduling | dependency-level scheduler |
| LMQL | constrained typed generation | schema → JSON validation + bounded repair |

Open questions: cross-workflow structural alignment; principled parameter
inference from traces; cache-invalidation semantics under model revision;
break-even under real inference costs; MCP authorization model.
