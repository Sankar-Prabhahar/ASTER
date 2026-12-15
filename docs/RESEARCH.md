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

## TraceCompiler (Aug 2026) — closest prior work, and ASTER's differentiation

TraceCompiler mines agent execution traces and compiles recurring behavior into
mostly-deterministic workflows (reported: 34 API calls → 11 runtime calls on one
workflow; escalation on unobserved branches; refusal to compile underdetermined
irreversible side effects; offline compilation cost excluded from its efficiency
results). Compiling traces into deterministic workflows is therefore **not** a
novel idea in itself — neither is it ASTER's claim.

ASTER's contribution is the surrounding contract machinery that TraceCompiler does
not emphasise:

| Mechanism | TraceCompiler (as reported) | ASTER |
|---|---|---|
| Learning source | Observed traces (executions assumed good) | **Independently verified traces only** (`confirmed = schema-valid ∧ verify-passed`); unverified corpora refused |
| Selective acceptance | Escalate on unobserved branches | **Statistical risk control**: threshold tuned on validation, certified on a separate calibration set via one-sided Clopper–Pearson bound ≤ pre-set risk (5%) |
| Effect safety | Refuses underdetermined irreversible compilation | Typed effect system: Pure nodes fold/merge/die; Inference/Write/Irreversible never merged, reordered, or blindly replayed |
| Drift handling | Branch escalation | **Version pinning** (model/prompt/schema hashes in rules) + input-domain guards; any drift → live inference |
| Acceptance gate | — | **Pre-set accuracy-loss margin** evaluated on held-out validation *before* compilation is accepted; test set measured once, never used for selection |
| Economics | Compilation cost excluded | Collection + verification + learning + compile costs measured; break-even N published |

Open questions: cross-workflow structural alignment; principled parameter
inference from traces; cache-invalidation semantics under model revision;
break-even under real inference costs; MCP authorization model.
