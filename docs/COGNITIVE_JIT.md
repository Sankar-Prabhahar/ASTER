# Cognitive JIT

Lifecycle: explore (dynamic execution) → record hashed traces → analyze →
parameterize → validate on held-out data → compile artifact → guarded reuse →
fallback to dynamic execution on guard failure.

## Evidence rule

Requires **≥ 2 successful traces** for the workflow. One trace is insufficient
evidence to generalize; the optimizer refuses.

## Analysis (`aster optimize`)

- **Stable nodes:** same kind+label present in every trace.
- **Varying inputs:** nodes whose input fingerprint (hash of bound input
  values / input expression) differs across traces — these become parameters.
- Inference nodes stay model calls; only pure compute structure is ever
  eligible for reuse. `act` nodes mark the artifact `contains_side_effects`
  and guards refuse blind replay (human approval required).

## Guards (checked before every specialized execution)

1. Required input parameter present and type-compatible.
2. Required providers configured; required output schemas defined.
3. No side-effect replay without approval.
On failure: record fallback reason, fall through to normal dynamic execution.
Fallback is a safety feature, not a compiler failure.

## Validation

`--eval holdout.jsonl` (lines: `{"input": ..., "expected": ...}`): both
baseline and specialized paths execute every case; report contains total,
passed, success rates, fallback rate, and mismatch notes. Artifact:
`.aster/optimized/<workflow>.json` (versioned, rollback = delete/previous version).

## Break-even

`N = C_compile / (C_baseline − C_optimized)`, reported only when denominator > 0.

## Known limitations (v0.6)

Structural alignment is by node identity/label within one workflowid, not
cross-workflow graph isomorphism. Parameter mapping is inferred from varying
fingerprints and must be reviewed; mappings are not auto-promoted for
side-effecting workflows. See RESEARCH.md for prior art (FlashScript, typed
workflow compilation) and why their reported gains are not claimed here.
