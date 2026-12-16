# Security (v0.6)

- **No arbitrary shell execution.** `act` nodes may only invoke tools from the
  built-in registry (`echo`, `support.create_ticket`); unknown tools are
  refused with the registered list. `approval: required` refuses execution
  unless `ASTER_APPROVE_ACT=1`. `support.create_ticket` writes an audit record
  to `.aster/actions/audit.jsonl` and derives its ticket id deterministically
  from the `idempotency_key`. External-action registries with per-user
  permissions and MCP wiring are future work.
- **No blind side-effect replay.** Cognitive JIT guards refuse specialized
  execution for workflows containing `act` without human approval.
- **Privacy by default.** Traces store SHA-256 content hashes + metadata only —
  never raw prompts, files, or credentials. Content recording is off.
- **Credentials:** resolved from environment at runtime by provider decls,
  never hardcoded, never written to traces; `aster doctor` redacts keys.
- **Budgets as security bounds:** timeout, max model calls, max input/output
  tokens enforced (model calls count actual provider HTTP attempts); one bounded
  repair attempt for invalid structured output (no infinite retry loops).
- **Untrusted inputs:** model output is validated against the declared schema
  locally (missing/wrong-type/unexpected fields rejected). Tool/model output
  is treated as data, not instructions.
- **Delivery semantics:** v0.6 makes no exactly-once claim for external
  systems. `act` carries an optional `idempotency_key` field for future
  tool-backed execution.

Threats deferred to later phases: MCP server trust/authorization flows,
prompt-injection defenses beyond schema validation, multi-user cache isolation
(inference caching is not enabled by default in v0.6; pure-compute cache keys
include expression + bound input values).
