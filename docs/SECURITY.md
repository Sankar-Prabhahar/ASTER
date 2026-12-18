# Security (v0.6)

## Tool execution

- **No arbitrary shell execution.** `act` nodes may only invoke tools from the
  built-in registry (`echo`, `support.create_ticket`); unknown tools are
  refused with the registered list. `approval: required` refuses execution
  unless `ASTER_APPROVE_ACT=1`. The approval check runs before the registry
  check, so an unapproved unknown tool also fails closed.
  `support.create_ticket` writes an audit record to `.aster/actions/audit.jsonl`
  and derives its ticket id deterministically from the `idempotency_key`.
  External-action registries with per-user permissions and MCP wiring are
  future work.
- **No blind side-effect replay.** Cognitive JIT guards refuse specialized
  execution for workflows containing `act` without human approval.

## Budgets and untrusted data

- **Budgets as security bounds:** timeout, max model calls, max input/output
  tokens are enforced. Before each provider HTTP attempt one atomic reservation
  takes (1) one call, (2) the attempt's maximum output tokens, and (3) a
  prompt-token estimate; a retry reserves all three again. Parallel siblings
  therefore cannot spend the same output allowance twice, and an attempt that
  cannot reserve is never sent. Actual usage is reconciled after the response
  and unused output reservation is released; a dispatched attempt that fails
  without usage keeps its conservative charges. Budget scope is a single
  workflow run — there is no shared cross-process budget yet. Prompt-token
  enforcement is **estimate-based** (`chars/4`, not the backend tokenizer), and
  `max_tokens` is a request parameter that a backend may ignore (reconciliation
  then fails the run rather than silently absorbing the overspend).
- **Untrusted inputs:** model output is validated against the declared schema
  locally (missing/wrong-type/unexpected fields rejected). Tool/model output
  is treated as data, not instructions.
- **Privacy by default.** Traces store SHA-256 content hashes + metadata only —
  never raw prompts, files, or credentials. Content recording is off.
- **Credentials:** resolved from environment at runtime by provider decls,
  never hardcoded, never written to traces; `aster doctor` redacts keys.
- **Delivery semantics:** v0.6 makes no exactly-once claim for external
  systems. `act` carries an optional `idempotency_key` field for future
  tool-backed execution.

## Daemon exposure

The daemon binds `127.0.0.1` only. It is a local execution surface; do not
expose it directly to a network.

- **Authentication:** set `ASTER_DAEMON_TOKEN` to a non-empty secret before
  starting `aster serve`. `POST /run` then requires
  `Authorization: Bearer <token>`; comparison is length-checked and
  constant-time. Requests without a valid token get `401` before the body is
  parsed or executed. `GET /health` stays unauthenticated (it returns only
  version/service). Setting an empty token is a startup error rather than a
  silent downgrade to no auth.
- **TLS:** the daemon does **not** terminate TLS itself. If it must be reached
  beyond the local machine, put it behind a TLS-terminating reverse proxy on
  the same host, require the bearer token at the proxy or daemon, and never
  port-forward the daemon's HTTP port. Native TLS is future work.
- **Request limits:** request bodies are capped at 8 MiB (`413`), socket
  reads/writes have a 15 s timeout so a stalled client cannot hold a handler
  thread forever, and malformed requests get a JSON error rather than a panic.
- **Connection limit:** at most `ASTER_DAEMON_MAX_CONNECTIONS` (default 64)
  handler threads run concurrently; excess connections are refused immediately
  with `503` (no thread spawned). Setting the variable to a non-positive or
  non-integer value is a startup error. There is still no per-client rate limit
  or multi-user isolation.
- **Residual risks:** the `/run`
  request accepts a `file` field and will read a local path (subject to the
  token gate); untrusted callers should not be given the token. These are
  documented limits, not silent guarantees.

## What was tested

The audit suite includes a deterministic mutation property test over parser and
checker inputs (300 mutants), ten malformed-provider response classes (invalid
JSON, missing/empty choices, null content, wrong usage types, 100 KB content),
tool registry/approval enforcement, truncated and tampered checkpoints,
concurrent checkpoint writes, a 100-run mock soak, a real-daemon test for
missing/wrong/correct bearer tokens, and a daemon connection-limit test (503 at
cap, slots freed on disconnect). These are deterministic regression tests,
not coverage-guided fuzzing, a long-duration soak, or a penetration test. See
`docs/AUDIT.md` for commands and the honest residual-gap list.

Threats deferred to later phases: MCP server trust/authorization flows,
prompt-injection defenses beyond schema validation, multi-user cache isolation
(inference caching is not enabled by default in v0.6; pure-compute cache keys
include expression + bound input values), native TLS, and per-client rate
limiting.
