# ASTER for VS Code

Syntax highlighting, snippets, and commands for ASTER `.ast` workflows.

## Commands
- **ASTER: Check File** — runs `aster check --json`, publishes diagnostics to Problems.
- **ASTER: Show Execution Plan** — runs `aster plan --explain --format mermaid`, opens the plan.
- **ASTER: Run (mock provider)** — runs the current file offline with the mock provider.

## Setup
1. Install the ASTER CLI (`cargo build --release` in the ASTER repo) and point
   `aster.binaryPath` at it (or put `aster` on PATH).
2. Optionally run `aster serve` for daemon-backed execution
   (`aster.daemonUrl`, default http://127.0.0.1:8787).

## Status / limits
Syntax highlighting + snippets + check/plan/run commands are functional.
Diagnostics use `aster check --json` (line/col/code). A full LSP server
(completion, hover, go-to-definition) and visual DAG debugger are roadmap items
(Phase 4), not yet shipped — plan output is the current inspection surface.
