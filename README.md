# ASTER - a typed, effect-aware AI workflow language (v0.6)

ASTER (AI Systems, Tooling, Execution and Runtime) is an AI-native typed workflow
language with a compiler, DAG runtime, structured tracing, and a guarded
Cognitive JIT that specializes recurring workflows from validated traces.

**It is not an LLM and not a serving engine.** ASTER sits above existing
inference engines (llama.cpp server, vLLM, SGLang, OpenAI-compatible endpoints)
and makes application-level execution explicit: `infer` (probabilistic),
`compute` (deterministic), `decide` (bounded choice), `act` (external, gated),
`verify` (invariants), with budgets and effects tracked by the type system.

```aster
provider local = openai_compatible {
    endpoint: env("ASTER_BASE_URL")
    model: env("ASTER_MODEL")
    api_key: env_optional("ASTER_API_KEY")
}
enum Category { billing technical account general }
schema Ticket { category: Category priority: Int[1, 5] summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    budget { max_output_tokens: 512 timeout: 20s }
    let normalized = compute trim(email)
    let ticket = infer local {
        input: normalized
        instruction: "Classify this support email."
        output: Ticket
        temperature: 0.0
    }
    verify ticket {
        assert ticket.priority >= 1
        assert ticket.priority <= 5
    }
    return ticket
}
```

## Quick start (offline, mock provider)

```powershell
cargo build --release
.\target\release\aster.exe check examples/ticket.ast
.\target\release\aster.exe run examples/ticket.ast --input fixtures/ticket.json
.\target\release\aster.exe trace list
.\target\release\aster.exe optimize examples/ticket.ast --traces .aster/traces --eval fixtures/holdout.jsonl
.\target\release\aster.exe bench examples/ticket.ast --runs 20
cargo test
```

Real inference: set `ASTER_USE_REAL_PROVIDER=1`, `ASTER_BASE_URL`, `ASTER_MODEL`
(optionally `ASTER_API_KEY`) pointing at any OpenAI-compatible
`/v1/chat/completions` endpoint (llama.cpp server, vLLM, SGLang, LM Studio).
Without that flag ASTER uses the deterministic mock provider — usable with no
network. The mock is for development/testing only; it never silently substitutes
for a real model when real mode is requested.

## Commands

| Command | Purpose |
|---|---|
| `aster init <name>` | scaffold project |
| `aster check <file> [--json]` | parse + type/effect check, diagnostics, exit 2 on error |
| `aster fmt <file> [--stdout]` | pretty-print from AST |
| `aster run <file> --input in.json [--mock\|--specialized artifact]` | execute, record trace |
| `aster build <file> [--optimize] [--out air.json]` | AIR artifact |
| `aster inspect <file>` / `aster plan <file> [--format dot\|mermaid]` | typed IR + execution plan |
| `aster trace list\|show <run-id>` | SQLite trace history (hashes only by default) |
| `aster optimize <file> --traces dir [--eval holdout.jsonl]` | Cognitive JIT artifact + validation report |
| `aster bench <file> --runs N` | baseline vs optimized, break-even, no fabricated speedups |
| `aster eval <file> --dataset d.jsonl [--mock] [--out r.json]` | accuracy/validity/latency/token/call report on a JSONL dataset; flags deterministic coverage and false-deterministic answers |
| `aster lsp` | language server over stdio: diagnostics, hover, completion, formatting, symbols |
| `aster doctor` | environment diagnostics (credentials redacted) |
| `aster serve [--port 8787] [--mock]` | persistent daemon: compiled-program cache, no per-run spawn, HTTP `/run` + `/health`; set `ASTER_DAEMON_TOKEN` to require `Authorization: Bearer <token>` on `/run` |

## v0.6 scope (honest)

Implemented: lexer/parser/formatter, strong static checking (unknown fields,
undefined vars, return types, duplicate defs, unknown builtins), effect system
(Pure/Inference/IO/ToolCall/StateMutation/Random/Network), typed AIR DAG with
DOT/Mermaid export, dependency-aware parallel scheduler (bounded threads),
budgets (timeout, model calls, input/output tokens), structured-output validation
with one bounded repair, mock + OpenAI-compatible providers, SQLite traces
(content-hashed, never raw prompts by default), static optimizer (constant
folding, CSE for pure compute, DCE analysis), Cognitive JIT (≥2-trace evidence,
stable/varying analysis, guards, holdout validation, fallback — never blind
`act` replay).

Postponed (by design): custom GPU kernels, model training, arbitrary shell
execution (`act` runs only registered tools — `echo`, `support.create_ticket` —
under approval gating), tensor/MLIR lowering, streaming, package manager.
`aster lsp` covers diagnostics/hover/completion/formatting/symbols, not the
full Language Server Protocol surface.

Verified against real local models downloaded from Hugging Face
(Qwen2.5-0.5B-Instruct, SmolLM2-360M-Instruct): `python scripts/matrix_real.py`
exercises all 25 features end-to-end (25/25 on both models via Ollama's
OpenAI-compatible endpoint; see `docs/BENCHMARKS.md` for accuracy/latency
numbers and a documented llama.cpp dev-build grammar bug ASTER works around).

See `docs/` for LANGUAGE, ARCHITECTURE, COMPILER, RUNTIME, COGNITIVE_JIT,
SECURITY, BENCHMARKS, RESEARCH, and the December 2026 correctness/security
[audit](docs/AUDIT.md).

## Correctness before speed

No benchmark in this repo claims a speedup from Rust or from the mock provider.
`aster bench` measures ASTER overhead under the mock and prints the break-even
formula `N = C_compile / (C_baseline − C_optimized)` only when the denominator
is positive. Real-endpoint numbers require real runs.
