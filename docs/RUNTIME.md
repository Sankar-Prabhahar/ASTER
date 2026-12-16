# Runtime

- Scheduler: Kahn levels over AIR; ready Infer/Decide nodes run on bounded
  threads (`max_concurrency`, default 4). Pure nodes run inline with a
  content-addressed cache keyed by expression + bound input values.
- Budgets enforced: wall-clock timeout (also passed into in-flight provider
  requests), max model calls (actual provider HTTP attempts, including repair,
  escalation and provider fallback chains), max input/output tokens
  (provider-reported; unknown reported as unknown, never estimated). Tool calls
  are not charged as model calls. Over-budget multi-attempt completions are
  detected after they return, since tokens are already spent.
- Providers: `ModelProvider` trait. `MockProvider` deterministic/offline.
  `OpenAiProvider` POSTs OpenAI-compatible `/v1/chat/completions`. When a
  schema is present it first tries grammar-constrained
  `response_format: json_schema` (non-strict — llama.cpp rejects `strict`),
  falls back to `json_object`, then plain prompting; the prompt always embeds
  the JSON schema. Small local models get `repeat_penalty` (localhost only,
  override via `ASTER_REPEAT_PENALTY`) to prevent repetition-loop degeneration.
  Output is extracted robustly (fences/prose tolerant) and validated locally;
  one bounded repair retry carries the validation error back to the model.
  Workflow `max_output_tokens` budgets are forwarded as `max_tokens`.
  Known backend issue: llama.cpp dev builds (b12343) intermittently 500 on
  grammar requests — see BENCHMARKS.md; ASTER's fallback chain (grammar retry →
  json_object → capped plain) absorbs transient failures, and Ollama `/v1`
  structured output passed the full 25-feature real-model matrix cleanly.
  Endpoint/model/key from provider decl `env()`. Activate with
  `ASTER_USE_REAL_PROVIDER=1`. Default endpoint `http://127.0.0.1:8080`
  (llama.cpp server).
- Structured validation rejects missing/wrong-type/unexpected properties.
- Traces: SQLite (`.aster/traces/traces.db`), hashed inputs/outputs, per-node
  duration/tokens/cache status, fallback reasons. JSONL export supported.
- `act` executes only registered tools (`echo`, `support.create_ticket`)
  under the approval gate; unknown tools refused (see SECURITY.md).
