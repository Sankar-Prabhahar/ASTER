use crate::ast::*;
use crate::value::Value as AValue;
use serde_json::{json, Value as Json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

#[derive(Debug, Clone)]
pub struct Completion {
    pub value: AValue,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub raw: String,
    /// Stage timings (ms) for profiling: prompt construction, schema generation,
    /// queue+send latency to first token, generation to completion.
    pub prompt_ms: f64,
    pub schema_ms: f64,
    pub ttft_ms: f64,
    pub gen_ms: f64,
    /// Number of provider HTTP attempts this completion actually consumed
    /// (includes provider fallback chain, repair retries, escalation).
    pub model_calls: i64,
}
impl Completion {
    pub fn new(value: AValue, pt: Option<i64>, ct: Option<i64>, raw: String) -> Self {
        Self {
            value,
            prompt_tokens: pt.map(|v| v.max(0)),
            completion_tokens: ct.map(|v| v.max(0)),
            raw,
            prompt_ms: 0.0,
            schema_ms: 0.0,
            ttft_ms: 0.0,
            gen_ms: 0.0,
            model_calls: 1,
        }
    }
}

/// (content, prompt_tokens, completion_tokens, ttft_ms, gen_ms, http_calls)
pub type RawCompletion = (String, Option<i64>, Option<i64>, f64, f64, i64);

/// Thread-safe, preemptive budget shared by every provider call in one workflow.
///
/// `try_reserve_call` is the hard gate: it is executed *before* each HTTP
/// attempt, so a provider fallback chain cannot spend more calls than the
/// remaining allowance. Token budget is necessarily estimate-based before a
/// call (a chars/4 prompt estimate) and is reconciled with provider-reported
/// usage afterwards; missing usage leaves the estimate charged, never zero.
pub struct CallBudget {
    max_calls: i64,
    remaining_calls: AtomicI64,
    used_calls: AtomicI64,
    max_input_tokens: i64,
    remaining_input: AtomicI64,
    max_output_tokens: i64,
    remaining_output: AtomicI64,
    cancelled: AtomicBool,
}

impl CallBudget {
    pub fn new(max_calls: i64, max_input_tokens: i64, max_output_tokens: i64) -> Self {
        Self {
            max_calls,
            remaining_calls: AtomicI64::new(max_calls),
            used_calls: AtomicI64::new(0),
            max_input_tokens,
            remaining_input: AtomicI64::new(max_input_tokens),
            max_output_tokens,
            remaining_output: AtomicI64::new(max_output_tokens),
            cancelled: AtomicBool::new(false),
        }
    }
    pub fn unbounded() -> Self {
        Self::new(i64::MAX, i64::MAX, i64::MAX)
    }
    fn is_bounded(v: i64) -> bool {
        v != i64::MAX
    }
    pub fn try_reserve_call(&self) -> Result<(), String> {
        loop {
            let rem = self.remaining_calls.load(Ordering::SeqCst);
            if rem <= 0 {
                self.cancelled.store(true, Ordering::SeqCst);
                return Err(format!(
                    "budget exceeded: max_model_calls={} exceeded (used {})",
                    self.max_calls,
                    self.used_calls.load(Ordering::SeqCst)
                ));
            }
            if self
                .remaining_calls
                .compare_exchange(rem, rem - 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                self.used_calls.fetch_add(1, Ordering::SeqCst);
                return Ok(());
            }
        }
    }
    /// Reserve one complete provider attempt in the required order: call,
    /// maximum permitted output, then estimated input. The returned guard rolls
    /// back every reservation if the attempt is dropped before dispatch. Once
    /// dispatched, dropping it without reconciliation keeps the conservative
    /// charges (a failed provider may have consumed tokens).
    pub fn begin_attempt(
        &self,
        requested_output: Option<i64>,
        input_chars: usize,
    ) -> Result<AttemptReservation<'_>, String> {
        if self.is_cancelled() {
            return Err("budget exceeded: workflow cancelled by a parallel budget failure".into());
        }
        self.try_reserve_call()?;
        let (output_reserved, output_cap) = match self.reserve_output(requested_output) {
            Ok(v) => v,
            Err(e) => {
                self.release_call();
                return Err(e);
            }
        };
        let input_reserved = match self.reserve_input_estimate(input_chars) {
            Ok(v) => v,
            Err(e) => {
                self.reconcile_output(output_reserved, Some(0));
                self.release_call();
                return Err(e);
            }
        };
        Ok(AttemptReservation {
            budget: self,
            input_reserved,
            output_reserved,
            output_cap,
            dispatched: false,
            settled: false,
        })
    }
    fn release_call(&self) {
        self.remaining_calls.fetch_add(1, Ordering::SeqCst);
        self.used_calls.fetch_sub(1, Ordering::SeqCst);
    }
    /// Reserve an estimated input-token charge before an HTTP attempt. The
    /// estimate is deliberately conservative (chars/4, at least 1) because the
    /// runtime has no tokenizer; the actual charge is reconciled after the call.
    pub fn reserve_input_estimate(&self, chars: usize) -> Result<i64, String> {
        if !Self::is_bounded(self.max_input_tokens) {
            return Ok(0);
        }
        let est = i64::try_from(chars.div_ceil(4).max(1)).unwrap_or(i64::MAX);
        loop {
            let rem = self.remaining_input.load(Ordering::SeqCst);
            if rem < est {
                self.cancelled.store(true, Ordering::SeqCst);
                return Err(format!(
                    "budget exceeded: max_input_tokens={} would be exceeded (estimated {} more, {} left)",
                    self.max_input_tokens, est, rem.max(0)
                ));
            }
            if self
                .remaining_input
                .compare_exchange(rem, rem - est, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Ok(est);
            }
        }
    }
    /// Replace a reserved estimate with actual provider-reported prompt tokens.
    /// `None` keeps the estimate charged (never silently free). Negative or
    /// absurd provider values are clamped/saturated so a hostile response
    /// cannot wrap the counter into looking unspent.
    pub fn reconcile_input(&self, reserved: i64, actual: Option<i64>) {
        if !Self::is_bounded(self.max_input_tokens) || reserved <= 0 {
            return;
        }
        if let Some(actual) = actual {
            let actual = actual.max(0);
            if actual >= reserved {
                Self::saturating_sub(&self.remaining_input, actual - reserved);
            } else {
                Self::saturating_add(&self.remaining_input, reserved - actual);
            }
        }
    }
    fn saturating_sub(counter: &AtomicI64, amount: i64) {
        let _ = counter.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
            Some(cur.saturating_sub(amount.max(0)))
        });
    }
    fn saturating_add(counter: &AtomicI64, amount: i64) {
        let _ = counter.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
            Some(cur.saturating_add(amount.max(0)))
        });
    }
    /// Atomically reserve the maximum output this attempt may request. Unlike a
    /// read-only cap, concurrent attempts cannot all assume the same allowance
    /// is unspent. Returns (reserved tokens, provider-side max_tokens cap).
    fn reserve_output(&self, requested: Option<i64>) -> Result<(i64, Option<i64>), String> {
        if !Self::is_bounded(self.max_output_tokens) {
            return Ok((0, requested.map(|n| n.max(0))));
        }
        loop {
            let rem = self.remaining_output.load(Ordering::SeqCst);
            if rem <= 0 {
                self.cancelled.store(true, Ordering::SeqCst);
                return Err(format!(
                    "budget exceeded: max_output_tokens={} exceeded (used {})",
                    self.max_output_tokens,
                    self.max_output_tokens.saturating_sub(rem)
                ));
            }
            let reserve = requested.unwrap_or(rem).max(0).min(rem);
            if self
                .remaining_output
                .compare_exchange(rem, rem - reserve, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Ok((reserve, Some(reserve)));
            }
        }
    }
    /// Reconcile a dispatched attempt's output reservation. Unused reservation
    /// is released only when the provider reports usage; `None` keeps the full
    /// reservation charged. Negative values clamp to zero and can never refund
    /// more than this attempt reserved.
    pub fn reconcile_output(&self, reserved: i64, actual: Option<i64>) {
        if !Self::is_bounded(self.max_output_tokens) || reserved <= 0 {
            return;
        }
        if let Some(actual) = actual {
            let actual = actual.max(0);
            if actual >= reserved {
                Self::saturating_sub(&self.remaining_output, actual - reserved);
            } else {
                Self::saturating_add(&self.remaining_output, reserved - actual);
            }
        }
    }
    /// True when the run must stop: a hard call reservation failed or actual
    /// token usage overshot the workflow allowance.
    pub fn check(&self) -> Option<String> {
        if Self::is_bounded(self.max_input_tokens) {
            let rem = self.remaining_input.load(Ordering::SeqCst);
            if rem < 0 {
                return Some(format!(
                    "budget exceeded: max_input_tokens={} exceeded (used {})",
                    self.max_input_tokens,
                    self.max_input_tokens.saturating_sub(rem)
                ));
            }
        }
        if Self::is_bounded(self.max_output_tokens) {
            let rem = self.remaining_output.load(Ordering::SeqCst);
            if rem < 0 {
                return Some(format!(
                    "budget exceeded: max_output_tokens={} exceeded (used {})",
                    self.max_output_tokens,
                    self.max_output_tokens.saturating_sub(rem)
                ));
            }
        }
        None
    }
    pub fn used_calls(&self) -> i64 {
        self.used_calls.load(Ordering::SeqCst)
    }
    pub fn remaining_calls(&self) -> i64 {
        self.remaining_calls.load(Ordering::SeqCst)
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Atomic reservations for one provider attempt. Use `mark_dispatched`
/// immediately before the provider request and `reconcile` after a response.
/// Dropping an undispatched guard releases the call, output, and input charges.
pub struct AttemptReservation<'a> {
    budget: &'a CallBudget,
    input_reserved: i64,
    output_reserved: i64,
    output_cap: Option<i64>,
    dispatched: bool,
    settled: bool,
}

impl AttemptReservation<'_> {
    pub fn output_cap(&self) -> Option<i64> {
        self.output_cap
    }
    pub fn mark_dispatched(&mut self) {
        self.dispatched = true;
    }
    pub fn reconcile(mut self, prompt_tokens: Option<i64>, completion_tokens: Option<i64>) {
        // Mark settled first so Drop cannot double-release after reconciliation.
        self.settled = true;
        self.budget
            .reconcile_input(self.input_reserved, prompt_tokens);
        self.budget
            .reconcile_output(self.output_reserved, completion_tokens);
    }
}

impl Drop for AttemptReservation<'_> {
    fn drop(&mut self) {
        if !self.dispatched && !self.settled {
            self.budget.reconcile_output(self.output_reserved, Some(0));
            self.budget.reconcile_input(self.input_reserved, Some(0));
            self.budget.release_call();
        }
    }
}

pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    #[allow(clippy::too_many_arguments)]
    fn complete_structured(
        &self,
        instruction: &str,
        input: &AValue,
        schema: Option<&SchemaDecl>,
        temperature: f64,
        max_output_tokens: Option<i64>,
        // Remaining wall-clock allowance for this call (None = provider default).
        timeout: Option<std::time::Duration>,
        // Shared preemptive budget for this workflow (None = unaccounted caller).
        budget: Option<&CallBudget>,
    ) -> Result<Completion, String>;
    fn complete_choice(
        &self,
        input: &AValue,
        choices: &[String],
        timeout: Option<std::time::Duration>,
        budget: Option<&CallBudget>,
    ) -> Result<Completion, String>;
    fn capabilities(&self) -> Json {
        json!({"structured_output": true, "streaming": false, "prefix_cache": false})
    }
}

/// Deterministic offline provider. Heuristic, schema-conformant, never pretends to be a real model.
pub struct MockProvider {
    pub model: String,
    pub enums: BTreeMap<String, Vec<String>>,
}
impl MockProvider {
    pub fn new() -> Self {
        Self {
            model: "mock-aster-1".into(),
            enums: BTreeMap::new(),
        }
    }
    pub fn with_enums(enums: BTreeMap<String, Vec<String>>) -> Self {
        Self {
            model: "mock-aster-1".into(),
            enums,
        }
    }
}
impl Default for MockProvider {
    fn default() -> Self {
        Self::new()
    }
}

fn pick_enum(values: &[String], lower: &str) -> String {
    // direct mention wins
    for v in values {
        if lower.contains(&v.to_lowercase()) {
            return v.clone();
        }
    }
    let kw: &[(&str, &[&str])] = &[
        (
            "billing",
            &[
                "bill",
                "invoice",
                "payment",
                "charge",
                "refund",
                "overcharg",
            ],
        ),
        (
            "account",
            &[
                "password", "account", "login", "access", "locked", "sign in",
            ],
        ),
        (
            "technical",
            &["crash", "error", "bug", "broken", "fails", "throws"],
        ),
    ];
    for (val, words) in kw {
        if values.iter().any(|v| v == val) && words.iter().any(|w| lower.contains(w)) {
            return val.to_string();
        }
    }
    values
        .iter()
        .find(|v| v.as_str() == "general")
        .cloned()
        .unwrap_or_else(|| values.first().cloned().unwrap_or_default())
}

fn fill_field(
    name: &str,
    ty: &TypeExpr,
    input_text: &str,
    schema_name: &str,
    enums: &BTreeMap<String, Vec<String>>,
) -> Json {
    let lower = input_text.to_lowercase();
    if let Some(values) = enums.get(ty.base()) {
        return json!(pick_enum(values, &lower));
    }
    let nonempty = |s: &str| -> String {
        let t = s.trim();
        if t.is_empty() {
            "n/a".to_string()
        } else {
            t.to_string()
        }
    };
    match ty.base() {
        "Text" => match name {
            "category" => {
                if lower.contains("bill")
                    || lower.contains("invoice")
                    || lower.contains("payment")
                    || lower.contains("charge")
                {
                    json!("billing")
                } else if lower.contains("password")
                    || lower.contains("account")
                    || lower.contains("login")
                    || lower.contains("access")
                {
                    json!("account")
                } else if lower.contains("crash")
                    || lower.contains("error")
                    || lower.contains("bug")
                    || lower.contains("technical")
                    || lower.contains("broken")
                {
                    json!("technical")
                } else {
                    json!("general")
                }
            }
            "summary" => json!(truncate(&nonempty(input_text), 120)),
            "title" => json!(truncate(&nonempty(input_text), 60)),
            _ => json!(truncate(&nonempty(input_text), 200)),
        },
        "Int" => match name {
            "priority" => json!(if lower.contains("urgent")
                || lower.contains("outage")
                || lower.contains("critical")
            {
                5
            } else if lower.contains("important") {
                3
            } else {
                2
            }),
            _ => json!(1),
        },
        "Float" => match name {
            "confidence" => json!(0.9),
            _ => json!(0.5),
        },
        "Bool" => json!(lower.contains("yes") || lower.contains("true")),
        "List" => {
            let TypeExpr::Named(_, a) = ty;
            let inner = a
                .first()
                .cloned()
                .unwrap_or_else(|| TypeExpr::named("Text"));
            json!([fill_field(name, &inner, input_text, schema_name, enums)])
        }
        _ => {
            let _ = schema_name;
            json!(truncate(&nonempty(input_text), 200))
        }
    }
}
fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n).collect::<String>() + "…"
    }
}

impl ModelProvider for MockProvider {
    fn name(&self) -> &str {
        &self.model
    }
    fn complete_structured(
        &self,
        _instruction: &str,
        input: &AValue,
        schema: Option<&SchemaDecl>,
        _temperature: f64,
        max_output_tokens: Option<i64>,
        _timeout: Option<std::time::Duration>,
        budget: Option<&CallBudget>,
    ) -> Result<Completion, String> {
        let input_text = input.as_text();
        let mut reservation = budget
            .map(|b| b.begin_attempt(max_output_tokens.or(Some(512)), input_text.len() + 32))
            .transpose()?;
        if let Some(r) = reservation.as_mut() {
            r.mark_dispatched();
        }
        let val = match schema {
            Some(sc) => {
                let mut obj = serde_json::Map::new();
                for f in &sc.fields {
                    let mut v = fill_field(&f.name, &f.ty, &input_text, &sc.name, &self.enums);
                    if let Some((lo, hi)) = f.bounds {
                        if let Some(n) = v.as_f64() {
                            let c = n.clamp(lo, hi);
                            v = if f.ty.base() == "Int" {
                                json!(c as i64)
                            } else {
                                json!(c)
                            };
                        }
                    }
                    obj.insert(f.name.clone(), v);
                }
                Json::Object(obj)
            }
            None => json!({"result": truncate(&input_text, 200)}),
        };
        let raw = val.to_string();
        let ct = (raw.len() / 4).max(1) as i64;
        let pt = (input_text.len() / 4).max(1) as i64;
        if let Some(r) = reservation.take() {
            r.reconcile(Some(pt), Some(ct));
        }
        Ok(Completion::new(
            AValue::from_json(&val),
            Some(pt),
            Some(ct),
            raw,
        ))
    }
    fn complete_choice(
        &self,
        input: &AValue,
        choices: &[String],
        _timeout: Option<std::time::Duration>,
        budget: Option<&CallBudget>,
    ) -> Result<Completion, String> {
        let input_text = input.as_text();
        let mut reservation = budget
            .map(|b| b.begin_attempt(Some(1), input_text.len() + 32))
            .transpose()?;
        if let Some(r) = reservation.as_mut() {
            r.mark_dispatched();
        }
        let text = input.as_text().to_lowercase();
        let mut best = choices.first().cloned().unwrap_or_default();
        for c in choices {
            if text.contains(&c.to_lowercase()) {
                best = c.clone();
                break;
            }
        }
        // keyword heuristics for common routing
        if text.contains("bill") || text.contains("invoice") || text.contains("payment") {
            for c in choices {
                if c == "billing" {
                    best = c.clone();
                }
            }
        }
        if text.contains("password") || text.contains("account") || text.contains("login") {
            for c in choices {
                if c == "account" {
                    best = c.clone();
                }
            }
        }
        if text.contains("crash") || text.contains("error") || text.contains("bug") {
            for c in choices {
                if c == "technical" {
                    best = c.clone();
                }
            }
        }
        let pt = (input_text.len() / 4).max(1) as i64;
        if let Some(r) = reservation.take() {
            r.reconcile(Some(pt), Some(1));
        }
        Ok(Completion::new(
            AValue::Text(best.clone()),
            Some(pt),
            Some(1),
            best,
        ))
    }
}

/// OpenAI-compatible HTTP provider (chat/completions). Works with llama.cpp server, vLLM, SGLang, OpenAI, LM Studio.
pub struct OpenAiProvider {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
    pub enums: BTreeMap<String, Vec<String>>,
}
/// Process-wide pool of ureq agents keyed by endpoint URL. ureq agents pool
/// keep-alive connections internally, so reusing one agent per endpoint avoids
/// a fresh TCP/HTTP handshake on every provider call. Per-request deadlines are
/// applied with `Request::timeout`, not baked into the pooled agent.
fn pooled_agent(endpoint_url: &str) -> ureq::Agent {
    static POOL: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, ureq::Agent>>,
    > = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut map = pool.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(agent) = map.get(endpoint_url) {
        return agent.clone();
    }
    if map.len() > 128 {
        map.clear();
    }
    let agent = ureq::AgentBuilder::new().build();
    map.insert(endpoint_url.to_string(), agent.clone());
    agent
}

impl OpenAiProvider {
    pub fn endpoint_url(&self) -> String {
        let base = self.endpoint.trim_end_matches('/');
        if base.ends_with("/v1/chat/completions") {
            base.to_string()
        } else if base.ends_with("/v1") {
            format!("{}/chat/completions", base)
        } else {
            format!("{}/v1/chat/completions", base)
        }
    }
    fn schema_json(&self, schema: Option<&SchemaDecl>) -> Option<Json> {
        schema.map(|sc| field_schema_jsons(sc, &self.enums))
    }
    /// Returns (parsed JSON, ttft_ms, total_ms). Streams the body so TTFT
    /// (time to first response byte) can be measured separately from generation.
    fn call(
        &self,
        body: Json,
        timeout: Option<std::time::Duration>,
    ) -> Result<(Json, f64, f64), String> {
        use std::io::Read;
        // Caller passes the remaining workflow deadline; fall back to the fixed
        // provider default (180s) when no budget was supplied. Clamp to >=1ms so a
        // near-expired budget fails fast instead of becoming an unbounded wait.
        let dur = timeout
            .unwrap_or_else(|| std::time::Duration::from_secs(self.timeout_secs.max(1)))
            .max(std::time::Duration::from_millis(1));
        let agent = pooled_agent(&self.endpoint_url());
        let mut req = agent
            .post(&self.endpoint_url())
            .timeout(dur)
            .set("Content-Type", "application/json");
        if let Some(k) = &self.api_key {
            if !k.is_empty() {
                req = req.set("Authorization", &format!("Bearer {}", k));
            }
        }
        let t0 = std::time::Instant::now();
        let resp = match req.send_json(body) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, resp)) => {
                let txt = resp.into_string().unwrap_or_default();
                return Err(format!("provider HTTP {}: {}", code, truncate(&txt, 500)));
            }
            Err(e) => return Err(format!("provider request failed: {}", e)),
        };
        let mut reader = resp.into_reader();
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut ttft_ms: Option<f64> = None;
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                Err(e) => return Err(format!("provider response read failed: {}", e)),
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let parsed: Json = serde_json::from_slice(&buf)
            .map_err(|e| format!("provider returned invalid JSON: {}", e))?;
        Ok((parsed, ttft_ms.unwrap_or(total_ms), total_ms))
    }
    fn complete_raw(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
        max_output_tokens: Option<i64>,
        json_mode: bool,
        timeout: Option<std::time::Duration>,
    ) -> Result<RawCompletion, String> {
        self.complete_raw_mode(
            system,
            user,
            temperature,
            max_output_tokens,
            if json_mode { 1 } else { 0 },
            None,
            None,
            timeout,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn complete_raw_mode(
        &self,
        system: &str,
        user: &str,
        temperature: f64,
        max_output_tokens: Option<i64>,
        mode: u8,
        schema: Option<&Json>,
        schema_name: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> Result<RawCompletion, String> {
        // mode: 0=plain, 1=json_object, 2=json_schema (grammar-constrained where supported)
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "temperature": temperature,
        });
        if let Some(m) = max_output_tokens {
            body["max_tokens"] = json!(m);
        }
        match mode {
            1 => {
                body["response_format"] = json!({"type": "json_object"});
            }
            2 => {
                if let Some(sj) = schema {
                    // NOTE: no "strict": true — llama.cpp grammar builder rejects strict schemas (HTTP 500, verified 2026-12-13).
                    body["response_format"] = json!({"type": "json_schema", "json_schema": {"name": schema_name.unwrap_or("AsterSchema"), "schema": sj}});
                } else {
                    body["response_format"] = json!({"type": "json_object"});
                }
            }
            _ => {}
        }
        // Small local models degenerate into repetition loops without a penalty (verified with Qwen2.5-0.5B).
        // Hosted OpenAI APIs reject unknown fields, so only send it to local endpoints (or when explicitly configured).
        let local = self.endpoint.contains("127.0.0.1") || self.endpoint.contains("localhost");
        let rp_env = std::env::var("ASTER_REPEAT_PENALTY")
            .ok()
            .and_then(|v| v.parse::<f64>().ok());
        if local || rp_env.is_some() {
            body["repeat_penalty"] = json!(rp_env.unwrap_or(1.1));
        }
        let (resp, ttft_ms, total_ms) = self.call(body, timeout)?;
        let content = resp
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .ok_or_else(|| {
                format!(
                    "provider response missing choices[0].message.content: {}",
                    resp
                )
            })?
            .to_string();
        let usage = resp.get("usage");
        // Clamp at the parse site: negative provider usage is treated as 0 so it
        // can neither refund budget nor appear as a negative total downstream.
        let pt = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_i64())
            .map(|v| v.max(0));
        let ct = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_i64())
            .map(|v| v.max(0));
        Ok((content, pt, ct, ttft_ms, (total_ms - ttft_ms).max(0.0), 1))
    }
}
impl ModelProvider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.model
    }
    fn capabilities(&self) -> Json {
        json!({"structured_output": true, "streaming": false, "prefix_cache": false, "endpoint": self.endpoint})
    }
    fn complete_structured(
        &self,
        instruction: &str,
        input: &AValue,
        schema: Option<&SchemaDecl>,
        temperature: f64,
        max_output_tokens: Option<i64>,
        timeout: Option<std::time::Duration>,
        budget: Option<&CallBudget>,
    ) -> Result<Completion, String> {
        // Embed the target JSON schema in the prompt: `response_format: json_object`
        // alone does NOT tell the model which keys to produce (works on some hosted
        // APIs via the prompt, fails on small local models). Schema-in-prompt is portable.
        let t_schema = std::time::Instant::now();
        let sj = schema.and_then(|sc| self.schema_json(Some(sc)));
        let schema_ms = t_schema.elapsed().as_secs_f64() * 1000.0;
        let t_prompt = std::time::Instant::now();
        let system = match schema {
            Some(sc) => {
                let _ = sc;
                // Compact schema + lean boilerplate: fewer tokens, and long/pretty prompts
                // deterministically crash llama.cpp grammar sampling (HTTP 500 beyond
                // ~600 prompt chars with a schema, verified 2026-12-13, b12343).
                format!(
                    "{}\nJSON schema: {}\nRespond with ONLY the JSON object.",
                    instruction,
                    serde_json::to_string(sj.as_ref().unwrap_or(&Json::Null)).unwrap()
                )
            }
            None => format!("{}\nRespond with ONLY the JSON object.", instruction),
        };
        let user = match input {
            AValue::Text(s) => s.clone(),
            other => other.to_json().to_string(),
        };
        let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;
        // Prefer grammar-constrained json_schema decoding when a schema exists;
        // fall back to json_object, then plain prompting, if the backend rejects it.
        let sname = schema.map(|sc| sc.name.clone());
        let eff_max = max_output_tokens.or(Some(512));
        let input_chars = system.len() + user.len() + 32;
        let started = std::time::Instant::now();
        let mut calls: i64 = 0;
        let attempt: Result<RawCompletion, String> = match &sj {
            Some(s) => {
                // Fallback chain: grammar json_schema (2 tries) -> json_object -> plain (hard cap 128).
                // Each attempted HTTP request reserves one call *before* it is sent and is
                // charged its own prompt estimate: a retry resends the full prompt, so one
                // charge per `complete_structured` call would undercount input tokens by
                // the number of attempts.
                let mut last_err = String::from("no provider attempt made");
                let mut ok: Option<RawCompletion> = None;
                for (mode, requested_cap) in [
                    (2u8, eff_max),
                    (2u8, eff_max),
                    (1u8, eff_max),
                    (0u8, Some(128)),
                ] {
                    if let Some(b) = budget {
                        if b.is_cancelled() {
                            return Err(
                                "budget exceeded: workflow cancelled by a parallel budget failure"
                                    .to_string(),
                            );
                        }
                    }
                    // Atomic per-attempt reservation: call -> max output -> estimated
                    // input. Parallel siblings cannot share one output allowance.
                    let mut reservation = match budget {
                        Some(b) => Some(b.begin_attempt(requested_cap, input_chars)?),
                        None => None,
                    };
                    let cap = match &reservation {
                        Some(r) => r.output_cap(),
                        None => requested_cap,
                    };
                    let remaining = timeout.map(|t| t.saturating_sub(started.elapsed()));
                    if remaining == Some(std::time::Duration::ZERO) {
                        // No request is sent: dropping the undispatched guard
                        // releases the call, output, and input charges.
                        drop(reservation);
                        last_err =
                            "provider call timed out (workflow timeout budget exhausted)".into();
                        break;
                    }
                    if let Some(r) = reservation.as_mut() {
                        r.mark_dispatched();
                    }
                    calls += 1;
                    match self.complete_raw_mode(
                        &system,
                        &user,
                        temperature,
                        cap,
                        mode,
                        if mode == 2 { Some(s) } else { None },
                        if mode == 2 { sname.as_deref() } else { None },
                        remaining,
                    ) {
                        Ok(r) => {
                            if let Some(res) = reservation.take() {
                                res.reconcile(r.1, r.2);
                            }
                            ok = Some(r);
                            break;
                        }
                        // Request was dispatched: dropping the guard keeps the
                        // full conservative charges when no usage is reported.
                        Err(e) => last_err = e,
                    }
                }
                match ok {
                    Some(r) => Ok(r),
                    None => Err(last_err),
                }
            }
            None => {
                if let Some(b) = budget {
                    if b.is_cancelled() {
                        return Err(
                            "budget exceeded: workflow cancelled by a parallel budget failure"
                                .to_string(),
                        );
                    }
                }
                let mut reservation = match budget {
                    Some(b) => Some(b.begin_attempt(eff_max, input_chars)?),
                    None => None,
                };
                let cap = match &reservation {
                    Some(r) => r.output_cap(),
                    None => eff_max,
                };
                if let Some(r) = reservation.as_mut() {
                    r.mark_dispatched();
                }
                calls += 1;
                match self.complete_raw(&system, &user, temperature, cap, true, timeout) {
                    Ok(r) => {
                        if let Some(res) = reservation.take() {
                            res.reconcile(r.1, r.2);
                        }
                        Ok(r)
                    }
                    // Dispatched without usage: keep conservative charges.
                    Err(e) => Err(e),
                }
            }
        };
        let (content, pt, ct, ttft_ms, gen_ms, _) = attempt?;
        let parsed = extract_json(&content)
            .map_err(|e| format!("{} (raw: {})", e, truncate(&content, 300)))?;
        Ok(Completion {
            value: AValue::from_json(&parsed),
            prompt_tokens: pt,
            completion_tokens: ct,
            raw: content,
            prompt_ms,
            schema_ms,
            ttft_ms,
            gen_ms,
            model_calls: calls,
        })
    }
    fn complete_choice(
        &self,
        input: &AValue,
        choices: &[String],
        timeout: Option<std::time::Duration>,
        budget: Option<&CallBudget>,
    ) -> Result<Completion, String> {
        let system = format!("Choose exactly one of these options and reply with ONLY that exact option text, nothing else: {}", choices.join(", "));
        let user = match input {
            AValue::Text(s) => s.clone(),
            other => other.to_json().to_string(),
        };
        let mut reservation = match budget {
            Some(b) => Some(b.begin_attempt(Some(64), system.len() + user.len() + 32)?),
            None => None,
        };
        let cap = match &reservation {
            Some(r) => r.output_cap(),
            None => Some(64),
        };
        if let Some(r) = reservation.as_mut() {
            r.mark_dispatched();
        }
        let (content, pt, ct, ttft_ms, gen_ms, calls) =
            match self.complete_raw(&system, &user, 0.0, cap, false, timeout) {
                Ok(x) => x,
                Err(e) => {
                    // Dispatched without usage: keep conservative charges.
                    return Err(e);
                }
            };
        if let Some(res) = reservation.take() {
            res.reconcile(pt, ct);
        }
        let txt = content.trim().trim_matches('"').trim().to_string();
        let chosen = choices
            .iter()
            .find(|ch| txt.eq_ignore_ascii_case(ch))
            .cloned()
            .or_else(|| {
                choices
                    .iter()
                    .find(|ch| txt.to_lowercase().contains(&ch.to_lowercase()))
                    .cloned()
            })
            .unwrap_or_else(|| txt.clone());
        Ok(Completion {
            value: AValue::Text(chosen),
            prompt_tokens: pt,
            completion_tokens: ct,
            raw: txt,
            prompt_ms: 0.0,
            schema_ms: 0.0,
            ttft_ms,
            gen_ms,
            model_calls: calls,
        })
    }
}

/// Robust JSON extraction for small/local models: strips markdown fences and
/// surrounding prose, returning the first balanced JSON value if possible.
pub fn extract_json(content: &str) -> Result<Json, String> {
    let trimmed = content.trim().trim_start_matches('\u{feff}').trim();
    let unfenced = if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        rest.trim().trim_end_matches('`').trim()
    } else {
        trimmed
    };
    if let Ok(v) = serde_json::from_str::<Json>(unfenced) {
        return Ok(v);
    }
    // Find the first { or [ and parse the first JSON value beginning there. Never
    // slice at arbitrary byte offsets: multi-byte UTF-8 in trailing prose made the
    // old byte-by-byte slice loop panic.
    if let Some(start) = unfenced.find(['{', '[']) {
        let mut stream = serde_json::Deserializer::from_str(&unfenced[start..]).into_iter::<Json>();
        if let Some(Ok(v)) = stream.next() {
            return Ok(v);
        }
        // Fallback for malformed trailing garbage the streaming parser rejects:
        // trim from the end, staying on UTF-8 char boundaries.
        let mut end = unfenced.len();
        while end > start {
            while end > start && !unfenced.is_char_boundary(end) {
                end -= 1;
            }
            if end <= start {
                break;
            }
            if let Ok(v) = serde_json::from_str::<Json>(&unfenced[start..end]) {
                return Ok(v);
            }
            end -= 1;
        }
    }
    Err("model output is not valid JSON".to_string())
}

pub fn field_schema_jsons(sc: &SchemaDecl, enums: &BTreeMap<String, Vec<String>>) -> Json {
    let mut props = serde_json::Map::new();
    for f in &sc.fields {
        let mut prop = if let Some(values) = enums.get(f.ty.base()) {
            json!({"type": "string", "enum": values})
        } else {
            match f.ty.base() {
                "Text" => json!({"type": "string", "minLength": 1}),
                "Int" => json!({"type": "integer"}),
                "Float" => json!({"type": "number"}),
                "Bool" => json!({"type": "boolean"}),
                "List" => json!({"type": "array", "items": {"type": "string"}}),
                _ => json!({"type": "string", "minLength": 1}),
            }
        };
        if let Some((lo, hi)) = f.bounds {
            // Integer bounds MUST be emitted as JSON integers: llama.cpp's grammar
            // builder rejects `1.0` for integer minimum/maximum (HTTP 500, verified
            // against Qwen2.5-0.5B + llama-server b12343 on 2026-12-13).
            if f.ty.base() == "Int" {
                prop["minimum"] = json!(lo as i64);
                prop["maximum"] = json!(hi as i64);
            } else {
                prop["minimum"] = json!(lo);
                prop["maximum"] = json!(hi);
            }
        }
        props.insert(f.name.clone(), prop);
    }
    json!({"type": "object", "properties": props, "required": sc.fields.iter().map(|f| f.name.clone()).collect::<Vec<_>>(), "additionalProperties": false})
}

pub fn schema_to_json_schema(sc: &SchemaDecl, enums: &BTreeMap<String, Vec<String>>) -> Json {
    field_schema_jsons(sc, enums)
}

pub fn validate_against_schema(
    v: &AValue,
    sc: &SchemaDecl,
    enums: &BTreeMap<String, Vec<String>>,
) -> Result<(), String> {
    let j = v.to_json();
    let obj = j
        .as_object()
        .ok_or_else(|| format!("expected JSON object for schema '{}', got {}", sc.name, j))?;
    for f in &sc.fields {
        let fv = obj.get(&f.name).ok_or_else(|| {
            format!(
                "missing required field '{}' for schema '{}'",
                f.name, sc.name
            )
        })?;
        if let Some(values) = enums.get(f.ty.base()) {
            let s = fv.as_str().ok_or_else(|| {
                format!("field '{}' must be a string enum value, got {}", f.name, fv)
            })?;
            if !values.iter().any(|x| x == s) {
                return Err(format!(
                    "field '{}' value '{}' is not one of enum {} ({:?})",
                    f.name,
                    s,
                    f.ty.base(),
                    values
                ));
            }
            continue;
        }
        let ok = match f.ty.base() {
            "Text" => fv.is_string(),
            "Int" => fv.is_i64() || fv.is_u64(),
            "Float" => fv.is_number(),
            "Bool" => fv.is_boolean(),
            "List" => fv.is_array(),
            _ => true,
        };
        if !ok {
            return Err(format!(
                "field '{}' has wrong type: expected {}, got {}",
                f.name,
                f.ty.render(),
                fv
            ));
        }
        if f.ty.base() == "Text" {
            if let Some(s) = fv.as_str() {
                if s.trim().is_empty() {
                    return Err(format!("field '{}' must be a non-empty string", f.name));
                }
            }
        }
        if let Some((lo, hi)) = f.bounds {
            if let Some(n) = fv.as_f64() {
                if n < lo || n > hi {
                    return Err(format!(
                        "field '{}' value {} is outside allowed range [{}, {}]",
                        f.name, n, lo, hi
                    ));
                }
            }
        }
    }
    for k in obj.keys() {
        if !sc.fields.iter().any(|f| &f.name == k) {
            return Err(format!(
                "unexpected property '{}' for schema '{}'",
                k, sc.name
            ));
        }
    }
    Ok(())
}

pub fn resolve_provider_config(p: &Program, decl_name: &str) -> (String, String, Option<String>) {
    // returns (endpoint, model, api_key) resolving env()/env_optional()
    let mut endpoint = "http://127.0.0.1:8080".to_string(); // llama.cpp server default; mock used unless ASTER_USE_REAL_PROVIDER=1
    let mut model = "mock-aster-1".to_string();
    let mut key: Option<String> = None;
    if let Some(decl) = p.provider(decl_name) {
        for f in &decl.fields {
            let val = match &f.value {
                Expr::Env(n) => std::env::var(n).unwrap_or_default(),
                Expr::EnvOptional(n) => std::env::var(n).unwrap_or_default(),
                Expr::Text(s) => s.clone(),
                _ => String::new(),
            };
            match f.name.as_str() {
                "endpoint" => {
                    if !val.is_empty() {
                        endpoint = val;
                    }
                }
                "model" => {
                    if !val.is_empty() {
                        model = val;
                    }
                }
                "api_key" => {
                    if !val.is_empty() {
                        key = Some(val);
                    }
                }
                _ => {}
            }
            let _ = f;
        }
    }
    (endpoint, model, key)
}

pub fn build_provider(
    p: &Program,
    provider_name: &str,
    force_mock: bool,
) -> std::sync::Arc<dyn ModelProvider> {
    // Process-wide cache keyed by the fully resolved configuration (endpoint,
    // model, credential presence/value, and enum domains). Runtime code calls
    // build_provider per node (and per learned-node model check); without a
    // cache each call re-resolved env config and rebuilt the provider (and its
    // connection pool). Env changes between calls change the key, so tests that
    // swap ASTER_BASE_URL/Aster_MODEL per case never observe a stale provider.
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<dyn ModelProvider>>>,
    > = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let use_real = !force_mock
        && (std::env::var("ASTER_USE_REAL_PROVIDER")
            .map(|v| v == "1")
            .unwrap_or(false));
    let enums = p.enum_map();
    let enums_key =
        crate::trace::hash_value(&serde_json::to_value(&enums).unwrap_or(serde_json::Value::Null));
    let (cache_key, build): (
        String,
        Box<dyn FnOnce() -> std::sync::Arc<dyn ModelProvider>>,
    ) = if !use_real {
        (
            format!("mock|{}", enums_key),
            Box::new(move || std::sync::Arc::new(MockProvider::with_enums(enums))),
        )
    } else {
        let (endpoint, model, key) = resolve_provider_config(p, provider_name);
        let model = if model.is_empty() || model == "mock-aster-1" {
            std::env::var("ASTER_MODEL").unwrap_or_else(|_| "default".into())
        } else {
            model
        };
        let cache_key = format!(
            "real|{}|{}|{}|{}",
            endpoint,
            model,
            key.clone().unwrap_or_default(),
            enums_key
        );
        (
            cache_key,
            Box::new(move || {
                std::sync::Arc::new(OpenAiProvider {
                    endpoint,
                    model,
                    api_key: key,
                    timeout_secs: 180,
                    enums,
                })
            }),
        )
    };
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = map.get(&cache_key) {
        return hit.clone();
    }
    if map.len() > 128 {
        map.clear();
    }
    let provider = build();
    map.insert(cache_key, provider.clone());
    provider
}

pub fn fields_map(m: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    m.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_json_is_utf8_safe_and_handles_prose_and_fences() {
        // Regression: trailing multi-byte char used to panic in a byte-indexed slice loop.
        assert_eq!(extract_json("{\"a\":1} 中").unwrap()["a"], 1);
        assert_eq!(extract_json("prefix {\"a\":1} 中文后缀").unwrap()["a"], 1);
        assert_eq!(extract_json("{\"a\":1} }}").unwrap()["a"], 1);
        assert_eq!(
            extract_json("```json\n{\"a\":\"中\"}\n```").unwrap()["a"],
            "中"
        );
        assert_eq!(extract_json("```\n{\"a\":2}\n```\nnote").unwrap()["a"], 2);
        assert!(extract_json("not json 中文").is_err());
        assert!(extract_json("{\"a\": 中}").is_err());
    }

    #[test]
    fn negative_or_missing_usage_never_refunds_budget() {
        let b = CallBudget::new(2, 100, 10);
        assert!(b.try_reserve_call().is_ok());
        assert!(b.try_reserve_call().is_ok());
        assert!(b.try_reserve_call().is_err());
        assert_eq!(b.used_calls(), 2);

        let b = CallBudget::new(1, 100, 10);
        let reserved = b.reserve_input_estimate(400).unwrap();
        assert_eq!(reserved, 100);
        b.reconcile_input(reserved, Some(-5));
        // Negative usage clamps to 0, so reconciliation returns at most the
        // reservation itself: remaining reaches the max again, never above it.
        // A second full reservation succeeds, a third must fail.
        assert_eq!(b.reserve_input_estimate(400).unwrap(), 100);
        assert!(
            b.reserve_input_estimate(4).is_err(),
            "budget was fabricated"
        );

        // Negative reported completion usage clamps to 0: reconciliation can
        // release at most this attempt's reservation, never raise the cap.
        let b = CallBudget::new(10, 100, 10);
        let mut r = b.begin_attempt(Some(10), 4).unwrap();
        assert_eq!(r.output_cap(), Some(10));
        r.mark_dispatched();
        r.reconcile(Some(1), Some(-1000));
        let r2 = b.begin_attempt(Some(10), 4).unwrap();
        assert_eq!(
            r2.output_cap(),
            Some(10),
            "negative usage must not raise the output allowance above the max"
        );
        drop(r2);

        // Missing completion usage keeps the whole reservation charged.
        let b = CallBudget::new(10, 100, 10);
        let mut r = b.begin_attempt(Some(10), 4).unwrap();
        r.mark_dispatched();
        r.reconcile(Some(1), None);
        let err = b
            .begin_attempt(Some(1), 4)
            .err()
            .expect("missing usage must keep the output reservation charged");
        assert!(err.contains("max_output_tokens=10"), "{}", err);
    }

    #[test]
    fn output_reservation_is_atomic_and_rolls_back_when_undispatched() {
        // A held reservation blocks a concurrent sibling immediately, before
        // any response or reconciliation.
        let b = CallBudget::new(10, 10_000, 100);
        let mut first = b.begin_attempt(Some(100), 4).unwrap();
        assert_eq!(first.output_cap(), Some(100));
        let err = b
            .begin_attempt(Some(100), 4)
            .err()
            .expect("second attempt must not share the same output allowance");
        assert!(err.contains("max_output_tokens=100"), "{}", err);
        first.mark_dispatched();
        first.reconcile(Some(1), Some(30));

        // Unused reservation is released on reconciliation (fresh budget: the
        // sibling failure above correctly latches workflow cancellation).
        let b = CallBudget::new(10, 10_000, 100);
        let mut first = b.begin_attempt(Some(100), 4).unwrap();
        first.mark_dispatched();
        first.reconcile(Some(1), Some(30));
        let mut second = b.begin_attempt(Some(70), 4).unwrap();
        assert_eq!(second.output_cap(), Some(70));
        second.mark_dispatched();
        second.reconcile(Some(1), Some(70));
        assert_eq!(b.used_calls(), 2);

        // Dropping before dispatch releases call + output + input charges.
        let b = CallBudget::new(10, 10_000, 100);
        let guard = b.begin_attempt(Some(100), 400).unwrap();
        assert_eq!(b.used_calls(), 1);
        drop(guard);
        assert_eq!(
            b.used_calls(),
            0,
            "undispatched attempt must release its call"
        );
        let mut retry = b.begin_attempt(Some(100), 4).unwrap();
        assert_eq!(retry.output_cap(), Some(100));
        retry.mark_dispatched();
        retry.reconcile(Some(1), Some(100));

        // Input-estimate failure rolls back the call and output reservations.
        let b = CallBudget::new(10, 10, 100);
        assert!(b.begin_attempt(Some(100), 400).is_err());
        assert_eq!(b.used_calls(), 0, "failed attempt must release its call");
        assert_eq!(
            b.reserve_output(Some(100)).unwrap(),
            (100, Some(100)),
            "failed attempt must release its output reservation"
        );
    }

    #[test]
    fn concurrent_attempts_cannot_overspend_output_budget() {
        use std::sync::{Arc, Barrier};
        let budget = Arc::new(CallBudget::new(10, 10_000, 100));
        let barrier = Arc::new(Barrier::new(4));
        let outcomes: Vec<Result<Option<i64>, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let budget = budget.clone();
                    let barrier = barrier.clone();
                    scope.spawn(move || {
                        let (outcome, _hold) = match budget.begin_attempt(Some(100), 4) {
                            Ok(r) => (Ok(r.output_cap()), Some(r)),
                            Err(e) => (Err(e), None),
                        };
                        // Hold any successful reservation until every sibling
                        // has attempted, so contention is deterministic.
                        barrier.wait();
                        let _ = &_hold;
                        outcome
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let successes = outcomes.iter().filter(|r| r.is_ok()).count();
        let failures = outcomes.iter().filter(|r| r.is_err()).count();
        assert_eq!(successes + failures, 4);
        assert_eq!(
            successes, 1,
            "exactly one attempt may hold the 100-token output budget: {:?}",
            outcomes
        );
        assert_eq!(failures, 3);
        for r in outcomes.iter().filter_map(|r| r.as_ref().err()) {
            assert!(
                r.contains("max_output_tokens=100")
                    || r.contains("cancelled by a parallel budget failure"),
                "{}",
                r
            );
        }
    }
}
