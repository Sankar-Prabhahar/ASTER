use crate::ast::*;
use crate::value::Value as AValue;
use serde_json::{json, Value as Json};
use std::collections::BTreeMap;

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
}
impl Completion {
    pub fn new(value: AValue, pt: Option<i64>, ct: Option<i64>, raw: String) -> Self {
        Self {
            value,
            prompt_tokens: pt,
            completion_tokens: ct,
            raw,
            prompt_ms: 0.0,
            schema_ms: 0.0,
            ttft_ms: 0.0,
            gen_ms: 0.0,
        }
    }
}

/// (content, prompt_tokens, completion_tokens, ttft_ms, gen_ms)
pub type RawCompletion = (String, Option<i64>, Option<i64>, f64, f64);

pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    fn complete_structured(
        &self,
        instruction: &str,
        input: &AValue,
        schema: Option<&SchemaDecl>,
        temperature: f64,
        max_output_tokens: Option<i64>,
    ) -> Result<Completion, String>;
    fn complete_choice(&self, input: &AValue, choices: &[String]) -> Result<Completion, String>;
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
        _max_output_tokens: Option<i64>,
    ) -> Result<Completion, String> {
        let input_text = input.as_text();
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
        Ok(Completion::new(
            AValue::from_json(&val),
            Some(pt),
            Some(ct),
            raw,
        ))
    }
    fn complete_choice(&self, input: &AValue, choices: &[String]) -> Result<Completion, String> {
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
        Ok(Completion::new(
            AValue::Text(best.clone()),
            Some((input.as_text().len() / 4).max(1) as i64),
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
    fn call(&self, body: Json) -> Result<(Json, f64, f64), String> {
        use std::io::Read;
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(self.timeout_secs.max(1)))
            .build();
        let mut req = agent
            .post(&self.endpoint_url())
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
    ) -> Result<RawCompletion, String> {
        self.complete_raw_mode(
            system,
            user,
            temperature,
            max_output_tokens,
            if json_mode { 1 } else { 0 },
            None,
            None,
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
        let (resp, ttft_ms, total_ms) = self.call(body)?;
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
        let pt = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_i64());
        let ct = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_i64());
        Ok((content, pt, ct, ttft_ms, (total_ms - ttft_ms).max(0.0)))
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
        let attempt = match &sj {
            Some(s) => self
                .complete_raw_mode(
                    &system,
                    &user,
                    temperature,
                    eff_max,
                    2,
                    Some(s),
                    sname.as_deref(),
                )
                // llama.cpp dev builds intermittently 500 on grammar requests after
                // KV-prefix reuse; a second grammar attempt often lands on a clean slot.
                .or_else(|_| {
                    self.complete_raw_mode(
                        &system,
                        &user,
                        temperature,
                        eff_max,
                        2,
                        Some(s),
                        sname.as_deref(),
                    )
                })
                .or_else(|_| {
                    self.complete_raw_mode(&system, &user, temperature, eff_max, 1, None, None)
                })
                // Plain prompting is the last resort: tiny models often degenerate, so cap tokens hard.
                .or_else(|_| self.complete_raw(&system, &user, temperature, Some(128), false)),
            None => self.complete_raw(&system, &user, temperature, eff_max, true),
        };
        let (content, pt, ct, ttft_ms, gen_ms) = attempt?;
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
        })
    }
    fn complete_choice(&self, input: &AValue, choices: &[String]) -> Result<Completion, String> {
        let system = format!("Choose exactly one of these options and reply with ONLY that exact option text, nothing else: {}", choices.join(", "));
        let user = match input {
            AValue::Text(s) => s.clone(),
            other => other.to_json().to_string(),
        };
        let (content, pt, ct, ttft_ms, gen_ms) =
            self.complete_raw(&system, &user, 0.0, Some(64), false)?;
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
        })
    }
}

/// Robust JSON extraction for small/local models: strips markdown fences and
/// surrounding prose, returning the first balanced JSON value if possible.
pub fn extract_json(content: &str) -> Result<Json, String> {
    let trimmed = content.trim().trim_start_matches('\u{feff}').trim();
    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end_matches('`').trim())
        .unwrap_or(trimmed);
    if let Ok(v) = serde_json::from_str::<Json>(unfenced) {
        return Ok(v);
    }
    // find first { or [ and try progressively shorter slices from the matching end
    if let Some(start) = unfenced.find(['{', '[']) {
        for end in (start + 1..=unfenced.len()).rev() {
            if let Ok(v) = serde_json::from_str::<Json>(&unfenced[start..end]) {
                return Ok(v);
            }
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
    let use_real = !force_mock
        && (std::env::var("ASTER_USE_REAL_PROVIDER")
            .map(|v| v == "1")
            .unwrap_or(false));
    if !use_real {
        return std::sync::Arc::new(MockProvider::with_enums(p.enum_map()));
    }
    let (endpoint, model, key) = resolve_provider_config(p, provider_name);
    let model = if model.is_empty() || model == "mock-aster-1" {
        std::env::var("ASTER_MODEL").unwrap_or_else(|_| "default".into())
    } else {
        model
    };
    std::sync::Arc::new(OpenAiProvider {
        endpoint,
        model,
        api_key: key,
        timeout_secs: 180,
        enums: p.enum_map(),
    })
}

pub fn fields_map(m: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    m.clone()
}
