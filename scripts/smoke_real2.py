import json, urllib.request

BASE = "http://127.0.0.1:8080"
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string"}, "priority": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SYSTEM = "Classify this email.\n\nRespond with ONLY a single JSON object. No markdown fences, no commentary. The object must match this JSON schema exactly:\n" + json.dumps(SCHEMA, indent=2)
USER = "My invoice total looks wrong, urgent please help with billing"

def post(body, label):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        c = resp["choices"][0]["message"]["content"]
        print(f"[{label}] finish={resp['choices'][0]['finish_reason']} usage={resp.get('usage')}")
        print(f"[{label}] content={c!r}")
        try:
            print(f"[{label}] PARSED OK: {json.loads(c)}")
        except Exception as e:
            print(f"[{label}] PARSE FAIL: {e}")
    except urllib.error.HTTPError as e:
        print(f"[{label}] HTTP {e.code}: {e.read().decode()[:400]}")

base = {"model": "qwen2.5-0.5b-instruct", "temperature": 0.0, "max_tokens": 160,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]}

post(dict(base, response_format={"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA, "strict": True}}), "json_schema")
post(dict(base), "schema-in-prompt-only")
post(dict(base, response_format={"type": "json_object"}), "json_object+schema-prompt")
