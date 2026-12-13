import json, urllib.request

BASE = "http://127.0.0.1:8080"
SCHEMA = {"type": "object", "properties": {
    "summary": {"type": "string"}, "findings": {"type": "array", "items": {"type": "string"}},
    "confidence": {"type": "number"}},
    "required": ["summary", "findings", "confidence"], "additionalProperties": False}
SYSTEM = ("Analyze the supplied information.\n\nRespond with ONLY a single JSON object matching:\n" + json.dumps(SCHEMA))
USER = "My invoice total looks wrong, urgent please help with billing"

for i in range(3):
    body = {"model": "m", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
            "temperature": 0.0, "max_tokens": 512, "repeat_penalty": 1.1,
            "response_format": {"type": "json_schema", "json_schema": {"name": "Analysis", "schema": SCHEMA}}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        c = resp["choices"][0]["message"]["content"]
        print(f"try{i}: finish={resp['choices'][0]['finish_reason']} content={c!r}")
    except urllib.error.HTTPError as e:
        print(f"try{i}: HTTP {e.code}: {e.read().decode()[:200]}")

# ticket schema x3 (accuracy failures?)
TSCHEMA = {"type": "object", "properties": {
    "category": {"type": "string"}, "priority": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
TSYS = "Classify this support email.\n\nRespond with ONLY a single JSON object matching:\n" + json.dumps(TSCHEMA)
for text in ["I was charged twice for my subscription, invoice wrong",
             "Cannot login, password reset link never arrives",
             "App crashes with error whenever I open settings",
             "Please refund the duplicate payment on my card"]:
    body = {"model": "m", "messages": [{"role": "system", "content": TSYS}, {"role": "user", "content": text}],
            "temperature": 0.0, "max_tokens": 512, "repeat_penalty": 1.1,
            "response_format": {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": TSCHEMA}}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        print(f"ticket {text[:28]!r}: {resp['choices'][0]['message']['content']!r}")
    except urllib.error.HTTPError as e:
        print(f"ticket {text[:28]!r}: HTTP {e.code}: {e.read().decode()[:160]}")
