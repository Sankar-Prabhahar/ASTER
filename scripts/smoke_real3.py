import json, urllib.request

BASE = "http://127.0.0.1:8080"
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string"}, "priority": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SYSTEM = "Classify this email.\n\nRespond with ONLY a single JSON object matching:\n" + json.dumps(SCHEMA)

def post(body, label, path="/v1/chat/completions"):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        if path.startswith("/v1"):
            c = resp["choices"][0]["message"]["content"]; fin = resp["choices"][0]["finish_reason"]
        else:
            c = resp.get("content", ""); fin = resp.get("stopped_eos") or resp.get("stop")
        print(f"[{label}] finish={fin} content={c!r}")
        try:
            print(f"[{label}] PARSED: {json.loads(c)}")
        except Exception as e:
            print(f"[{label}] parse fail: {e}")
    except urllib.error.HTTPError as e:
        print(f"[{label}] HTTP {e.code}: {e.read().decode()[:300]}")

msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "My invoice total looks wrong, urgent please help with billing"}]
post({"model": "m", "messages": [{"role": "user", "content": "Say hello in one word."}], "temperature": 0.7, "max_tokens": 32,
      "repeat_penalty": 1.1}, "sanity-hello")
post({"model": "m", "messages": msgs, "temperature": 0.0, "max_tokens": 200, "repeat_penalty": 1.15, "top_p": 0.95}, "prompt+penalty")
post({"model": "m", "messages": msgs, "temperature": 0.0, "max_tokens": 200, "repeat_penalty": 1.15,
      "response_format": {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}}, "json_schema-nonstrict+penalty")
post({"prompt": SYSTEM + "\n\nEmail: My invoice total looks wrong, urgent please help with billing\nJSON:", "n_predict": 160,
      "temperature": 0.0, "repeat_penalty": 1.15, "json_schema": SCHEMA}, "completion-endpoint-json_schema", path="/completion")
