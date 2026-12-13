import json, urllib.request, sys

BASE = "http://127.0.0.1:8080"

def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())

print("MODELS:", json.dumps(get("/v1/models"))[:400])
body = {
    "model": "qwen2.5-0.5b-instruct",
    "messages": [
        {"role": "system", "content": "Classify this email. Respond with ONLY a single JSON object with keys category (string), priority (integer 1-5), summary (string). No markdown."},
        {"role": "user", "content": "My invoice total looks wrong, urgent please help with billing"},
    ],
    "temperature": 0.0, "max_tokens": 160,
    "response_format": {"type": "json_object"},
}
resp = post("/v1/chat/completions", body)
print("CHAT:", json.dumps(resp)[:1200])
content = resp["choices"][0]["message"]["content"]
print("CONTENT:", repr(content))
try:
    print("PARSED:", json.loads(content))
except Exception as e:
    print("PARSE FAIL:", e)
print("USAGE:", resp.get("usage"))
