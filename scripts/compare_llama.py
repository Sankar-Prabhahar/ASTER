"""Head-to-head: raw llama-server vs ASTER (same Qwen2.5-0.5B weights).
Measures latency, valid-JSON rate, accuracy, tokens. No cherry-picking: failures counted.
"""
import json, os, subprocess, tempfile, time, urllib.request, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
LLAMA = "http://127.0.0.1:8080"
OLLAMA = "http://127.0.0.1:11434"

CASES = [
    ("I was charged twice for my subscription, invoice wrong", "billing"),
    ("Cannot login, password reset link never arrives", "account"),
    ("App crashes with error whenever I open settings", "technical"),
    ("Please refund the duplicate payment on my card", "billing"),
    ("My account is locked out after too many attempts", "account"),
    ("The export button throws a bug error every time", "technical"),
    ("My invoice total looks wrong, urgent please help with billing", "billing"),
    ("Forgot my password and cannot access my account", "account"),
    ("The app freezes and shows an error when saving", "technical"),
    ("Why was I charged twice this month?", "billing"),
]
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SYSTEM_PLAIN = ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
                "technical (crashes, errors, bugs), account (login, password, access), or general (anything else). "
                "Respond with ONLY one JSON object like {\"category\":\"billing\",\"priority\":3,\"summary\":\"...\"} "
                "where priority is an integer 1-5.")

def post(base, path, body, timeout=120):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode())
        return resp, (time.time() - t0) * 1000, None
    except Exception as e:
        return None, (time.time() - t0) * 1000, str(e)[:120]

def extract(content):
    try:
        return json.loads(content)
    except Exception:
        try:
            s = content[content.index("{"):content.rindex("}") + 1]
            return json.loads(s)
        except Exception:
            return None

def wait(base):
    for _ in range(60):
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                if r.status == 200: return True
        except Exception:
            pass
        time.sleep(2)
    return False

def aster_run(env_extra, text):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    env = dict(os.environ); env.update(env_extra)
    t0 = time.time()
    p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)],
                       capture_output=True, text=True, env=env, timeout=300, cwd=str(ROOT))
    dt = (time.time() - t0) * 1000
    if p.returncode != 0:
        return None, dt, (p.stderr or p.stdout)[:120]
    txt = p.stdout.split("--- run")[0]
    try:
        return json.loads(txt[txt.index("{"):].strip()), dt, None
    except Exception as e:
        return None, dt, str(e)

def summarize(label, rows):
    # rows: (ms, value_or_None, err)
    ok = [r for r in rows if r[1] is not None]
    times = [r[0] for r in rows]
    acc = sum(1 for (_, v, _), (_, want) in zip(rows, CASES) if v and v.get("category") == want)
    print(f"{label:34s} n={len(rows):2d} valid={len(ok)}/{len(rows)} correct={acc}/{len(rows)} "
          f"avg={statistics.mean(times):7.0f}ms median={statistics.median(times):7.0f}ms total={sum(times)/1000:5.1f}s")
    return rows

def main():
    print("waiting for llama-server..."); assert wait(LLAMA), "llama-server not up"
    print("waiting for ollama..."); assert wait(OLLAMA), "ollama not up"

    # 1) ASTER on llama-server FIRST (fresh server, best case for its grammar path)
    env_llama = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
    rows = []
    for text, _ in CASES[:6]:
        v, dt, err = aster_run(env_llama, text)
        rows.append((dt, v, err))
        print(f"  aster@llama: {dt:6.0f}ms valid={v is not None} {str(v)[:80]} {err or ''}", flush=True)
    summarize("ASTER via llama-server (grammar)", rows)

    # 2) Raw llama-server, plain prompt (the typical developer baseline)
    rows = []
    for text, _ in CASES:
        body = {"model": "qwen2.5-0.5b-instruct", "temperature": 0.0, "max_tokens": 160, "repeat_penalty": 1.1,
                "messages": [{"role": "system", "content": SYSTEM_PLAIN}, {"role": "user", "content": text}]}
        resp, dt, err = post(LLAMA, "/v1/chat/completions", body)
        v = None
        if resp:
            try: v = extract(resp["choices"][0]["message"]["content"])
            except Exception: pass
        rows.append((dt, v, err))
        print(f"  raw-plain: {dt:6.0f}ms valid={v is not None} {str(v)[:80]}", flush=True)
    summarize("RAW llama-server plain prompt x10", rows)

    # 3) Raw llama-server WITH json_schema grammar (best-case raw)
    rows = []
    for text, _ in CASES[:6]:
        body = {"model": "qwen2.5-0.5b-instruct", "temperature": 0.0, "max_tokens": 256, "repeat_penalty": 1.1,
                "messages": [{"role": "system", "content": SYSTEM_PLAIN}, {"role": "user", "content": text}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}}
        resp, dt, err = post(LLAMA, "/v1/chat/completions", body)
        v = None
        if resp:
            try: v = extract(resp["choices"][0]["message"]["content"])
            except Exception: pass
        rows.append((dt, v, err))
        print(f"  raw-grammar: {dt:6.0f}ms valid={v is not None} {str(v)[:80]} {err or ''}", flush=True)
    summarize("RAW llama-server + grammar x6", rows)

    # 4) ASTER via Ollama (same weights, working grammar backend)
    env_oll = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": OLLAMA, "ASTER_MODEL": "qwen-aster"}
    rows = []
    for text, _ in CASES[:6]:
        v, dt, err = aster_run(env_oll, text)
        rows.append((dt, v, err))
        print(f"  aster@ollama: {dt:6.0f}ms valid={v is not None} {str(v)[:80]}", flush=True)
    summarize("ASTER via Ollama (grammar)", rows)

    # 5) ASTER overhead via mock (parse+check+IR+schedule+mock infer)
    env_mock = {}
    rows = []
    for text, _ in CASES[:6]:
        v, dt, err = aster_run(env_mock, text)
        rows.append((dt, v, err))
    summarize("ASTER mock overhead (incl. process spawn)", rows)

    # 6) Parallel: ASTER parallel.ast (2 infers) vs 2 sequential single infers (ollama)
    t0 = time.time()
    p = subprocess.run([BIN, "run", "examples/parallel.ast", "--input", "fixtures/ticket.json"],
                       capture_output=True, text=True, env={**os.environ, **env_oll}, timeout=300, cwd=str(ROOT))
    par_ms = (time.time() - t0) * 1000
    seq = 0.0
    for _ in range(2):
        _, dt, _ = aster_run(env_oll, CASES[0][0]); seq += dt
    print(f"PARALLEL via ASTER DAG: {par_ms:.0f}ms (2 infers) | SEQUENTIAL 2x single: {seq:.0f}ms | speedup {seq/par_ms:.2f}x (ollama serializes model, DAG still correct)")

if __name__ == "__main__":
    main()
