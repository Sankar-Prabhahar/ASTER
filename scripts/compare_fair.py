"""ZERO-BIAS comparison: ASTER vs raw llama.cpp.
Controls:
- Same backend (llama-server only), same model weights, fresh server.
- Byte-identical system/user prompts on the wire for every arm.
- Same 150 examples, same order rotation per example (arm order rotates by index).
- Same scoring function for every arm (strict schema validation in Python).
- Same sampling: temp 0, max_tokens 512, repeat_penalty 1.1.
Arms:
  RAW_GRAMMAR   raw HTTP, identical prompt, json_schema grammar (same schema ASTER sends)
  RAW_PLAIN     raw HTTP, identical prompt, NO grammar
  ASTER_CLI     aster subprocess (includes ~50ms spawn — a real ASTER CLI cost, reported separately)
  ASTER_DAEMON  aster daemon HTTP (no spawn; isolates runtime)
Failures/errors counted for every arm. Results: fixtures/compare_fair_results.json
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
LLAMA = "http://127.0.0.1:8080"
DAEMON = "http://127.0.0.1:8787"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]

INSTRUCTION = ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
               "technical (crashes, errors, bugs), account (login, password, access), or general (anything else).")
# ASTER schema_json (serde BTreeMap = sorted keys, compact separators, int bounds as integers)
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SCHEMA_COMPACT_SORTED = json.dumps(SCHEMA, sort_keys=True, separators=(",", ":"))
ASTER_SYSTEM = f"{INSTRUCTION}\nJSON schema: {SCHEMA_COMPACT_SORTED}\nRespond with ONLY the JSON object."
ENUMS = {"billing", "technical", "account", "general"}

def schema_valid(v):
    if not isinstance(v, dict) or set(v.keys()) != {"category", "priority", "summary"}: return False
    if v["category"] not in ENUMS: return False
    if not isinstance(v["priority"], int) or not (1 <= v["priority"] <= 5): return False
    if not isinstance(v["summary"], str) or not v["summary"].strip(): return False
    return True

def extract(content):
    try: return json.loads(content)
    except Exception:
        try: return json.loads(content[content.index("{"):content.rindex("}") + 1])
        except Exception: return None

def wait(base, path="/v1/models"):
    for _ in range(60):
        try:
            with urllib.request.urlopen(base + path, timeout=5) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(2)
    return False

# ---------- arms (each returns value_or_None, ms, error_or_None, model_calls) ----------
def arm_raw(text, grammar):
    body = {"model": "qwen2.5-0.5b-instruct", "temperature": 0.0, "max_tokens": 512, "repeat_penalty": 1.1,
            "messages": [{"role": "system", "content": ASTER_SYSTEM}, {"role": "user", "content": text.strip()}]}
    if grammar:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}
    req = urllib.request.Request(LLAMA + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read().decode())
        return extract(resp["choices"][0]["message"]["content"]), (time.time()-t0)*1000, None, 1
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0

SRC = (ROOT / "examples" / "ticket.ast").read_text()

def arm_aster_cli(text):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    env = {**os.environ, "ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
    t0 = time.time()
    try:
        p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)],
                           capture_output=True, text=True, env=env, timeout=600, cwd=str(ROOT))
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0
    dt = (time.time()-t0)*1000
    if p.returncode != 0:
        return None, dt, (p.stderr or "")[:100], 0
    txt = p.stdout.split("--- run")[0]
    mc = 1
    try:
        v = json.loads(txt[txt.index("{"):].strip())
        import re
        m = re.search(r"model_calls=(\d+)", p.stdout)
        if m: mc = int(m.group(1))
        return v, dt, None, mc
    except Exception:
        return None, dt, "unparseable", mc

def arm_aster_daemon(text):
    body = {"source": SRC, "input": {"email": text}}
    req = urllib.request.Request(DAEMON + "/run", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read().decode())
        dt = (time.time()-t0)*1000
        if resp.get("ok"):
            return resp.get("result"), dt, None, resp.get("model_calls", 1)
        return None, dt, str(resp.get("error"))[:100], 0
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0

ARMS = {
    "RAW_GRAMMAR": lambda t: arm_raw(t, True),
    "RAW_PLAIN": lambda t: arm_raw(t, False),
    "ASTER_CLI": arm_aster_cli,
    "ASTER_DAEMON": arm_aster_daemon,
}

def main():
    assert wait(LLAMA), "llama down"
    denv = {**os.environ, "ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
    proc = subprocess.Popen([BIN, "serve", "--port", "8787"], cwd=str(ROOT), env=denv,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    arm_names = list(ARMS.keys())
    rows = {a: [] for a in arm_names}
    try:
        assert wait(DAEMON, "/health"), "daemon down"
        for i, row in enumerate(DATA):
            order = arm_names[i % 4:] + arm_names[: i % 4]  # rotate start arm per example
            for arm in order:
                v, dt, err, mc = ARMS[arm](row["email"])
                rows[arm].append({"ms": dt, "valid": schema_valid(v) if v else False,
                                  "correct": bool(v) and v.get("category") == row["label"],
                                  "err": err, "model_calls": mc})
            if (i+1) % 25 == 0:
                msg = " ".join(f"{a}:v={sum(r['valid'] for r in rows[a])},c={sum(r['correct'] for r in rows[a])}" for a in arm_names)
                print(f"[{i+1}/150] {msg}", flush=True)
    finally:
        proc.terminate()
    out = {"protocol": "identical prompts/backend/dataset/scoring; arm order rotated per example; single fresh llama-server",
           "arms": {}}
    for a in arm_names:
        rs = rows[a]; times = [r["ms"] for r in rs]
        out["arms"][a] = {"n": len(rs), "valid": sum(r["valid"] for r in rs), "correct": sum(r["correct"] for r in rs),
                          "valid_pct": round(100*sum(r["valid"] for r in rs)/len(rs), 1),
                          "correct_pct": round(100*sum(r["correct"] for r in rs)/len(rs), 1),
                          "errors": sum(1 for r in rs if r["err"]), "model_calls_total": sum(r["model_calls"] for r in rs),
                          "avg_ms": round(statistics.mean(times)), "median_ms": round(statistics.median(times)),
                          "p95_ms": round(sorted(times)[max(0, int(0.95*len(times))-1)]), "total_s": round(sum(times)/1000, 1)}
        print(a, json.dumps(out["arms"][a]), flush=True)
    (ROOT / "fixtures" / "compare_fair_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
