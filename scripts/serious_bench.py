"""Serious JIT benchmark. PRE-SET ACCEPTABLE ACCURACY-LOSS MARGIN (declared BEFORE any results):
    ACCEPTABLE_ACCURACY_LOSS = 0.05  (5 percentage points, JIT-on vs JIT-off, on TEST)
Verdict at end compares against this pre-set margin — chosen now, not after seeing data.

Protocol:
- dataset600 stratified: train(300) for traces ONLY, val(150) for optimize --eval, test(150) untouched by learning.
- Arms on TEST (llama-server, identical ASTER prompt bytes, arm order rotated per example):
  RAW_PLAIN / RAW_GRAMMAR / ASTER_JIT_OFF / ASTER_JIT_ON (trace-compiled artifact).
- Metrics: accuracy, validity, deterministic coverage, false-deterministic rate, p50/p95, model calls, tokens.
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ACCEPTABLE_ACCURACY_LOSS = 0.05  # <-- PRE-SET before running. Do not edit after seeing results.

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
LLAMA = "http://127.0.0.1:8080"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset600.jsonl").read_text().strip().split("\n")]
TRAIN = [r for r in DATA if r["split"] == "train"]
VAL = [r for r in DATA if r["split"] == "val"]
TEST = [r for r in DATA if r["split"] == "test"]
INSTRUCTION = ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
               "technical (crashes, errors, bugs), account (login, password, access), or general (anything else).")
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SCHEMA_COMPACT_SORTED = json.dumps(SCHEMA, sort_keys=True, separators=(",", ":"))
ASTER_SYSTEM = f"{INSTRUCTION}\nJSON schema: {SCHEMA_COMPACT_SORTED}\nRespond with ONLY the JSON object."
ENUMS = {"billing", "technical", "account", "general"}
ENV_LLAMA = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}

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

def wait(base):
    for _ in range(60):
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(2)
    return False

def raw_call(text, grammar):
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
        u = resp.get("usage") or {}
        return extract(resp["choices"][0]["message"]["content"]), (time.time()-t0)*1000, None, 1, u.get("prompt_tokens"), u.get("completion_tokens")
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0, None, None

def aster_call(text, specialized=False):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    args = [BIN, "run", "examples/ticket.ast", "--input", str(inp)]
    if specialized:
        args += ["--specialized", str(ROOT / ".aster" / "optimized" / "classify_ticket.json")]
    t0 = time.time()
    try:
        p = subprocess.run(args, capture_output=True, text=True, env={**os.environ, **ENV_LLAMA}, timeout=600, cwd=str(ROOT))
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0, None, None, None, None
    dt = (time.time()-t0)*1000
    rid = None
    if "run " in p.stdout:
        try: rid = p.stdout.split("run ")[-1].split()[0]
        except Exception: pass
    if p.returncode != 0:
        return None, dt, (p.stderr or "")[:100], 0, None, None, rid, None
    txt = p.stdout.split("--- run")[0]
    try:
        v = json.loads(txt[txt.index("{"):].strip())
    except Exception:
        return None, dt, "unparseable", 0, None, None, rid, None
    import re
    m = re.search(r"model_calls=(\d+)", p.stdout)
    return v, dt, None, int(m.group(1)) if m else 1, None, None, rid, None

def trace_info(rid):
    if not rid: return {}
    out = subprocess.run([BIN, "trace", "show", rid], capture_output=True, text=True, cwd=str(ROOT)).stdout
    try:
        t = json.loads(out[out.index("{"):])
    except Exception:
        return {}
    info = {"pt": sum(n.get("prompt_tokens") or 0 for n in t["nodes"]), "ct": sum(n.get("completion_tokens") or 0 for n in t["nodes"])}
    for n in t["nodes"]:
        if n["kind"] == "LearnedInfer":
            info["learned_status"] = n.get("cache_status")
    return info

def main():
    print(f"PRE-SET ACCEPTABLE ACCURACY LOSS (JIT-on vs JIT-off): {ACCEPTABLE_ACCURACY_LOSS:.2f} — declared before any results", flush=True)
    assert wait(LLAMA), "llama down"
    # Phase 1: collect verified training traces (train split ONLY)
    ok = 0
    for i, r in enumerate(TRAIN):
        inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": r["email"]}))
        p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)], capture_output=True, text=True,
                           env={**os.environ, **ENV_LLAMA, "ASTER_RECORD_CONTENT": "1"}, timeout=600, cwd=str(ROOT))
        ok += (p.returncode == 0)
        if (i+1) % 50 == 0: print(f"train traces {i+1}/300 ok={ok}", flush=True)
    # Phase 2: compile with VAL eval (never test)
    val_path = ROOT / "fixtures" / "val_eval.jsonl"
    val_path.write_text("\n".join(json.dumps({"input": {"email": r["email"]}, "expected": {"category": r["label"]}}) for r in VAL) + "\n")
    t0 = time.time()
    p = subprocess.run([BIN, "optimize", "examples/ticket.ast", "--traces", ".aster/traces", "--eval", str(val_path)],
                       capture_output=True, text=True, env={**os.environ, **ENV_LLAMA}, timeout=1800, cwd=str(ROOT))
    opt_ms = (time.time()-t0)*1000
    print("optimize rc=", p.returncode, "ms=", round(opt_ms), flush=True)
    print(p.stdout[-1500:], flush=True)
    art = ROOT / ".aster" / "optimized" / "classify_ticket.json"
    kinds = [n["kind"] for n in json.loads(art.read_text()).get("graph", {}).get("nodes", [])] if art.exists() else []
    print("artifact kinds:", kinds, flush=True)

    # Phase 3: TEST arms interleaved
    arms = {
        "RAW_PLAIN": lambda t: raw_call(t, False) + (None, None),
        "RAW_GRAMMAR": lambda t: raw_call(t, True) + (None, None),
        "ASTER_JIT_OFF": lambda t: aster_call(t, False),
        "ASTER_JIT_ON": lambda t: aster_call(t, True),
    }
    names = list(arms.keys())
    rows = {a: [] for a in names}
    for i, row in enumerate(TEST):
        order = names[i % 4:] + names[: i % 4]
        for arm in order:
            out = arms[arm](row["email"])
            v, dt, err, mc, pt, ct = out[0], out[1], out[2], out[3], out[4], out[5]
            ti = trace_info(out[6]) if len(out) > 6 and out[6] else {}
            if ti.get("pt") is not None and pt is None:
                pt, ct = ti.get("pt"), ti.get("ct")
            rows[arm].append({"ms": dt, "v": v, "valid": schema_valid(v) if v else False,
                              "correct": bool(v) and v.get("category") == row["label"], "err": err, "mc": mc,
                              "pt": pt or 0, "ct": ct or 0, "learned_status": ti.get("learned_status")})
        if (i+1) % 25 == 0:
            print(f"[{i+1}/150] " + " ".join(f"{a}:c={sum(r['correct'] for r in rows[a])}" for a in names), flush=True)

    def summ(a):
        rs = rows[a]; times = [r["ms"] for r in rs]
        learned = [r for r in rs if r.get("learned_status") == "learned"]
        return {"n": len(rs), "valid": sum(r["valid"] for r in rs), "correct": sum(r["correct"] for r in rs),
                "correct_pct": round(100*sum(r["correct"] for r in rs)/len(rs), 1),
                "errors": sum(1 for r in rs if r["err"]), "model_calls": sum(r["mc"] for r in rs),
                "prompt_tokens": sum(r["pt"] for r in rs), "completion_tokens": sum(r["ct"] for r in rs),
                "avg_ms": round(statistics.mean(times)), "median_ms": round(statistics.median(times)),
                "p95_ms": round(sorted(times)[max(0, int(0.95*len(times))-1)]),
                "deterministic_coverage": len(learned),
                "false_deterministic": sum(1 for r in learned if not r["correct"])}
    out = {"preset_margin": ACCEPTABLE_ACCURACY_LOSS, "optimize_ms": round(opt_ms), "graph_kinds": kinds,
           "arms": {a: summ(a) for a in names}}
    off = out["arms"]["ASTER_JIT_OFF"]["correct_pct"]; on = out["arms"]["ASTER_JIT_ON"]["correct_pct"]
    verdict = "PASS" if (off - on) <= ACCEPTABLE_ACCURACY_LOSS*100 else "FAIL"
    out["verdict_vs_preset_margin"] = f"{verdict}: JIT-on {on}% vs JIT-off {off}% (loss {round(off-on,1)}pts vs preset {ACCEPTABLE_ACCURACY_LOSS*100:.0f}pts)"
    (ROOT / "fixtures" / "serious_bench_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
