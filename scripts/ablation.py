"""Ablation A-F on dataset150 via Ollama /v1 (same Qwen2.5-0.5B weights for all variants).
A raw plain | B raw grammar | C raw schema-in-prompt+grammar | D ASTER no-repair |
E ASTER repair | F ASTER full (repair + category verify workflow)
Saves fixtures/ablation_results.json. ASTER D/E/F capture ASTER_PROFILE stage timings (D profiling).
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
BASE = "http://127.0.0.1:11434"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
INSTR = ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
         "technical (crashes, errors, bugs), account (login, password, access), or general (anything else).")
PLAIN_SYSTEM = INSTR + " Respond with ONLY one JSON object like {\"category\":\"billing\",\"priority\":3,\"summary\":\"...\"} where priority is an integer 1-5."
SCHEMA_SYSTEM = f"{INSTR}\nJSON schema: {json.dumps(SCHEMA)}\nRespond with ONLY the JSON object."
ENUMS = {"billing", "technical", "account", "general"}

def schema_valid(v):
    if not isinstance(v, dict): return False
    if set(v.keys()) != {"category", "priority", "summary"}: return False
    if v["category"] not in ENUMS: return False
    if not isinstance(v["priority"], int) or not (1 <= v["priority"] <= 5): return False
    if not isinstance(v["summary"], str) or not v["summary"].strip(): return False
    return True

def extract(content):
    try: return json.loads(content)
    except Exception:
        try: return json.loads(content[content.index("{"):content.rindex("}") + 1])
        except Exception: return None

def raw_call(system, grammar, text):
    body = {"model": "qwen-aster", "temperature": 0.0, "max_tokens": 256,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    if grammar:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        dt = (time.time() - t0) * 1000
        c = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage") or {}
        return extract(c), dt, usage.get("prompt_tokens"), usage.get("completion_tokens"), None
    except Exception as e:
        return None, (time.time() - t0) * 1000, None, None, str(e)[:100]

def aster_call(workflow_file, text, extra_env):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    env = dict(os.environ)
    env.update({"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": BASE, "ASTER_MODEL": "qwen-aster", "ASTER_PROFILE": "1"})
    env.update(extra_env)
    env.pop("ASTER_DISABLE_REPAIR", None) if "ASTER_DISABLE_REPAIR" not in extra_env else None
    t0 = time.time()
    try:
        p = subprocess.run([BIN, "run", workflow_file, "--input", str(inp)],
                           capture_output=True, text=True, env=env, timeout=300, cwd=str(ROOT))
    except Exception as e:
        return None, (time.time() - t0) * 1000, None, None, str(e)[:100], None
    dt = (time.time() - t0) * 1000
    prof = None
    for line in (p.stderr or "").split("\n"):
        if line.startswith("[profile] "):
            try: prof = json.loads(line[len("[profile] "):])
            except Exception: pass
    if p.returncode != 0:
        return None, dt, None, None, (p.stderr or "")[:100], prof
    txt = p.stdout.split("--- run")[0]
    try:
        v = json.loads(txt[txt.index("{"):].strip())
    except Exception:
        return None, dt, None, None, "unparseable stdout", prof
    return v, dt, (prof or {}).get("prompt_tokens"), (prof or {}).get("completion_tokens"), None, prof

def run_variant(label, fn):
    rows = []
    for i, row in enumerate(DATA):
        out = fn(row["email"])
        v, dt = out[0], out[1]
        rows.append({"ms": dt, "value": v, "valid": schema_valid(v) if v is not None else False,
                     "correct": bool(v) and v.get("category") == row["label"],
                     "pt": out[2] if len(out) > 2 else None, "ct": out[3] if len(out) > 3 else None,
                     "err": out[4] if len(out) > 4 else None,
                     "profile": out[5] if len(out) > 5 else None})
        if (i + 1) % 25 == 0:
            ok = sum(1 for r in rows if r["valid"]); cor = sum(1 for r in rows if r["correct"])
            print(f"[{label}] {i+1}/150 valid={ok} correct={cor} avg={statistics.mean([r['ms'] for r in rows]):.0f}ms", flush=True)
    valid = sum(1 for r in rows if r["valid"]); correct = sum(1 for r in rows if r["correct"])
    times = [r["ms"] for r in rows]
    summ = {"variant": label, "n": len(rows), "valid": valid, "valid_pct": round(100*valid/len(rows),1),
            "correct": correct, "correct_pct": round(100*correct/len(rows),1),
            "correct_of_valid_pct": round(100*correct/valid,1) if valid else 0,
            "avg_ms": round(statistics.mean(times)), "median_ms": round(statistics.median(times)),
            "total_s": round(sum(times)/1000,1),
            "errors": sum(1 for r in rows if r["err"])}
    print("RESULT", json.dumps(summ), flush=True)
    return summ, rows

def main():
    results = {}
    variants = [
        ("A_raw_plain", lambda t: raw_call(PLAIN_SYSTEM, False, t)[:4] + (None,)),
        ("B_raw_grammar", lambda t: raw_call(PLAIN_SYSTEM, True, t)[:4] + (None,)),
        ("C_raw_schema_grammar", lambda t: raw_call(SCHEMA_SYSTEM, True, t)[:4] + (None,)),
        ("D_aster_no_repair", lambda t: aster_call("examples/ticket.ast", t, {"ASTER_DISABLE_REPAIR": "1"})),
        ("E_aster_repair", lambda t: aster_call("examples/ticket.ast", t, {})),
        ("F_aster_full", lambda t: aster_call("examples/ticket_full.ast", t, {})),
    ]
    all_profiles = []
    for label, fn in variants:
        summ, rows = run_variant(label, fn)
        results[label] = summ
        for r in rows:
            if r.get("profile"):
                all_profiles.append(r["profile"])
    # profiling aggregates over D/E/F profile samples
    PROF_KEYS = ["parse_ms", "check_ms", "lower_ms", "queue_ms", "prompt_ms", "schema_ms", "ttft_ms", "gen_ms", "validation_ms", "serialization_ms", "execute_total_ms"]
    prof_agg = {}
    for k in PROF_KEYS:
        vals = [p["stages_ms"][k] for p in all_profiles if k in p.get("stages_ms", {})]
        if vals:
            prof_agg[k] = {"n": len(vals), "median_ms": round(statistics.median(vals), 3), "avg_ms": round(statistics.mean(vals), 3), "p95_ms": round(sorted(vals)[int(0.95*len(vals))-1 if len(vals)>1 else 0], 3)}
    repairs = [p.get("repair_attempts", 0) for p in all_profiles]
    out = {"dataset_n": len(DATA), "backend": "Ollama /v1, Qwen2.5-0.5B-Instruct Q4_K_M (qwen-aster)",
           "variants": results, "profile_agg": prof_agg,
           "profile_samples": len(all_profiles), "repair_attempts_total": sum(repairs),
           "repair_runs": sum(1 for r in repairs if r > 0)}
    (ROOT / "fixtures" / "ablation_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
