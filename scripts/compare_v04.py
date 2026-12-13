"""ASTER v0.4.0 vs raw llama.cpp — full comparison (same protocol as compare_full.py v0.3.0).
Sections: raw plain x150 | aster@llama x30 | raw grammar x150 | aster@ollama x150 |
compiled@llama holdout30 (trace-compiled LearnedInfer) | routing demo (degenerate escalation, live)
| daemon exact-cache | checkpoint resume | optimizer nodes | warm parallel.
Output: fixtures/compare_v04_results.json
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
LLAMA = "http://127.0.0.1:8080"
OLLAMA = "http://127.0.0.1:11434"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]
HOLDOUT = [r for r in DATA if r["split"] == "holdout"]
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SYSTEM_PLAIN = ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
                "technical (crashes, errors, bugs), account (login, password, access), or general (anything else). "
                "Respond with ONLY one JSON object like {\"category\":\"billing\",\"priority\":3,\"summary\":\"...\"} "
                "where priority is an integer 1-5.")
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

def wait(base):
    for _ in range(60):
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(2)
    return False

def raw_call(base, grammar, text):
    body = {"model": "qwen2.5-0.5b-instruct", "temperature": 0.0, "max_tokens": 256, "repeat_penalty": 1.1,
            "messages": [{"role": "system", "content": SYSTEM_PLAIN}, {"role": "user", "content": text}]}
    if grammar:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        return extract(resp["choices"][0]["message"]["content"]), (time.time()-t0)*1000, None
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100]

def aster_run(env_extra, text, extra_args=None, inp_key="email"):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({inp_key: text}))
    env = dict(os.environ); env.update(env_extra)
    args = [BIN, "run", "examples/ticket.ast", "--input", str(inp)] + (extra_args or [])
    t0 = time.time()
    try:
        p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=300, cwd=str(ROOT))
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], None
    dt = (time.time()-t0)*1000
    rid = None
    if "run " in p.stdout:
        try: rid = p.stdout.split("run ")[-1].split()[0]
        except Exception: pass
    if p.returncode != 0:
        return None, dt, (p.stderr or "")[:100], rid
    txt = p.stdout.split("--- run")[0]
    try: return json.loads(txt[txt.index("{"):].strip()), dt, None, rid
    except Exception: return None, dt, "unparseable", rid

def trace_of(rid):
    if not rid: return None
    out = subprocess.run([BIN, "trace", "show", rid], capture_output=True, text=True, cwd=str(ROOT)).stdout
    try: return json.loads(out[out.index("{"):])
    except Exception: return None

def run_block(label, fn, rows_data, key="email"):
    rows = []
    for i, row in enumerate(rows_data):
        out = fn(row[key])
        v, dt, err = out[0], out[1], out[2]
        rows.append({"ms": dt, "v": v, "valid": schema_valid(v) if v else False,
                     "correct": bool(v) and v.get("category") == row["label"], "err": err,
                     "rid": out[3] if len(out) > 3 else None})
        if (i+1) % 25 == 0:
            print(f"[{label}] {i+1}/{len(rows_data)} valid={sum(r['valid'] for r in rows)} correct={sum(r['correct'] for r in rows)}", flush=True)
    times = [r["ms"] for r in rows]
    summ = {"n": len(rows), "valid": sum(r["valid"] for r in rows), "correct": sum(r["correct"] for r in rows),
            "errors": sum(1 for r in rows if r["err"]), "avg_ms": round(statistics.mean(times)),
            "median_ms": round(statistics.median(times)), "p95_ms": round(sorted(times)[max(0,int(0.95*len(times))-1)]),
            "total_s": round(sum(times)/1000, 1)}
    print(f"RESULT {label}: {json.dumps(summ)}", flush=True)
    return summ, rows

def main():
    assert wait(LLAMA), "llama down"
    assert wait(OLLAMA), "ollama down"
    out = {}
    env_llama = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
    env_oll = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": OLLAMA, "ASTER_MODEL": "qwen-aster"}

    out["raw_llama_plain_x150"], _ = run_block("raw_plain", lambda t: raw_call(LLAMA, False, t), DATA)
    out["aster_at_llama_x30"], _ = run_block("aster@llama", lambda t: aster_call_wrap(env_llama, t), DATA[:30])
    out["raw_llama_grammar_x150"], _ = run_block("raw_grammar", lambda t: raw_call(LLAMA, True, t), DATA)
    out["aster_at_ollama_x150"], _ = run_block("aster@ollama", lambda t: aster_call_wrap(env_oll, t), DATA)

    # --- trace-compiled on llama backend (holdout 30) ---
    art = ROOT / ".aster" / "optimized" / "classify_ticket.json"
    kinds = []
    if art.exists():
        kinds = [n["kind"] for n in json.loads(art.read_text()).get("graph", {}).get("nodes", [])]
    learned = fallback = correct_c = 0; cms = []
    if "LearnedInfer" in kinds:
        for r in HOLDOUT:
            v, dt, err, rid = aster_call_wrap(env_llama, r["email"], ["--specialized", str(art)])
            cms.append(dt)
            if v and v.get("category") == r["label"]: correct_c += 1
            t = trace_of(rid)
            if t:
                for n in t["nodes"]:
                    if n["kind"] == "LearnedInfer":
                        if n.get("cache_status") == "learned": learned += 1
                        elif n.get("cache_status") == "fallback-infer": fallback += 1
    out["compiled_at_llama_holdout30"] = {"graph_kinds": kinds, "correct": correct_c, "learned": learned,
                                          "fallback_infer": fallback,
                                          "median_ms": round(statistics.median(cms)) if cms else None,
                                          "avg_ms": round(statistics.mean(cms)) if cms else None}
    print("compiled@llama:", json.dumps(out["compiled_at_llama_holdout30"]), flush=True)

    # --- routing demo: degenerate small output must escalate to large (live, ollama) ---
    env_route = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": OLLAMA, "ASTER_MODEL": "qwen-aster", "ASTER_MODEL_SMALL": "smol-aster"}
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"input": "My invoice total looks wrong, urgent please help with billing"}))
    t0 = time.time()
    p = subprocess.run([BIN, "run", "examples/route.ast", "--input", str(inp)], capture_output=True, text=True,
                       env={**os.environ, **env_route}, timeout=600, cwd=str(ROOT))
    route_ms = (time.time()-t0)*1000
    rid = p.stdout.split("run ")[-1].split()[0] if "run " in p.stdout else None
    t = trace_of(rid)
    esc = [n.get("escalations") for n in t["nodes"] if n["kind"] == "Infer"] if t else None
    try:
        res = json.loads(p.stdout.split("--- run")[0].strip())
    except Exception:
        res = None
    out["routing_demo_live"] = {"rc": p.returncode, "ms": round(route_ms), "escalations": esc, "result": res}
    print("routing_demo_live:", json.dumps(out["routing_demo_live"])[:300], flush=True)

    # --- optimizer demo ---
    demo_wf = Path(tempfile.mktemp(suffix=".ast"))
    demo_wf.write_text('''
provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema Ticket { category: Text priority: Int summary: Text }
workflow classify_ticket(email: Text) -> Ticket {
    let normalized = compute trim(email)
    let dead1 = compute upper("unused")
    let dead2 = compute concat("a", "b")
    let dup = compute trim(email)
    let k = compute length("hello")
    let ticket = infer local { input: normalized instruction: "Classify." output: Ticket temperature: 0.0 }
    verify ticket { assert ticket.priority >= 1 }
    return ticket
}
''')
    def build_nodes(opt):
        args = [BIN, "build", str(demo_wf)] + (["--optimize"] if opt else [])
        pp = subprocess.run(args, capture_output=True, text=True, cwd=str(ROOT), timeout=120)
        return len(json.loads(pp.stdout[pp.stdout.index("{"):])["graph"]["nodes"])
    out["optimizer_demo"] = {"nodes_before": build_nodes(False), "nodes_after": build_nodes(True)}
    print("optimizer_demo:", out["optimizer_demo"], flush=True)

    # --- checkpoint demo (mock) ---
    env_mock = {k: v for k, v in os.environ.items() if not k.startswith("ASTER_")}
    env_act = {**env_mock, "ASTER_APPROVE_ACT": "1"}
    ck_dir = ROOT / ".aster" / "compare-ckpts2"
    subprocess.run([BIN, "run", "examples/act.ast", "--input", "fixtures/ticket.json", "--checkpoint-dir", str(ck_dir)],
                   capture_output=True, text=True, env=env_act, timeout=120, cwd=str(ROOT))
    ck = max(ck_dir.glob("*.json"), key=lambda f: f.stat().st_mtime)
    t0 = time.time()
    p2 = subprocess.run([BIN, "run", "examples/act.ast", "--input", "fixtures/ticket.json", "--resume-from", str(ck)],
                        capture_output=True, text=True, env=env_act, timeout=120, cwd=str(ROOT))
    out["checkpoint_demo"] = {"resume_ms": round((time.time()-t0)*1000), "model_calls_0": "model_calls=0" in p2.stdout, "rc": p2.returncode}
    print("checkpoint_demo:", out["checkpoint_demo"], flush=True)

    # --- warm parallel (second trial matters) ---
    def par_run(file, key="text"):
        inp2 = Path(tempfile.mktemp(suffix=".json")); inp2.write_text(json.dumps({key: "My invoice is wrong and I cannot login, urgent", "value": "x"}))
        t0 = time.time()
        pp = subprocess.run([BIN, "run", file, "--input", str(inp2)], capture_output=True, text=True, env={**os.environ, **env_llama}, timeout=600, cwd=str(ROOT))
        return pp.returncode, (time.time()-t0)*1000
    trials = []
    for _ in range(2):
        _, pms = par_run("examples/parallel_decide.ast")
        sms = 0.0
        for _i in range(4):
            _, dt = par_run("examples/decide.ast"); sms += dt
        trials.append({"parallel4_ms": round(pms), "sequential4_ms": round(sms), "speedup": round(sms/pms, 2)})
    out["parallel_trials"] = trials
    print("parallel_trials:", trials, flush=True)

    (ROOT / "fixtures" / "compare_v04_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

def aster_call_wrap(env_extra, text, extra_args=None):
    return aster_run(env_extra, text, extra_args)

if __name__ == "__main__":
    main()
