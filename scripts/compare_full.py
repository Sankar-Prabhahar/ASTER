"""FULL comparison: ASTER v0.3.0 vs raw llama.cpp (llama-server), same Qwen2.5-0.5B weights.
Sections: raw plain x150 | raw grammar x150 | ASTER@llama x30 (fresh-server) | ASTER@ollama x150
          | demos: optimizer DCE/folding, checkpoint resume, daemon exact-cache, routing escalation.
Outputs fixtures/compare_full_results.json + printed table. Failures counted, never hidden.
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
LLAMA = "http://127.0.0.1:8080"
OLLAMA = "http://127.0.0.1:11434"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]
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

def aster_call(env_extra, text):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    env = dict(os.environ); env.update(env_extra)
    t0 = time.time()
    try:
        p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)],
                           capture_output=True, text=True, env=env, timeout=300, cwd=str(ROOT))
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100]
    dt = (time.time()-t0)*1000
    if p.returncode != 0:
        return None, dt, (p.stderr or "")[:100]
    txt = p.stdout.split("--- run")[0]
    try: return json.loads(txt[txt.index("{"):].strip()), dt, None
    except Exception: return None, dt, "unparseable"

def run_block(label, fn, rows_data):
    rows = []
    for i, row in enumerate(rows_data):
        v, dt, err = fn(row["email"])
        rows.append({"ms": dt, "v": v, "valid": schema_valid(v) if v else False,
                     "correct": bool(v) and v.get("category") == row["label"], "err": err})
        if (i+1) % 25 == 0:
            print(f"[{label}] {i+1}/{len(rows_data)} valid={sum(r['valid'] for r in rows)} correct={sum(r['correct'] for r in rows)}", flush=True)
    times = [r["ms"] for r in rows]
    summ = {"n": len(rows), "valid": sum(r["valid"] for r in rows), "correct": sum(r["correct"] for r in rows),
            "errors": sum(1 for r in rows if r["err"]), "avg_ms": round(statistics.mean(times)),
            "median_ms": round(statistics.median(times)), "p95_ms": round(sorted(times)[max(0,int(0.95*len(times))-1)]),
            "total_s": round(sum(times)/1000, 1)}
    print(f"RESULT {label}: {json.dumps(summ)}", flush=True)
    return summ

def main():
    assert wait(LLAMA), "llama-server down"
    assert wait(OLLAMA), "ollama down"
    out = {}
    env_llama = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
    env_oll = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": OLLAMA, "ASTER_MODEL": "qwen-aster"}

    out["raw_llama_plain_x150"] = run_block("raw_plain_llama", lambda t: raw_call(LLAMA, False, t), DATA)
    out["aster_at_llama_x30_fresh"] = run_block("aster@llama", lambda t: aster_call(env_llama, t), DATA[:30])
    out["raw_llama_grammar_x150"] = run_block("raw_grammar_llama", lambda t: raw_call(LLAMA, True, t), DATA)
    out["aster_at_ollama_x150"] = run_block("aster@ollama", lambda t: aster_call(env_oll, t), DATA)

    # --- Demo 1: optimizer DCE/folding on a workflow with dead pure code ---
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
        p = subprocess.run(args, capture_output=True, text=True, cwd=str(ROOT), timeout=120)
        return len(json.loads(p.stdout[p.stdout.index("{"):])["graph"]["nodes"]), p.stdout
    n_base, _ = build_nodes(False); n_opt, opt_out = build_nodes(True)
    out["optimizer_demo"] = {"nodes_before": n_base, "nodes_after": n_opt, "removed": n_base - n_opt}
    print("optimizer_demo:", out["optimizer_demo"], flush=True)

    # --- Demo 2: routing escalation (mock unit-visible via trace) ---
    route_wf = Path(tempfile.mktemp(suffix=".ast"))
    route_wf.write_text('''
provider small = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL_SMALL") }
provider large = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema Analysis { summary: Text confidence: Float[0.0, 1.0] }
workflow analyze(input: Text) -> Analysis {
    let r = infer small { input: input instruction: "Analyze." output: Analysis temperature: 0.0 fallback: large min_confidence: 0.99 }
    return r
}
''')
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"input": "hello world"}))
    env_m = {k: v for k, v in os.environ.items() if not k.startswith("ASTER_")}
    p = subprocess.run([BIN, "run", str(route_wf), "--input", str(inp)], capture_output=True, text=True, env=env_m, timeout=120, cwd=str(ROOT))
    lst = subprocess.run([BIN, "trace", "list", "--limit", "1"], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
    rid = lst.split()[0] if lst else ""
    esc = None
    if rid:
        show = subprocess.run([BIN, "trace", "show", rid], capture_output=True, text=True, cwd=str(ROOT)).stdout
        t = json.loads(show[show.index("{"):])
        esc = [n.get("escalations") for n in t["nodes"] if n["kind"] == "Infer"]
    out["routing_demo"] = {"rc": p.returncode, "escalations_in_trace": esc}
    print("routing_demo:", out["routing_demo"], flush=True)

    # --- Demo 3: checkpoint/resume (mock act workflow) ---
    env_act = dict(env_m); env_act["ASTER_APPROVE_ACT"] = "1"
    ck_dir = ROOT / ".aster" / "compare-ckpts"
    p1 = subprocess.run([BIN, "run", "examples/act.ast", "--input", "fixtures/ticket.json", "--checkpoint-dir", str(ck_dir)],
                        capture_output=True, text=True, env=env_act, timeout=120, cwd=str(ROOT))
    ck = max(ck_dir.glob("*.json"), key=lambda f: f.stat().st_mtime) if ck_dir.exists() else None
    t0 = time.time()
    p2 = subprocess.run([BIN, "run", "examples/act.ast", "--input", "fixtures/ticket.json", "--resume-from", str(ck)],
                        capture_output=True, text=True, env=env_act, timeout=120, cwd=str(ROOT))
    resume_ms = (time.time() - t0) * 1000
    out["checkpoint_demo"] = {"first_rc": p1.returncode, "resume_rc": p2.returncode, "resume_ms": round(resume_ms),
                              "resume_model_calls_0": "model_calls=0" in p2.stdout}
    print("checkpoint_demo:", out["checkpoint_demo"], flush=True)

    # --- Demo 4: daemon exact-cache (spawn daemon, same request twice) ---
    denv = {**os.environ, "ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": OLLAMA, "ASTER_MODEL": "qwen-aster", "ASTER_INFERENCE_CACHE": "1"}
    proc = subprocess.Popen([BIN, "serve", "--port", "8789"], cwd=str(ROOT), env=denv,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(30):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8789/health", timeout=3) as r:
                    if r.status == 200: break
            except Exception: time.sleep(0.5)
        src = (ROOT / "examples" / "ticket.ast").read_text()
        def dpost():
            body = {"source": src, "input": {"email": "urgent billing invoice wrong"}}
            req = urllib.request.Request("http://127.0.0.1:8789/run", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode()), (time.time()-t0)*1000
        r1, ms1 = dpost(); r2, ms2 = dpost()
        out["daemon_cache_demo"] = {"first_ms": round(ms1), "second_ms": round(ms2),
                                    "same_result": r1.get("result") == r2.get("result")}
    finally:
        proc.terminate()
    print("daemon_cache_demo:", out["daemon_cache_demo"], flush=True)

    (ROOT / "fixtures" / "compare_full_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
