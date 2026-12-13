"""ASTER full-feature matrix against a REAL local model (llama-server, OpenAI-compatible).
Usage: python scripts/matrix_real.py [--mock-only]
Env: ASTER_BIN override path. Prints PASS/FAIL per feature; exit 1 if any FAIL.
"""
import json, os, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("ASTER_BIN", str(ROOT / "target" / "release" / "aster.exe"))
MOCK_ONLY = "--mock-only" in sys.argv
results = []

def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} :: {detail[:300]}", flush=True)

def run(args, env_extra=None, timeout=300, cwd=None):
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    t0 = time.time()
    p = subprocess.run([BIN] + args, capture_output=True, text=True, env=env, timeout=timeout,
                       cwd=str(cwd or ROOT))
    return p.returncode, p.stdout, p.stderr, time.time() - t0

BASE_URL = os.environ.get("MATRIX_BASE_URL", "http://127.0.0.1:8080")
MODEL_NAME = os.environ.get("MATRIX_MODEL", "qwen2.5-0.5b-instruct")

def real_env():
    return {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": BASE_URL,
            "ASTER_MODEL": MODEL_NAME}

def wait_server():
    for _ in range(60):
        try:
            with urllib.request.urlopen(BASE_URL + "/v1/models", timeout=5) as r:
                if r.status == 200: return True
        except Exception:
            pass
        time.sleep(2)
    return False

def first_json_obj(stdout):
    # aster run may print warnings, then pretty JSON, then a '--- run ...' trailer
    txt = stdout.split("--- run")[0]
    start = txt.find("{")
    if start < 0:
        # decide returns a bare JSON string like "billing"
        return json.loads(txt.strip().split(chr(10))[-1].strip())
    return json.loads(txt[start:].strip())

def main():
    if not MOCK_ONLY and not wait_server():
        print("SERVER NOT UP"); return 1
    env = {} if MOCK_ONLY else real_env()
    mode = "mock" if MOCK_ONLY else "REAL qwen2.5-0.5b"

    # doctor
    rc, out, err, _ = run(["doctor"], env)
    record("doctor", rc == 0 and "ASTER v0.1" in out, out.strip().split(chr(10))[0])

    # check valid + invalid + json mode
    rc, out, _, _ = run(["check", "examples/ticket.ast"], env)
    record("check valid", rc == 0 and "OK" in out, out.strip()[-120:])
    bad = Path(tempfile.mktemp(suffix=".ast"))
    bad.write_text((ROOT / "examples/ticket.ast").read_text().replace("ticket.priority >= 1", "ticket.nope >= 1"))
    rc, out, _, _ = run(["check", str(bad)], env)
    record("check invalid field -> exit2", rc == 2 and "nope" in out, out.strip()[-160:])
    rc, out, _, _ = run(["check", "examples/ticket.ast", "--json"], env)
    record("check --json", rc == 0 and '"ok":true' in out.replace(" ", ""), out.strip()[-120:])

    # fmt roundtrip
    rc, out, _, _ = run(["fmt", "examples/ticket.ast", "--stdout"], env)
    ok = rc == 0 and "workflow classify_ticket" in out
    if ok:
        tmp = Path(tempfile.mktemp(suffix=".ast")); tmp.write_text(out)
        rc2, out2, _, _ = run(["check", str(tmp)], env)
        ok = rc2 == 0
    record("fmt roundtrip", ok, "")

    # run ticket (core path)
    rc, out, err, dt = run(["run", "examples/ticket.ast", "--input", "fixtures/ticket.json"], env)
    try:
        v = first_json_obj(out)
        ok = rc == 0 and v.get("category") in ("billing", "technical", "account", "general") and 1 <= int(v.get("priority", -1)) <= 5
        record(f"run ticket [{mode}]", ok, f"{dt:.1f}s {json.dumps(v)[:160]} err={err[:120]}")
    except Exception as e:
        record(f"run ticket [{mode}]", False, f"rc={rc} parse={e} out={out[:200]} err={err[:200]}")

    # run hello
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text('{"name": "  Ada  "}')
    rc, out, err, dt = run(["run", "examples/hello.ast", "--input", str(inp)], env)
    try:
        v = first_json_obj(out); record(f"run hello [{mode}]", rc == 0 and isinstance(v, dict) and len(v) >= 1, f"{dt:.1f}s {json.dumps(v)[:140]}")
    except Exception as e:
        record(f"run hello [{mode}]", False, f"rc={rc} {e} out={out[:160]} err={err[:160]}")

    # run parallel
    rc, out, err, dt = run(["run", "examples/parallel.ast", "--input", "fixtures/ticket.json"], env)
    try:
        v = first_json_obj(out); record(f"run parallel [{mode}]", rc == 0 and "summary" in v, f"{dt:.1f}s calls~2 {json.dumps(v)[:120]}")
    except Exception as e:
        record(f"run parallel [{mode}]", False, f"rc={rc} {e} out={out[:160]} err={err[:160]}")

    # run decide
    rc, out, err, dt = run(["run", "examples/decide.ast", "--input", "fixtures/ticket.json"], env)
    try:
        v = first_json_obj(out)
        record(f"run decide [{mode}]", rc == 0 and v in ("technical", "billing", "account"), f"{dt:.1f}s -> {v!r} err={err[:120]}")
    except Exception as e:
        record(f"run decide [{mode}]", False, f"rc={rc} out={out[:160]} err={err[:160]}")

    # act gate: reject without approval, succeed with approval
    rc, out, err, _ = run(["run", "examples/act.ast", "--input", "fixtures/ticket.json"], env)
    record("act approval gate", rc != 0 and "approval" in (out + err), f"rc={rc} {(out+err)[-160:]}")
    e2 = dict(env); e2["ASTER_APPROVE_ACT"] = "1"
    rc, out, err, dt = run(["run", "examples/act.ast", "--input", "fixtures/ticket.json"], e2)
    try:
        v = first_json_obj(out); record("act approved run", rc == 0 and v.get("status") == "created", f"{dt:.1f}s {json.dumps(v)[:140]}")
    except Exception as e:
        record("act approved run", False, f"rc={rc} out={out[:160]} err={err[:160]}")

    # build / inspect / plan
    rc, out, _, _ = run(["build", "examples/ticket.ast", "--optimize"], env)
    try:
        art = json.loads(out[out.index("{"):]); plan_ok = art["format"] == "aster-air-v1" and len(art["graph"]["nodes"]) >= 5
    except Exception:
        plan_ok = False
    record("build --optimize AIR", rc == 0 and plan_ok, out.strip()[-100:])
    rc, out, _, _ = run(["inspect", "examples/ticket.ast"], env)
    try:
        g = json.loads(out); record("inspect IR", rc == 0 and g["workflow"] == "classify_ticket", f"nodes={len(g.get('nodes', []))}")
    except Exception as e:
        record("inspect IR", False, str(e))
    rc, out, _, _ = run(["plan", "examples/ticket.ast", "--format", "mermaid"], env)
    record("plan mermaid", rc == 0 and "flowchart" in out and "-->" in out, "")
    rc, out, _, _ = run(["plan", "examples/ticket.ast", "--format", "dot"], env)
    record("plan dot", rc == 0 and "digraph" in out, "")

    # trace list/show (runs above recorded traces)
    rc, out, _, _ = run(["trace", "list", "--limit", "5"], env)
    record("trace list", rc == 0 and "workflow=" in out, out.strip().split(chr(10))[0][:140] if out.strip() else "(empty)")
    first_id = out.strip().split()[0] if out.strip() else ""
    if first_id:
        rc, out, _, _ = run(["trace", "show", first_id], env)
        try:
            t = json.loads(out); record("trace show", rc == 0 and t["run_id"] == first_id and len(t["nodes"]) >= 1, f"nodes={len(t.get('nodes', []))}")
        except Exception as e:
            record("trace show", False, str(e))
    else:
        record("trace show", False, "no run_id from list")

    # budgets: max_model_calls=0 style workflow must fail fast with budget error
    bw = Path(tempfile.mktemp(suffix=".ast"))
    bw.write_text('provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL")-input: }\n'.replace('-input: }', '}') + '''
schema T { a: Text }
workflow w(x: Text) -> T {
    budget { max_model_calls: 0 timeout: 20s }
    let r = infer local { input: x instruction: "x" output: T temperature: 0.0 }
    return r
}
''')
    rc, out, err, _ = run(["run", str(bw), "--input", "fixtures/ticket.json"], env)
    record("budget max_model_calls", rc != 0 and "budget" in (out + err), f"rc={rc} {(out+err)[-160:]}")

    # verify failure workflow must error
    vw = Path(tempfile.mktemp(suffix=".ast"))
    vw.write_text('''provider local = openai_compatible { endpoint: env("ASTER_BASE_URL") model: env("ASTER_MODEL") }
schema T { priority: Int }
workflow w(x: Text) -> T {
    let r = infer local { input: x instruction: "give priority" output: T temperature: 0.0 }
    verify r { assert r.priority >= 99 }
    return r
}
''')
    rc, out, err, _ = run(["run", str(vw), "--input", "fixtures/ticket.json"], env)
    record("verify failure rejects", rc != 0 and "verify" in (out + err), f"rc={rc} {(out+err)[-160:]}")

    # init in temp dir
    with tempfile.TemporaryDirectory() as td:
        rc, out, _, _ = run(["init", "demo"], env, cwd=Path(td))
        ok = rc == 0 and (Path(td) / "demo" / "examples" / "main.ast").exists()
        record("init scaffold", ok, out.strip()[:120])

    # optimize (JIT) using accumulated traces + holdout; then specialized run
    rc, out, err, dt = run(["optimize", "examples/ticket.ast", "--traces", ".aster/traces", "--eval", "fixtures/holdout.jsonl"], env, timeout=900)
    art = ROOT / ".aster/optimized/classify_ticket.json"
    record(f"optimize JIT [{mode}]", rc == 0 and art.exists(), f"{dt:.0f}s {out.strip()[-220:]} err={err[:140]}")
    if art.exists() and rc == 0:
        rc, out, err, dt = run(["run", "examples/ticket.ast", "--input", "fixtures/ticket.json",
                                "--specialized", ".aster/optimized/classify_ticket.json"], env)
        try:
            v = first_json_obj(out)
            fb = "fallback=true" in out
            record("specialized run (guarded)", rc == 0 and not fb, f"fallback={fb} {json.dumps(v)[:120]}")
        except Exception as e:
            record("specialized run (guarded)", False, f"rc={rc} out={out[:160]} err={err[:160]}")

    # bench (small N; mock-fast or real-slow)
    n = "3" if not MOCK_ONLY else "10"
    rc, out, err, dt = run(["bench", "examples/ticket.ast", "--runs", n], env, timeout=900)
    record("bench", rc == 0 and "baseline" in out and "break-even" in out, f"{dt:.0f}s {out.strip().split(chr(10))[0][:160]}")

    # labeled accuracy: mock vs real on 6 emails
    cases = [
        ("I was charged twice for my subscription, invoice wrong", "billing"),
        ("Cannot login, password reset link never arrives", "account"),
        ("App crashes with error whenever I open settings", "technical"),
        ("Please refund the duplicate payment on my card", "billing"),
        ("My account is locked out after too many attempts", "account"),
        ("The export button throws a bug error every time", "technical"),
    ]
    for label, extra in (("mock]", {}),):
        pass
    for lab, eenv in ([("mock", {})] if MOCK_ONLY else [("mock", {}), ("real", env)]):
        correct = 0; valid = 0
        for text, want in cases:
            p = Path(tempfile.mktemp(suffix=".json")); p.write_text(json.dumps({"email": text}))
            rc, out, err, _ = run(["run", "examples/ticket.ast", "--input", str(p)], eenv)
            try:
                v = first_json_obj(out)
                if isinstance(v, dict) and "category" in v: valid += 1
                if v.get("category") == want: correct += 1
            except Exception:
                pass
        record(f"accuracy {lab} (valid {valid}/6, correct {correct}/6)", valid >= 5, f"correct={correct}/6 valid={valid}/6")

    npass = sum(1 for _, ok, _ in results if ok)
    print(f"\n== {npass}/{len(results)} passed [{mode}] ==")
    for name, ok, _ in results:
        if not ok: print("  FAIL:", name)
    return 0 if npass == len(results) else 1

if __name__ == "__main__":
    sys.exit(main())
