"""E: Cognitive JIT independent test.
- Baseline: 100 cold subprocess runs (dataset varying inputs).
- Daemon path: 100 runs via `aster serve` (compiled-program cache; specialized artifact after optimize).
- Measures: per-run time, success, tokens, cache hits, fallback cases, optimize (compile) cost, break-even.
Requires daemon on 8787 with real provider env (ASTER_USE_REAL_PROVIDER=1, Ollama qwen-aster).
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
DAEMON = "http://127.0.0.1:8787"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")][:100]
ENV = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:11434", "ASTER_MODEL": "qwen-aster"}

def daemon_run(body):
    req = urllib.request.Request(DAEMON + "/run", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode()), (time.time() - t0) * 1000
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode()), (time.time() - t0) * 1000
        except Exception:
            return {"ok": False, "error": str(e)[:120]}, (time.time() - t0) * 1000

def subprocess_run(text):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    t0 = time.time()
    p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)],
                       capture_output=True, text=True, env={**os.environ, **ENV}, timeout=300, cwd=str(ROOT))
    return p.returncode == 0, (time.time() - t0) * 1000

def main():
    src = (ROOT / "examples" / "ticket.ast").read_text()
    # warm daemon health
    with urllib.request.urlopen(DAEMON + "/health", timeout=15) as r:
        print("daemon:", r.read().decode()[:120], flush=True)

    # --- Baseline: cold subprocess x100 ---
    base_times, base_ok = [], 0
    for i, row in enumerate(DATA):
        ok, dt = subprocess_run(row["email"])
        base_times.append(dt); base_ok += ok
        if (i + 1) % 25 == 0: print(f"baseline {i+1}/100 ok={base_ok} avg={statistics.mean(base_times):.0f}ms", flush=True)
    base_total = sum(base_times); base_avg = statistics.mean(base_times)

    # --- Compile: ASTER optimize from accumulated traces (daemon runs recorded traces too) ---
    t0 = time.time()
    p = subprocess.run([BIN, "optimize", "examples/ticket.ast", "--traces", ".aster/traces"],
                       capture_output=True, text=True, env={**os.environ, **ENV}, timeout=600, cwd=str(ROOT))
    compile_ms = (time.time() - t0) * 1000
    print("optimize rc=", p.returncode, p.stdout[-400:], p.stderr[-200:], flush=True)
    art = ROOT / ".aster" / "optimized" / "classify_ticket.json"
    have_art = art.exists() and p.returncode == 0

    # --- Daemon path x100 (specialized guarded when artifact available) ---
    d_times, d_ok, cache_hits, fallbacks, toks = [], 0, 0, 0, 0
    for i, row in enumerate(DATA):
        body = {"source": src, "input": {"email": row["email"]}}
        if have_art: body["specialized_path"] = str(art)
        r, dt = daemon_run(body)
        d_times.append(dt)
        if r.get("ok"): d_ok += 1
        if r.get("cache_hit"): cache_hits += 1
        if r.get("fallback"): fallbacks += 1
        toks += (r.get("completion_tokens") or 0)
        if (i + 1) % 25 == 0: print(f"daemon {i+1}/100 ok={d_ok} cache_hits={cache_hits} avg={statistics.mean(d_times):.0f}ms", flush=True)
    d_avg = statistics.mean(d_times); d_total = sum(d_times)

    # --- Guard fallback probes: inputs with wrong-typed email (guard should fall back, run may still succeed dynamically) ---
    fb_probes = 0; fb_ok = 0; fb_detected = 0
    for bad in [{"email": {"nested": "object"}}, {"email": [1, 2, 3]}, {"email": True}, {"email": 42.5}, {"wrongfield": "x"}]:
        body = {"source": src, "input": bad}
        if have_art: body["specialized_path"] = str(art)
        r, dt = daemon_run(body)
        fb_probes += 1
        if r.get("fallback"): fb_detected += 1
        if r.get("ok"): fb_ok += 1
        print(f"guard probe {str(bad)[:40]}: ok={r.get('ok')} fallback={r.get('fallback')} err={str(r.get('error'))[:100]}", flush=True)

    saving = base_avg - d_avg
    be = (compile_ms / saving) if saving > 0 else None
    out = {
        "baseline_subprocess": {"n": 100, "ok": base_ok, "avg_ms": round(base_avg), "median_ms": round(statistics.median(base_times)), "total_s": round(base_total/1000, 1)},
        "daemon_compiled": {"n": 100, "ok": d_ok, "avg_ms": round(d_avg), "median_ms": round(statistics.median(d_times)), "total_s": round(d_total/1000, 1), "cache_hits": cache_hits, "fallbacks_during_runs": fallbacks, "completion_tokens_total": toks},
        "compile_cost_ms": round(compile_ms), "specialized_artifact": have_art,
        "per_run_saving_ms": round(saving), "break_even_runs": (round(be, 1) if be else None),
        "guard_probes": {"n": fb_probes, "fallback_detected": fb_detected, "still_succeeded": fb_ok},
    }
    (ROOT / "fixtures" / "jit_eval_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
