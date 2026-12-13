"""Daemon eval: single-flight coalescing (20 concurrent identical) + verified semantic cache.
Starts its own daemon on 8788 with ASTER_INFERENCE_CACHE=1 + ASTER_SEMANTIC_CACHE=1 (mock provider for speed).
"""
import json, os, subprocess, tempfile, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
BASE = "http://127.0.0.1:8788"
SRC = (ROOT / "examples" / "ticket.ast").read_text()

PAIRS = [
    ("urgent billing invoice wrong charge", "invoice wrong urgent billing charge error", "billing"),
    ("cannot login password reset fails", "password reset login cannot access", "account"),
    ("app crashes with error on startup", "app startup crash error freezes", "technical"),
    ("please refund duplicate card payment", "duplicate payment refund card charge", "billing"),
    ("my account locked out cannot sign in", "locked account sign in access denied", "account"),
    ("export button bug throws error", "export button error bug broken", "technical"),
    ("why was i charged twice this month", "charged twice month duplicate bill", "billing"),
    ("forgot password cannot access account", "account access password forgot login", "account"),
]

def post(body):
    req = urllib.request.Request(BASE + "/run", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode()), (time.time()-t0)*1000

def main():
    env = {**os.environ, "ASTER_INFERENCE_CACHE": "1", "ASTER_SEMANTIC_CACHE": "1", "ASTER_SEMANTIC_THRESHOLD": "0.5"}
    proc = subprocess.Popen([BIN, "serve", "--port", "8788", "--mock"], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if r.status == 200: break
            except Exception: time.sleep(0.5)

        # --- single-flight: 20 concurrent identical requests ---
        results = []
        def worker():
            try: results.append(post({"source": SRC, "input": {"email": "urgent billing invoice wrong"}}))
            except Exception as e: results.append(({"ok": False, "error": str(e)}, -1))
        threads = [threading.Thread(target=worker) for _ in range(20)]
        t0 = time.time()
        for t in threads: t.start()
        for t in threads: t.join()
        wall = (time.time()-t0)*1000
        run_ids = {r[0].get("run_id") for r in results if r[0].get("ok")}
        print(f"coalescing: 20 concurrent identical -> wall={wall:.0f}ms distinct_run_ids={len(run_ids)} oks={sum(1 for r in results if r[0].get('ok'))}/20")

        # --- semantic cache: prime with A, query paraphrase B ---
        hits = correct = total = 0
        for a, b, want in PAIRS:
            ra, _ = post({"source": SRC, "input": {"email": a}})
            rb, msb = post({"source": SRC, "input": {"email": b}})
            total += 1
            if rb.get("cache_hit_kind") == "semantic": hits += 1
            ok = rb.get("ok") and (rb.get("result") or {}).get("category") == want
            correct += ok
            print(f"pair[{want}] primed={a[:30]!r} paraphrase={b[:30]!r} kind={rb.get('cache_hit_kind')} sim={rb.get('similarity')} correct={ok} ms={msb:.0f}")
        out = {"concurrent_wall_ms": round(wall), "distinct_run_ids": len(run_ids),
               "semantic_hits": hits, "semantic_pairs_total": total, "correct_with_cache": correct}
        (ROOT / "fixtures" / "semantic_eval_results.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
    finally:
        proc.terminate()

if __name__ == "__main__":
    main()
