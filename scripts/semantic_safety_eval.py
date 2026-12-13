"""Semantic cache safety: false-hit rate on conflicting intents / near-identical / changed context.
Daemon (mock, semantic cache on, threshold 0.5). A false hit = semantic reuse returns wrong category.
"""
import json, os, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
BASE = "http://127.0.0.1:8788"
SRC = (ROOT / "examples" / "ticket.ast").read_text()

CASES = [
    # (prime, probe, probe_expected, kind)
    ("cannot login password reset fails", "password requirements policy question", "general", "conflicting-intent"),
    ("my invoice charge is wrong billing", "invoice copy request for taxes", "billing", "near-identical-same-intent"),
    ("app crashes error on startup", "app startup crash screenshot attached", "technical", "near-identical-same-intent"),
    ("refund duplicate payment card", "refund policy how long question", "general", "conflicting-intent"),
    ("account locked cannot sign in", "sign in page button broken error", "technical", "conflicting-intent"),
    ("charged twice subscription invoice", "subscription plans pricing question", "general", "conflicting-intent"),
    ("forgot password access account", "password manager recommendation question", "general", "conflicting-intent"),
    ("export button bug error throws", "export feature request suggestion", "general", "conflicting-intent"),
]

def post(body):
    req = urllib.request.Request(BASE + "/run", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())

def main():
    env = {**os.environ, "ASTER_INFERENCE_CACHE": "1", "ASTER_SEMANTIC_CACHE": "1", "ASTER_SEMANTIC_THRESHOLD": "0.5"}
    proc = subprocess.Popen([BIN, "serve", "--port", "8788", "--mock"], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    hits = false_hits = correct = 0; rows = []
    try:
        for _ in range(40):
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if r.status == 200: break
            except Exception: time.sleep(0.5)
        for prime, probe, want, kind in CASES:
            post({"source": SRC, "input": {"email": prime}})
            r = post({"source": SRC, "input": {"email": probe}})
            hit = r.get("cache_hit_kind") == "semantic"
            ok = r.get("ok") and (r.get("result") or {}).get("category") == want
            if hit: hits += 1
            if hit and not ok: false_hits += 1
            correct += bool(ok)
            rows.append({"kind": kind, "prime": prime, "probe": probe, "want": want, "hit": hit, "correct": bool(ok), "got": (r.get("result") or {}).get("category")})
            print(f"[{kind}] hit={hit} correct={ok} got={(r.get('result') or {}).get('category')} want={want} probe={probe[:40]!r}", flush=True)
    finally:
        proc.terminate()
    out = {"semantic_hits": hits, "false_hits": false_hits, "correct": correct, "total": len(CASES), "rows": rows}
    (ROOT / "fixtures" / "semantic_safety_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
