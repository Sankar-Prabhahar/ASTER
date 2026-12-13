"""Offline router learning: evaluate small vs large model per category on dataset150,
emit fixtures/route_policy.json (best model per category by accuracy, tie-break latency)."""
import json, os, statistics, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]

def run_model(model):
    env = {**os.environ, "ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:11434", "ASTER_MODEL": model}
    rows = []
    for i, r in enumerate(DATA):
        inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": r["email"]}))
        t0 = time.time()
        p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)], capture_output=True, text=True, env=env, timeout=300, cwd=str(ROOT))
        dt = (time.time()-t0)*1000
        v = None
        if p.returncode == 0:
            try:
                txt = p.stdout.split("--- run")[0]
                v = json.loads(txt[txt.index("{"):].strip())
            except Exception: pass
        rows.append({"label": r["label"], "correct": bool(v) and v.get("category") == r["label"], "ms": dt})
        if (i+1) % 50 == 0: print(f"{model} {i+1}/150 correct={sum(x['correct'] for x in rows)}", flush=True)
    return rows

def per_cat(rows):
    cats = {}
    for c in ["billing", "technical", "account", "general"]:
        sub = [r for r in rows if r["label"] == c]
        cats[c] = {"n": len(sub), "correct": sum(r["correct"] for r in sub),
                   "acc_pct": round(100*sum(r["correct"] for r in sub)/max(1,len(sub)), 1),
                   "avg_ms": round(statistics.mean([r["ms"] for r in sub])) if sub else 0}
    return cats

def main():
    small = run_model("smol-aster")
    large = run_model("qwen-aster")
    ps, pl = per_cat(small), per_cat(large)
    # keyword hints per true category (precision>=0.8, support>=3 on ground-truth labels)
    import re
    from collections import Counter, defaultdict
    tok_total, tok_cat = Counter(), defaultdict(Counter)
    for r in DATA:
        toks = {w for w in re.findall(r"[a-z0-9]+", r["email"].lower()) if len(w) >= 3}
        for t in toks:
            tok_total[t] += 1; tok_cat[t][r["label"]] += 1
    keywords = {}
    for c in ["billing", "technical", "account", "general"]:
        kws = [t for t in tok_total if tok_cat[t][c] >= 3 and tok_cat[t][c]/tok_total[t] >= 0.8]
        keywords[c] = sorted(kws)
    policy = {"models": {}, "stats": {"small_smol_360m": ps, "large_qwen_05b": pl}, "keywords": keywords}
    for c in ps:
        # choose by accuracy; tie-break lower latency; require large only if clearly better (>5pts)
        if pl[c]["acc_pct"] > ps[c]["acc_pct"] + 5:
            policy["models"][c] = "large"
        else:
            policy["models"][c] = "small"
    (ROOT / "fixtures" / "route_policy.json").write_text(json.dumps(policy, indent=2))
    print(json.dumps(policy, indent=2))

if __name__ == "__main__":
    main()
