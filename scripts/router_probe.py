"""Reduced wider-pool routing probe (stratified subsample, wide-CI caveat).
Val subsample 40 (10/cat) x {smol-360m, qwen-0.5b, qwen3.5-4b} -> per-category policy
(pre-declared rule: cheapest within 5pts of best-in-category, else most accurate).
Test subsample 40: routed (policy) vs always-medium. Metric: ms per correct task.
"""
import json, os, re, statistics, subprocess, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset1800.jsonl").read_text().strip().split("\n")]
VAL = [r for r in DATA if r["split"] == "val"]
TEST = [r for r in DATA if r["split"] == "test"]
CATS = ["billing", "technical", "account", "general"]
MODELS = {"small": "smol-aster", "medium": "qwen-aster", "large": "hf.co/unsloth/Qwen3.5-4B-MTP-GGUF:Q4_K_M"}

def subsample(rows, per_cat):
    out = []
    for c in CATS:
        out += [r for r in rows if r["label"] == c][:per_cat]
    return out

def run_aster(model, text):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    env = {**os.environ, "ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:11434", "ASTER_MODEL": model}
    t0 = time.time()
    try:
        p = subprocess.run([BIN, "run", "examples/ticket.ast", "--input", str(inp)], capture_output=True, text=True, env=env, timeout=900, cwd=str(ROOT))
    except Exception:
        return None, (time.time()-t0)*1000
    dt = (time.time()-t0)*1000
    if p.returncode != 0: return None, dt
    try:
        txt = p.stdout.split("--- run")[0]
        return json.loads(txt[txt.index("{"):].strip()), dt
    except Exception:
        return None, dt

def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3}

def main():
    val_sub = subsample(VAL, 10)
    stats = {}
    for tier, model in MODELS.items():
        rows = []
        for r in val_sub:
            v, dt = run_aster(model, r["email"])
            rows.append({"label": r["label"], "correct": bool(v) and v.get("category") == r["label"], "ms": dt})
        cats = {}
        for c in CATS:
            sub = [x for x in rows if x["label"] == c]
            cats[c] = {"n": len(sub), "correct": sum(x["correct"] for x in sub),
                       "acc_pct": round(100*sum(x["correct"] for x in sub)/max(1, len(sub)), 1),
                       "avg_ms": round(statistics.mean([x["ms"] for x in sub])) if sub else 0}
        stats[tier] = cats
        print(f"val {tier}: " + " ".join(f"{c}={cats[c]['correct']}/{cats[c]['n']}@{cats[c]['avg_ms']}ms" for c in CATS), flush=True)
    tok_total, tok_cat = Counter(), defaultdict(Counter)
    for r in val_sub:
        for t in toks(r["email"]):
            tok_total[t] += 1; tok_cat[t][r["label"]] += 1
    keywords = {c: sorted(t for t in tok_total if tok_cat[t][c] >= 3 and tok_cat[t][c]/tok_total[t] >= 0.8) for c in CATS}
    policy = {}
    for c in CATS:
        best_acc = max(stats[t][c]["acc_pct"] for t in MODELS)
        cands = [(stats[t][c]["avg_ms"], t) for t in MODELS if stats[t][c]["acc_pct"] >= best_acc - 5]
        policy[c] = min(cands)[1] if cands else max(MODELS, key=lambda t: stats[t][c]["acc_pct"])
    print("policy:", policy, flush=True)

    def guess(text):
        ts = toks(text)
        scored = sorted(((c, sum(1 for k in keywords[c] if k in ts)) for c in CATS), key=lambda x: -x[1])
        return scored[0][0] if scored and scored[0][1] > 0 else "general"

    test_sub = subsample(TEST, 10)
    routed, fixed = [], []
    for r in test_sub:
        cat = guess(r["email"])
        v, dt = run_aster(MODELS[policy[cat]], r["email"])
        routed.append({"correct": bool(v) and v.get("category") == r["label"], "ms": dt, "chosen": policy[cat]})
        v2, dt2 = run_aster(MODELS["medium"], r["email"])
        fixed.append({"correct": bool(v2) and v2.get("category") == r["label"], "ms": dt2})
    def summ(rows):
        c = sum(r["correct"] for r in rows); tot = sum(r["ms"] for r in rows)
        return {"n": len(rows), "correct": c, "correct_pct": round(100*c/len(rows), 1),
                "avg_ms": round(statistics.mean([r["ms"] for r in rows])), "ms_per_correct": round(tot/max(1, c)), "total_s": round(tot/1000, 1)}
    out = {"val_subsample_stats": stats, "keywords": keywords, "policy": policy,
           "test_routed": summ(routed), "test_always_medium": summ(fixed),
           "routed_mix": dict(Counter(r["chosen"] for r in routed)),
           "caveat": "subsample n=10/category for policy learning and test simulation; wide confidence intervals"}
    (ROOT / "fixtures" / "router_probe_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
