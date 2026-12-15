"""Wider-pool routing eval (LLMRouter-style): heterogeneous models, learned policy vs always-best-fixed.
Policy (declared BEFORE results): per category, choose the cheapest (lowest avg latency) model whose
accuracy is within 5pts of the best-in-category; else the most accurate. Learned on VAL only.
Test: simulate routing (keyword category guess -> chosen model, identical ASTER prompt via subprocess)
vs always-medium (qwen-aster). Metric focus: cost per correctly completed task (ms/correct, tokens/correct).
Requires Ollama with models: smol-aster, qwen-aster, hf.co/unsloth/Qwen3.5-4B-MTP-GGUF:Q4_K_M
"""
import json, os, re, statistics, subprocess, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset1800.jsonl").read_text().strip().split("\n")]
VAL = [r for r in DATA if r["split"] == "val"]
TEST = [r for r in DATA if r["split"] == "test"]
MODELS = {"small": "smol-aster", "medium": "qwen-aster", "large": "hf.co/unsloth/Qwen3.5-4B-MTP-GGUF:Q4_K_M"}
CATS = ["billing", "technical", "account", "general"]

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
    txt = p.stdout.split("--- run")[0]
    try: return json.loads(txt[txt.index("{"):].strip()), dt
    except Exception: return None, dt

def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3}

def main():
    # learn on VAL
    stats = {}
    for tier, model in MODELS.items():
        rows = []
        for i, r in enumerate(VAL):
            v, dt = run_aster(model, r["email"])
            rows.append({"label": r["label"], "correct": bool(v) and v.get("category") == r["label"], "ms": dt})
            if (i+1) % 50 == 0: print(f"val {tier} {i+1}/{len(VAL)} correct={sum(x['correct'] for x in rows)}", flush=True)
        cats = {}
        for c in CATS:
            sub = [x for x in rows if x["label"] == c]
            cats[c] = {"n": len(sub), "acc_pct": round(100*sum(x["correct"] for x in sub)/max(1, len(sub)), 1),
                       "avg_ms": round(statistics.mean([x["ms"] for x in sub])) if sub else 0}
        stats[tier] = cats
    # keywords per true category from VAL labels
    tok_total, tok_cat = Counter(), defaultdict(Counter)
    for r in VAL:
        for t in toks(r["email"]):
            tok_total[t] += 1; tok_cat[t][r["label"]] += 1
    keywords = {c: sorted(t for t in tok_total if tok_cat[t][c] >= 3 and tok_cat[t][c]/tok_total[t] >= 0.8) for c in CATS}
    # policy: cheapest within 5pts of best accuracy in category
    policy = {}
    for c in CATS:
        best_acc = max(stats[t][c]["acc_pct"] for t in MODELS)
        cands = [(stats[t][c]["avg_ms"], t) for t in MODELS if stats[t][c]["acc_pct"] >= best_acc - 5]
        policy[c] = min(cands)[1] if cands else max(MODELS, key=lambda t: stats[t][c]["acc_pct"])
    print("policy:", policy, flush=True)
    print("val stats:", json.dumps(stats), flush=True)

    def guessed_category(text):
        ts = toks(text)
        scored = sorted(((c, sum(1 for k in keywords[c] if k in ts)) for c in CATS), key=lambda x: -x[1])
        return scored[0][0] if scored and scored[0][1] > 0 else "general"

    # TEST: routed vs always-medium
    routed, fixed = [], []
    for i, r in enumerate(TEST):
        cat = guessed_category(r["email"])
        v, dt = run_aster(MODELS[policy[cat]], r["email"])
        routed.append({"correct": bool(v) and v.get("category") == r["label"], "ms": dt, "chosen": policy[cat]})
        v2, dt2 = run_aster(MODELS["medium"], r["email"])
        fixed.append({"correct": bool(v2) and v2.get("category") == r["label"], "ms": dt2})
        if (i+1) % 50 == 0: print(f"test {i+1}/{len(TEST)} routed_correct={sum(x['correct'] for x in routed)} fixed_correct={sum(x['correct'] for x in fixed)}", flush=True)

    def summ(rows):
        n = len(rows); c = sum(r["correct"] for r in rows); tot = sum(r["ms"] for r in rows)
        return {"n": n, "correct": c, "correct_pct": round(100*c/n, 1), "avg_ms": round(statistics.mean([r["ms"] for r in rows])),
                "ms_per_correct": round(tot/max(1, c)), "total_s": round(tot/1000, 1)}
    out = {"val_stats": stats, "policy": policy, "keywords": keywords,
           "test_routed": summ(routed), "test_always_medium": summ(fixed),
           "routed_model_mix": dict(Counter(r["chosen"] for r in routed))}
    (ROOT / "fixtures" / "router_pool_results.json").write_text(json.dumps(out, indent=2))
    (ROOT / "fixtures" / "router_pool_policy.json").write_text(json.dumps({"models": policy, "keywords": keywords, "stats": stats}, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
