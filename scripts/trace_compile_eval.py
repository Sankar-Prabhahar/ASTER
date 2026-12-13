"""Trace compilation eval: collect content traces (train), compile learned rules,
measure holdout: accuracy / latency / fallback rate / model calls removed."""
import json, os, statistics, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]
TRAIN = [r for r in DATA if r["split"] == "train"][:60]
HOLDOUT = [r for r in DATA if r["split"] == "holdout"]
ENV = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:11434", "ASTER_MODEL": "qwen-aster"}

def run_aster(args, extra_env=None):
    env = {**os.environ, **ENV}
    if extra_env: env.update(extra_env)
    t0 = time.time()
    p = subprocess.run([BIN] + args, capture_output=True, text=True, env=env, timeout=600, cwd=str(ROOT))
    return p, (time.time()-t0)*1000

def main():
    # holdout eval file for `aster optimize --eval`
    eval_path = ROOT / "fixtures" / "holdout30.jsonl"
    eval_path.write_text("\n".join(json.dumps({"input": {"email": r["email"]}, "expected": {"category": r["label"]}}) for r in HOLDOUT) + "\n")

    # 1) collect content-recorded training traces
    ok = 0
    for i, r in enumerate(TRAIN):
        inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": r["email"]}))
        p, _ = run_aster(["run", "examples/ticket.ast", "--input", str(inp)], {"ASTER_RECORD_CONTENT": "1"})
        ok += (p.returncode == 0)
        if (i+1) % 20 == 0: print(f"collect {i+1}/60 ok={ok}", flush=True)

    # 2) compile: optimize with holdout validation
    p, opt_ms = run_aster(["optimize", "examples/ticket.ast", "--traces", ".aster/traces", "--eval", str(eval_path)])
    print(p.stdout[-1200:], p.stderr[-300:], flush=True)
    art = ROOT / ".aster" / "optimized" / "classify_ticket.json"
    graph = json.loads(art.read_text()).get("graph") if art.exists() else None
    kinds = [n["kind"] for n in graph["nodes"]] if graph else []
    rules = None
    if graph:
        for n in graph["nodes"]:
            if n.get("learned_rules"): rules = n["learned_rules"]
    print(f"artifact kinds={kinds} rules_trained_on={rules.get('trained_on') if rules else None}", flush=True)
    if rules:
        print("keywords:", json.dumps(rules.get("keywords")), flush=True)

    # 3) holdout measurement: baseline vs specialized
    def measure(specialized):
        rows = []
        for r in HOLDOUT:
            inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": r["email"]}))
            args = ["run", "examples/ticket.ast", "--input", str(inp)]
            if specialized: args += ["--specialized", str(art)]
            p, dt = run_aster(args)
            v = None; status = None; mcalls = None
            if p.returncode == 0:
                txt = p.stdout.split("--- run")[0]
                try: v = json.loads(txt[txt.index("{"):].strip())
                except Exception: pass
                rid = p.stdout.split("run ")[-1].split()[0] if "run " in p.stdout else ""
                show = subprocess.run([BIN, "trace", "show", rid], capture_output=True, text=True, cwd=str(ROOT)).stdout
                try:
                    t = json.loads(show[show.index("{"):])
                    for n in t["nodes"]:
                        if n["kind"] in ("Infer", "LearnedInfer"):
                            status = n.get("cache_status"); mcalls = (n.get("cache_hit"), n.get("escalations"))
                except Exception: pass
            rows.append({"ms": dt, "v": v, "correct": bool(v) and v.get("category") == r["label"], "status": status})
        return rows
    base = measure(False)
    comp = measure(True)
    def summ(rows):
        return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                "avg_ms": round(statistics.mean([r["ms"] for r in rows])),
                "median_ms": round(statistics.median([r["ms"] for r in rows])),
                "learned": sum(1 for r in rows if r["status"] == "learned"),
                "fallback_infer": sum(1 for r in rows if r["status"] == "fallback-infer")}
    out = {"optimize_ms": round(opt_ms), "graph_kinds": kinds, "trained_on": rules.get("trained_on") if rules else None,
           "keywords": rules.get("keywords") if rules else None,
           "baseline_holdout": summ(base), "compiled_holdout": summ(comp)}
    (ROOT / "fixtures" / "trace_compile_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
