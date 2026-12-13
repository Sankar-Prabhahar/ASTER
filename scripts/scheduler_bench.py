"""Adaptive scheduler benchmark: concurrency levels 1/2/4/8 on llama-server --parallel 4.
Workflow: parallel_decide with max_concurrency rewritten per level. Metrics: total, per-call p95 proxy (avg), speedup vs conc=1.
Run twice (cold/warm). Requires fresh llama-server --parallel 4 on 8080.
"""
import json, os, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
ENV = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:8080", "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
TMPL = (ROOT / "examples" / "parallel_decide.ast").read_text()

def run_conc(c):
    wf = TMPL.replace("max_concurrency: 4", f"max_concurrency: {c}")
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"text": "My invoice is wrong and I cannot login, urgent"}))
    f = Path(tempfile.mktemp(suffix=".ast")); f.write_text(wf)
    t0 = time.time()
    p = subprocess.run([BIN, "run", str(f), "--input", str(inp)], capture_output=True, text=True,
                       env={**os.environ, **ENV}, timeout=900, cwd=str(ROOT))
    return p.returncode, (time.time()-t0)*1000

def main():
    out = {"trials": []}
    for trial in (1, 2):
        row = {"trial": trial}
        base = None
        for c in (1, 2, 4, 8):
            rc, ms = run_conc(c)
            row[f"conc{c}_ms"] = round(ms); row[f"conc{c}_rc"] = rc
            if c == 1: base = ms
            print(f"trial{trial} conc={c}: {ms:.0f}ms rc={rc}", flush=True)
        row["speedup_conc4_vs_conc1"] = round(base / row["conc4_ms"], 2) if row.get("conc4_ms") else None
        out["trials"].append(row)
    (ROOT / "fixtures" / "scheduler_bench_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
