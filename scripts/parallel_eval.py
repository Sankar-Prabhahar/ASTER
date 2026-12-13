"""Parallel throughput test on llama-server with 4 slots.
ASTER parallel_decide (4 concurrent decides in one DAG) vs 4 sequential single-decide runs.
Requires fresh llama-server on 8080 with --parallel 4.
"""
import json, os, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
ENV = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": "http://127.0.0.1:8080", "ASTER_MODEL": "qwen2.5-0.5b-instruct"}
TEXT = "My invoice is wrong and I cannot login, urgent"

def run(file):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"text": TEXT, "value": TEXT}))
    # parallel_decide param is `text`; decide example param is `text` too
    t0 = time.time()
    p = subprocess.run([BIN, "run", file, "--input", str(inp)], capture_output=True, text=True,
                       env={**os.environ, **ENV}, timeout=600, cwd=str(ROOT))
    return p.returncode, (time.time() - t0) * 1000, (p.stdout or "")[:120], (p.stderr or "")[:200]

def main():
    for trial in range(2):
        rc, par_ms, out, err = run("examples/parallel_decide.ast")
        seq_ms = 0.0; seq_ok = 0
        for _ in range(4):
            rc2, dt, _, _ = run("examples/decide.ast")
            seq_ms += dt; seq_ok += (rc2 == 0)
        print(f"trial{trial+1}: parallel4={par_ms:.0f}ms rc={rc} | sequential4={seq_ms:.0f}ms ok={seq_ok}/4 | speedup={seq_ms/par_ms:.2f}x out={out!r} err={err!r}", flush=True)

if __name__ == "__main__":
    main()
