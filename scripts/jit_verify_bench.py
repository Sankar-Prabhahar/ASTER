"""Four-arm verification + Cognitive JIT benchmark.

PRE-SET ACCEPTABLE ACCURACY-LOSS MARGIN (declared before any results):
    ACCEPTABLE_ACCURACY_LOSS = 0.05 (5 percentage points on TEST).

Protocol:
  dataset600: train 300 -> content-recorded confirmed traces ONLY
              val 148  -> 20-example holdout gate + threshold tuning
              calibration1000 -> risk certification (independent of test)
              test 152 -> measured exactly once, never used for learning
  Arms, rotated per example, identical model/prompt/schema:
    RAW_GRAMMAR       direct Ollama /v1 + json_schema
    ASTER_VERIFIED    ASTER workflow with verify, no JIT artifact
    ASTER_JIT         same workflow without verify + no-verify JIT artifact
    ASTER_JIT_VERIFY  workflow with verify + verify JIT artifact

This script deliberately does not combine these numbers with the separate
60-task returns-triage benchmark: different task, labels, and protocol.
"""

import json
import os
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ACCEPTABLE_ACCURACY_LOSS = 0.05  # pre-set before running
ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("ASTER_BIN", str(ROOT / "target" / "release" / "aster.exe"))
OLLAMA = os.environ.get("ASTER_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("ASTER_MODEL", "qwen2.5-0.5b-instruct")
RUN_DIR = Path(tempfile.mkdtemp(prefix="aster-jitverify-"))
TRACE_DIR = RUN_DIR / "traces"
ART_DIR = RUN_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("ASTER_BENCH_PORT", "8791"))

DATA = [
    json.loads(line)
    for line in (ROOT / "fixtures" / "dataset600.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
TRAIN = [r for r in DATA if r["split"] == "train"]
VAL = [r for r in DATA if r["split"] == "val"]
TEST = [r for r in DATA if r["split"] == "test"]
for _i, _row in enumerate(DATA):
    _row.setdefault("id", f"d{_i:03d}")

INSTRUCTION = (
    "Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
    "technical (crashes, errors, bugs), account (login, password, access), or general (anything else)."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
        "priority": {"type": "integer", "minimum": 1, "maximum": 5},
        "summary": {"type": "string", "minLength": 1},
    },
    "required": ["category", "priority", "summary"],
    "additionalProperties": False,
}
SCHEMA_COMPACT = json.dumps(SCHEMA, sort_keys=True, separators=(",", ":"))
ASTER_SYSTEM = f"{INSTRUCTION}\nJSON schema: {SCHEMA_COMPACT}\nRespond with ONLY the JSON object."
ENUMS = {"billing", "technical", "account", "general"}
ENV = {
    "ASTER_USE_REAL_PROVIDER": "1",
    "ASTER_BASE_URL": OLLAMA,
    "ASTER_MODEL": MODEL,
    "ASTER_INFERENCE_CACHE": "0",
    "ASTER_SEMANTIC_CACHE": "0",
}

NO_VERIFY_SOURCE = f"""provider local = openai_compatible {{
    endpoint: env("ASTER_BASE_URL")
    model: env("ASTER_MODEL")
    api_key: env_optional("ASTER_API_KEY")
}}

enum Category {{
    billing
    technical
    account
    general
}}

schema Ticket {{
    category: Category
    priority: Int[1, 5]
    summary: Text
}}

workflow classify_ticket(email: Text) -> Ticket {{
    budget {{
        max_output_tokens: 512
        timeout: 20s
    }}
    let normalized = compute trim(email)
    let ticket = infer local {{
        input: normalized
        instruction: "{INSTRUCTION}"
        output: Ticket
        temperature: 0.0
    }}
    return ticket
}}
"""

VERIFY_SOURCE = (ROOT / "examples" / "ticket.ast").read_text(encoding="utf-8")


def http_json(url, payload=None, timeout=300):
    headers = {"Content-Type": "application/json"}
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def wait_ollama():
    for _ in range(60):
        try:
            status, _ = http_json(OLLAMA + "/api/tags", timeout=5)
            if status == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def extract(content):
    try:
        return json.loads(content)
    except Exception:
        try:
            return json.loads(content[content.index("{") : content.rindex("}") + 1])
        except Exception:
            return None


def schema_valid(v):
    if not isinstance(v, dict) or set(v) != {"category", "priority", "summary"}:
        return False
    return (
        v["category"] in ENUMS
        and isinstance(v["priority"], int)
        and 1 <= v["priority"] <= 5
        and isinstance(v["summary"], str)
        and bool(v["summary"].strip())
    )


def raw_grammar(text):
    body = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": 512,
        "repeat_penalty": 1.1,
        "messages": [
            {"role": "system", "content": ASTER_SYSTEM},
            {"role": "user", "content": text.strip()},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}},
    }
    t0 = time.perf_counter()
    try:
        _, resp = http_json(OLLAMA + "/v1/chat/completions", body, timeout=300)
        usage = resp.get("usage") or {}
        return {
            "ok": True,
            "value": extract(resp["choices"][0]["message"]["content"]),
            "ms": (time.perf_counter() - t0) * 1000.0,
            "model_calls": 1,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "value": None,
            "ms": (time.perf_counter() - t0) * 1000.0,
            "model_calls": 0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "error": str(e)[:200],
        }


class Daemon:
    def __init__(self):
        self.proc = None

    def start(self):
        env = {**os.environ, **ENV}
        self.proc = subprocess.Popen(
            [BIN, "serve", "--port", str(PORT)],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(80):
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/health")
                with urllib.request.urlopen(req, timeout=2) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(0.25)
        return False

    def run(self, source, email, specialized=None, timeout=120):
        body = {"source": source, "input": {"email": email}}
        if specialized:
            body["specialized_path"] = str(specialized)
        t0 = time.perf_counter()
        try:
            status, resp = http_json(f"http://127.0.0.1:{PORT}/run", body, timeout=timeout)
        except urllib.error.HTTPError as e:
            status = e.code
            try:
                resp = json.loads(e.read().decode())
            except Exception:
                resp = {"ok": False, "error": str(e)}
        except Exception as e:
            status = 0
            resp = {"ok": False, "error": str(e)[:300]}
        return {
            "ok": bool(resp.get("ok")),
            "value": resp.get("result"),
            "ms": (time.perf_counter() - t0) * 1000.0,
            "model_calls": resp.get("model_calls"),
            "prompt_tokens": resp.get("prompt_tokens"),
            "completion_tokens": resp.get("completion_tokens"),
            "error": resp.get("error"),
            "cache_hit": resp.get("cache_hit"),
        }

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def collect_traces():
    ok = 0
    env = {**os.environ, **ENV, "ASTER_RECORD_CONTENT": "1"}
    for i, row in enumerate(TRAIN):
        inp = Path(tempfile.mktemp(suffix=".json"))
        inp.write_text(json.dumps({"email": row["email"]}), encoding="utf-8")
        p = subprocess.run(
            [BIN, "run", "examples/ticket.ast", "--input", str(inp), "--traces", str(TRACE_DIR)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        ok += p.returncode == 0
        if (i + 1) % 50 == 0:
            print(f"train traces {i+1}/{len(TRAIN)} ok={ok}", flush=True)
    return ok


def compile_artifacts():
    val20 = ROOT / "fixtures" / "jit_verify_val20.jsonl"
    val20.write_text(
        "\n".join(
            json.dumps({"input": {"email": r["email"]}, "expected": {"category": r["label"]}})
            for r in VAL[:20]
        )
        + "\n",
        encoding="utf-8",
    )
    calib = ROOT / "fixtures" / "calibration1000.jsonl"
    noverify_src = RUN_DIR / "ticket_noverify.ast"
    noverify_src.write_text(NO_VERIFY_SOURCE, encoding="utf-8")
    artifacts = {}
    for name, src in (("verify", ROOT / "examples" / "ticket.ast"), ("noverify", noverify_src)):
        out = ART_DIR / f"classify_ticket_{name}.json"
        t0 = time.time()
        p = subprocess.run(
            [
                BIN,
                "optimize",
                str(src),
                "--traces",
                str(TRACE_DIR),
                "--eval",
                str(val20),
                "--calibration",
                str(calib),
                "--out",
                str(out),
            ],
            cwd=str(ROOT),
            env={**os.environ, **ENV},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        print(f"optimize {name}: rc={p.returncode} {time.time()-t0:.1f}s", flush=True)
        print(p.stdout[-1200:], flush=True)
        if p.returncode != 0:
            print(p.stderr[-800:], flush=True)
        if out.exists():
            art = json.loads(out.read_text(encoding="utf-8"))
            nodes = art.get("graph", {}).get("nodes", [])
            kinds = [n.get("kind") for n in nodes]
            rules = next((n.get("learned_rules") for n in nodes if n.get("learned_rules")), None)
            artifacts[name] = {
                "path": str(out),
                "kinds": kinds,
                "learned": bool(rules),
                "trained_on": (rules or {}).get("trained_on"),
                "certified": (rules or {}).get("certified"),
                "tau": (rules or {}).get("tau"),
                "ucb95": (rules or {}).get("ucb95"),
                "validation": art.get("validation"),
            }
    return artifacts


def summarize(rows, arm):
    rs = [r for r in rows if r["arm"] == arm]
    n = len(rs)
    times = [r["ms"] for r in rs]
    ok_rows = [r for r in rs if r["ok"] and schema_valid(r["value"])]
    correct = sum(1 for r in ok_rows if r["value"].get("category") == r["label"])
    learned = [r for r in rs if r["model_calls"] == 0]  # None (error) is not zero
    learned_ok = [r for r in learned if r["ok"] and schema_valid(r["value"])]
    learned_correct = sum(1 for r in learned_ok if r["value"].get("category") == r["label"])
    returned = sum(1 for r in rs if r["ok"])
    return {
        "n": n,
        "ok": returned,
        # Validity is measured separately for every arm (never inferred):
        # schema_valid counts returned answers passing schema validation;
        # refusals/errors are neither valid nor invalid returns.
        "schema_valid": len(ok_rows),
        "validity_pct_of_returned": round(100.0 * len(ok_rows) / returned, 1) if returned else None,
        "validity_pct_of_all": round(100.0 * len(ok_rows) / n, 1) if n else None,
        "returned": returned,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 1) if n else None,
        "accepted_precision_pct": round(100.0 * correct / len(ok_rows), 1) if ok_rows else None,
        # Coverage = accepted (returned AND schema-valid) answers / all requests.
        # Refusal rate = requests with no returned answer / all requests.
        # Returned-but-invalid answers are reported separately, never merged.
        "coverage_pct": round(100.0 * len(ok_rows) / n, 1) if n else None,
        "invalid_returned": returned - len(ok_rows),
        "refusal_rate_pct": round(100.0 * (n - returned) / n, 1) if n else None,
        "refused": sum(1 for r in rs if not r["ok"]),
        "deterministic": len(learned),
        "deterministic_coverage_pct": round(100.0 * len(learned) / n, 1) if n else None,
        "deterministic_errors": len(learned) - learned_correct,
        "false_deterministic_rate_pct": round(100.0 * (len(learned) - learned_correct) / len(learned), 1)
        if learned
        else None,
        "mean_ms": round(statistics.mean(times), 1) if times else None,
        "median_ms": round(statistics.median(times), 1) if times else None,
        "p95_ms": round(sorted(times)[max(0, int(0.95 * len(times)) - 1)], 1) if times else None,
        "model_calls": sum(r["model_calls"] or 0 for r in rs),
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rs),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in rs),
    }


def mcnemar(rows, a, b, key):
    av = {r["id"]: r[key] for r in rows if r["arm"] == a}
    bv = {r["id"]: r[key] for r in rows if r["arm"] == b}
    ids = sorted(set(av) & set(bv))
    both = sum(1 for i in ids if av[i] and bv[i])
    only_a = sum(1 for i in ids if av[i] and not bv[i])
    only_b = sum(1 for i in ids if bv[i] and not av[i])
    neither = sum(1 for i in ids if not av[i] and not bv[i])
    m = only_a + only_b
    if m == 0:
        p_two = 1.0
        p_one = 1.0
    else:
        # Exact two-sided McNemar (binomial on discordant pairs): double the
        # smaller one-sided tail, capped at 1. With m=5 ALL favoring A, the
        # smallest possible two-sided p is 2 * (1/2)^5 = 0.0625 (not 0.03125,
        # which is the one-sided value).
        k = min(only_a, only_b)
        tail = sum(__import__("math").comb(m, i) for i in range(k + 1)) / (2**m)
        p_two = min(1.0, 2 * tail)
        p_one = sum(__import__("math").comb(m, i) for i in range(only_a, m + 1)) / (2**m)
    return {
        "test": "exact two-sided McNemar (binomial on discordant pairs, doubled tail capped at 1)",
        "both": both,
        "only_a": only_a,
        "only_b": only_b,
        "neither": neither,
        "p_exact_two_sided": p_two,
        "p_exact_one_sided_favoring_a": p_one,
    }


def main():
    print(f"PRE-SET ACCEPTABLE ACCURACY LOSS: {ACCEPTABLE_ACCURACY_LOSS:.2f} (declared before results)", flush=True)
    assert wait_ollama(), "Ollama is not reachable"
    print(f"run dir: {RUN_DIR}", flush=True)
    ok = collect_traces()
    print(f"trace collection: {ok}/{len(TRAIN)} ok", flush=True)
    artifacts = compile_artifacts()
    print("artifacts:", json.dumps(artifacts, indent=2)[:3000], flush=True)
    if not artifacts.get("noverify", {}).get("learned") or not artifacts.get("verify", {}).get("learned"):
        print("WARNING: one or both artifacts have no learned rules; JIT coverage will be zero", flush=True)

    daemon = Daemon()
    assert daemon.start(), "daemon failed to start"
    arms = ["RAW_GRAMMAR", "ASTER_VERIFIED", "ASTER_JIT", "ASTER_JIT_VERIFY"]
    rows = []

    def execute(arm, row):
        if arm == "RAW_GRAMMAR":
            out = raw_grammar(row["email"])
        elif arm == "ASTER_VERIFIED":
            out = daemon.run(VERIFY_SOURCE, row["email"])
        elif arm == "ASTER_JIT":
            out = daemon.run(
                NO_VERIFY_SOURCE,
                row["email"],
                specialized=artifacts.get("noverify", {}).get("path"),
            )
        else:
            out = daemon.run(
                VERIFY_SOURCE,
                row["email"],
                specialized=artifacts.get("verify", {}).get("path"),
            )
        out.update({"arm": arm, "id": row["id"], "label": row["label"], "email": row["email"]})
        out["schema_valid"] = bool(out["ok"] and schema_valid(out["value"]))
        out["correct"] = bool(out["schema_valid"] and out["value"].get("category") == row["label"])
        return out

    # Warm both cached source paths, excluded from measurements.
    for arm in arms:
        execute(arm, TEST[0])

    try:
        for i, row in enumerate(TEST):
            order = arms[i % 4 :] + arms[: i % 4]
            for arm in order:
                rows.append(execute(arm, row))
            if (i + 1) % 20 == 0:
                print(
                    f"[{i+1}/{len(TEST)}] "
                    + " ".join(
                        f"{a}:c={sum(1 for r in rows if r['arm']==a and r['correct'])}"
                        for a in arms
                    ),
                    flush=True,
                )
    finally:
        daemon.stop()

    summary = {a: summarize(rows, a) for a in arms}
    out = {
        "scenario": "dataset600 ticket classification, template-mixed train/val/test",
        "preset_margin": ACCEPTABLE_ACCURACY_LOSS,
        "model": MODEL,
        "backend": OLLAMA,
        "n_test": len(TEST),
        "artifacts": artifacts,
        "arms": summary,
        "mcnemar_correct": {
            "ASTER_JIT_vs_ASTER_VERIFIED": mcnemar(rows, "ASTER_JIT", "ASTER_VERIFIED", "correct"),
            "ASTER_JIT_VERIFY_vs_ASTER_VERIFIED": mcnemar(
                rows, "ASTER_JIT_VERIFY", "ASTER_VERIFIED", "correct"
            ),
            "RAW_GRAMMAR_vs_ASTER_VERIFIED": mcnemar(
                rows, "RAW_GRAMMAR", "ASTER_VERIFIED", "correct"
            ),
        },
        "rows": rows,
    }
    off = summary["ASTER_VERIFIED"]["accuracy_pct"] or 0.0
    on = summary["ASTER_JIT_VERIFY"]["accuracy_pct"] or 0.0
    verdict = "PASS" if (off - on) <= ACCEPTABLE_ACCURACY_LOSS * 100 else "FAIL"
    out["verdict_vs_preset_margin"] = (
        f"{verdict}: JIT+verify {on}% vs ASTER verified {off}% "
        f"(loss {round(off-on,1)}pts vs preset {ACCEPTABLE_ACCURACY_LOSS*100:.0f}pts)"
    )
    path = ROOT / "fixtures" / "jit_verify_bench_results.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2), flush=True)
    print(f"\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
