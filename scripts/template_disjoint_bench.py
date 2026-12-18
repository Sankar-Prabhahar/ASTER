"""Four-arm Cognitive JIT benchmark on TEMPLATE-DISJOINT splits (dataset1740).

PRE-SET CRITERIA (declared in this file BEFORE any results; do not edit after):
  ACCEPTABLE_ACCURACY_LOSS = 0.05  (5 pts, ASTER_JIT_VERIFY vs ASTER_VERIFIED on TEST)
  RISK_TARGET              = 0.05  (one-sided 95% Clopper-Pearson UCB on CALIBRATION)
  USEFUL_COVERAGE_MIN      = 0.10  (deterministic coverage on TEST at least 10%)
Success requires ALL: margin PASS, deterministic coverage >= 10%, and observed
false-deterministic rate on TEST <= 5%. (The test-set CP upper bound is reported
descriptively; certification itself rests on the independent calibration set.)

Protocol:
  dataset1740 (scripts/gen_dataset1740.py): no template string and no
  opener/closer framing string is shared across splits (asserted at generation).
    train 300 (10 families/label)       -> content-recorded confirmed traces ONLY
    val 200 (5 families/label)          -> 20-example holdout gate for optimize
    calibration 1000 (5 families/label) -> fixed-sequence risk certification
    test 240 (4 unseen families/label + negation/typo/paraphrase/short/
              multi-intent stress families) -> measured exactly once
  Arms, rotated per example, identical model/prompt/schema (Ollama, temp 0):
    RAW_GRAMMAR       direct Ollama /v1 + json_schema
    ASTER_VERIFIED    ASTER workflow with verify, no JIT artifact
    ASTER_JIT         same workflow without verify + no-verify JIT artifact
    ASTER_JIT_VERIFY  workflow with verify + verify JIT artifact

Metrics are kept separate: accuracy over ALL requests, accepted-answer
precision, coverage (accepted/all), refusal rate, validity among returned,
invalid returned, deterministic coverage and false-deterministic rate,
model calls (true count incl. refused rows' inference call), p50/p95 latency,
and total compilation cost (collection + optimize wall time and calls).

This script deliberately does not combine these numbers with the dataset600
template-mixed run or the 60-task returns-triage benchmark.
"""

import json
import math
import os
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ACCEPTABLE_ACCURACY_LOSS = 0.05
RISK_TARGET = 0.05
USEFUL_COVERAGE_MIN = 0.10

ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("ASTER_BIN", str(ROOT / "target" / "release" / "aster.exe"))
OLLAMA = os.environ.get("ASTER_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("ASTER_MODEL", "qwen2.5-0.5b-instruct")
RUN_DIR = Path(tempfile.mkdtemp(prefix="aster-tpldisjoint-"))
TRACE_DIR = RUN_DIR / "traces"
ART_DIR = RUN_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("ASTER_BENCH_PORT", "8795"))

_DATASET = Path(os.environ.get("ASTER_DATASET", str(ROOT / "fixtures" / "dataset1740.jsonl")))
if not _DATASET.is_absolute():
    _DATASET = ROOT / _DATASET
DATA = [
    json.loads(line)
    for line in _DATASET.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
for _i, _row in enumerate(DATA):
    _row.setdefault("id", f"t{_i:04d}")
TRAIN = [r for r in DATA if r["split"] == "train"]
VAL = [r for r in DATA if r["split"] == "val"]
CALIB = [r for r in DATA if r["split"] == "calibration"]
TEST = [r for r in DATA if r["split"] == "test"]
VAL_GATE = VAL[:20]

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
    "ASTER_JIT_RISK_TARGET": str(RISK_TARGET),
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


def cp_upper(errors, n, conf=0.95):
    """One-sided Clopper-Pearson upper bound via bisection on the binomial CDF."""
    if n == 0:
        return None
    alpha = 1.0 - conf
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * mid**i * (1 - mid) ** (n - i) for i in range(errors + 1))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return hi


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
    t0 = time.time()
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
    wall_ms = (time.time() - t0) * 1000.0
    return {"ok": ok, "requests": len(TRAIN), "wall_ms": wall_ms}


def compile_artifacts():
    val20 = RUN_DIR / "val20_gate.jsonl"
    val20.write_text(
        "\n".join(
            json.dumps({"input": {"email": r["email"]}, "expected": {"category": r["label"]}})
            for r in VAL_GATE
        )
        + "\n",
        encoding="utf-8",
    )
    calib = RUN_DIR / "calibration1000.jsonl"
    calib.write_text(
        "\n".join(json.dumps({"email": r["email"], "label": r["label"]}) for r in CALIB) + "\n",
        encoding="utf-8",
    )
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
        wall_ms = (time.time() - t0) * 1000.0
        print(f"optimize {name}: rc={p.returncode} {wall_ms/1000:.1f}s", flush=True)
        print(p.stdout[-1600:], flush=True)
        if p.returncode != 0:
            print(p.stderr[-800:], flush=True)
        entry = {"path": str(out), "wall_ms": wall_ms, "rc": p.returncode, "learned": False}
        if out.exists():
            art = json.loads(out.read_text(encoding="utf-8"))
            nodes = art.get("graph", {}).get("nodes", [])
            kinds = [n.get("kind") for n in nodes]
            rules = next((n.get("learned_rules") for n in nodes if n.get("learned_rules")), None)
            entry.update({
                "graph_kinds": kinds,
                "graph_node_count": len(nodes),
                "learned": bool(rules),
                "rules": (
                    {
                        k: (rules or {}).get(k)
                        for k in [
                            "trained_on", "certified", "tau",
                            "certified_error_upper_bound", "certified_coverage",
                            "calibration_dataset_id", "calibration_size",
                            "confidence_level", "risk_target", "rule_version",
                            "calib_accepted", "calib_errors", "ucb95",
                            "threshold_attempts", "validation_accepted",
                            "validation_errors", "validation_coverage",
                        ]
                    }
                    if rules
                    else None
                ),
                "validation_report": art.get("validation"),
            })
        artifacts[name] = entry
    return artifacts


def true_model_calls(r):
    if isinstance(r.get("model_calls"), int):
        return r["model_calls"]
    # Daemon error rows omit model_calls. A verify refusal happens AFTER its
    # inference call (1 call); other errors are counted conservatively as 0
    # here and flagged via missing_usage_rows in the summary.
    err = r.get("error") or ""
    return 1 if "verify failed" in err else 0


def summarize(rows, arm):
    rs = [r for r in rows if r["arm"] == arm]
    n = len(rs)
    times = [r["ms"] for r in rs]
    returned_rows = [r for r in rs if r["ok"]]
    valid_rows = [r for r in returned_rows if schema_valid(r["value"])]
    correct = sum(1 for r in valid_rows if r["value"].get("category") == r["label"])
    det = [r for r in rs if r["ok"] and r.get("model_calls") == 0]
    det_valid = [r for r in det if schema_valid(r["value"])]
    det_correct = sum(1 for r in det_valid if r["value"].get("category") == r["label"])
    det_errors = len(det) - det_correct
    subtype = {}
    for r in rs:
        st = r["subtype"]
        bucket = subtype.setdefault(st, {"n": 0, "correct": 0, "deterministic": 0, "deterministic_errors": 0})
        bucket["n"] += 1
        bucket["correct"] += 1 if r["correct"] else 0
        if r["ok"] and r.get("model_calls") == 0:
            bucket["deterministic"] += 1
            if not r["correct"]:
                bucket["deterministic_errors"] += 1
    for bucket in subtype.values():
        bucket["accuracy_pct"] = round(100.0 * bucket["correct"] / bucket["n"], 1) if bucket["n"] else None
        bucket["deterministic_coverage_pct"] = (
            round(100.0 * bucket["deterministic"] / bucket["n"], 1) if bucket["n"] else None
        )
    return {
        "n": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 1) if n else None,
        "returned": len(returned_rows),
        "valid_returned": len(valid_rows),
        "validity_pct_of_returned": round(100.0 * len(valid_rows) / len(returned_rows), 1) if returned_rows else None,
        "validity_pct_of_all": round(100.0 * len(valid_rows) / n, 1) if n else None,
        "invalid_returned": len(returned_rows) - len(valid_rows),
        "accepted_precision_pct": round(100.0 * correct / len(valid_rows), 1) if valid_rows else None,
        "coverage_pct": round(100.0 * len(valid_rows) / n, 1) if n else None,
        "refused": n - len(returned_rows),
        "refusal_rate_pct": round(100.0 * (n - len(returned_rows)) / n, 1) if n else None,
        "deterministic": len(det),
        "deterministic_coverage_pct": round(100.0 * len(det) / n, 1) if n else None,
        "deterministic_correct": det_correct,
        "deterministic_errors": det_errors,
        "false_deterministic_rate_pct": round(100.0 * det_errors / len(det), 1) if det else None,
        "false_deterministic_cp95_upper_pct": (
            round(100.0 * cp_upper(det_errors, len(det)), 2) if det else None
        ),
        "mean_ms": round(statistics.mean(times), 1) if times else None,
        "median_ms": round(statistics.median(times), 1) if times else None,
        "p50_ms": round(statistics.median(times), 1) if times else None,
        "p95_ms": round(sorted(times)[max(0, int(0.95 * len(times)) - 1)], 1) if times else None,
        "model_calls_true": sum(true_model_calls(r) for r in rs),
        "model_calls_reported_sum": sum(r["model_calls"] or 0 for r in rs),
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rs),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in rs),
        "missing_usage_rows": sum(1 for r in rs if r.get("prompt_tokens") is None),
        "by_subtype": subtype,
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
        k = min(only_a, only_b)
        tail = sum(math.comb(m, i) for i in range(k + 1)) / (2**m)
        p_two = min(1.0, 2 * tail)
        p_one = sum(math.comb(m, i) for i in range(only_a, m + 1)) / (2**m)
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
    print(f"PRE-SET margin={ACCEPTABLE_ACCURACY_LOSS} risk={RISK_TARGET} useful_coverage>={USEFUL_COVERAGE_MIN}", flush=True)
    assert wait_ollama(), "Ollama is not reachable"
    print(f"run dir: {RUN_DIR}", flush=True)
    print(f"train={len(TRAIN)} val={len(VAL)} calib={len(CALIB)} test={len(TEST)}", flush=True)
    collection = collect_traces()
    print(f"trace collection: {collection['ok']}/{collection['requests']} ok wall={collection['wall_ms']/1000:.1f}s", flush=True)
    artifacts = compile_artifacts()
    print("artifacts:", json.dumps(artifacts, indent=2)[:4000], flush=True)
    if not artifacts.get("noverify", {}).get("learned") or not artifacts.get("verify", {}).get("learned"):
        print("WARNING: one or both artifacts have no learned rules; JIT deterministic coverage will be zero", flush=True)

    total_compile_ms = collection["wall_ms"] + sum(a.get("wall_ms", 0.0) for a in artifacts.values())
    compilation = {
        "collection_requests": collection["requests"],
        "collection_successful": collection["ok"],
        "collection_wall_ms": round(collection["wall_ms"], 1),
        "optimize_wall_ms": {k: round(v.get("wall_ms", 0.0), 1) for k, v in artifacts.items()},
        "total_wall_ms": round(total_compile_ms, 1),
        "note": "collection_requests counts one workflow run per train row; optimize wall includes the 20-row holdout gate provider executions. Never report collection as 0.",
    }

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
        out.update({
            "arm": arm,
            "id": row["id"],
            "label": row["label"],
            "subtype": row.get("subtype", "regular"),
            "family_id": row.get("family_id"),
            "email": row["email"],
        })
        out["schema_valid"] = bool(out["ok"] and schema_valid(out["value"]))
        out["correct"] = bool(out["schema_valid"] and out["value"].get("category") == row["label"])
        out["deterministic"] = bool(out["ok"] and out.get("model_calls") == 0)
        return out

    for arm in arms:
        execute(arm, TEST[0])  # warmup, excluded from measurements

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
    off = summary["ASTER_VERIFIED"]["accuracy_pct"] or 0.0
    on = summary["ASTER_JIT_VERIFY"]["accuracy_pct"] or 0.0
    margin_pass = (off - on) <= ACCEPTABLE_ACCURACY_LOSS * 100
    jitv = summary["ASTER_JIT_VERIFY"]
    det_cov = (jitv["deterministic_coverage_pct"] or 0.0) / 100.0
    coverage_pass = det_cov >= USEFUL_COVERAGE_MIN
    false_rate = jitv["false_deterministic_rate_pct"]
    risk_pass = false_rate is not None and false_rate <= RISK_TARGET * 100
    # Economics in calls: deterministic rows avoid 1 inference call each.
    calls_saved_per_request = jitv["deterministic"] / jitv["n"] if jitv["n"] else 0.0
    break_even = (
        round(collection["requests"] / calls_saved_per_request, 1)
        if calls_saved_per_request > 0
        else None
    )
    out_doc = {
        "scenario": "dataset1740 template-disjoint ticket classification (train/val/calibration/test share no template or framing)",
        "preset": {
            "acceptable_accuracy_loss": ACCEPTABLE_ACCURACY_LOSS,
            "risk_target": RISK_TARGET,
            "useful_coverage_min": USEFUL_COVERAGE_MIN,
        },
        "model": MODEL,
        "backend": OLLAMA,
        "n_train": len(TRAIN),
        "n_val": len(VAL),
        "n_calibration": len(CALIB),
        "n_test": len(TEST),
        "compilation": compilation,
        "artifacts": artifacts,
        "arms": summary,
        "mcnemar_correct": {
            "ASTER_JIT_VERIFY_vs_ASTER_VERIFIED": mcnemar(rows, "ASTER_JIT_VERIFY", "ASTER_VERIFIED", "correct"),
            "ASTER_JIT_vs_ASTER_VERIFIED": mcnemar(rows, "ASTER_JIT", "ASTER_VERIFIED", "correct"),
            "ASTER_JIT_VERIFY_vs_RAW_GRAMMAR": mcnemar(rows, "ASTER_JIT_VERIFY", "RAW_GRAMMAR", "correct"),
        },
        "economics_calls": {
            "calls_saved_per_request_jit_verify": calls_saved_per_request,
            "collection_requests": collection["requests"],
            "break_even_requests_collection_only": break_even,
            "note": "break-even counts collection workflow runs only; optimize wall time is reported separately in compilation.total_wall_ms and is not converted to calls.",
        },
        "verdicts": {
            "accuracy_margin": ("PASS" if margin_pass else "FAIL")
            + f": JIT+verify {on}% vs verified {off}% (loss {round(off-on,1)}pts vs preset {ACCEPTABLE_ACCURACY_LOSS*100:.0f}pts)",
            "useful_coverage": ("PASS" if coverage_pass else "FAIL")
            + f": deterministic coverage {jitv['deterministic_coverage_pct']}% ({jitv['deterministic']}/{jitv['n']}) vs min {USEFUL_COVERAGE_MIN*100:.0f}%",
            "false_deterministic_on_test": ("PASS" if risk_pass else "FAIL")
            + f": observed {false_rate}% ({jitv['deterministic_errors']}/{jitv['deterministic']}), test CP95 upper {jitv['false_deterministic_cp95_upper_pct']}%",
            "overall_success_requires_all_three": bool(margin_pass and coverage_pass and risk_pass),
        },
        "rows": rows,
    }
    path = Path(os.environ.get("ASTER_BENCH_OUT", str(ROOT / "fixtures" / "template_disjoint_bench_results.json")))
    if not path.is_absolute():
        path = ROOT / path
    path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out_doc.items() if k != "rows"}, indent=2), flush=True)
    print(f"\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
