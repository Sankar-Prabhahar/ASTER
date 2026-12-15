"""Serious JIT benchmark v2. PRE-SET ACCEPTABLE ACCURACY-LOSS MARGIN (declared BEFORE any results):
    ACCEPTABLE_ACCURACY_LOSS = 0.05  (5 percentage points, JIT-on vs JIT-off, on TEST)
Risk target for certification: 5% one-sided 95% Clopper-Pearson upper bound (ASTER_JIT_RISK_TARGET default).

Protocol:
- dataset1800 TEMPLATE-disjoint: train(300) traces ONLY, val(200) threshold tuning (--eval),
  calibration(1000) risk certification (--calibration), test(243) measured exactly once.
  The optimize margin gate uses VAL only; test never influences acceptance.
- Arms on TEST (llama-server, identical ASTER prompt bytes, arm order rotated per example):
  RAW_PLAIN / RAW_GRAMMAR / ASTER_JIT_OFF / ASTER_JIT_ON (certified trace-compiled artifact).
- Metrics: accuracy, validity, deterministic coverage, false-deterministic rate, p50/p95,
  model calls, tokens, exact paired McNemar (JIT-on vs JIT-off; grammar vs ASTER-off),
  economics: learning/compile cost, per-request saving, break-even N, net benefit table.
"""
import json, os, statistics, subprocess, tempfile, time, urllib.request
from pathlib import Path

ACCEPTABLE_ACCURACY_LOSS = 0.05  # <-- PRE-SET before running. Do not edit after seeing results.

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "aster.exe")
LLAMA = "http://127.0.0.1:8080"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset1800.jsonl").read_text().strip().split("\n")]
TRAIN = [r for r in DATA if r["split"] == "train"]
VAL = [r for r in DATA if r["split"] == "val"]
CALIB = [r for r in DATA if r["split"] == "calibration"]
TEST = [r for r in DATA if r["split"] == "test"]
INSTRUCTION = ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
               "technical (crashes, errors, bugs), account (login, password, access), or general (anything else).")
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SCHEMA_COMPACT_SORTED = json.dumps(SCHEMA, sort_keys=True, separators=(",", ":"))
ASTER_SYSTEM = f"{INSTRUCTION}\nJSON schema: {SCHEMA_COMPACT_SORTED}\nRespond with ONLY the JSON object."
ENUMS = {"billing", "technical", "account", "general"}
ENV_LLAMA = {"ASTER_USE_REAL_PROVIDER": "1", "ASTER_BASE_URL": LLAMA, "ASTER_MODEL": "qwen2.5-0.5b-instruct"}

def schema_valid(v):
    if not isinstance(v, dict) or set(v.keys()) != {"category", "priority", "summary"}: return False
    if v["category"] not in ENUMS: return False
    if not isinstance(v["priority"], int) or not (1 <= v["priority"] <= 5): return False
    if not isinstance(v["summary"], str) or not v["summary"].strip(): return False
    return True

def extract(content):
    try: return json.loads(content)
    except Exception:
        try: return json.loads(content[content.index("{"):content.rindex("}") + 1])
        except Exception: return None

def wait(base):
    for _ in range(60):
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(2)
    return False

def raw_call(text, grammar):
    body = {"model": "qwen2.5-0.5b-instruct", "temperature": 0.0, "max_tokens": 512, "repeat_penalty": 1.1,
            "messages": [{"role": "system", "content": ASTER_SYSTEM}, {"role": "user", "content": text.strip()}]}
    if grammar:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}
    req = urllib.request.Request(LLAMA + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read().decode())
        u = resp.get("usage") or {}
        return extract(resp["choices"][0]["message"]["content"]), (time.time()-t0)*1000, None, 1, u.get("prompt_tokens"), u.get("completion_tokens")
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0, None, None

def aster_call(text, specialized=False):
    inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": text}))
    args = [BIN, "run", "examples/ticket.ast", "--input", str(inp)]
    if specialized:
        args += ["--specialized", str(ROOT / ".aster" / "optimized" / "classify_ticket.json")]
    t0 = time.time()
    try:
        p = subprocess.run(args, capture_output=True, text=True, env={**os.environ, **ENV_LLAMA}, timeout=600, cwd=str(ROOT))
    except Exception as e:
        return None, (time.time()-t0)*1000, str(e)[:100], 0, None, None, None, None
    dt = (time.time()-t0)*1000
    rid = None
    if "run " in p.stdout:
        try: rid = p.stdout.split("run ")[-1].split()[0]
        except Exception: pass
    if p.returncode != 0:
        return None, dt, (p.stderr or "")[:100], 0, None, None, rid, None
    txt = p.stdout.split("--- run")[0]
    try:
        v = json.loads(txt[txt.index("{"):].strip())
    except Exception:
        return None, dt, "unparseable", 0, None, None, rid, None
    import re
    m = re.search(r"model_calls=(\d+)", p.stdout)
    return v, dt, None, int(m.group(1)) if m else 1, None, None, rid, None

def trace_info(rid):
    if not rid: return {}
    out = subprocess.run([BIN, "trace", "show", rid], capture_output=True, text=True, cwd=str(ROOT)).stdout
    try:
        t = json.loads(out[out.index("{"):])
    except Exception:
        return {}
    info = {"pt": sum(n.get("prompt_tokens") or 0 for n in t["nodes"]), "ct": sum(n.get("completion_tokens") or 0 for n in t["nodes"])}
    for n in t["nodes"]:
        if n["kind"] == "LearnedInfer":
            info["learned_status"] = n.get("cache_status")
    return info

def mcnemar_exact(a_correct, b_correct):
    import math
    both = sum(1 for x, y in zip(a_correct, b_correct) if x and y)
    only_a = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    only_b = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    neither = sum(1 for x, y in zip(a_correct, b_correct) if not x and not y)
    n = only_a + only_b
    if n == 0:
        return {"both_correct": both, "only_first": only_a, "only_second": only_b, "both_incorrect": neither, "exact_p_two_sided": 1.0}
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return {"both_correct": both, "only_first": only_a, "only_second": only_b, "both_incorrect": neither,
            "exact_p_two_sided": round(min(1.0, 2 * tail), 4)}

def main():
    print(f"PRE-SET ACCEPTABLE ACCURACY LOSS (JIT-on vs JIT-off): {ACCEPTABLE_ACCURACY_LOSS:.2f} — declared before any results", flush=True)
    print(f"PRE-SET RISK TARGET (certification): 0.05 one-sided 95% Clopper-Pearson UCB", flush=True)
    assert wait(LLAMA), "llama down"
    t_phase0 = time.time()
    ok = 0
    reuse = os.environ.get("BENCH_TRAIN_DIR")
    train_workdir = Path(reuse) if reuse else Path(tempfile.mkdtemp(prefix="aster-bench2-"))
    print(f"isolated trace dir: {train_workdir}", flush=True)
    for i, r in enumerate([] if reuse else TRAIN):
        inp = Path(tempfile.mktemp(suffix=".json")); inp.write_text(json.dumps({"email": r["email"]}))
        p = subprocess.run([BIN, "run", str(ROOT / "examples" / "ticket.ast"), "--input", str(inp)], capture_output=True, text=True,
                           env={**os.environ, **ENV_LLAMA, "ASTER_RECORD_CONTENT": "1"}, timeout=600, cwd=str(train_workdir))
        ok += (p.returncode == 0)
        if (i+1) % 50 == 0: print(f"train traces {i+1}/{len(TRAIN)} ok={ok}", flush=True)
    collect_ms = (time.time()-t_phase0)*1000
    collection_reused = bool(reuse)
    if collection_reused:
        # Reused traces: the real collection time was paid in an earlier run.
        # Use BENCH_COLLECT_MS to restore it; never pretend collection was free.
        override = os.environ.get("BENCH_COLLECT_MS")
        collect_ms = float(override) if override else None
    bench_traces = str(train_workdir / ".aster" / "traces")
    val_path = ROOT / "fixtures" / "val200_eval.jsonl"
    val_path.write_text("\n".join(json.dumps({"input": {"email": r["email"]}, "expected": {"category": r["label"]}}) for r in VAL) + "\n")
    calib_path = ROOT / "fixtures" / "calibration1000.jsonl"
    calib_path.write_text("\n".join(json.dumps({"email": r["email"], "label": r["label"]}) for r in CALIB) + "\n")
    t0 = time.time()
    p = subprocess.run([BIN, "optimize", "examples/ticket.ast", "--traces", bench_traces, "--eval", str(val_path), "--calibration", str(calib_path)],
                       capture_output=True, text=True, env={**os.environ, **ENV_LLAMA}, timeout=1800, cwd=str(ROOT))
    opt_ms = (time.time()-t0)*1000
    print("optimize rc=", p.returncode, "ms=", round(opt_ms), flush=True)
    print(p.stdout[-2000:], flush=True)
    art = ROOT / ".aster" / "optimized" / "classify_ticket.json"
    art_doc = json.loads(art.read_text()) if art.exists() else {}
    kinds = [n["kind"] for n in art_doc.get("graph", {}).get("nodes", [])]
    rules = None
    for n in art_doc.get("graph", {}).get("nodes", []):
        if n.get("learned_rules"): rules = n["learned_rules"]
    print("artifact kinds:", kinds, "certified:", bool(rules and rules.get("certified")), flush=True)

    arms = {
        "RAW_PLAIN": lambda t: raw_call(t, False) + (None, None),
        "RAW_GRAMMAR": lambda t: raw_call(t, True) + (None, None),
        "ASTER_JIT_OFF": lambda t: aster_call(t, False),
        "ASTER_JIT_ON": lambda t: aster_call(t, True),
    }
    names = list(arms.keys())
    rows = {a: [] for a in names}
    for i, row in enumerate(TEST):
        order = names[i % 4:] + names[: i % 4]
        for arm in order:
            out = arms[arm](row["email"])
            v, dt, err, mc, pt, ct = out[0], out[1], out[2], out[3], out[4], out[5]
            ti = trace_info(out[6]) if len(out) > 6 and out[6] else {}
            if ti.get("pt") is not None and pt is None:
                pt, ct = ti.get("pt"), ti.get("ct")
            rows[arm].append({"ms": dt, "v": v, "valid": schema_valid(v) if v else False,
                              "correct": bool(v) and v.get("category") == row["label"], "err": err, "mc": mc,
                              "pt": pt or 0, "ct": ct or 0, "learned_status": ti.get("learned_status")})
        if (i+1) % 25 == 0:
            print(f"[{i+1}/{len(TEST)}] " + " ".join(f"{a}:c={sum(r['correct'] for r in rows[a])}" for a in names), flush=True)

    def summ(a):
        rs = rows[a]; times = [r["ms"] for r in rs]
        learned = [r for r in rs if r.get("learned_status") == "learned"]
        return {"n": len(rs), "valid": sum(r["valid"] for r in rs), "correct": sum(r["correct"] for r in rs),
                "correct_pct": round(100*sum(r["correct"] for r in rs)/len(rs), 1),
                "errors": sum(1 for r in rs if r["err"]), "model_calls": sum(r["mc"] for r in rs),
                "prompt_tokens": sum(r["pt"] for r in rs), "completion_tokens": sum(r["ct"] for r in rs),
                "avg_ms": round(statistics.mean(times)), "median_ms": round(statistics.median(times)),
                "p95_ms": round(sorted(times)[max(0, int(0.95*len(times))-1)]),
                "deterministic_coverage": len(learned),
                "false_deterministic": sum(1 for r in learned if not r["correct"])}
    out = {"preset_margin": ACCEPTABLE_ACCURACY_LOSS, "optimize_ms": round(opt_ms),
           "collect_ms": (round(collect_ms) if collect_ms is not None else None),
           "collection_reused": collection_reused,
           "graph_kinds": kinds, "certified_rules": bool(rules and rules.get("certified")),
           "rules_summary": ({k: rules.get(k) for k in ["trained_on", "tau", "ucb95", "calib_accepted", "calib_errors", "risk_target"]} if rules else None),
           "arms": {a: summ(a) for a in names}}
    off = out["arms"]["ASTER_JIT_OFF"]; on = out["arms"]["ASTER_JIT_ON"]
    verdict = "PASS" if (off["correct_pct"] - on["correct_pct"]) <= ACCEPTABLE_ACCURACY_LOSS*100 else "FAIL"
    out["verdict_vs_preset_margin"] = f"{verdict}: JIT-on {on['correct_pct']}% vs JIT-off {off['correct_pct']}% (loss {round(off['correct_pct']-on['correct_pct'],1)}pts vs preset {ACCEPTABLE_ACCURACY_LOSS*100:.0f}pts)"
    out["mcnemar_jit_on_vs_off"] = mcnemar_exact([r["correct"] for r in rows["ASTER_JIT_ON"]], [r["correct"] for r in rows["ASTER_JIT_OFF"]])
    out["mcnemar_grammar_vs_aster_off"] = mcnemar_exact([r["correct"] for r in rows["RAW_GRAMMAR"]], [r["correct"] for r in rows["ASTER_JIT_OFF"]])
    # Economics: NetBenefit(N) = N * per-request saving - learning cost (collect + optimize).
    # Report the conservative median-latency saving and the measured mean-latency saving;
    # tokens avoided use the directly measured total token delta, not a coverage estimate.
    saving_median_ms = off["median_ms"] - on["median_ms"]
    saving_mean_ms = off["avg_ms"] - on["avg_ms"]
    tokens_avoided_per_1000 = round(
        1000 * ((off["prompt_tokens"] + off["completion_tokens"]) - (on["prompt_tokens"] + on["completion_tokens"])) / max(1, on["n"]), 1)
    econ = {
        "per_request_saving_median_ms": saving_median_ms,
        "per_request_saving_mean_ms": round(saving_mean_ms, 1),
        "tokens_avoided_per_1000_requests_measured": tokens_avoided_per_1000,
    }
    if collect_ms is not None:
        learning_ms = collect_ms + opt_ms
        econ.update({
            "learning_cost_ms": round(learning_ms),
            "break_even_requests_median_ms": (round(learning_ms / saving_median_ms, 1) if saving_median_ms > 0 else None),
            "break_even_requests_mean_ms": (round(learning_ms / saving_mean_ms, 1) if saving_mean_ms > 0 else None),
            "net_benefit_ms_by_N": {str(N): round(N * saving_median_ms - learning_ms) for N in [10, 50, 100, 500, 1000, 5000, 10000]},
        })
    else:
        econ["note"] = "collection traces reused without BENCH_COLLECT_MS; full-collection break-even not computed (collect_ms is NOT 0)"
    out["economics"] = econ
    (ROOT / "fixtures" / "serious_bench2_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
