"""Offline prompt optimization (DSPy-style, minimal): try instruction variants on TRAIN split,
select best, confirm once on untouched HOLDOUT. Raw Ollama /v1 + grammar (variant C style)."""
import json, statistics, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:11434"
DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().strip().split("\n")]
TRAIN = [r for r in DATA if r["split"] == "train"]
HOLDOUT = [r for r in DATA if r["split"] == "holdout"]
SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "summary": {"type": "string", "minLength": 1}},
    "required": ["category", "priority", "summary"], "additionalProperties": False}
SCHEMA_TXT = json.dumps(SCHEMA)

VARIANTS = {
    "V0_short": "Classify this email.",
    "V1_enriched": ("Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
                    "technical (crashes, errors, bugs), account (login, password, access), or general (anything else)."),
    "V2_fewshot": ("Classify this support email into exactly one category: billing, technical, account, or general.\n"
                   "Examples:\n"
                   "- \"charged twice on my card\" -> billing\n"
                   "- \"app crashes with error 500\" -> technical\n"
                   "- \"cannot login, forgot password\" -> account\n"
                   "- \"do you ship internationally?\" -> general\n"
                   "- \"refund my duplicate payment\" -> billing\n"
                   "- \"password reset link never arrived\" -> account"),
    "V3_hints": ("Classify this support email.billing = money: charges, invoices, payments, refunds, billing errors. "
                 "technical = software faults: crashes, errors, bugs, freezes. "
                 "account = access identity: login, password, locked account, verification. "
                 "general = everything else: questions, feedback, compliments."),
    "V4_revorder": ("Classify this support email into exactly one category: general (anything else), account (login, password, access), "
                    "technical (crashes, errors, bugs), or billing (charges, invoices, payments, refunds)."),
}

def keys_instruction(instr):
    return f"{instr}\nJSON schema: {SCHEMA_TXT}\nRespond with ONLY the JSON object."

def call(instr, text):
    system = keys_instruction(instr) if not instr.startswith("Classify this support email into exactly one category: billing (charges") else instr + f"\nJSON schema: {SCHEMA_TXT}\nRespond with ONLY the JSON object."
    body = {"model": "qwen-aster", "temperature": 0.0, "max_tokens": 256,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "Ticket", "schema": SCHEMA}}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        c = resp["choices"][0]["message"]["content"]
        v = json.loads(c)
        return v.get("category"), (time.time() - t0) * 1000
    except Exception:
        return None, (time.time() - t0) * 1000

def evaluate(instr, rows, label):
    correct = valid = 0; times = []
    for r in rows:
        cat, dt = call(instr, r["email"])
        times.append(dt)
        if cat in ("billing", "technical", "account", "general"): valid += 1
        if cat == r["label"]: correct += 1
    print(f"{label}: n={len(rows)} correct={correct} ({100*correct/len(rows):.1f}%) valid={valid} avg={statistics.mean(times):.0f}ms", flush=True)
    return {"n": len(rows), "correct": correct, "pct": round(100*correct/len(rows), 1), "avg_ms": round(statistics.mean(times))}

def main():
    results = {}
    for name, instr in VARIANTS.items():
        results[name] = evaluate(instr, TRAIN, f"train {name}")
    best = max(results, key=lambda k: results[k]["correct"])
    print(f"BEST on train: {best} {results[best]}", flush=True)
    hold = {best: evaluate(VARIANTS[best], HOLDOUT, f"holdout {best} (selected)"),
            "V1_enriched": evaluate(VARIANTS["V1_enriched"], HOLDOUT, "holdout V1_enriched (baseline)")}
    out = {"train": results, "selected": best, "holdout": hold}
    (ROOT / "fixtures" / "prompt_opt_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
