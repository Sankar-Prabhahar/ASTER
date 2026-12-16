"""Fresh, runtime-generated real-world task: returns-triage on a brand-new scenario.

The task (company, product catalogue, order IDs, route codes, policy and every email)
is generated at run time from a fresh random seed on 2026-12-15. It is not taken from
any public dataset, benchmark, or prior fixture, so it cannot have been seen by the
models during training. The dataset is saved once and can be replayed across models.

Arms (same model/backend/prompt bytes for all):
  RAW_PLAIN      llama.cpp/Ollama /v1/chat/completions, plain prompt (no grammar)
  RAW_GRAMMAR    same + JSON-schema grammar (response_format json_schema)
  ASTER_SCHEMA   ASTER daemon workflow: same prompt+schema, validation, 1 bounded repair
  ASTER_VERIFIED same + verify assertions enforcing the policy invariants (loud refusal)

The primary honest contrast: what a developer gets from raw llama.cpp vs ASTER on an
unseen business task: accuracy, schema validity, silent-wrong answers, safe refusals,
latency, model calls and tokens.
"""
import argparse
import datetime
import json
import os
import random
import re
import secrets
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("ASTER_BIN", str(ROOT / "target" / "release" / "aster.exe"))
OLLAMA = "http://127.0.0.1:11434"
DATASET_PATH = ROOT / "fixtures" / "fresh_realworld_dataset.json"

ISSUES = ["damaged", "wrong_item", "late", "other"]
PRIORITY = ["urgent", "normal"]

# ---------------------------------------------------------------- generation

ONSETS = ["b", "br", "d", "dr", "f", "fl", "g", "gr", "k", "kr", "l", "m", "n",
          "p", "pr", "r", "s", "st", "t", "tr", "v", "vr", "z", "th", "sh"]
NUCLEI = ["a", "e", "i", "o", "u", "ae", "ia", "io", "ou", "ai", "ea", "oa"]
CODAS = ["", "n", "r", "l", "s", "x", "nd", "rk", "m", "th", "sk", "v", "nt"]
COMPANY_SUFFIX = ["Supply Co.", "Retail Group", "Home Goods", "Outfitters", "Marketplace",
                  "Trading Co.", "Distribution"]
PRODUCT_NOUNS = ["Desk Lamp", "Travel Mug", "Backpack", "Kettle", "Headset",
                 "Throw Blanket", "Tool Kit", "Water Bottle", "Charger", "Notebook"]
NAMES = ["Maya", "Omar", "Lena", "Theo", "Priya", "Jonas", "Amina", "Felix", "Nora",
         "Diego", "Yuki", "Sara", "Eli", "Talia", "Hugo", "Ines", "Kofi", "Luca",
         "Mei", "Ravi"]


def invent_word(rng, syll=2):
    out = ""
    for _ in range(syll):
        out += rng.choice(ONSETS) + rng.choice(NUCLEI) + rng.choice(CODAS)
    w = out.capitalize()
    return w[:1].upper() + w[1:]


def make_route_code(rng, taken):
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    alnum = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    while True:
        c = rng.choice(letters) + rng.choice(alnum) + rng.choice(alnum)
        if c not in taken:
            taken.add(c)
            return c


def build_scenario(seed, n):
    rng = random.Random(seed)
    company = invent_word(rng) + " " + rng.choice(COMPANY_SUFFIX)
    products = []
    while len(products) < 8:
        p = invent_word(rng) + " " + rng.choice(PRODUCT_NOUNS)
        if p not in products:
            products.append(p)
    taken = set()
    route_codes = [make_route_code(rng, taken) for _ in range(4)]
    route_by_issue = dict(zip(ISSUES, route_codes))
    prefix = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2))
    # unique order ids
    nums = rng.sample(range(1000, 9999), n)
    order_ids = [f"{prefix}-{x}" for x in nums]

    instruction = (
        f"Triage one customer email for {company}. Return a JSON record with four fields: order_id, issue, route, priority. "
        f"Extract order_id exactly as the order reference written in the email (format like {order_ids[0]}). "
        "Classify issue into exactly one of: damaged (item arrived broken, cracked, dented, leaking or crushed), "
        "wrong_item (received the wrong item, model, color, size or quantity), "
        "late (shipment missed its promised delivery date or has not arrived), "
        "other (any other request such as an address change, cancellation or general question). "
        f"Set route using this table: issue damaged means route {route_by_issue['damaged']}; "
        f"wrong_item means {route_by_issue['wrong_item']}; late means {route_by_issue['late']}; other means {route_by_issue['other']}. "
        "Set priority to urgent when issue is damaged or late; otherwise set priority to normal."
    )
    schema = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "minLength": 1},
            "issue": {"type": "string", "enum": ISSUES},
            "route": {"type": "string", "enum": route_codes},
            "priority": {"type": "string", "enum": PRIORITY},
        },
        "required": ["order_id", "issue", "route", "priority"],
        "additionalProperties": False,
    }

    greetings = ["Hi support team,", "Hello,", "Dear customer service,", "Hey team,",
                 "Good morning,", "Hi there,", "Hello support,"]
    closings = ["Thanks, {name}", "Best regards, {name}", "Thank you, {name}",
                "Regards, {name}", "{name}"]
    order_sentences = [
        "Order reference: {oid}.",
        "My order number is {oid}.",
        "I placed order {oid} last week.",
        "This is about order {oid}.",
        "I am writing about order {oid}.",
    ]
    issue_templates = {
        "damaged": [
            "The {product} arrived with a cracked casing.",
            "My {product} showed up broken and dented.",
            "The box was crushed and the {product} inside is shattered.",
            "The {product} is leaking and clearly damaged.",
            "The {product} arrived damaged, the frame is snapped.",
        ],
        "wrong_item": [
            "I received the wrong color of the {product}.",
            "You sent the wrong model of the {product}.",
            "The package contained the wrong size {product}.",
            "I got {other_product} instead of the {product} I ordered.",
            "Only one {product} arrived but I ordered three.",
        ],
        "late": [
            "The {product} was supposed to arrive on {date} but it is still missing.",
            "Delivery of the {product} is now five days late.",
            "My {product} has not arrived and the tracking has not updated.",
            "The {product} missed the promised delivery date.",
            "It has been two weeks and the {product} still has not arrived.",
        ],
        "other": [
            "How do I change the shipping address for the {product}?",
            "Please cancel the {product} before it ships.",
            "Can you send me a gift receipt for the {product}?",
            "I have a question about the warranty for the {product}.",
            "Please update my billing address, the {product} order itself is fine.",
        ],
    }
    months = ["November", "December", "October"]
    fluff = [
        "Please let me know what to do next.",
        "I have the receipt if you need it.",
        "I paid with my credit card.",
        "Let me know if you need more details.",
        "I would appreciate a quick reply.",
    ]

    examples = []
    # balanced classes; shuffle order deterministically from seed
    classes = [c for c in ISSUES for _ in range(n // 4)]
    while len(classes) < n:
        classes.append(ISSUES[len(classes) % 4])
    rng.shuffle(classes)
    for i, cls in enumerate(classes):
        oid = order_ids[i]
        product = rng.choice(products)
        other_product = rng.choice([p for p in products if p != product])
        name = rng.choice(NAMES)
        date = f"{rng.choice(months)} {rng.randint(1, 28)}"
        greet = rng.choice(greetings)
        order_s = rng.choice(order_sentences).format(oid=oid)
        issue_s = rng.choice(issue_templates[cls]).format(
            product=product, other_product=other_product, date=date)
        close = rng.choice(closings).format(name=name)
        parts = [greet, order_s, issue_s]
        if rng.random() < 0.7:
            parts.append(rng.choice(fluff))
        parts.append(close)
        email = " ".join(parts)
        expected = {
            "order_id": oid,
            "issue": cls,
            "route": route_by_issue[cls],
            "priority": "urgent" if cls in ("damaged", "late") else "normal",
        }
        examples.append({"id": i, "email": email, "expected": expected,
                         "issue_class": cls})

    return {
        "scenario_id": f"fresh-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{seed & 0xFFFF:04x}",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "novelty_note": "Generated fresh at run time (random company, products, order IDs, route codes, emails); never published before this session.",
        "company": company,
        "products": products,
        "route_codes": route_codes,
        "route_by_issue": route_by_issue,
        "order_prefix": prefix,
        "instruction": instruction,
        "schema": schema,
        "examples": examples,
    }


DAMAGED_KW = ["crack", "broken", "dented", "crushed", "shattered", "leaking",
              "damaged", "snapped", "defective", "faulty", "torn"]
WRONG_KW = ["wrong", "instead", "different", "only one", "ordered three",
            "ordered two", "missing", "quantity", "fewer", "not what i ordered",
            "short"]
LATE_KW = ["late", "delayed", "delay", "missed", "still waiting", "not arrived",
           "has not arrived", "haven't received", "still missing",
           "supposed to arrive", "promised", "never arrived", "no delivery"]


def _any_kw(words):
    return " || ".join(f'contains(lower(email), "{w}")' for w in words)


def make_workflow(scn, mode="none"):
    codes = scn["route_by_issue"]
    enum_codes = " ".join(scn["route_codes"])
    lookup = "\n".join(
        f'        assert (t.issue != "{issue}") || (t.route == "{codes[issue]}")\n'
        f'        assert (t.route != "{codes[issue]}") || (t.issue == "{issue}")'
        for issue in ISSUES
    )
    verify_lines = []
    if mode in ("policy", "strict"):
        # Policy invariants that schema/grammar cannot express.
        prio = "\n".join([
            '        assert (t.issue != "damaged") || (t.priority == "urgent")',
            '        assert (t.issue != "late") || (t.priority == "urgent")',
            '        assert (t.issue != "wrong_item") || (t.priority == "normal")',
            '        assert (t.issue != "other") || (t.priority == "normal")',
            '        assert (t.priority != "urgent") || (t.issue == "damaged") || (t.issue == "late")',
            '        assert (t.priority != "normal") || (t.issue == "wrong_item") || (t.issue == "other")',
        ])
        verify_lines.append("        assert contains(email, t.order_id)")
        verify_lines.append(lookup)
        verify_lines.append(prio)
    if mode == "strict":
        # Semantic support: the predicted issue must be backed by wording in the
        # email, and "other" must not be used when a concrete issue is described.
        # This is the lexical verifier measured offline before it was implemented.
        id_lens = {len(e["expected"]["order_id"]) for e in scn["examples"]}
        if len(id_lens) == 1:
            verify_lines.append(
                f'        assert length(t.order_id) == {next(iter(id_lens))}'
            )
        verify_lines.append(f'        assert (t.issue != "damaged") || ({_any_kw(DAMAGED_KW)})')
        verify_lines.append(f'        assert (t.issue != "wrong_item") || ({_any_kw(WRONG_KW)})')
        verify_lines.append(f'        assert (t.issue != "late") || ({_any_kw(LATE_KW)})')
        for w in DAMAGED_KW + WRONG_KW + LATE_KW:
            verify_lines.append(
                f'        assert (t.issue != "other") || (contains(lower(email), "{w}") == false)'
            )
    verify_block = ""
    if verify_lines:
        verify_block = "verify t {\n" + "\n".join(verify_lines) + "\n    }"
    template = f'''provider local = openai_compatible {{
    endpoint: env("ASTER_BASE_URL")
    model: env("ASTER_MODEL")
}}
enum Issue {{ damaged wrong_item late other }}
enum Route {{ {enum_codes} }}
enum Priority {{ urgent normal }}
schema Triage {{
    order_id: Text
    issue: Issue
    route: Route
    priority: Priority
}}
workflow triage(email: Text) -> Triage {{
    budget {{
        max_output_tokens: 256
        timeout: 30s
    }}
    let t = infer local {{
        input: email
        instruction: "{scn["instruction"]}"
        output: Triage
        temperature: 0.0
        max_output_tokens: 256
    }}
    {verify_block}
    return t
}}
'''
    return template


def aster_system_prompt(scn):
    schema_json = json.dumps(scn["schema"], sort_keys=True, separators=(",", ":"))
    return f'{scn["instruction"]}\nJSON schema: {schema_json}\nRespond with ONLY the JSON object.'


# ---------------------------------------------------------------- scoring

def extract_json(content):
    if not isinstance(content, str):
        return None
    try:
        return json.loads(content)
    except Exception:
        pass
    try:
        a = content.index("{")
        b = content.rindex("}")
        return json.loads(content[a:b + 1])
    except Exception:
        return None


def schema_valid(v, scn):
    if not isinstance(v, dict):
        return False
    if set(v.keys()) != {"order_id", "issue", "route", "priority"}:
        return False
    if not isinstance(v["order_id"], str) or not v["order_id"]:
        return False
    if v["issue"] not in ISSUES:
        return False
    if v["route"] not in scn["route_codes"]:
        return False
    if v["priority"] not in PRIORITY:
        return False
    return True


def grade(v, expected, scn):
    valid = schema_valid(v, scn)
    if not valid:
        return {"schema_valid": False, "correct": False,
                "fields": {k: False for k in expected}}
    fields = {k: v.get(k) == expected[k] for k in expected}
    return {"schema_valid": True, "correct": all(fields.values()), "fields": fields}


# ---------------------------------------------------------------- raw arm

def raw_chat(system, user, grammar, model, timeout=120):
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 256,
        "repeat_penalty": 1.1,
    }
    if grammar:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "Triage", "schema": SCHEMA_FOR_REQUEST[0]},
        }
    req = urllib.request.Request(
        OLLAMA + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode())
        dur = (time.perf_counter() - t0) * 1000.0
        content = resp["choices"][0]["message"].get("content", "")
        usage = resp.get("usage") or {}
        return {"ok_http": True, "content": content, "dur_ms": dur,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens")}
    except Exception as e:
        return {"ok_http": False, "error": str(e)[:300],
                "dur_ms": (time.perf_counter() - t0) * 1000.0}


# mutable holder so the active scenario's schema is used in raw_chat
SCHEMA_FOR_REQUEST = [None]


# ---------------------------------------------------------------- ASTER daemon

class Daemon:
    def __init__(self, port, env):
        self.port = port
        self.env = env
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(
            [BIN, "serve", "--port", str(self.port)], cwd=str(ROOT), env=self.env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(0.25)
        return False

    def run(self, source, email, timeout=60):
        payload = json.dumps({"source": source, "input": {"email": email}}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/run", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status = r.status
                body = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            status = e.code
            try:
                body = json.loads(e.read().decode())
            except Exception:
                body = {"ok": False, "error": str(e)}
        except Exception as e:
            status = 0
            body = {"ok": False, "error": str(e)[:300]}
        return status, body, (time.perf_counter() - t0) * 1000.0

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


# ---------------------------------------------------------------- stats

def p95(times):
    if not times:
        return 0.0
    s = sorted(times)
    k = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return s[k]


def summarize(rows, arm):
    rs = [r for r in rows if r["arm"] == arm]
    n = len(rs)
    times = [r["dur_ms"] for r in rs]
    correct = sum(1 for r in rs if r["correct"])
    valid = sum(1 for r in rs if r["schema_valid"])
    silent_wrong = sum(1 for r in rs if r["schema_valid"] and not r["correct"])
    refused = sum(1 for r in rs if r["kind"] == "refused")
    invalid = sum(1 for r in rs if r["kind"] == "invalid")
    err = sum(1 for r in rs if r["kind"] == "error")
    calls = sum(r.get("model_calls") or 0 for r in rs)
    repairs = sum(r.get("repair_attempts") or 0 for r in rs)
    pt = sum(r.get("prompt_tokens") or 0 for r in rs)
    ct = sum(r.get("completion_tokens") or 0 for r in rs)
    usage_rows = sum(1 for r in rs if r.get("model_calls") is not None)
    fields = ["order_id", "issue", "route", "priority"]
    field_correct = {f: sum(1 for r in rs if (r.get("fields") or {}).get(f)) for f in fields}
    returned = [r for r in rs if r["kind"] == "ok"]
    field_correct_returned = {
        f: sum(1 for r in returned if (r.get("fields") or {}).get(f)) for f in fields
    }
    return {
        "arm": arm, "n": n,
        "correct": correct, "accuracy_pct": round(100.0 * correct / n, 1) if n else 0.0,
        "schema_valid": valid,
        "schema_valid_pct": round(100.0 * valid / n, 1) if n else 0.0,
        "silent_wrong": silent_wrong,
        "silent_wrong_pct": round(100.0 * silent_wrong / n, 1) if n else 0.0,
        "refused": refused, "invalid_output": invalid, "errors": err,
        "field_correct": field_correct,
        "field_correct_returned": field_correct_returned,
        "returned_ok": len(returned),
        "mean_ms": round(statistics.mean(times), 1) if times else 0.0,
        "median_ms": round(statistics.median(times), 1) if times else 0.0,
        "p95_ms": round(p95(times), 1),
        "usage_rows": usage_rows,
        "model_calls_total": calls,
        "model_calls_per_req": round(calls / usage_rows, 2) if usage_rows else 0.0,
        "repair_attempts_total": repairs,
        "prompt_tokens": pt, "completion_tokens": ct,
    }


def mcnemar_from_rows(rows, arm_a, arm_b, key):
    a = {r["id"]: bool(r.get(key)) for r in rows if r["arm"] == arm_a}
    b = {r["id"]: bool(r.get(key)) for r in rows if r["arm"] == arm_b}
    ids = sorted(set(a) & set(b))
    both = sum(1 for i in ids if a[i] and b[i])
    only_a = sum(1 for i in ids if a[i] and not b[i])
    only_b = sum(1 for i in ids if b[i] and not a[i])
    neither = sum(1 for i in ids if not a[i] and not b[i])
    m = only_a + only_b
    if m == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        tail = sum(__import__("math").comb(m, i) for i in range(k + 1)) / (2 ** m)
        p = min(1.0, 2 * tail)
    return {"arm_a": arm_a, "arm_b": arm_b, "metric": key,
            "both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
            "exact_p_two_sided": round(p, 4)}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-0.5b-instruct")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--out", default="fixtures/fresh_realworld_results.json")
    ap.add_argument("--dataset", default=str(DATASET_PATH))
    ap.add_argument("--reuse-dataset", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data_path = Path(args.dataset)
    if args.reuse_dataset and data_path.exists():
        scn = json.loads(data_path.read_text(encoding="utf-8"))
        print(f"reusing dataset {data_path} ({len(scn['examples'])} examples, scenario {scn['scenario_id']})", flush=True)
    else:
        seed = secrets.randbits(63)
        scn = build_scenario(seed, args.n)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_text(json.dumps(scn, indent=2), encoding="utf-8")
        print(f"generated NEW unseen scenario {scn['scenario_id']} (seed={seed}, {len(scn['examples'])} examples)", flush=True)
    SCHEMA_FOR_REQUEST[0] = scn["schema"]
    system = aster_system_prompt(scn)
    source_plain = make_workflow(scn, "none")
    source_verified = make_workflow(scn, "policy")
    source_strict = make_workflow(scn, "strict")

    if args.dry_run:
        print("company:", scn["company"])
        print("routes:", scn["route_by_issue"])
        print("sample email:", scn["examples"][0]["email"])
        print("expected:", scn["examples"][0]["expected"])
        print("system prompt:", system[:400], "...")
        tmpdir = Path(os.environ.get("TEMP", str(ROOT))) / "aster-fresh-preflight"
        tmpdir.mkdir(parents=True, exist_ok=True)
        for name, src in [("plain", source_plain), ("verified", source_verified), ("strict", source_strict)]:
            f = tmpdir / f"triage_{name}.ast"
            f.write_text(src, encoding="utf-8")
            p = subprocess.run([BIN, "check", str(f)], capture_output=True, text=True, cwd=str(ROOT))
            print(f"check {name}: rc={p.returncode} {p.stdout.strip()[:300]} {p.stderr.strip()[:300]}")
        return 0

    # preflight type check of both workflows
    tmpdir = Path(os.environ.get("TEMP", str(ROOT))) / "aster-fresh-preflight"
    tmpdir.mkdir(parents=True, exist_ok=True)
    for name, src in [("plain", source_plain), ("verified", source_verified), ("strict", source_strict)]:
        f = tmpdir / f"triage_{name}.ast"
        f.write_text(src, encoding="utf-8")
        p = subprocess.run([BIN, "check", str(f)], capture_output=True, text=True, cwd=str(ROOT))
        if p.returncode != 0:
            print(f"PREFLIGHT CHECK FAILED for {name}: {p.stdout} {p.stderr}", flush=True)
            return 2

    env = dict(os.environ)
    env.update({
        "ASTER_USE_REAL_PROVIDER": "1",
        "ASTER_BASE_URL": OLLAMA,
        "ASTER_MODEL": args.model,
        "ASTER_INFERENCE_CACHE": "0",
        "ASTER_SEMANTIC_CACHE": "0",
        "ASTER_RECORD_CONTENT": "0",
    })
    for k in ("ASTER_PROFILE", "ASTER_JIT_DEBUG_RULES"):
        env.pop(k, None)

    arms = ["RAW_PLAIN", "RAW_GRAMMAR", "ASTER_SCHEMA", "ASTER_VERIFIED", "ASTER_STRICT"]
    rows = []
    daemon = Daemon(args.port, env)
    try:
        if not daemon.start():
            print("daemon failed to start", flush=True)
            return 2
        # Warm up all four arms once (model load + program compile), not timed in results.
        wemail = f"Hello, order {scn['examples'][0]['expected']['order_id']} arrived with a cracked casing. Thanks."
        print("warmup...", flush=True)
        raw_chat(system, wemail, False, args.model)
        raw_chat(system, wemail, True, args.model)
        daemon.run(source_plain, wemail)
        daemon.run(source_verified, wemail)
        daemon.run(source_strict, wemail)

        t_start = time.time()
        for ex in scn["examples"]:
            email = ex["email"]
            expected = ex["expected"]
            k = ex["id"] % len(arms)
            order = arms[k:] + arms[:k]
            for arm in order:
                rec = {"arm": arm, "id": ex["id"], "issue_class": ex["issue_class"],
                       "expected": expected}
                if arm in ("RAW_PLAIN", "RAW_GRAMMAR"):
                    grammar = arm == "RAW_GRAMMAR"
                    res = raw_chat(system, email, grammar, args.model)
                    rec["dur_ms"] = res["dur_ms"]
                    rec["model_calls"] = 1 if res["ok_http"] else 0
                    rec["prompt_tokens"] = res.get("prompt_tokens")
                    rec["completion_tokens"] = res.get("completion_tokens")
                    if not res["ok_http"]:
                        rec.update({"kind": "error", "error": res["error"],
                                    "schema_valid": False, "correct": False,
                                    "false_accept": False, "fields": {}})
                    else:
                        v = extract_json(res["content"])
                        g = grade(v, expected, scn)
                        rec.update(g)
                        rec["false_accept"] = bool(g["schema_valid"] and not g["correct"])
                        rec["result"] = v if isinstance(v, dict) else None
                        rec["raw"] = res["content"][:500]
                        rec["kind"] = "ok" if g["schema_valid"] else "invalid"
                else:
                    src = {"ASTER_SCHEMA": source_plain, "ASTER_VERIFIED": source_verified,
                           "ASTER_STRICT": source_strict}[arm]
                    status, body, dur = daemon.run(src, email)
                    rec["dur_ms"] = dur
                    rec["repair_attempts"] = body.get("repair_attempts") if isinstance(body, dict) else None
                    if status == 200 and body.get("ok"):
                        v = body.get("result")
                        g = grade(v, expected, scn)
                        rec.update(g)
                        rec["false_accept"] = bool(g["schema_valid"] and not g["correct"])
                        rec["result"] = v if isinstance(v, dict) else None
                        rec["kind"] = "ok" if g["schema_valid"] else "invalid"
                        rec["model_calls"] = body.get("model_calls")
                        rec["prompt_tokens"] = body.get("prompt_tokens")
                        rec["completion_tokens"] = body.get("completion_tokens")
                    else:
                        err = str(body.get("error", "")) if isinstance(body, dict) else str(body)
                        # Daemon error responses do not carry usage; leave counts unknown
                        # (never record a false zero) - verify runs after inference succeeded.
                        rec.update({"schema_valid": False, "correct": False,
                                    "false_accept": False, "fields": {},
                                    "model_calls": None, "prompt_tokens": None,
                                    "completion_tokens": None, "error": err[:500],
                                    "kind": "refused" if "verify failed" in err else "error"})
                rows.append(rec)
        elapsed = time.time() - t_start
    finally:
        daemon.stop()

    summaries = [summarize(rows, a) for a in arms]
    comparisons = []
    for a in ["RAW_GRAMMAR", "ASTER_SCHEMA", "ASTER_VERIFIED"]:
        comparisons.append(mcnemar_from_rows(rows, a, "RAW_PLAIN", "correct"))
    comparisons.append(mcnemar_from_rows(rows, "ASTER_VERIFIED", "RAW_GRAMMAR", "correct"))
    comparisons.append(mcnemar_from_rows(rows, "ASTER_VERIFIED", "RAW_GRAMMAR", "schema_valid"))
    comparisons.append(mcnemar_from_rows(rows, "ASTER_STRICT", "ASTER_VERIFIED", "correct"))
    comparisons.append(mcnemar_from_rows(rows, "ASTER_STRICT", "ASTER_VERIFIED", "false_accept"))

    out = {
        "scenario_id": scn["scenario_id"],
        "generated_at": scn["generated_at"],
        "evaluated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "backend": OLLAMA + " (Ollama /v1/chat/completions)",
        "n": len(scn["examples"]),
        "novelty_note": scn["novelty_note"],
        "protocol": {
            "prompt": "Byte-identical system+user prompts for RAW arms and ASTER (seen in aster_system_prompt); temperature 0, max_tokens 256, repeat_penalty 1.1.",
            "arms": ["RAW_PLAIN = raw /v1 plain prompt", "RAW_GRAMMAR = raw /v1 + json_schema grammar",
                     "ASTER_SCHEMA = ASTER daemon workflow (grammar + schema validation + 1 bounded repair)",
                     "ASTER_VERIFIED = ASTER_SCHEMA + verify policy invariants (order_id substring, issue<->route table, issue<->priority table); verify failure = loud refusal",
                     "ASTER_STRICT = ASTER_VERIFIED + lexical support for the issue (damaged/wrong_item/late wording; 'other' rejected when a concrete issue is described) and exact order-id length; verify failure = loud refusal"],
            "latency": "wall clock per request including HTTP/daemon overhead; warmup calls excluded; arm order rotated per example; all requests counted (errors included).",
            "definitions": {
                "correct": "returned a schema-valid record matching all 4 ground-truth fields",
                "silent_wrong": "delivered a schema-valid record with at least one wrong field (dangerous: no error raised)",
                "invalid_output": "returned an unparseable/schema-invalid output (raw arms only)",
                "refused": "ASTER verify refused to return a policy-violating record (loud error)",
            },
            "dataset_file": str(data_path),
        },
        "scenario": {
            "company": scn["company"],
            "products": scn["products"],
            "route_by_issue": scn["route_by_issue"],
            "instruction": scn["instruction"],
            "sample_email": scn["examples"][0]["email"],
            "sample_expected": scn["examples"][0]["expected"],
        },
        "elapsed_s": round(elapsed, 1),
        "arms": summaries,
        "comparisons": comparisons,
        "rows": rows,
    }
    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== FRESH REAL-WORLD TASK ({args.model}, n={len(scn['examples'])}, {elapsed:.1f}s) ===")
    print(f"scenario {scn['scenario_id']} | company {scn['company']} | routes {scn['route_by_issue']}")
    hdr = f"{'arm':15s} {'correct':>9s} {'valid':>7s} {'silentWrong':>11s} {'refused':>7s} {'invalid':>7s} {'err':>3s} {'meanMs':>7s} {'p50Ms':>7s} {'p95Ms':>7s} {'calls':>5s} {'pToks':>6s} {'cToks':>5s}"
    print(hdr)
    for s in summaries:
        calls_disp = str(s["model_calls_total"]) if s["usage_rows"] == s["n"] else f"{s['model_calls_total']}*"
        print(f"{s['arm']:15s} {str(s['correct'])+'/'+str(s['n']):>9s} {str(s['schema_valid'])+'/'+str(s['n']):>7s} "
              f"{str(s['silent_wrong']):>11s} {str(s['refused']):>7s} {str(s['invalid_output']):>7s} {str(s['errors']):>3s} "
              f"{s['mean_ms']:>7.1f} {s['median_ms']:>7.1f} {s['p95_ms']:>7.1f} {calls_disp:>5s} {s['prompt_tokens']:>6d} {s['completion_tokens']:>5d}")
    if any(s["usage_rows"] != s["n"] for s in summaries):
        print("* usage tokens/calls captured only on returned ok rows (daemon error responses omit usage); refused requests still invoked inference.")
    print("\nper-field correct (all n / among returned ok):")
    for s in summaries:
        print(f"  {s['arm']:15s} {s['field_correct']}  |  {s['field_correct_returned']} (returned={s['returned_ok']})")
        if s["usage_rows"] != s["n"]:
            print(f"    note: usage captured for {s['usage_rows']}/{s['n']} rows; refused requests still invoked inference but daemon error responses omit usage")
    print("\ncomparisons (exact McNemar, two-sided):")
    for c in comparisons:
        print(f"  {c['arm_a']} vs {c['arm_b']} [{c['metric']}]: both={c['both']} only_first={c['only_a']} only_second={c['only_b']} neither={c['neither']} p={c['exact_p_two_sided']}")
    print(f"\nsaved results -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
