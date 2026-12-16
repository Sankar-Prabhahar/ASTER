"""Re-score the fresh 60-task benchmark's fixed model outputs under stricter
verification policies. This is an offline analysis of existing rows: it does
not call a model and it does not change the model's outputs.

Policies:
  current          the benchmark's shipped verify block (order_id substring,
                   issue-route and issue-priority consistency)
  keyword          current + the predicted issue must be supported by keywords
                   in the email (rejects self-consistent but unsupported labels)
  keyword_norm     keyword + deterministically derive route/priority from the
                   issue (accepts correct issues whose route/priority were wrong)
  norm_only        order_id + deterministic route/priority normalization, no
                   issue-support check (upper bound on coverage, unsafe)
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "qwen2.5-0.5b": ROOT / "fixtures" / "fresh_realworld_results_qwen.json",
    "smollm2-360m": ROOT / "fixtures" / "fresh_realworld_results_smol.json",
}
ROUTE = {"damaged": "CBZ", "wrong_item": "X5R", "late": "XGU", "other": "QVL"}
PRIORITY = {"damaged": "urgent", "wrong_item": "normal", "late": "urgent", "other": "normal"}

PATTERNS = {
    "damaged": re.compile(
        r"\b(broken|cracked|crack|dented|leak(?:ing|ed)?|crushed|damaged|"
        r"smashed|defective|faulty|fell apart)\b",
        re.I,
    ),
    "wrong_item": re.compile(
        r"\b(wrong|instead|different (?:item|model|color|colour|size|product)|"
        r"not what i ordered|received .{0,40} instead|sent .{0,40} instead|"
        r"only one|only \d+|ordered (?:two|three|four|five|more)|short(?:ed|age)?|"
        r"quantity|missing (?:item|unit|piece)|fewer than ordered)\b",
        re.I,
    ),
    "late": re.compile(
        r"\b(late|delayed|delay|missed|still waiting|not arrived|hasn't arrived|"
        r"haven't received|still missing|supposed to arrive|promised|"
        r"never arrived|no delivery)\b",
        re.I,
    ),
    "other": re.compile(
        r"\b(address|cancel|receipt|question|change|update|available|"
        r"return policy|invoice copy|gift note|reschedule)\b",
        re.I,
    ),
}
STRONG_CLASSES = ("damaged", "wrong_item", "late")


def predicted(row):
    if isinstance(row.get("result"), dict):
        return row["result"]
    err = row.get("error") or ""
    marker = "value="
    if marker in err:
        raw = err[err.rfind(marker) + len(marker) :].rstrip(")")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return None


def supports(issue, email):
    if issue not in PATTERNS:
        return False
    if issue != "other":
        return bool(PATTERNS[issue].search(email))
    # "other" is a catch-all: reject it when a different issue has a strong
    # lexical signal, otherwise accept it (a plain question need not contain a
    # magic word).
    if any(PATTERNS[k].search(email) for k in STRONG_CLASSES):
        return False
    return True


def score(rows, policy):
    out = []
    for row in rows:
        pred = predicted(row) or {}
        issue = pred.get("issue")
        order_ok = pred.get("order_id") == row["expected"]["order_id"]
        kw_ok = supports(issue, row.get("email", "")) if issue else False
        norm = None
        if issue in ROUTE:
            norm = dict(pred)
            norm["route"] = ROUTE[issue]
            norm["priority"] = PRIORITY[issue]
        accepted = False
        final = pred
        if policy == "current":
            accepted = bool(row.get("schema_valid"))
        elif policy == "keyword":
            accepted = bool(row.get("schema_valid")) and kw_ok
        elif policy == "keyword_norm":
            accepted = order_ok and kw_ok
            final = norm or pred
        elif policy == "norm_only":
            accepted = order_ok and norm is not None
            final = norm or pred
        correct = bool(accepted) and all(
            final.get(k) == row["expected"][k]
            for k in ("order_id", "issue", "route", "priority")
        )
        out.append(
            {
                "id": row["id"],
                "issue_class": row["issue_class"],
                "accepted": accepted,
                "correct": correct,
                "expected": row["expected"],
                "predicted": pred,
                "final": final,
                "issue_ok": issue == row["expected"]["issue"],
                "order_ok": order_ok,
                "kw_ok": kw_ok,
            }
        )
    return out


def summarize(scored):
    accepted = [r for r in scored if r["accepted"]]
    correct = [r for r in accepted if r["correct"]]
    refused = [r for r in scored if not r["accepted"]]
    recoverable = [
        r
        for r in refused
        if r["order_ok"]
        and r["issue_ok"]
        and r["kw_ok"]
        and r["final"].get("route") in ROUTE.values()
    ]
    return {
        "n": len(scored),
        "accepted": len(accepted),
        "correct_accepted": len(correct),
        "silent_wrong": len(accepted) - len(correct),
        "precision_pct": round(100.0 * len(correct) / len(accepted), 1) if accepted else None,
        "coverage_pct": round(100.0 * len(accepted) / len(scored), 1),
        "refused": len(refused),
        "correct_refused": sum(1 for r in refused if r["issue_ok"] and r["order_ok"]),
        "recoverable_refusals": len(recoverable),
        "accepted_wrong_issue": sum(1 for r in accepted if not r["issue_ok"]),
    }


def by_class(scored, policy):
    table = defaultdict(lambda: {"n": 0, "accepted": 0, "correct": 0})
    for r in scored:
        row = table[r["issue_class"]]
        row["n"] += 1
        row["accepted"] += int(r["accepted"])
        row["correct"] += int(r["correct"] and r["accepted"])
    return dict(table)


def main():
    report = {}
    for model, path in FILES.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        dataset = json.loads(
            (ROOT / "fixtures" / "fresh_realworld_dataset.json").read_text(encoding="utf-8")
        )
        emails = {e["id"]: e["email"] for e in dataset["examples"]}
        rows = []
        for r in data["rows"]:
            if r["arm"] != "ASTER_VERIFIED":
                continue
            r = dict(r)
            r["email"] = emails[r["id"]]
            rows.append(r)
        model_report = {"n": len(rows), "policies": {}}
        for policy in ("current", "keyword", "keyword_norm", "norm_only"):
            scored = score(rows, policy)
            model_report["policies"][policy] = {
                "summary": summarize(scored),
                "by_class": by_class(scored, policy),
            }
            if policy == "keyword_norm":
                model_report["keyword_norm_cases"] = {
                    "wrong_accepted": [
                        {
                            "id": r["id"],
                            "class": r["issue_class"],
                            "expected": r["expected"],
                            "predicted": r["predicted"],
                        }
                        for r in scored
                        if r["accepted"] and not r["correct"]
                    ],
                    "recovered": [
                        {
                            "id": r["id"],
                            "class": r["issue_class"],
                            "expected": r["expected"],
                            "predicted": r["predicted"],
                        }
                        for r in scored
                        if r["accepted"]
                        and r["correct"]
                        and not any(
                            x["id"] == r["id"] and x["accepted"]
                            for x in score(rows, "current")
                        )
                    ],
                }
        report[model] = model_report
    out = ROOT / "fixtures" / "verification_analysis.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
