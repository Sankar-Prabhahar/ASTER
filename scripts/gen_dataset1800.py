"""1800-example suite with TEMPLATE-disjoint splits (no template appears in two splits).
train 300 / val 200 / calibration 1000 / test 240 (incl. stress templates only in test).
Label convention: primary intent = first-mentioned intent for multi-intent; negation ruled by actual ask.
"""
import importlib.util, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gen150", ROOT / "scripts" / "gen_dataset.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)

EXTRA = {
    "billing": ["My statement shows a debit I do not recognize, amount ${amt}", "The renewal cost changed without warning to ${amt}",
                "Please send a corrected invoice for ${amt}", "Card charged ${amt} despite free trial cancellation",
                "Billing department charged my old card ${amt}", "Price increased on my bill to ${amt} unexpectedly",
                "I need receipts for payments of ${amt} last month", "Overcharged by ${amt} on the latest invoice"],
    "technical": ["The program freezes up whenever I save", "Nothing happens when I press the button, it is broken",
                  "The software stops working mid-task with an error popup", "Pages keep loading forever and then fail",
                  "The application behaves strangely and closes by itself", "Every action triggers an exception message",
                  "The interface becomes unresponsive after a few minutes", "It keeps crashing straight after launch"],
    "account": ["The sign-in form rejects my credentials every time", "Access to my profile is blocked after a password change",
                "Verification codes for two-step login never arrive", "My login details stopped working overnight",
                "Locked out of the customer portal since yesterday", "Cannot get into my user account at all",
                "The reset process for my credentials is broken", "My account credentials are rejected on sign in"],
    "general": ["What payment options are available for your plans?", "Can you tell me about your company history?",
                "Is there a way to book a demo at your office?", "Kudos to the support agent who helped me",
                "Where can I read your terms and privacy policy?", "Do you plan to hire more staff next year?",
                "Just a question about your opening times on holidays", "Can you recommend a reseller near me?"],
}
STRESS = {  # test-only stress templates: (template, label)
    "billing": ["invioce chrage wrong pls hlp", "I don't want a refund, just asking why the fee is ${amt}"],
    "technical": ["app froze and died, screen went blank", "I don't need support, the crash is already reported elsewhere"],
    "account": ["cant get in, loggin fails everytime", "my password thing doesn't work and I am locked out"],
    "general": ["I don't want a refund, just a brochure please", "do you sell gift cards or vouchers?"],
}
# multi-intent (first intent wins) + ambiguous, test-only
MULTI = [
    ("My invoice is wrong and the app keeps crashing", "billing"),
    ("Cannot login and also charged twice", "account"),
    ("App crashes and I was charged twice", "technical"),
]

rng = random.Random(777)
def fill(t):
    return t.format(amt=rng.choice([9, 19, 29, 49, 99, 149]), amt2=rng.choice([5, 15, 39]),
                    code=rng.choice(["500", "404", "E-214"]), n=rng.choice([3, 4, 5]))

def make(label, templates, count, seen):
    out = []
    while len(out) < count:
        tpl = rng.choice(templates)
        body = fill(tpl)
        full = " ".join(x for x in [rng.choice(g.OPENERS), body + rng.choice([".", "!", ""]), rng.choice(g.CLOSERS)] if x).strip()
        full = " ".join(" ".join(full.split()).split())
        if full in seen: continue
        seen.add(full); out.append((full, tpl))
    return out

rows = []
for label, base in [("billing", g.BILLING), ("technical", g.TECHNICAL), ("account", g.ACCOUNT), ("general", g.GENERAL)]:
    pool = list(base) + EXTRA[label]
    rng.shuffle(pool)
    n = len(pool)
    tpl = {"train": pool[:10], "val": pool[10:15], "calibration": pool[15:20], "test": pool[20:]}
    counts = {"train": 75, "val": 50, "calibration": 250, "test": 50}
    seen = set()
    for split, templates in tpl.items():
        for e, tpl_used in make(label, templates, counts[split], seen):
            rows.append({"email": e, "label": label, "split": split, "template": tpl_used})
    # stress (test only)
    stress_pool = STRESS[label]
    for e, _tpl in make(label, stress_pool, 10, seen):
        rows.append({"email": e, "label": label, "split": "test", "template": "stress"})
for text, label in MULTI:
    rows.append({"email": text, "label": label, "split": "test", "template": "multi"})
rng.shuffle(rows)
out = ROOT / "fixtures" / "dataset1800.jsonl"
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
from collections import Counter
print(f"wrote {len(rows)} -> {out}")
print(Counter(r["split"] for r in rows), Counter(r["label"] for r in rows if r["split"] == "test"))
