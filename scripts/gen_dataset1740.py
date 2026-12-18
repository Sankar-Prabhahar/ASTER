"""1740-example suite with TEMPLATE-DISJOINT splits (stronger than dataset1800).

- No template string appears in two splits (asserted below).
- Opener and closer pools are also disjoint per split (structural framing
  cannot leak across splits).
- train 300 (10 template families/label), val 200 (5/label),
  calibration 1000 (5/label), test 240 (4 UNSEEN regular families/label
  plus test-only stress families: negation, typos, paraphrases with
  unseen wording, short fragments, multi-intent).
- Multi-intent convention (declared): primary intent = first-mentioned intent.
- Label convention for negation: the actual ask, not a negated keyword.

Output: fixtures/dataset1740.jsonl with fields
{email, label, split, template, family_id, subtype}.
"""
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gen150", ROOT / "scripts" / "gen_dataset.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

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

# Test-only stress families (never in train/val/calibration pools).
NEGATION = {
    "billing": ["I do not want a refund, I just want to understand this ${amt} charge on my bill",
                "Not asking for my money back, but my invoice shows an unexplained extra charge of ${amt}"],
    "technical": ["The app did not crash, it simply freezes and shows an error whenever I save",
                  "It is not a billing problem, the software stops working with an error popup mid-task"],
    "account": ["I am not locked out, I just cannot sign in because my password is rejected every time",
                "My credentials are fine, the sign-in form itself rejects them and I cannot access my account"],
    "general": ["I do not need a refund or technical help, just your product brochure please",
                "No complaint here, just asking what payment methods you accept"],
}
TYPO = {
    "billing": ["invioce chrage wrong pls hlp ${amt}", "billign mistke, charged ${amt} twice"],
    "technical": ["app froze and died, screen went blank after luanch", "everyting crashes with eror cod {code}"],
    "account": ["cant get in, loggin fails everytime", "passwrod thing dosent work and I am locked out"],
    "general": ["do u sell gift crads or vouchers?", "where can i reed ur terms polcy?"],
}
PARAPHRASE = {
    "billing": ["My bank statement lists a debit of ${amt} that I cannot identify",
                "The amount taken from my card increased this month without any notice"],
    "technical": ["The program becomes unresponsive and closes itself shortly after startup",
                  "Nothing responds when I tap the button and the screen stays blank"],
    "account": ["The credentials I type at sign-in are refused every single morning",
                "I am shut out of my profile and the recovery email never shows up"],
    "general": ["Could you mail me your catalogue and company price list?",
                "A compliment for your colleague who assisted me yesterday"],
}
SHORT = {
    "billing": ["charged ${amt} twice??", "invoice wrong"],
    "technical": ["crashes on launch", "error {code} every time"],
    "account": ["locked out again", "password reset never arrives"],
    "general": ["opening hours?", "brochure please"],
}
MULTI = {  # first-mentioned intent is the label (declared convention)
    "billing": ["My invoice is wrong and the app keeps crashing after the ${amt} charge"],
    "technical": ["The app crashes and I was charged twice for ${amt}"],
    "account": ["Cannot login and also charged twice, ${amt} taken"],
    "general": ["Thanks for the help earlier, also what are your opening hours?"],
}

# Split-disjoint framing pools: no opener/closer string is shared across splits.
OPENERS = {
    "train": ["Hi team,", "Hello,", "Hey,", "Good day,", "Dear team,"],
    "val": ["Dear support,", "Good morning,", "Greetings support,", "To the support team,", "Hello team,"],
    "calibration": ["Hey there,", "Hi,", "Hello there,", "Hi support,", "Hey team,"],
    "test": ["Greetings,", "Hello support team,", "Dear Sir or Madam,", "To whom it may concern,", "Good afternoon,"],
}
CLOSERS = {
    "train": ["Thanks!", "", "Many thanks.", "Cheers,", "Thank you kindly."],
    "val": ["Thank you.", "Regards.", "Best regards.", "With thanks.", "Thanks so much."],
    "calibration": ["Please help ASAP.", "This is urgent.", "Need this sorted quickly.", "Please reply soon.", "Help needed urgently."],
    "test": ["Kind regards.", "Awaiting your reply.", "Looking forward to your response.", "Please advise.", "Yours faithfully."],
}

import os

# ASTER_DS_SEED selects a fresh partition draw (same template universe);
# default reproduces the committed fixtures/dataset1740.jsonl exactly.
rng = random.Random(int(os.environ.get("ASTER_DS_SEED", "20261218")))


def fill(t):
    return t.format(amt=rng.choice([9, 19, 29, 49, 99, 149, 199]),
                    amt2=rng.choice([5, 15, 25, 39, 79]),
                    code=rng.choice(["500", "404", "E-214", "0x3F", "ERR_9"]),
                    n=rng.choice([3, 4, 5]))


def make(split, label, templates, count, seen, subtype="regular", framing=True):
    out = []
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > 10000:
            raise RuntimeError(f"could not reach count {count} for {split}/{label}/{subtype}")
        idx = rng.randrange(len(templates))
        tpl = templates[idx]
        body = fill(tpl)
        if framing:
            full = " ".join(x for x in [rng.choice(OPENERS[split]), body + rng.choice([".", "!", "?", ""]), rng.choice(CLOSERS[split])] if x).strip()
        else:
            full = body.strip()
        full = " ".join(" ".join(full.split()).split())
        if full in seen:
            continue
        seen.add(full)
        out.append({
            "email": full,
            "label": label,
            "split": split,
            "template": tpl,
            "family_id": f"{label}-{split}-{subtype}-{idx:02d}",
            "subtype": subtype,
        })
    return out


COUNTS = {"train": 75, "val": 50, "calibration": 250, "test": 40}  # per label
rows = []
assignment = {}
for label, base in [("billing", g.BILLING), ("technical", g.TECHNICAL), ("account", g.ACCOUNT), ("general", g.GENERAL)]:
    pool = list(base) + EXTRA[label]
    if len(pool) != 24:
        raise RuntimeError(f"pool size changed for {label}: {len(pool)}")
    rng.shuffle(pool)
    tpl = {"train": pool[:10], "val": pool[10:15], "calibration": pool[15:20], "test": pool[20:24]}
    assignment[label] = {s: list(t) for s, t in tpl.items()}
    seen = set()
    for split in ["train", "val", "calibration", "test"]:
        rows.extend(make(split, label, tpl[split], COUNTS[split], seen))
    # Test-only stress families (disjoint from every pool above).
    rows.extend(make("test", label, NEGATION[label], 5, seen, subtype="negation"))
    rows.extend(make("test", label, TYPO[label], 5, seen, subtype="typo"))
    rows.extend(make("test", label, PARAPHRASE[label], 5, seen, subtype="paraphrase"))
    rows.extend(make("test", label, SHORT[label], 2, seen, subtype="short", framing=False))
    rows.extend(make("test", label, MULTI[label], 3, seen, subtype="multi_intent"))

# --- assertions: disjointness is verified, not assumed ---
by_split_templates = {}
for split in ["train", "val", "calibration", "test"]:
    by_split_templates[split] = {r["template"] for r in rows if r["split"] == split}
splits = list(by_split_templates)
for i, a in enumerate(splits):
    for b in splits[i + 1:]:
        shared = by_split_templates[a] & by_split_templates[b]
        if shared:
            raise RuntimeError(f"template leak {a}/{b}: {shared}")
emails = [r["email"] for r in rows]
if len(set(emails)) != len(emails):
    raise RuntimeError("duplicate emails generated")
for a in OPENERS:
    for b in OPENERS:
        if a < b and set(OPENERS[a]) & set(OPENERS[b]):
            raise RuntimeError(f"opener leak {a}/{b}")
        if a < b and set(CLOSERS[a]) & set(CLOSERS[b]):
            raise RuntimeError(f"closer leak {a}/{b}")

rng.shuffle(rows)
out = Path(os.environ.get("ASTER_DS_OUT", str(ROOT / "fixtures" / "dataset1740.jsonl")))
if not out.is_absolute():
    out = ROOT / out
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)} -> {out}")
print("splits:", Counter(r["split"] for r in rows))
print("test by label/subtype:", Counter((r["label"], r["subtype"]) for r in rows if r["split"] == "test"))
print("families per split:", {s: len({r['family_id'] for r in rows if r['split'] == s}) for s in splits})
