"""Deterministic labeled email dataset for the ablation study.
150 examples, 4 categories, template+slot generated with seed 42.
Split: every 5th example (30) marked holdout (held out from JIT optimize eval by default).
"""
import json, random
from pathlib import Path

rng = random.Random(42)

OPENERS = ["Hi team,", "Hello,", "Dear support,", "Hi,", "Good morning,", "Hey there,", ""]
CLOSERS = ["Thanks!", "Thank you.", "Regards.", "Please help ASAP.", "This is urgent.", ""]

BILLING = [
    "I was charged twice for my subscription this month",
    "My invoice total looks wrong, it is higher than usual",
    "Why is there an unexpected charge of ${amt} on my card?",
    "Please refund the duplicate payment of ${amt}",
    "The bill shows ${amt} but my plan costs ${amt2}",
    "I need a copy of my invoice for ${amt} for tax purposes",
    "You billed me after I cancelled my subscription",
    "The payment failed but I was still charged ${amt}",
    "Can you explain this ${amt} fee on my statement?",
    "I paid ${amt} but the receipt says ${amt2}",
    "My credit card was charged ${amt} twice in one day",
    "The renewal price jumped to ${amt} without notice",
    "Please adjust my bill, the amount ${amt} is incorrect",
    "I never authorized the ${amt} charge on my account",
    "The invoice for March is missing and I need it resent",
    "Refund my ${amt} payment, the service was never activated",
]
TECHNICAL = [
    "The app crashes with error {code} whenever I open settings",
    "The export button throws a bug error every time I click it",
    "The app freezes and shows error {code} when saving",
    "Since the update the app will not start, it just shows a black screen",
    "I get error {code} every time I try to upload a file",
    "The website times out and displays error {code}",
    "The sync feature stopped working and throws an exception",
    "Clicking the save button does nothing, seems like a bug",
    "The mobile app closes immediately after launch with error {code}",
    "Video playback is broken, it buffers forever and then errors out",
    "The search crashes the app with error {code}",
    "Notifications stopped arriving after the last update, bug?",
    "The page loads blank in my browser, error {code} in console",
    "Uploading a large file causes error {code} and loses my work",
    "The installer fails halfway with error {code}",
    "Keyboard shortcuts stopped working, the app is unresponsive",
]
ACCOUNT = [
    "I cannot login, the password reset link never arrives",
    "Forgot my password and cannot access my account",
    "My account is locked out after too many attempts",
    "The password reset email does not arrive at my inbox",
    "I cannot sign in with my email, it says account not found",
    "Please unlock my account, I entered the wrong password {n} times",
    "Two-factor codes never arrive so I cannot log in",
    "My account was disabled and I need access restored",
    "I changed my email but cannot verify the new account",
    "The login page rejects my correct password every time",
    "Please reset my account password, the link expired",
    "I am locked out of my account after travelling abroad",
    "The verification email for my new account never came",
    "Someone else seems to have access to my account, help",
    "I cannot access my account from the new device I bought",
    "The sign-in button does nothing on my account page",
]
GENERAL = [
    "Do you offer a discount for students?",
    "What are your opening hours on weekends?",
    "Can I change my delivery address for future orders?",
    "Just wanted to say thanks, the team was very helpful",
    "Do you have any job openings in the support team?",
    "Question about your company, where are you located?",
    "Can I upgrade to a bigger plan later if needed?",
    "Feedback: the new website layout looks great",
    "Can you send me your product brochure?",
    "Is there a mobile app planned for next year?",
    "I have a suggestion for a new feature, who do I tell?",
    "Do you ship internationally to my country?",
    "Compliment to your colleague who helped me yesterday",
    "What payment methods do you accept?",
    "Can I visit your office to see the product demo?",
    "Just checking, is everything working normally today?",
]

def fill(t):
    return t.format(amt=rng.choice([9, 19, 29, 49, 99, 149, 199]),
                    amt2=rng.choice([5, 15, 25, 39, 79]),
                    code=rng.choice(["500", "404", "E-214", "0x3F", "ERR_9"]),
                    n=rng.choice([3, 4, 5]))

def make(label, templates, count):
    out = []
    seen = set()
    while len(out) < count:
        body = fill(rng.choice(templates))
        full = " ".join(x for x in [rng.choice(OPENERS), body + rng.choice([".", "!", ""]), rng.choice(CLOSERS)] if x).strip()
        full = " ".join(full.split())
        if full in seen: continue
        seen.add(full)
        out.append(full)
    return out

if __name__ == "__main__":
    rows = []
    for label, templates in [("billing", BILLING), ("technical", TECHNICAL), ("account", ACCOUNT), ("general", GENERAL)]:
        for email in make(label, templates, 38):
            rows.append({"email": email, "label": label})
    rng.shuffle(rows)
    rows = rows[:150]
    for i, r in enumerate(rows):
        r["split"] = "holdout" if i % 5 == 4 else "train"
    out = Path(__file__).resolve().parent.parent / "fixtures" / "dataset150.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"wrote {len(rows)} -> {out}")
    print(Counter(r['label'] for r in rows), Counter(r['split'] for r in rows))
    print(rows[0]); print(rows[1])
