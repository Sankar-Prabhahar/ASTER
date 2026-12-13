"""600-example stratified dataset: per class 75 train / 37 val / 38 test.
Templates imported from gen_dataset.py (its import regenerates dataset150 deterministically).
Test split is NEVER used for training traces or rule learning.
"""
import importlib.util, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gen150", ROOT / "scripts" / "gen_dataset.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)  # rewrites dataset150 identically

rng = random.Random(1234)
EXISTING = {json.loads(l)["email"] for l in (ROOT / "fixtures" / "dataset150.jsonl").read_text().split("\n") if l.strip()}

def make(label, templates, count, seen):
    out = []
    while len(out) < count:
        body = g.fill(rng.choice(templates)) if hasattr(g, "fill") else rng.choice(templates)
        full = " ".join(x for x in [rng.choice(g.OPENERS), body + rng.choice([".", "!", ""]), rng.choice(g.CLOSERS)] if x).strip()
        full = " ".join(full.split())
        if full in seen or full in EXISTING: continue
        seen.add(full); out.append(full)
    return out

rows = []
for label, templates in [("billing", g.BILLING), ("technical", g.TECHNICAL), ("account", g.ACCOUNT), ("general", g.GENERAL)]:
    seen = set()
    train = make(label, templates, 75, seen)
    val = make(label, templates, 37, seen)
    test = make(label, templates, 38, seen)
    rows += [{"email": e, "label": label, "split": "train"} for e in train]
    rows += [{"email": e, "label": label, "split": "val"} for e in val]
    rows += [{"email": e, "label": label, "split": "test"} for e in test]
rng.shuffle(rows)
out = ROOT / "fixtures" / "dataset600.jsonl"
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
from collections import Counter
print(f"wrote {len(rows)} -> {out}")
print(Counter(r["split"] for r in rows), Counter(r["label"] for r in rows))
