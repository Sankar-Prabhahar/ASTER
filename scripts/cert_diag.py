"""Offline diagnosis: rebuild verified pairs from trace DB, replicate Rust learner,
evaluate frontiers on val/calibration for classifier variants."""
import json, math, re, sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
conn = sqlite3.connect(ROOT / ".aster" / "traces" / "traces.db")
rows = conn.execute("SELECT trace_json FROM runs").fetchall()
pairs = []
for (tj,) in rows:
    t = json.loads(tj)
    if t.get("workflow") != "classify_ticket" or not t.get("success"):
        continue
    for n in t["nodes"]:
        if n["kind"] == "Infer" and n.get("input_value") is not None and n.get("output_value") is not None:
            if n.get("confirmed"):
                iv = n["input_value"]; ov = n["output_value"]
                text = iv if isinstance(iv, str) else json.dumps(iv)
                pairs.append((text, ov))
print(f"verified pairs in DB: {len(pairs)}")
print("class dist:", Counter(ov.get("category") for _, ov in pairs))

DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset1800.jsonl").read_text().strip().split("\n")]
VAL = [(r["email"], r["label"]) for r in DATA if r["split"] == "val"]
CAL = [(r["email"], r["label"]) for r in DATA if r["split"] == "calibration"]

STOP = {"the","and","was","with","this","that","you","your","are","for","not","but","all","any","can","have","has","had","will","would","there","here","what","when","where","which","who","how","why","been","were","they","them","then","than","too","very","just","from","into","over","under","after","before","about","because","should","could","please"}  # noqa

def toks(text, grams=False):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3]
    if grams:
        out = set(words)
        for w in words:
            if len(w) >= 4:
                for i in range(len(w)-2):
                    out.add("~"+w[i:i+3])
        return out
    return set(words)

def wilson(s, n, z=1.96):
    if n == 0: return 0.0
    p = s/n; d = 1+z*z/n
    return max(0.0, (p + z*z/(2*n) - z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d)

def learn(use_grams=False, min_support=3, min_prec=0.85, min_wilson=0.6, stopwords=True):
    tok_total = Counter(); tok_class = defaultdict(Counter)
    for text, ov in pairs:
        cls = ov.get("category")
        if not cls: continue
        for t in toks(text, use_grams):
            if stopwords and not t.startswith("~") and t in STOP: continue
            tok_total[t] += 1; tok_class[t][cls] += 1
    keywords = defaultdict(list)
    classes = sorted({ov.get("category") for _, ov in pairs if ov.get("category")})
    # per-class support >=5 verified (mirror Rust)
    cc = Counter(ov.get("category") for _, ov in pairs)
    classes = [c for c in classes if cc[c] >= 5]
    for cls in classes:
        for tok, per in tok_class.items():
            sup = per.get(cls, 0)
            if sup < min_support: continue
            if any(c2 != cls and n2 >= 2 for c2, n2 in per.items()): continue
            tot = tok_total[tok]
            if tot > 0 and sup/tot >= min_prec and wilson(sup, tot) >= min_wilson:
                keywords[cls].append(tok)
    return dict(keywords)

def evaluate(kw, pairs_eval, grams=False):
    res = {}
    for tau in [1,2,3,4,5,6,8,10]:
        acc = err = 0
        for text, truth in pairs_eval:
            ts = toks(text, grams)
            scored = sorted(((c, sum(1 for k in ks if k in ts)) for c, ks in kw.items()), key=lambda x: -x[1])
            if not scored: continue
            margin = scored[0][1] - (scored[1][1] if len(scored) > 1 else 0)
            if scored[0][1] >= 1 and margin >= tau:
                acc += 1
                if scored[0][0] != truth: err += 1
        res[tau] = (acc, err)
    return res

def cp_upper(e, n, conf=0.95):
    # via simple bisection on binomial CDF (python-side, for diagnosis only)
    def cdf_le(k, n, p):
        return sum(math.comb(n, i) * p**i * (1-p)**(n-i) for i in range(0, k+1))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo+hi)/2
        if cdf_le(e, n, mid) > 1-conf: lo = mid
        else: hi = mid
    return hi

for label, kw, grams in [
    ("current-rust-replica", learn(), False),
    ("strict-prec95-sup5", learn(min_support=5, min_prec=0.95, min_wilson=0.7), False),
    ("trigrams", learn(use_grams=True), True),
    ("trigrams-strict", learn(use_grams=True, min_support=5, min_prec=0.9, min_wilson=0.65), True),
]:
    print(f"\n=== {label}: keywords={{c: len(v) for c, v in kw.items()}}")
    print("  kw counts:", {c: len(v) for c, v in kw.items()})
    vr = evaluate(kw, VAL, grams); cr = evaluate(kw, CAL, grams)
    for tau in [1,2,3,4,5,6,8,10]:
        va, ve = vr[tau]; ca, ce = cr[tau]
        ucb = cp_upper(ce, ca) if ca else 1.0
        print(f"  tau={tau}: VAL acc={va} err={ve} ({(ve/max(1,va)*100):.1f}%) | CAL acc={ca} err={ce} ({(ce/max(1,ca)*100):.1f}%) UCB95={ucb:.3f} cert@5%={ucb<=0.05}")
