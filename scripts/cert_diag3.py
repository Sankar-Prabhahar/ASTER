import json, math, re, sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = Path(r"C:\Users\Dell\AppData\Local\Temp\aster-bench2-9dg5auty\.aster\traces\traces.db")
conn = sqlite3.connect(DB)
pairs = []
for (tj,) in conn.execute("SELECT trace_json FROM runs"):
    t = json.loads(tj)
    if t.get("workflow") != "classify_ticket" or not t.get("success"): continue
    for n in t["nodes"]:
        if n["kind"] == "Infer" and n.get("input_value") is not None and n.get("output_value") is not None and n.get("confirmed"):
            iv = n["input_value"]
            pairs.append(((iv if isinstance(iv, str) else json.dumps(iv)), n["output_value"]))
pairs.sort(key=lambda p: p[0])  # order-independent
counts = Counter(ov.get("category") for _, ov in pairs)
cap = max(15, 3*min(counts.values()))
kept = Counter(); bal = []
for text, ov in pairs:
    c = ov.get("category")
    if kept[c] < cap:
        kept[c] += 1; bal.append((text, ov))
pairs = bal
print(f"balanced pairs: {len(pairs)} dist={dict(kept)} cap={cap}")

STOP = {"the","and","was","with","this","that","you","your","are","for","not","but","all","any","can","have","has","had","will","would","there","here","what","when","where","which","who","how","why","been","were","they","them","then","than","too","very","just","from","into","over","under","after","before","about","because","should","could","please"}
def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in STOP}
def wilson(s, n, z=1.96):
    if n == 0: return 0.0
    p = s/n; d = 1+z*z/n
    return max(0.0, (p + z*z/(2*n) - z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d)
def cp_upper(e, n, conf=0.95):
    def cdf_le(k, nn, p):
        return sum(math.comb(nn, i) * p**i * (1-p)**(nn-i) for i in range(0, k+1))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo+hi)/2
        if cdf_le(e, n, mid) > 1-conf: lo = mid
        else: hi = mid
    return hi

DATA = [json.loads(l) for l in (ROOT / "fixtures" / "dataset1800.jsonl").read_text().strip().split("\n")]
VAL = [(r["email"], r["label"]) for r in DATA if r["split"] == "val"]
CAL = [(r["email"], r["label"]) for r in DATA if r["split"] == "calibration"]

def learn(min_sup, min_prec, min_wilson):
    tok_total = Counter(); tok_class = defaultdict(Counter)
    for text, ov in pairs:
        cls = ov.get("category")
        for t in toks(text):
            tok_total[t] += 1; tok_class[t][cls] += 1
    kw = defaultdict(list)
    classes = [c for c, n in Counter(ov.get("category") for _, ov in pairs).items() if n >= 5]
    for cls in classes:
        for tok, per in tok_class.items():
            sup = per.get(cls, 0)
            if sup < min_sup: continue
            if any(c2 != cls and n2 >= 2 for c2, n2 in per.items()): continue
            tot = tok_total[tok]
            if sup/tot >= min_prec and wilson(sup, tot) >= min_wilson:
                kw[cls].append(tok)
    return dict(kw)

def evaluate(kw, data_pairs, tau):
    acc = err = 0
    for text, truth in data_pairs:
        ts = toks(text)
        scored = sorted(((c, sum(1 for k in ks if k in ts)) for c, ks in kw.items()), key=lambda x: -x[1])
        if not scored: continue
        margin = scored[0][1] - (scored[1][1] if len(scored) > 1 else 0)
        if scored[0][1] >= 1 and margin >= tau:
            acc += 1
            if scored[0][0] != truth: err += 1
    return acc, err

for label, (ms, mp, mw) in {
    "current(3,0.85,0.6)": (3, 0.85, 0.6),
    "strict(4,0.9,0.65)": (4, 0.9, 0.65),
    "strict2(5,0.95,0.7)": (5, 0.95, 0.7),
    "strict3(6,0.95,0.75)": (6, 0.95, 0.75),
}.items():
    kw = learn(ms, mp, mw)
    print(f"\n=== {label}: kw={{c:len(v) for c,v in kw.items()}} -> { {c: len(v) for c, v in kw.items()} }")
    print("   kw billing:", kw.get("billing"), "technical:", kw.get("technical"))
    for tau in [1, 2, 3]:
        va, ve = evaluate(kw, VAL, tau); ca, ce = evaluate(kw, CAL, tau)
        vucb = cp_upper(ve, va) if va else 1.0; cucb = cp_upper(ce, ca) if ca else 1.0
        print(f"  tau={tau}: VAL acc={va} err={ve} UCB={vucb:.3f} | CAL acc={ca} err={ce} ({ce/max(1,ca)*100:.1f}%) UCB={cucb:.3f} cert@5%={cucb<=0.05 and ca>=100}")
