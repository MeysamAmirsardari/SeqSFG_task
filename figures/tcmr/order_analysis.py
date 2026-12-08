"""Exp 1 order analysis: does the layout of the shuffled offsets in the TONE interval change detection?
Classes: sweep (ascending/descending), distance-matched zigzag (same lags per band as the sweep, far
flankers swapped), other 20 orders. Continuous: near-flanker lag (|F2|+|F3| in steps), adjacent-band lag.
Model per trial: P(correct) = 1/3 + 2/3 * logistic((L - theta_track - shift)/s), shift = b . x (dB)."""
import csv, sys, numpy as np
from scipy.optimize import minimize
ROOT = "/Users/eminent/Res/SeqSFG/data"
MAIN = [("S103",2),("S105",2),("S107",1),("S108",2),("S109",1),("S111",1),("S112",1),("S113",1),("S118",1),("S120",1)]
EXP1E = [("S114",1),("S115",1),("S116",1),("S117",1)]
SWEEP = {(-2,-1,0,1,2),(2,1,0,-1,-2)}
ZIG = {(2,-1,0,1,-2),(-2,1,0,-1,2)}

def load(sets, env, steps):
    rows = []
    for code, ses in sets:
        with open(f"{ROOT}/{code}/tcmr_session_{ses:02d}/trials.csv") as f:
            for r in csv.DictReader(f):
                if r["phase"] != "main" or r["status"] != "ok" or r["envelope"] != env: continue
                if r["arrangement"] != "frozen" or float(r["dt_ms"]) not in steps: continue
                if r["correct"] not in ("True", "False"): continue
                o = tuple(int(x) for x in r["orders"].split("|")[int(r["signal_interval"]) - 1].split(","))
                rows.append(dict(track=f"{code}-{r['track']}", code=code, L=float(r["level_db"]),
                                 y=r["correct"] == "True", o=o, dt=float(r["dt_ms"])))
    return rows

def feats(o):
    near = abs(o[1]) + abs(o[3])                       # 2 = near flankers at +-1 step
    adj = sum(abs(o[i + 1] - o[i]) for i in range(4))  # 4 = smooth sweep
    return dict(sweep=float(o in SWEEP), zig=float(o in ZIG), near=near - 2.0, adj=adj - 4.0)

def fit(rows, keys):
    tracks = sorted({r["track"] for r in rows}); ti = {t: i for i, t in enumerate(tracks)}
    T = np.array([ti[r["track"]] for r in rows]); L = np.array([r["L"] for r in rows])
    Y = np.array([r["y"] for r in rows], float)
    X = np.array([[feats(r["o"])[k] for k in keys] for r in rows]) if keys else np.zeros((len(rows), 0))
    th0 = np.array([L[T == i].mean() for i in range(len(tracks))])
    def nll(p):
        th, ls, b = p[:len(tracks)], p[len(tracks)], p[len(tracks) + 1:]
        z = (L - th[T] - X @ b) / np.exp(ls)
        pc = 1/3 + 2/3 / (1 + np.exp(-z)); pc = np.clip(pc, 1e-6, 1 - 1e-6)
        return -(Y * np.log(pc) + (1 - Y) * np.log(1 - pc)).sum()
    p0 = np.concatenate([th0, [np.log(2.0)], np.zeros(len(keys))])
    res = minimize(nll, p0, method="L-BFGS-B")
    return res.x[len(tracks) + 1:], res

def report(name, rows, keys, nboot=300, seed=1):
    b, _ = fit(rows, keys)
    codes = sorted({r["code"] for r in rows}); rng = np.random.default_rng(seed); bs = []
    by = {c: [r for r in rows if r["code"] == c] for c in codes}
    for _ in range(nboot):
        pick = rng.choice(codes, len(codes)); rr = []
        for j, c in enumerate(pick):
            rr += [dict(r, track=f"{j}:{r['track']}") for r in by[c]]
        bs.append(fit(rr, keys)[0])
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    n = {k: int(sum(feats(r["o"])[k] > 0 for r in rows)) for k in ("sweep", "zig")}
    print(f"\n{name}: {len(rows)} trials, {len(codes)} listeners, tone interval sweep {n['sweep']}, zigzag {n['zig']}")
    for k, v, l, h in zip(keys, b, lo, hi):
        print(f"  {k:>6}: {v:+.2f} dB  (95% listener bootstrap {l:+.2f} to {h:+.2f})")
    if "sweep" in keys and "zig" in keys:
        d = bs[:, keys.index("sweep")] - bs[:, keys.index("zig")]
        v = b[keys.index("sweep")] - b[keys.index("zig")]
        print(f"  sweep - zigzag: {v:+.2f} dB  ({np.percentile(d,2.5):+.2f} to {np.percentile(d,97.5):+.2f})")

for label, sets in [("main set (c, d, f)", MAIN), ("main + exp1e", MAIN + EXP1E)]:
    co = load(sets, "co", {10.0, 20.0, 40.0}); rd = load(sets, "rand", {10.0, 20.0, 40.0})
    print(f"\n===== {label} (steps 10, 20, 40; positive shift = harder, dB of tone level)")
    report("co: classes", co, ["sweep", "zig"])
    report("co: continuous", co, ["near", "adj"])
    report("rand: classes (control)", rd, ["sweep", "zig"])
    report("rand: continuous (control)", rd, ["near", "adj"])
