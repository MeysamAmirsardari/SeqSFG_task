"""Exp 1 main set (16 listeners): why the plotted CMR is higher at 20 ms than at 10 ms.

a: comodulated thresholds against each listener's sync value; b: the same for random envelopes;
c: the release (random minus comodulated) computed two ways, with each step's own random track
(as in the pooled plot) and with one random baseline per listener (the median of their five random
tracks). Each threshold is one 32-trial track (psychometric fit from tcmr.analysis.summarize).

Run: .venv/bin/python figures/tcmr/plot_exp1_10_vs_20.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tcmr.analysis import summarize  # noqa: E402

MAIN = ["S103/tcmr_session_02", "S105/tcmr_session_02", "S107/tcmr_session_01", "S108/tcmr_session_02",
        "S109/tcmr_session_01", "S111/tcmr_session_01", "S112/tcmr_session_01", "S113/tcmr_session_01",
        "S118/tcmr_session_01", "S120/tcmr_session_01", "S122/tcmr_session_01", "S123/tcmr_session_01",
        "S124/tcmr_session_01", "S125/tcmr_session_01", "S126/tcmr_session_01", "S128/tcmr_session_02"]
D = [0, 5, 10, 20, 40]
LAB = ["sync", "5", "10", "20", "40"]
OUT = ROOT / "figures/tcmr/group/exp1_10_vs_20.png"


def key(kind, d):
    return f"{kind}_{'sync' if d == 0 else 'frozen'}_{d}"


co, ra, rev, codes = [], [], [], []
for s in MAIN:
    sm = summarize(ROOT / "data" / s)
    t, r = sm["thresholds_db"], sm["reversal_thresholds_db"]
    codes.append(s[:4])
    co.append([t[key("co", d)] for d in D])
    ra.append([t[key("rand", d)] for d in D])
    rev.append({k: (v[0] if v else None) for k, v in r.items()})
co, ra = np.array(co), np.array(ra)
n, x = len(co), np.arange(len(D))
i10, i20 = D.index(10), D.index(20)
jit = np.random.default_rng(3).uniform(-0.14, 0.14, n)


def mci(y):
    return y.mean(0), stats.t.ppf(0.975, n - 1) * y.std(0, ddof=1) / np.sqrt(n)


def p_t(v):
    return stats.ttest_1samp(v, 0).pvalue


def fp(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"


def dots(ax, y, lo, hi, fit=None, kind=""):
    for i in range(n):
        yc = np.clip(y[i], lo, hi)
        ax.plot(x + jit[i], yc, color="#e2e8f0", lw=0.8, zorder=1)
        ax.scatter(x + jit[i], yc, s=11, color="#a0aec0", zorder=2, linewidths=0)
        for j in np.where(y[i] < lo)[0]:
            ax.scatter(x[j] + jit[i], lo, marker="v", s=30, color="#4a5568", zorder=3)
            ax.annotate(f"{codes[i]}, {D[j]} ms: {y[i, j]:+.0f} dB off the axis;\nthe fit failed ({fit[i, j]:.1f} dB), its\nreversals say {rev[i][key(kind, D[j])]:.1f} dB",
                        (x[j] + jit[i], lo), xytext=(x[j] + 0.25, lo + 0.6), fontsize=7.5, color="#4a5568")
        for j in np.where(y[i] > hi)[0]:
            ax.scatter(x[j] + jit[i], hi, marker="^", s=30, color="#4a5568", zorder=3)
            ax.annotate(f"{codes[i]} {y[i, j]:+.0f}", (x[j] + jit[i], hi), xytext=(4, -3),
                        textcoords="offset points", fontsize=7.5, color="#4a5568")


def mean_line(ax, y, color="black", dx=0.0, ls="-", label=None):
    m, h = mci(y)
    ax.errorbar(x + dx, m, yerr=h, color=color, lw=1.6, ls=ls, marker="o", ms=6, mfc="white",
                mec=color, capsize=0, zorder=4, label=label)
    return m


fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
LO, HI = -9.5, 13.5

# a: comodulated
a = axes[0]
yc = co - co[:, [0]]
dots(a, yc, LO, HI, co, "co")
m = mean_line(a, yc)
a.set_title("a  Comodulated: threshold minus sync", loc="left", fontsize=11)
a.text(0.02, 0.97, f"10 ms {m[i10]:+.1f} dB, 20 ms {m[i20]:+.1f} dB:\nthe same "
       f"({fp(p_t(yc[:, i20] - yc[:, i10]))}); rises with the step ({fp(stats.friedmanchisquare(*co.T).pvalue)})",
       transform=a.transAxes, va="top", fontsize=8.5)
a.set_ylabel("dB re the listener's sync track")

# b: random envelopes
b = axes[1]
yr = ra - ra[:, [0]]
dots(b, yr, LO, HI, ra, "rand")
m = mean_line(b, yr)
b.set_title("b  Random envelopes: threshold minus sync", loc="left", fontsize=11)
b.text(0.02, 0.97, f"no change with the step ({fp(stats.friedmanchisquare(*ra.T).pvalue)})\n"
       f"but 10 ms came out {m[i20] - m[i10]:.1f} dB lower\nthan 20 ms ({fp(p_t(yr[:, i20] - yr[:, i10]))})",
       transform=b.transAxes, va="top", fontsize=8.5)

# c: release two ways
c = axes[2]
own = ra - co
one = np.median(ra, axis=1)[:, None] - co
mo = mean_line(c, own, color="#718096", dx=-0.07, ls="--", label="own random track per step (pooled plot)")
m1 = mean_line(c, one, color="#2b6cb0", dx=0.07, label="one random baseline (median of 5)")
c.axhline(0, color="#a0aec0", lw=0.8, zorder=0)
c.set_title("c  Release: random minus comodulated", loc="left", fontsize=11)
c.text(0.02, 0.03, f"20 minus 10: {mo[i20] - mo[i10]:+.1f} dB ({fp(p_t(own[:, i20] - own[:, i10]))}) with own tracks,\n"
       f"{m1[i20] - m1[i10]:+.1f} dB ({fp(p_t(one[:, i20] - one[:, i10]))}) with one baseline",
       transform=c.transAxes, fontsize=8.5)
c.legend(loc="upper right", fontsize=8, frameon=False)
c.set_ylabel("release (dB), mean and 95% CI")
c.set_ylim(-5.5, 9)

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(LAB)
    ax.set_xlabel("onset step between bands (ms)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
for ax in axes[:2]:
    ax.axhline(0, color="#a0aec0", lw=0.8, zorder=0)
    ax.set_ylim(LO - 0.8, HI + 3)
fig.suptitle(f"Exp 1, main set ({n} listeners; one 32-trial track per condition). Grey: listeners; black: mean and 95% CI.",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT)
