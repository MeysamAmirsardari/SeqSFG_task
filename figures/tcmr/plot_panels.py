"""CMR by onset step: one panel per listener (each session's CMR with its 95% parametric-bootstrap
interval from plot_listener.py's cached draws), then the group mean ± SE over listeners, with and
without listeners named in --exclude.

Usage: python figures/tcmr/plot_panels.py P00=data/P00/tcmr_session_05 P00=data/DEMO/tcmr_session_02 \
         S102=data/S102/tcmr_session_03 ... --exclude S102 --out figures/tcmr/group/panels"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("sessions", nargs="+")
ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--out", required=True)
a = ap.parse_args()
STEPS = [0, 5, 10, 20, 40]
key = lambda dt: "sync_0" if dt == 0 else f"frozen_{dt}"

per = {}
for item in a.sessions:
    lab, d = item.split("=", 1)
    d = Path(d)
    s = json.loads((d / "summary.json").read_text())
    z = np.load(next(d.glob("bootstrap_*.npz")), allow_pickle=True)
    names, draws = [str(n) for n in z["names"]], z["draws"]
    ci = {}
    for dt in STEPS:
        co, ra = f"co_{key(dt)}", f"rand_{key(dt)}"
        if co in names and ra in names:
            c = draws[:, names.index(ra)] - draws[:, names.index(co)]
            ci[dt] = np.percentile(c, [2.5, 97.5])
    per.setdefault(lab, []).append((f"{d.parent.name}/{d.name}", s["cmr_db"], ci))

labs = list(per)
n = len(labs) + 2
ncol = 4
nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.3 * nrow), dpi=200, sharey=True, sharex=True)
axes = axes.ravel()
lmeans = {}
for ax, lab in zip(axes, labs):
    ss = per[lab]
    for j, (name, cmr, ci) in enumerate(ss):
        off = (j - (len(ss) - 1) / 2) * 1.2
        xs = [dt + off for dt in STEPS if key(dt) in cmr]
        ys = [cmr[key(dt)] for dt in STEPS if key(dt) in cmr]
        lo = [cmr[key(dt)] - ci[dt][0] for dt in STEPS if key(dt) in cmr]
        hi = [ci[dt][1] - cmr[key(dt)] for dt in STEPS if key(dt) in cmr]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=3.5, lw=1, capsize=2,
                    color=["#4C72B0", "#DD8452"][j % 2], label=name if len(ss) > 1 else None)
    lmeans[lab] = [np.nanmean([c.get(key(dt), np.nan) for _, c, _ in ss]) for dt in STEPS]
    ax.set_title(lab + (" (excluded)" if lab in a.exclude else ""), fontsize=9)
    if len(ss) > 1:
        ax.legend(fontsize=5.5, frameon=False, loc="lower left")

def group(ax, labs_in, title):
    M = np.array([lmeans[l] for l in labs_in])
    m = np.nanmean(M, 0)
    se = np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(M), 0))
    for row in M:
        ax.plot(STEPS, row, color="0.75", lw=0.7, marker=".", ms=3)
    ax.errorbar(STEPS, m, yerr=se, color="k", lw=1.8, marker="s", ms=4, capsize=3)
    ax.set_title(f"{title} (n = {len(labs_in)})", fontsize=9)
    return m, se

g_all = group(axes[len(labs)], labs, "Mean ± SE, all")
keep = [l for l in labs if l not in a.exclude]
g_ex = group(axes[len(labs) + 1], keep, "Mean ± SE, without " + ", ".join(a.exclude))
for ax in axes[:n]:
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xticks(STEPS)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
for ax in axes[n:]:
    ax.axis("off")
for ax in axes[(nrow - 1) * ncol:]:
    ax.set_xlabel("onset step dT (ms)", fontsize=8)
for r in range(nrow):
    axes[r * ncol].set_ylabel("CMR (dB)", fontsize=8)
fig.suptitle("Masking release (random − comodulated) by onset step; listener panels: 95% bootstrap intervals",
             fontsize=8.5)
fig.tight_layout()
out = Path(a.out)
fig.savefig(out.with_suffix(".png")); fig.savefig(out.with_suffix(".pdf"))
for t, (m, se) in (("all", g_all), ("without " + ",".join(a.exclude), g_ex)):
    print(f"{t:16s}", " ".join(f"{x:+5.1f}±{e:3.1f}" for x, e in zip(m, se)))
