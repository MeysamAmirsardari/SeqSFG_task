"""Masking release (CMR) by onset step across listeners: each session's own CMR, each listener's
mean over their sessions, and the mean over listeners with its standard error.

Usage: python figures/tcmr/plot_group.py LABEL=session [LABEL=session ...] --out figures/tcmr/group/cmr
(several sessions with the same LABEL are one listener)."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("sessions", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
STEPS = [0, 5, 10, 20, 40]
key = lambda dt: "sync_0" if dt == 0 else f"frozen_{dt}"
per = {}
for item in a.sessions:
    lab, d = item.split("=", 1)
    s = json.loads((Path(d) / "summary.json").read_text())
    per.setdefault(lab, []).append((Path(d).parent.name + "/" + Path(d).name, s["cmr_db"]))
fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
cols = ["#4C72B0", "#55A868", "#8172B2", "#937860"]
listener = {}
for (lab, ss), c in zip(per.items(), cols):
    m = []
    for dt in STEPS:
        v = [x[key(dt)] for _, x in ss if key(dt) in x]
        m.append(np.mean(v) if v else np.nan)
    listener[lab] = m
    for name, x in ss if len(ss) > 1 else []:
        ax.plot(STEPS, [x.get(key(dt), np.nan) for dt in STEPS], color=c, lw=0.6, alpha=0.4, marker=".", ms=3)
    ax.plot(STEPS, m, color=c, lw=1, marker="o", ms=3.5, alpha=0.8, label=f"{lab} (n={len(ss)} session{'s' if len(ss) > 1 else ''})")
M = np.array(list(listener.values()))
n = np.sum(~np.isnan(M), 0)
mean = np.nanmean(M, 0)
se = np.nanstd(M, 0, ddof=1) / np.sqrt(n)
ax.errorbar(STEPS, mean, yerr=se, color="k", lw=2, marker="s", ms=5, capsize=3, label=f"mean of listeners ± SE")
ax.axhline(0, color="0.6", lw=0.6)
ax.set_xticks(STEPS)
ax.set_xlabel("onset step dT (ms)")
ax.set_ylabel("CMR (dB, random − comodulated)")
ax.legend(fontsize=6.5, frameon=False, loc="upper right")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
out = Path(a.out)
fig.savefig(out.with_suffix(".png")); fig.savefig(out.with_suffix(".pdf"))
print("listener means:"); [print(f"  {k:6s}", " ".join(f"{v:+5.1f}" if not np.isnan(v) else "   – " for v in m)) for k, m in listener.items()]
print("group mean    ", " ".join(f"{v:+5.1f}" for v in mean)); print("SE            ", " ".join(f"{v:5.1f}" for v in se)); print("n listeners   ", n)
