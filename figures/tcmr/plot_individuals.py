"""Every Exp 1 listener in its own panel: CMR (random minus comodulated) at each onset step, with
75% and 95% intervals from the session's bootstrap (bootstrap_<code>.npz, made by
plot_listener.py), and P0 for the presets that have it. Panels of listeners outside the main
analysis set are shaded and labelled with the reason.

Usage: python figures/tcmr/plot_individuals.py --out figures/tcmr/group/individuals_S120"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VERSION = {"f57d9da77f06a478": "exp1b", "88f99b787a2fba3e": "exp1c", "cce1c4c110acda8b": "exp1d",
           "41de918b8ea8720b": "exp1e", "5d83097cb4b2dec7": "exp1f"}
# (code, session, status, note); status: "in" main set, "flag" in but flagged, "out" not in it
LISTENERS = [
    ("S102", 3, "out", "excluded: failed practice twice"),
    ("S103", 2, "in", ""),
    ("S105", 2, "in", ""),
    ("S106", 1, "out", "experimenter, not naive"),
    ("S107", 1, "flag", "flag: possible sleep"),
    ("S108", 2, "flag", "flag: screen fail, accuracy 0.59"),
    ("S109", 1, "in", ""),
    ("S110", 2, "out", "excluded: phone, attention"),
    ("S111", 1, "in", ""),
    ("S112", 1, "in", ""),
    ("S113", 1, "flag", "flag: seen not careful"),
    ("S114", 1, "out", "left out: exp1e (P0 mixed in)"),
    ("S115", 1, "out", "left out: exp1e (P0 mixed in)"),
    ("S116", 1, "out", "left out: exp1e (P0 mixed in)"),
    ("S117", 1, "out", "left out: exp1e (P0 mixed in)"),
    ("S118", 1, "in", ""),
    ("S119", 1, "out", "excluded: left 4 kHz screen"),
    ("S120", 1, "in", ""),
    ("S122", 1, "in", ""),
    ("S123", 1, "in", ""),
    ("S124", 1, "in", ""),
    ("S125", 1, "in", ""),
    ("S126", 1, "in", ""),
    ("S128", 2, "in", ""),
    ("S135", 1, "in", ""),
]
STEPS = [("sync_0", 0), ("frozen_5", 5), ("frozen_10", 10), ("frozen_20", 20), ("frozen_40", 40)]
INK, OUT, FLAG = "#1f2a36", "#b03030", "#b07a00"


def load(code, ses):
    d = ROOT / "data" / code / f"tcmr_session_{ses:02d}"
    meta = json.loads((d / "session.json").read_text())
    sm = json.loads((d / "summary.json").read_text())
    z = np.load(d / f"bootstrap_{code}.npz")
    draw = {str(n): z["draws"][:, i] for i, n in enumerate(z["names"])}
    return VERSION.get(meta["config_hash"], meta["config_hash"][:6]), sm["cmr_db"], draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    n = len(LISTENERS)
    cols = 6
    rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.15, rows * 2.0), sharex=True, sharey=True)
    xs = np.arange(len(STEPS) + 1)
    for ax, (code, ses, status, note) in zip(axs.flat, LISTENERS):
        ver, cmr, draw = load(code, ses)
        keys = [k for k, _ in STEPS] + (["none_0"] if "none_0" in cmr else [])
        col = OUT if status == "out" else INK
        for i, k in enumerate(keys):
            b = draw[f"rand_{k}"] - draw[f"co_{k}"]
            q = np.nanpercentile(b, [2.5, 12.5, 87.5, 97.5])
            ax.vlines(xs[i], q[0], q[3], color=col, lw=0.8, alpha=0.8)
            ax.vlines(xs[i], q[1], q[2], color=col, lw=3.0, alpha=0.8)
        y = [cmr[k] for k, _ in STEPS]
        ax.plot(xs[:5], y, "-", color=col, lw=1.2)
        ax.plot(xs[:5], y, "o", color=col, mfc="white", ms=4, zorder=3)
        if "none_0" in cmr:
            ax.plot([xs[5]], [cmr["none_0"]], "s", color=col, mfc="white", ms=4, zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
        drop = cmr["sync_0"] - cmr["frozen_40"]
        ax.set_title(f"{code}  {ver}   drop {drop:+.1f}", fontsize=7.5, loc="left",
                     color=OUT if status == "out" else INK)
        if status == "out":
            ax.set_facecolor("#f6e7e7")
        if note:
            ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=5.6,
                    color=OUT if status == "out" else FLAG)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.5)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", "5", "10", "20", "40", "P0"])
    for ax in axs[:, 0]:
        ax.set_ylabel("CMR (dB)", fontsize=7)
    fig.suptitle("Exp 1, every listener: CMR (random - comodulated) by onset step (ms). "
                 "Red, shaded: not in the main set (c, d, f without S119); orange note: flagged, kept.",
                 fontsize=8, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Bars: 75% and 95% intervals (2000 re-run staircases per session). "
             "Square: P0 (no precursors), exp1e/exp1f only. drop = CMR at 0 minus CMR at 40 ms. "
             "Levels uncalibrated.", fontsize=6, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=200)
    fig.savefig(a.out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
