"""Exp 2 (B+) across listeners: CMR per condition and shear costs, each listener as a point and
the mean of the naive listeners as bars. The experimenter's own sessions are drawn but kept out of
the mean. Excluded listeners (data-quality rule, tcmr/README.md) are skipped; --with-excluded puts
them in, for the check that is reported alongside, and writes group_exp2_with_excluded.png.
--include=S139 puts in only the named ones and writes group_exp2_with_S139.png.
Run: .venv/bin/python figures/tcmr/plot_exp2_group.py data/P00/tcmr_session_06 data/S127/tcmr_session_01 ...
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcmr.analysis import summarize  # noqa: E402

CMR = ["SSSSS_0", "AAAAA_20", "SSSSA_20", "AAAAS_20", "S_0", "A_20"]
COST = ["shear_cost_AAAAA_20_db", "shear_cost_SSSSA_20_db", "shear_cost_AAAAS_20_db", "shear_cost_A_20_db"]
COST_LAB = ["AAAAA", "SSSSA", "AAAAS", "A\n(one precursor)"]
NOT_NAIVE = {"P00", "DEMO", "S106", "S133"}
EXCLUDED = {"S130": "rule 4: 10.9% of trials skipped by pausing",
            "S139": "failed the practice gate 3 times (3, 3, 5 of 8), run anyway"}
LCOL = ["#1a202c", "#2b6cb0", "#2f855a", "#6b46c1", "#319795", "#4a5568", "#b7791f", "#d53f8c", "#68a50f", "#9f7aea", "#00a3c4", "#822727"]
LMARK = ["o", "s", "D", "^", "v", "P", "X", "*", "<", ">", "h", "p"]
OUT = Path("figures/tcmr/exp2_pilot/group_exp2.png")


def main(args):
    with_excl = "--with-excluded" in args
    include = set(EXCLUDED) if with_excl else {c for a in args if a.startswith("--include=") for c in a[10:].split(",")}
    out = OUT.with_name("group_exp2_with_excluded.png" if with_excl else
                        f"group_exp2_with_{'_'.join(sorted(include))}.png") if include else OUT
    folders = [f for f in args if not f.startswith("--")]
    rows = []
    for f in folders:
        s = summarize(Path(f))
        if s["code"] in EXCLUDED and s["code"] not in include:
            print(f"{s['code']} excluded ({EXCLUDED[s['code']]})")
            continue
        rows.append((s["code"], [s["cmr_db"].get(k, np.nan) for k in CMR],
                     [s["contrasts_db"].get(k, np.nan) for k in COST]))
    naive = [r for r in rows if r[0] not in NOT_NAIVE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for ax, idx, labels, title, ylab in [
            (a, 1, [c.split("_")[0] for c in CMR], "CMR by precursor sequence", "CMR (dB), random minus comodulated"),
            (b, 2, COST_LAB, "Cost of shear vs all in sync (comodulated)", "threshold change (dB), + = harder")]:
        x = np.arange(len(labels))
        if naive:
            m = np.nanmean([r[idx] for r in naive], axis=0)
            ax.bar(x, m, 0.6, color="#9fc5e8", label=f"mean of naive listeners (n = {len(naive)})")
            for xi, v in zip(x, m):
                ax.text(xi, v + (0.3 if v >= 0 else -0.3), f"{v:+.1f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8)
        for j, (code, cmr, cost) in enumerate(rows):
            vals = cmr if idx == 1 else cost
            pilot = code in NOT_NAIVE
            col = "#888" if pilot else LCOL[j % len(LCOL)]
            ax.plot(x + (j - (len(rows) - 1) / 2) * 0.08, vals, LMARK[j % len(LMARK)], ms=6,
                    mfc="white" if pilot else col, mec=col,
                    label=f"{code} (your pilot)" if pilot else code)
        allv = [v for r in rows for v in r[idx] if np.isfinite(v)]
        ax.set_ylim(min(min(allv), 0) - 0.8, max(max(allv), 0) + 1.3)
        ax.axhline(0, color="k", lw=0.8)
        if idx == 1:
            ax.axvline(3.5, color="#999", ls=":", lw=1)
            ax.text(1.5, ax.get_ylim()[1], "five precursors", ha="center", va="top", fontsize=8, color="#555")
            ax.text(4.5, ax.get_ylim()[1], "one precursor\n(last block)", ha="center", va="top", fontsize=8, color="#555")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(ylab, fontsize=9); ax.set_title(title, fontsize=10.5, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    fig.suptitle("Exp 2 (B+, tcmr_exp2) so far; S = in sync, A = sheared at the 20-ms step"
                 + (f" (check, with {', '.join(c for c in EXCLUDED if c in include)})" if include else ""), fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(out)
    for code, cmr, cost in rows:
        print(code, "CMR", " ".join(f"{k.split('_')[0]} {v:+.1f}" for k, v in zip(CMR, cmr)),
              "| cost", " ".join(f"{l.split()[0]} {v:+.1f}" for l, v in zip(COST_LAB, cost)))


if __name__ == "__main__":
    main(sys.argv[1:])
