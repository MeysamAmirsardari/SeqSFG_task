"""Exp 2 (B+) session against the four accounts' predictions.

A: shear cost (co threshold minus the all-S co threshold of the same length) for SSSSA, AAAAS and
   AAAAA (five precursors) and A (one precursor), each track's reversal mean as a dot, the fitted
   value as a bar, and the predictions of each account as markers. E = Exp 1's kept-vs-lost effect
   at 20 ms (3.2 dB); "build-up" scales it by the share of A, "rhythm" leaves SSSSA/AAAAS open.
B: CMR (rand minus co, same block) for every comodulated condition, tracks as dots.

Run: .venv/bin/python figures/tcmr/plot_exp2_pilot.py data/P00/tcmr_session_06 [more sessions]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcmr.analysis import summarize  # noqa: E402

E = 3.2
SEQS = [("SSSSA", "SSSSS"), ("AAAAS", "SSSSS"), ("AAAAA", "SSSSS"), ("A", "S")]
PRED = {  # account -> predicted shear cost per sequence (None = either way)
    "build-up": {"SSSSA": E / 5, "AAAAS": 4 * E / 5, "AAAAA": E, "A": E / 2},
    "latest burst": {"SSSSA": E, "AAAAS": 0, "AAAAA": E, "A": E},
    "reset by change": {"SSSSA": 0, "AAAAS": 0, "AAAAA": E, "A": E},
    "rhythm": {"SSSSA": None, "AAAAS": None, "AAAAA": E, "A": 0},
    "any A, sticks": {"SSSSA": E, "AAAAS": E, "AAAAA": E, "A": E},  # asynchronous context destroys release
}
PCOL = {"build-up": "#2b6cb0", "latest burst": "#c05621", "reset by change": "#2f855a", "rhythm": "#6b46c1",
        "any A, sticks": "#1a202c"}
PMARK = {"build-up": "o", "latest burst": "s", "reset by change": "D", "rhythm": "^", "any A, sticks": "X"}
CO = ["SSSSS", "AAAAA", "SSSSA", "AAAAS", "S", "A"]


def key(env, seq):
    return f"{env}_{seq}_{'20' if 'A' in seq else '0'}"


def main(folders):
    for f in folders:
        f = Path(f)
        s = summarize(f)
        th, rv = s["thresholds_db"], s["reversal_thresholds_db"]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})

        for i, (seq, ref) in enumerate(SEQS):
            x = i + (0.5 if seq == "A" else 0)
            obs = th[key("co", seq)] - th[key("co", ref)]
            a.bar(x, obs, 0.5, color="#a0aec0", zorder=1)
            ref_m = np.mean([u for u in rv[key("co", ref)] if u is not None])
            for v in [u for u in rv[key("co", seq)] if u is not None]:
                a.plot(x + np.random.default_rng(int(v * 10)).uniform(-.1, .1), v - ref_m, "o",
                       mfc="white", mec="#1a202c", ms=6, zorder=3)
            for j, (acc, p) in enumerate(PRED.items()):
                xx = x + 0.32 + 0.06 * j
                if p[seq] is None:
                    a.plot([xx, xx], [0, E], color=PCOL[acc], lw=2, alpha=.6)
                else:
                    a.plot(xx, p[seq], PMARK[acc], color=PCOL[acc], ms=7)
        a.axhline(0, color="k", lw=.8)
        a.axvline(3.25, color="k", ls=":", lw=.8)
        a.set_xticks([0, 1, 2, 3.5], ["SSSSA\nvs SSSSS", "AAAAS\nvs SSSSS", "AAAAA\nvs SSSSS", "A\nvs S"])
        a.set_ylabel("shear cost (dB)  + = harder than in sync")
        a.set_title("A  Shear cost: observed (bar, dots = tracks) vs predicted", loc="left", fontsize=10)
        lo = min(a.get_ylim()[0], -1)
        top = max(E, a.get_ylim()[1]) + 1.2                   # never cut off a bar or a track
        a.set_ylim(lo, top)
        a.text(1.2, top - .4, "5 precursors", ha="center", fontsize=8)
        a.text(3.67, top - .4, "1 precursor", ha="center", fontsize=8)
        hs = [plt.Line2D([], [], ls="none", marker=PMARK[k], color=PCOL[k], ms=7, label=k) for k in PRED]
        hs[3] = plt.Line2D([], [], marker=PMARK["rhythm"], color=PCOL["rhythm"], ms=7,
                           label="rhythm (bar: either way)")
        a.legend(handles=hs, title="account predicts", fontsize=8, title_fontsize=8, frameon=False,
                 loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)

        for i, seq in enumerate(CO):
            x = i + (0.5 if len(seq) == 1 else 0)
            rand = key("rand", "S" * len(seq))
            cmr = th[rand] - th[key("co", seq)]
            col = "#2b6cb0" if seq.endswith("S") else "#c05621"
            b.bar(x, cmr, 0.6, color=col, alpha=.75)
            for v in [u for u in rv[key("co", seq)] if u is not None]:
                b.plot(x, np.mean([u for u in rv[rand] if u is not None]) - v, "o", mfc="white", mec="#1a202c", ms=5)
            b.text(x, max(cmr, 0) + .25, f"{cmr:+.1f}", ha="center", fontsize=8)
        b.axhline(0, color="k", lw=.8)
        b.axhline(3.5, color="#718096", ls="--", lw=.8)
        b.text(5.6, 3.6, "Exp 1 sync CMR", fontsize=7, color="#4a5568", ha="right", va="bottom")
        b.axvline(3.75, color="k", ls=":", lw=.8)
        b.set_xticks([0, 1, 2, 3, 4.5, 5.5], CO)
        b.set_ylabel("CMR (dB)  = rand - co")
        b.set_title("B  Masking release (blue: last precursor in sync)", loc="left", fontsize=10)

        fig.suptitle(f"{s['code']}  Exp 2 (B+)  {f.name}, {s['duration_min']:.0f} min, "
                     f"practice {s['practice_correct']}", fontsize=11)
        fig.tight_layout()
        out = Path(__file__).parent / "exp2_pilot"
        out.mkdir(exist_ok=True)
        p = out / f"{s['code']}_{f.name}.png"
        fig.savefig(p, dpi=160)
        fig.savefig(p.with_suffix(".pdf"))
        print(p)


if __name__ == "__main__":
    main(sys.argv[1:] or ["data/P00/tcmr_session_06"])
