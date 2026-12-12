"""Two ways to shift a flanker, on our own stimulus (one seed, precursor 3 close up).

  noise moved with the gate   Exp 1 as played (tcmr_exp1f, frozen order) and the how-many pilot
                              (tcmr_exp2k): the flanker's burst is the tone band's noise, moved by
                              its offset
  gates moved, noise aligned  Christiansen & Oxenham (2014): the flanker's burst is a window cut
                              from the same noise at its own time. Drawn here from a 100-ms burst
                              of sync with the same seed (every burst is the start of the same 1-s
                              noise whatever its length), seen through the moved 50-ms gate.

The 500-Hz flanker sits 10 ms late (Exp 1's 5-ms step, slot +2) or 40 ms late (Exp 1's 20-ms step,
slot +2; the pilot's shift); the tone band (1 kHz) is the same in all four panels.

Run: .venv/bin/python literature/tcmr_envelope_rules.py -> literature/tcmr_envelope_rules_2026-12-08.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import hilbert  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tcmr.config import Condition, Config, validate  # noqa: E402
from tcmr.stimulus import build, envelope  # noqa: E402

EXP1 = validate(Config.load(ROOT / "tcmr" / "configs" / "tcmr_exp1f.json"))
EXP2K = validate(Config.load(ROOT / "tcmr" / "configs" / "tcmr_exp2k.json"))
SEED = (20261208, 7)
FLANK, TONE = 1, 2                     # 500 Hz and the tone band (1 kHz)
OUT = ROOT / "literature" / "tcmr_envelope_rules_2026-12-08.png"


def envs(cfg, cond, orders):
    tr, _, stem = build(cfg, cond, None, SEED, n_intervals=1, orders=orders, stems=True)
    assert tuple(tr.seed) == SEED
    sr = cfg.sample_rate
    t_ms = (np.arange(stem.shape[1]) / sr - 0.05 - cfg.lead_ms / 1000) * 1000
    return t_ms, np.abs(hilbert(stem[:5], axis=1)) / cfg.uncal_peak_60db


def aligned(lag):
    """Gates moved, noise aligned: the 500-Hz flanker cut from sync's noise lag ms late."""
    sr = EXP1.sample_rate
    nb = int(round(EXP1.burst_ms / 1000 * sr))
    t, e = envs(EXP1, Condition("co", "sync", 0.0), None)
    _, _, long_ = build(EXP1.replace(burst_ms=100.0), Condition("co", "sync", 0.0), None, SEED,
                        n_intervals=1, stems=True)
    gate = envelope(np.arange(nb) / sr, EXP1.burst_ms / 1000, EXP1.ramp_ms / 1000)
    flank = np.zeros(long_.shape[1])
    for j in range(EXP1.n_precursors):
        s = int(round((0.05 + EXP1.lead_ms / 1000 + j * EXP1.noi_ms / 1000 + lag / 1000) * sr))
        flank[s:s + nb] = long_[FLANK, s:s + nb] * gate
    e = e.copy()
    e[FLANK] = np.abs(hilbert(flank))[:e.shape[1]] / EXP1.uncal_peak_60db
    return t, e


def main():
    order = [[-1, 2, 0, -2, 1]]                       # Exp 1: the 500-Hz flanker at slot +2
    shift = [[0, 1, 0, 0, 0]]                         # pilot: the 500-Hz flanker moved later
    rows = [("Noise moved with the gate (Exp 1 as played; the pilot)",
             [envs(EXP1, Condition("co", "frozen", 5.0), order), envs(EXP2K, Condition("co", "shift1", 40.0), shift)]),
            ("Gates moved, noise aligned (Christiansen & Oxenham 2014)", [aligned(10), aligned(40)])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharey=True)
    for i, (title, panels) in enumerate(rows):
        for c, ((t, e), lag) in enumerate(zip(panels, (10, 40))):
            ax = axes[i, c]
            w = (t > 380) & (t < 520)
            ax.axvspan(400 + lag, 450, color="#e8eef7", zorder=0)
            ax.plot(t[w], e[TONE][w], color="#111111", lw=3, label="1 kHz, tone band (in place)")
            ax.plot(t[w], e[FLANK][w], color="#3f8fc5", lw=1.8, label="500 Hz flanker (moved later)")
            note = ("same envelope at the same moment\nwhile both sound (shaded)" if i else
                    f"the same envelope {lag} ms later:\ndifferent at every moment")
            ax.text(0.98, 0.96, note, transform=ax.transAxes, ha="right", va="top", fontsize=9)
            ax.set_xlim(380, 520)
            ax.set_ylim(0, 2.7)
            ax.set_title(f"{title}\nflanker {lag} ms late" + (" (Exp 1, 5-ms step)" if c == 0 and i == 0 else
                                                               " (the pilot: 1 flanker moved)" if i == 0 else ""),
                         fontsize=9.5, loc="left")
            ax.set_xlabel("precursor 3 (ms)", fontsize=9)
            if c == 0:
                ax.set_ylabel("envelope\n(1 = band's long-term rms)", fontsize=9)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    fig.suptitle("Two ways to shift a flanker",
                 fontsize=12, x=0.05, ha="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9,
               frameon=False, bbox_to_anchor=(0.99, 0.995))
    fig.text(0.05, 0.005, "One seed: the tone band is the same in all four panels.\nShaded: where the flanker's "
             "burst overlaps the tone band's (40 of 50 ms at a 10-ms lag, 10 of 50 ms at 40 ms).", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(OUT, dpi=140)
    print(OUT)


if __name__ == "__main__":
    main()
