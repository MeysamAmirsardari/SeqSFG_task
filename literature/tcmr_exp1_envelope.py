"""Exp 1 envelopes: one interval of three Exp 1 conditions, drawn by the session's own code
(tcmr.stimulus.build, preset tcmr_exp1f) with one seed, no tone.

  co sync       every burst a fresh 20-Hz-wide noise, the same noise in all five bands
  co frozen     the same noise as co sync (same seed), each flanker's bursts moved by its slot
                x dT; the envelope moves with the gate
  rand sync     every band its own noise

Rows: the five envelopes over the interval; precursor 3 close up, all five on one axis; the level
of each burst (the comodulation across bursts).

Run: .venv/bin/python literature/tcmr_exp1_envelope.py -> literature/tcmr_exp1_envelope_2026-12-08.png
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
from tcmr.stimulus import build  # noqa: E402

CFG = validate(Config.load(ROOT / "tcmr" / "configs" / "tcmr_exp1f.json"))
SEED = (20261208, 7)
DT = 10.0
ORDER = [-1, 2, 0, -2, 1]            # slot by band (250 .. 4000 Hz) x dT: one frozen order
PRE_S = 0.05                         # silence before the interval (stimulus.build)
OUT = ROOT / "literature" / "tcmr_exp1_envelope_2026-12-08.png"

NAMES = ["250 Hz", "500 Hz", "1 kHz (tone band)", "2 kHz", "4 kHz"]
SHORT = ["250", "500", "1k", "2k", "4k"]
COL = ["#9ecae1", "#3f8fc5", "#111111", "#41ab8d", "#1b6e5a"]
PANELS = [("co", "sync", 0.0, None, "Comodulated, in sync (co sync)"),
          ("co", "frozen", DT, [ORDER], f"Comodulated, sheared: {DT:g}-ms step (co frozen)"),
          ("rand", "sync", 0.0, None, "Random envelopes, in sync (rand sync)")]


def render(env, arr, dt, orders):
    tr, _, stem = build(CFG, Condition(env, arr, dt), None, SEED, n_intervals=1,
                        orders=orders, stems=True)
    assert tuple(tr.seed) == SEED                      # not redrawn: one noise for all three
    sr = CFG.sample_rate
    amp = CFG.uncal_peak_60db * 10 ** ((CFG.band_db - 60) / 20)    # sine peak at the band level
    nb = int(round(CFG.burst_ms / 1000 * sr))
    t0 = PRE_S + CFG.lead_ms / 1000                    # the unshifted first precursor
    t_ms = (np.arange(stem.shape[1]) / sr - t0) * 1000
    envs = np.abs(hilbert(stem[:5], axis=1)) / amp     # 1 = the band's long-term rms envelope
    slots = tr.slots[0] if tr.slots else [[0] * 5] * CFG.n_precursors
    onsets = [[j * CFG.noi_ms + slots[j][b] * dt for j in range(CFG.n_precursors)]
              + [CFG.n_precursors * CFG.noi_ms] for b in range(5)]
    lev = np.zeros((5, CFG.n_precursors + 1))
    for b in range(5):
        for j, on in enumerate(onsets[b]):
            i0 = int(round((t0 + on / 1000) * sr))
            seg = stem[b, i0:i0 + nb]
            lev[b, j] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) / (amp / np.sqrt(2)))
    return t_ms, envs, onsets, lev


def main():
    data = [render(*p[:4]) for p in PANELS]
    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[2.3, 1.35, 1.05], hspace=0.42, wspace=0.12)
    gap = 2.6
    for c, ((env, arr, dt, orders, title), (t_ms, envs, onsets, lev)) in enumerate(zip(PANELS, data)):
        # A: the five envelopes over the interval
        ax = fig.add_subplot(gs[0, c])
        for on in onsets[2]:
            ax.axvline(on, color="0.85", lw=0.8, zorder=0)
        ax.axvspan(1000, 1050, color="#e8eef7", zorder=0)
        for b in range(5):
            ax.plot(t_ms, envs[b] + b * gap, color=COL[b], lw=1.6 if b == 2 else 1.2)
            if arr == "frozen" and b != 2:
                ax.text(1095, b * gap + 0.35, f"{ORDER[b] * dt:+g} ms", fontsize=8.5,
                        color=COL[b], va="center")
        ax.set_xlim(-80, 1150 if arr == "frozen" else 1080)
        ax.set_ylim(-0.3, 4 * gap + 2.4)
        ax.set_yticks([b * gap for b in range(5)])
        ax.set_yticklabels(NAMES if c == 0 else [""] * 5, fontsize=9)
        ax.set_xlabel("time from the first precursor (ms)", fontsize=9)
        ax.set_title(title, fontsize=11, loc="left")
        ax.text(1025, 4 * gap + 2.0, "final burst", ha="center", fontsize=8, color="#3b5b8c")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        # B: precursor 3 close up, the five envelopes on one axis
        ax = fig.add_subplot(gs[1, c])
        win = (t_ms > 360) & (t_ms < 540)
        for b in (0, 1, 3, 4, 2):
            lab = NAMES[b] if arr != "frozen" else (f"{NAMES[b]}  {ORDER[b] * dt:+g} ms" if b != 2
                                                     else "1 kHz (tone band)  0")
            ax.plot(t_ms[win], envs[b][win], color=COL[b], lw=3.2 if b == 2 else 1.4,
                    ls="-" if b == 2 or env == "rand" or arr == "frozen" else (0, (4, 3)),
                    label=lab, zorder=3 if b != 2 else 2)
        note = {"sync": "all five bands: one and the same curve",
                "frozen": "the same curve, moved with each band's gate"}[arr] if env == "co" else \
            "each band its own curve"
        ax.set_title(note, fontsize=9.5, loc="left")
        if arr == "frozen":
            ax.legend(fontsize=7.5, frameon=False, loc="upper right", handlelength=1.6)
        ax.set_xlim(360, 540)
        ax.set_ylim(0, None)
        ax.set_xlabel("precursor 3, close up (ms)", fontsize=9)
        if c == 0:
            ax.set_ylabel("envelope\n(1 = band's long-term rms)", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        # C: level of every burst
        ax = fig.add_subplot(gs[2, c])
        x = np.arange(1, CFG.n_precursors + 2)
        for b in (0, 1, 3, 4, 2):
            ax.plot(x, lev[b], "o-", color=COL[b], lw=3.0 if b == 2 else 1.3, ms=6 if b == 2 else 4,
                    zorder=2 if b == 2 else 3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"P{j}" for j in range(1, CFG.n_precursors + 1)] + ["final"], fontsize=9)
        ax.set_ylim(-14, 6)
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
        txt = "the same level sequence in all five bands" if env == "co" else \
            "each band its own level sequence"
        ax.text(0.02, 0.06, txt, transform=ax.transAxes, fontsize=9)
        if c == 0:
            ax.set_ylabel("burst level (dB re\nlong-term level)", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Exp 1: what the envelopes do (one interval, no tone; drawn by the session's own code, "
                 "preset tcmr_exp1f, one seed for all three)", fontsize=12.5, x=0.06, ha="left")
    fig.text(0.06, 0.012,
             "Each burst is a fresh 20-Hz-wide noise, 50 ms with 10-ms ramps, at its natural level, so "
             "burst levels vary. Comodulated: all five bands get the same noise in each burst (same "
             "envelope shape and level).\nSheared: same noise as in sync (same seed); each flanker's "
             f"bursts move with their gate, here 250 Hz {ORDER[0] * DT:+g}, 500 Hz {ORDER[1] * DT:+g}, "
             f"2 kHz {ORDER[3] * DT:+g}, 4 kHz {ORDER[4] * DT:+g} ms, the tone band at 0. The final "
             "burst is synchronous in every condition.", fontsize=9, va="bottom")
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
