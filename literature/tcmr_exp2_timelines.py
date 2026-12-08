"""Timelines of the three Exp 2 options of 2026-12-03, drawn to scale from the stimulus parameters.

A  Stretch: one precursor cycle. Is the limit a fixed lag or a fraction of the burst?
B  Switch: whole intervals. Does the last precursor, the majority, or the change set the grouping?
C  Gate or envelope: one cycle with the noise envelope drawn inside each burst. Must the onsets
   line up, or the fluctuations inside the bursts?

Bands as in tcmr: 250-4000 Hz, tone band 1000 Hz at slot 0, flankers at slots -2..+2 in one
frozen order. Predictions come from literature/tcmr_exp2_predictions.py and the design notes in
literature/tcmr_exp2_options_2026-12-03.md.

Run: .venv/bin/python literature/tcmr_exp2_timelines.py
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).with_name("tcmr_exp2_options_2026-12-03.png")
W, H = 180.0, 246.0                     # figure size, mm
BANDS = ["250", "500", "1000", "2000", "4000"]
TONE = 2
ORDER = [1, -2, 0, 2, -1]               # one frozen order: slot by band, tone band at 0
TONE_C = "#0b2545"                      # tone band
FLANK_C = "#3d6fa3"                     # flankers
SHEAR_C = "#a7c7e7"                     # flankers of a sheared precursor (B)
FINAL_C = "#7a7a7a"                     # final burst, the same in every condition
KEPT_C, LOST_C = "#0b2545", "#8a8a8a"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "xtick.major.size": 2.5, "xtick.labelsize": 6.5})


def axes(fig, x, y, w, h):
    """Axes placed in mm from the top-left corner."""
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def gate(t, dur, ramp=10.0):
    g = np.zeros_like(t)
    on = (t >= 0) & (t < ramp)
    top = (t >= ramp) & (t <= dur - ramp)
    off = (t > dur - ramp) & (t <= dur)
    g[on] = np.sin(0.5 * np.pi * t[on] / ramp) ** 2
    g[top] = 1.0
    g[off] = np.sin(0.5 * np.pi * (dur - t[off]) / ramp) ** 2
    return g


def burst(ax, onset, dur, y, color, h=0.75):
    t = np.linspace(onset, onset + dur, 400)
    ax.fill_between(t, y, y + h * gate(t - onset, dur), color=color, lw=0)


def tone_mark(ax, onset, dur, y, h=0.75):
    t = np.linspace(onset + 4, onset + dur - 4, 200)
    ax.plot(t, y + h / 2 + 0.22 * np.sin(2 * np.pi * (t - onset) / 7.0), color="black", lw=0.6)


def clean(ax, xlim, ylim, xticks):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(xticks)


def band_labels(ax, ys, x=-0.02):
    for b, y in enumerate(ys):
        ax.text(x, y, BANDS[b], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=6, color=TONE_C if b == TONE else "black",
                fontweight="bold" if b == TONE else "normal")


# ---------------------------------------------------------------- shared noise for panel C
K = np.arange(-10, 11)                  # 20-Hz baseband, 1-Hz bins, as in tcmr/stimulus.py


def noise_env(spec, t_ms):
    z = (spec[None, :] * np.exp(2j * np.pi * K[None, :] * t_ms[:, None] / 1000)).sum(1)
    return np.abs(z)


def pick_noise():
    """A draw whose envelope has two or three clear peaks well inside the tone band's burst."""
    t = np.arange(0, 150, 0.5)
    inner = (t >= 25) & (t <= 125)
    for seed in range(500):
        re_im = np.random.default_rng(seed).normal(size=(2, K.size))
        spec = re_im[0] + 1j * re_im[1]
        e = noise_env(spec, t)
        pk = [i for i in range(1, e.size - 1)
              if inner[i] and e[i] > e[i - 1] and e[i] >= e[i + 1] and e[i] > 0.6 * e.max()]
        if not 2 <= len(pk) <= 3 or np.diff(t[pk]).min() < 40:
            continue
        if all(e[a:b].min() < 0.45 * min(e[a], e[b]) for a, b in zip(pk[:-1], pk[1:])):
            return spec, t[pk]
    raise RuntimeError("no suitable draw")


def main():
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ys = [b * 1.0 for b in range(5)]

    # ------------------------------------------------------------ A  Stretch
    fig.text(4 / W, 1 - 6 / H, "A   Stretch: is the limit a fixed lag, or a fraction of the burst?",
             fontsize=8.5, fontweight="bold", va="center")
    fig.text(4 / W, 1 - 10.5 / H, "One precursor cycle of five, 4 Hz. Dotted lines: the tone band's "
             "burst. Exp 1 (left) lost CMR here.", fontsize=6.5, va="center", color="#333333")
    cases = [(50, 10, "Exp 1 geometry: 50-ms bursts, 10-ms step"),
             (150, 10, "150-ms bursts, the same 10-ms step"),
             (150, 30, "150-ms bursts, step scaled to 30 ms")]
    preds = ["measured in Exp 1: CMR gone (0.4 dB)",
             "fixed lag: lost   |   fraction: kept",
             "fixed lag: lost   |   fraction: lost, as Exp 1"]
    x0, wA, gap = 16, 50, 6
    for i, (dur, step, title) in enumerate(cases):
        ax = axes(fig, x0 + i * (wA + gap), 17, wA, 30)
        for b in range(5):
            burst(ax, ORDER[b] * step, dur, ys[b], TONE_C if b == TONE else FLANK_C)
        for x in (0, dur):
            ax.axvline(x, color=TONE_C, lw=0.5, ls=(0, (1, 1.5)), zorder=0)
        clean(ax, (-75, 225), (-0.2, 4.9), [0, 100, 200])
        ax.set_xlabel("ms", fontsize=6, labelpad=1)
        lag = np.mean([abs(s) * step for s in ORDER if s])
        ov = np.mean([max(0.0, 1 - abs(s) * step / dur) for s in ORDER if s])
        ax.set_title(title, fontsize=6.8, pad=3)
        ax.text(0.5, -0.36, f"mean lag {lag:.0f} ms   |   overlap {ov:.0%}", transform=ax.transAxes,
                ha="center", fontsize=6.5)
        ax.text(0.5, -0.50, preds[i], transform=ax.transAxes, ha="center", fontsize=6.5,
                color=TONE_C, style="italic")
        if i == 0:
            band_labels(ax, [y + 0.37 for y in ys])

    # ------------------------------------------------------------ B  Switch
    yB = 74
    fig.text(4 / W, 1 - yB / H, "B   Switch: does the last precursor, the majority, or the change "
             "set the grouping?", fontsize=8.5, fontweight="bold", va="center")
    fig.text(4 / W, 1 - (yB + 4.5) / H, "Whole interval, Exp 1 stimuli (50-ms bursts, 5 Hz). S: synchronous precursor; "
             "A: sheared at the 20-ms step (light). Grey: the final burst, with the tone.",
             fontsize=6.5, va="center", color="#333333")
    rows = [("P0", "", "no precursors: the missing Exp 1 control"),
            ("SSSSS", "SSSSS", "= Exp 1 sync"),
            ("AAAAA", "AAAAA", "= Exp 1, 20-ms step"),
            ("SSSSA", "SSSSA", "last precursor sheared"),
            ("AAAAS", "AAAAS", "last precursor synchronous")]
    table = {"P0": ["baseline"] * 3,
             "SSSSS": ["kept", "kept", "kept"],
             "AAAAA": ["lost", "lost", "lost"],
             "SSSSA": ["kept", "lost", "= P0"],
             "AAAAS": ["lost", "kept", "= P0"]}
    axB = axes(fig, 4, yB + 9, 172, 88)
    step, dur, noi, rowh = 20, 50, 200, 6.6
    n = len(rows)
    for r, (name, pat, note) in enumerate(rows):
        y0 = (n - 1 - r) * rowh
        for j, p in enumerate(pat):
            for b in range(5):
                s = ORDER[b] * step if p == "A" else 0
                c = TONE_C if b == TONE else (SHEAR_C if p == "A" else FLANK_C)
                burst(axB, j * noi + s, dur, y0 + ys[b] * 0.95, c, h=0.72)
        for b in range(5):
            burst(axB, 5 * noi, dur, y0 + ys[b] * 0.95, FINAL_C, h=0.72)
        tone_mark(axB, 5 * noi, dur, y0 + ys[TONE] * 0.95, h=0.72)
        axB.text(-400, y0 + 2.6, name, fontsize=8, fontweight="bold", va="center")
        axB.text(-400, y0 + 1.2, note, fontsize=6.3, va="center", color="#333333")
        for k, v in enumerate(table[name]):
            col = KEPT_C if v == "kept" else LOST_C
            axB.text(1215 + k * 140, y0 + 2.0, v, ha="center", va="center", fontsize=7,
                     color=col, fontweight="bold" if v == "kept" else "normal")
        if r < n - 1:
            axB.axhline(y0 - 0.85, xmin=0.0, xmax=1.0, color="#dddddd", lw=0.5)
    for k, h in enumerate(["build-up", "recency", "reset"]):
        axB.text(1215 + k * 140, n * rowh - 0.6, h, ha="center", va="bottom", fontsize=6.8,
                 fontweight="bold")
    axB.text(1355, n * rowh + 1.3, "predicted CMR, by account", ha="center", va="bottom",
             fontsize=6.5, color="#333333")
    clean(axB, (-400, 1560), (-1.2, n * rowh + 3.2), [0, 200, 400, 600, 800, 1000])
    axB.spines["bottom"].set_bounds(0, 1050)
    axB.set_xlabel("ms from the first precursor", fontsize=6, labelpad=1)
    axB.xaxis.set_label_coords(0.37, -0.07)
    for b in range(5):                            # band names once, next to the SSSSS row
        axB.text(-25, (n - 2) * rowh + ys[b] * 0.95 + 0.36, BANDS[b], ha="right", va="center",
                 fontsize=5.5, color=TONE_C if b == TONE else "#333333")

    # ------------------------------------------------------------ C  Gate or envelope
    yC = 182
    fig.text(4 / W, 1 - yC / H, "C   Gate or envelope: must the onsets line up, or the fluctuations "
             "inside the bursts?", fontsize=8.5, fontweight="bold", va="center")
    fig.text(4 / W, 1 - (yC + 4.5) / H, "One cycle, 150-ms bursts at 4 Hz, 20-ms step; the shared "
             "noise envelope is drawn inside each burst. Dotted lines: the tone band's envelope peaks.",
             fontsize=6.5, va="center", color="#333333")
    spec, peaks = pick_noise()
    t = np.arange(-80, 235, 0.25)
    emax = noise_env(spec, np.arange(-200, 400, 0.5)).max()
    cond = [(False, False, "sync", "every account: kept"),
            (True, False, "gates shifted, noise aligned", "onsets: lost  |  envelopes: kept"),
            (False, True, "gates synchronous, noise delayed", "onsets: kept  |  envelopes: lost"),
            (True, True, "both shifted (as in Exp 1)", "onsets: lost  |  envelopes: lost")]
    x0, wC, gap = 16, 37.5, 4.5
    for i, (gs, es, title, pred) in enumerate(cond):
        ax = axes(fig, x0 + i * (wC + gap), yC + 10, wC, 30)
        for b in range(5):
            s = ORDER[b] * 20
            g, e = (s if gs else 0), (s if es else 0)
            env = noise_env(spec, t - e) / emax * gate(t - g, 150.0)
            ax.fill_between(t, ys[b], ys[b] + 0.85 * env, color=TONE_C if b == TONE else FLANK_C,
                            lw=0)
        for p in peaks:
            ax.axvline(p, color="#555555", lw=0.5, ls=(0, (1, 1.5)), zorder=0)
        clean(ax, (-60, 215), (-0.2, 4.95), [0, 100, 200])
        ax.set_xlabel("ms", fontsize=6, labelpad=1)
        ax.set_title(title, fontsize=6.6, pad=3)
        ax.text(0.5, -0.33, pred, transform=ax.transAxes, ha="center", fontsize=6.3,
                color=TONE_C, style="italic")
        if i == 0:
            band_labels(ax, [y + 0.4 for y in ys])

    fig.text(4 / W, 1 - 240 / H, "Tone band (1000 Hz) dark, flankers blue, all to scale. The final "
             "burst is synchronous and identical in every condition; only the precursors differ. "
             "Each plan adds random-envelope references and the no-precursor baseline (P0).",
             fontsize=6.2, va="center", color="#333333", wrap=True)
    fig.savefig(OUT, dpi=220)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
