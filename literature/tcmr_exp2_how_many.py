"""Exp 2 proposal (2026-12-08, late): in the precursors, shift 0, 1, 2, 3 or 4 flankers together
by 40 ms (20% overlap); the tone band never moves. Only the 4-shifted context is Christiansen &
Oxenham's (2014) condition (mirrored: they moved the tone band); 1, 2 and 3 shifted are new.
Spectrogram-style sketches plus the shapes three accounts predict.
Run: .venv/bin/python literature/tcmr_exp2_how_many.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BANDS = [0.25, 0.5, 1, 2, 4]                 # kHz; tone band = 1 kHz (index 2)
BURST, NOI, SHIFT = 50, 200, 40              # ms
SYNC, OFF, TONE = "#1D9E75", "#D85A30", "#1f2a36"
SHIFTED = {0: [], 1: [3], 2: [1, 4], 3: [0, 1, 4], 4: [0, 1, 3, 4]}   # example sets (band index)
OUT = "literature/tcmr_exp2_how_many_2026-12-08.png"
rng = np.random.default_rng(3)


def env(n):                                  # one comodulated envelope per burst (same in all bands)
    e = np.abs(rng.normal(size=n) + 1j * rng.normal(size=n))
    return np.convolve(e, np.ones(3) / 3, "same")


def burst(ax, t0, y, col, e):
    w = BURST / len(e)
    for i, v in enumerate(e):
        ax.add_patch(Rectangle((t0 + i * w, y - 0.32), w, 0.64, color=col, alpha=0.25 + 0.6 * v / e.max(), lw=0))


def draw(ax, k, title, note):
    t_final = 1000
    for p in range(5):
        t = t_final - (5 - p) * NOI
        e = env(10)
        for b in range(5):
            moved = b in SHIFTED[k]
            burst(ax, t + (SHIFT if moved else 0), b, OFF if moved else SYNC, e)
    e = env(10)
    for b in range(5):
        burst(ax, t_final, b, SYNC, e)
    ax.plot([t_final + 5, t_final + BURST - 5], [2, 2], color=TONE, lw=3, solid_capstyle="butt")
    ax.annotate("tone", (t_final + BURST, 2), (t_final + 85, 2.9), fontsize=8, color=TONE,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=TONE))
    ax.set_xlim(-60, 1160); ax.set_ylim(-0.7, 4.7)
    ax.set_yticks(range(5)); ax.set_yticklabels([f"{f:g}" for f in BANDS], fontsize=8)
    ax.set_ylabel("kHz", fontsize=8)
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.text(0.0, -0.11, note, transform=ax.transAxes, fontsize=8.5, va="top", color="#444")
    ax.set_xticks([]); [s.set_visible(False) for s in ax.spines.values()]


rows = [(0, "0 shifted: all in sync  (Exp 1)",
         "4 of 4 flankers in step with the tone band; 0 of 10 band pairs out of step"),
        (1, "1 flanker shifted 40 ms  (new)",
         "3 of 4 flankers in step with the tone band; 4 of 10 band pairs out of step"),
        (2, "2 flankers shifted 40 ms  (new)",
         "2 of 4 flankers in step with the tone band; 6 of 10 band pairs out of step"),
        (3, "3 flankers shifted 40 ms  (new)",
         "1 of 4 flankers in step with the tone band; 6 of 10 band pairs out of step"),
        (4, "4 flankers shifted 40 ms  (Christiansen & Oxenham's condition)",
         "0 of 4 flankers in step with the tone band; 4 of 10 band pairs out of step (they moved the tone band instead)")]

fig = plt.figure(figsize=(11.5, 10.4))
gs = fig.add_gridspec(5, 2, hspace=0.85, wspace=0.10, left=0.06, right=0.98, top=0.875, bottom=0.10,
                      width_ratios=[1.12, 1])
for i, (k, t, n) in enumerate(rows):
    draw(fig.add_subplot(gs[i, 0]), k, t, n)

ax = fig.add_axes([0.60, 0.655, 0.34, 0.20])
x = np.arange(5)
preds = [("each flanker counts on its own", [1, .8, .55, .3, 0], "#2b6cb0", "o", "-"),
         ("one out-of-step flanker switches the release off", [1, 0, 0, 0, 0], "#7a7a7a", "s", "--")]
for lab, y, c, m, ls in preds:
    ax.plot(x, y, marker=m, ls=ls, color=c, lw=1.6, ms=6, label=lab)
ax.fill_between(x, [1, 0, 0, 0, 0], [1, .8, .55, .3, 0], color="#2b6cb0", alpha=0.07, lw=0)
ax.text(1.12, 0.08, "in between: the shifted flankers\nspoil the group", fontsize=8, color="#2b6cb0", style="italic")
ax.annotate("known: Exp 1", (0, 1), (0.25, 1.09), fontsize=8, color="#333",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#888"))
ax.annotate("known: Christiansen &\nOxenham (reduced)", (4, 0), (2.75, 0.62), fontsize=8, color="#333", ha="left",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#888"))
ax.set_xticks(x); ax.set_xlabel("flankers shifted (of 4)", fontsize=9)
ax.set_yticks([0, 1]); ax.set_yticklabels(["none", "full\n(as in sync)"], fontsize=8.5)
ax.set_ylim(-0.12, 1.12); ax.set_xlim(-0.3, 4.3)
ax.tick_params(labelsize=8.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("What each account predicts for the release (sketch)", fontsize=10.5, loc="left",
             fontweight="bold", pad=8)
ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.30), fontsize=8.5, frameon=False, handlelength=2.6)

fig.text(0.555, 0.53,
         "Why this design\n"
         "- The two ends are known: 0 shifted (Exp 1, release present)\n"
         "  and 4 shifted (Christiansen & Oxenham, release reduced).\n"
         "  The new data are 1, 2 and 3 shifted: the shape between.\n"
         "- 1 and 4 shifted have the same amount of asynchrony\n"
         "  (4 of 10 band pairs). If each flanker counts on its own,\n"
         "  1 shifted keeps most of the release; if one out-of-step\n"
         "  flanker switches it off, 1 loses it just like 4.\n"
         "- Falling below the blue line would mean out-of-step\n"
         "  flankers spoil the group, as Hall & Grose's (1990)\n"
         "  off-envelope bands did.\n"
         "- The tone band never moves, so its beat is never broken.\n"
         "  One shared random reference serves all five contexts\n"
         "  (Exp 1: random thresholds flat across shear, 66.3-67.3 dB).\n"
         "- Which flankers move, and whether earlier or later, is\n"
         "  drawn per interval and balanced over each track.\n\n"
         "Per listener: co x2 per context + rand x2 = 12 tracks,\n"
         "about 45-50 min. Key contrast 1 vs 4 shifted: about 2 dB\n"
         "if each flanker counts; about 24 usable listeners give\n"
         "80% power (SD about 3.3 dB, from Exp 1).",
         va="top", fontsize=9, color="#333", linespacing=1.45)

fig.text(0.06, 0.012, "Green = on the tone band's beat; orange = shifted. Shading inside a burst = the shared noise envelope.\n"
         "Every row ends in the same synchronous final burst carrying the 1-kHz tone; 200 ms between bursts.\n"
         "Shifted flankers move together by 40 ms (20% overlap with the tone band); the sets drawn here are examples.",
         fontsize=8.5, color="#555")
fig.text(0.06, 0.915, "Five contexts, 5 precursors each, all tracks interleaved. The tone band never moves.",
         fontsize=11.5, color="#1D6E56")
fig.suptitle("Exp 2 proposal: how many flankers must stay in step with the tone band?", fontsize=14,
             x=0.06, ha="left", y=0.985)
fig.savefig(OUT, dpi=170)
print(OUT)
