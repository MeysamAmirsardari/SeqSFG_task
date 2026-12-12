"""Exp 2 proposal (2026-12-08), assuming "asynchronous context destroys masking release":
what does the asynchrony destroy? Spectrogram-style sketches of the four contexts and what
three accounts predict. Same drawing style as literature/tcmr_exp2_bplus.py.
Run: .venv/bin/python literature/tcmr_exp2_which_band.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BANDS = [0.25, 0.5, 1, 2, 4]               # kHz; tone band = 1 kHz (index 2)
ORDER = [+2, -1, 0, -2, +1]                # Exp 1 shear slots by band (low to high), tone band at 0
STEP, BURST, NOI, SHIFT = 20, 50, 200, 40  # ms
SYNC, SHEAR, TONE = "#1D9E75", "#D85A30", "#1f2a36"
rng = np.random.default_rng(3)


def env(n):                                # one comodulated envelope per burst (same in all bands)
    e = np.abs(rng.normal(size=n) + 1j * rng.normal(size=n))
    return np.convolve(e, np.ones(3) / 3, "same")


def burst(ax, t0, y, col, e):
    w = BURST / len(e)
    for i, v in enumerate(e):
        ax.add_patch(Rectangle((t0 + i * w, y - 0.32), w, 0.64, color=col, alpha=0.25 + 0.6 * v / e.max(), lw=0))


def offsets(kind):
    if kind == "sync":
        return [0] * 5
    if kind == "scatter":
        return [o * STEP for o in ORDER]
    if kind == "tone":
        return [0, 0, SHIFT, 0, 0]
    if kind == "tone20":
        return [0, 0, 20, 0, 0]
    return [0, 0, 0, SHIFT, 0]              # one flanker (2 kHz here; drawn per interval in the task)


def draw(ax, kind, title, note):
    t_final = 1000
    off = offsets(kind)
    for k in range(5):
        t = t_final - (5 - k) * NOI
        e = env(10)
        for b in range(5):
            burst(ax, t + off[b], b, SHEAR if off[b] else SYNC, e)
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
    ax.text(0.0, -0.13, note, transform=ax.transAxes, fontsize=8.5, va="top", color="#444")
    ax.set_xticks([]); [s.set_visible(False) for s in ax.spines.values()]


rows = [("sync", "1  All in sync  (Exp 1)", "release present in Exp 1 (about the same with no precursors)"),
        ("tone20", "2  Tone band shifted 20 ms (60% overlap), flankers in sync", "Christiansen & Oxenham: 20 ms did not reduce the release with 187.5-ms bursts (89% overlap)"),
        ("tone", "3  Tone band shifted 40 ms (20% overlap), flankers in sync", "one band off: the tone band overlaps each flanker by 20%"),
        ("flank", "4  One flanker shifted 40 ms (20% overlap), the rest in sync", "one band off: the tone band stays fully in sync with three flankers")]
fig = plt.figure(figsize=(11, 8.2))
gs = fig.add_gridspec(4, 2, hspace=0.95, wspace=0.12, left=0.06, right=0.98, top=0.855, bottom=0.13)
axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]
for ax, (k, t, n) in zip(axes, rows):
    draw(ax, k, t, n)
axes[0].text(0, 1.5, "Four contexts, 5 precursors each, all tracks interleaved", transform=axes[0].transAxes,
             fontsize=11.5, color="#1D6E56")

tab = fig.add_subplot(gs[0:2, 1]); tab.axis("off")
cells = [["the tone band is pulled out of the group", "lost", "kept"],
         ["any asynchrony switches release off", "lost", "lost"],
         ["the flankers must stay coherent", "kept", "partly lost"]]
t = tab.table(cellText=cells, colLabels=["account", "3  tone band\nshifted", "4  one flanker\nshifted"],
              loc="upper left", cellLoc="center", colWidths=[0.52, 0.22, 0.22])
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 2.0)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#bbb"); cell.set_linewidth(0.5)
    txt = cell.get_text().get_text()
    if r == 0: cell.set_text_props(weight="bold")
    elif txt == "kept": cell.set_facecolor("#E1F5EE")
    elif txt in ("lost", "partly lost"): cell.set_facecolor("#FAECE7")
tab.text(0, 0.36, "Row 2: lag or overlap?\n"
         "- Christiansen & Oxenham shifted the tone band 20 ms with\n"
         "  187.5-ms bursts (89% overlap): the release was not reduced.\n"
         "- With our 50-ms bursts the same 20 ms leaves 60% overlap.\n"
         "- Release lost in row 2: overlap matters. Kept: lag matters.",
         transform=tab.transAxes, va="top", fontsize=9, color="#333", linespacing=1.45)
tab.set_title("What each account predicts for the release", fontsize=10.5, loc="left", fontweight="bold", pad=4)

note = fig.add_subplot(gs[2:, 1]); note.axis("off")
note.text(0, 1.0,
          "Why 3 vs 4 is the test\n"
          "- The same amount of asynchrony: one band 40 ms off its beat,\n"
          "  4 of the 10 band pairs asynchronous. Only which band differs.\n"
          "- 2 and 3 are Christiansen & Oxenham's (2014) manipulation\n"
          "  with our 50-ms bursts; 4 is the new condition.\n"
          "- Each context has its own random reference, so a cost that\n"
          "  hits comodulated and random alike (a broken beat in the tone\n"
          "  band) is not mistaken for lost release.\n\n"
          "Per listener: co x2 + rand x1 per context = 12 tracks,\n"
          "about 45-50 min. Key contrast co(3) - co(4): about 3 dB if\n"
          "the tone band is pulled out, 0 if release is switched off\n"
          "globally. With Exp 1's spread (SD about 4 dB), about 17\n"
          "listeners give 80% power for 3 dB (23 for 90%).",
          va="top", fontsize=9, color="#333", linespacing=1.45)

fig.text(0.06, 0.012, "Green = in sync; orange = shifted. Shading inside a burst = the shared noise envelope.\n"
         "Every row ends in the same synchronous final burst carrying the 1-kHz tone; 200 ms between bursts.\n"
         "In the task, the sign of the shift (earlier or later) and, in row 4, which flanker, are drawn per interval and balanced over each track.",
         fontsize=8.5, color="#555")
fig.suptitle("Exp 2 proposal: what does the asynchronous context destroy?", fontsize=14, x=0.06, ha="left", y=0.985)
fig.savefig("literature/tcmr_exp2_which_band_2026-12-08.png", dpi=170)
print("literature/tcmr_exp2_which_band_2026-12-08.png")
