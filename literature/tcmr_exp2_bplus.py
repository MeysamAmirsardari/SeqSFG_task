"""Illustration of Exp 2 plan B+ (2026-12-07): spectrogram-style sketches of the six conditions.
Bands 0.25-4 kHz (octaves), 50-ms bursts every 200 ms, 20-ms shear step, frozen shuffled order.
Run: .venv/bin/python literature/tcmr_exp2_bplus.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BANDS = [0.25, 0.5, 1, 2, 4]               # kHz; tone band = 1 kHz
ORDER = [+2, -1, 0, -2, +1]                # shear slots by band (low to high), tone band at 0
STEP, BURST, NOI = 20, 50, 200             # ms
SYNC, SHEAR, TONE = "#1D9E75", "#D85A30", "#1f2a36"
rng = np.random.default_rng(3)

def env(n):                                # one comodulated envelope per burst (same in all bands)
    e = np.abs(rng.normal(size=n) + 1j * rng.normal(size=n))
    return np.convolve(e, np.ones(3) / 3, "same")

def burst(ax, t0, y, col, e):
    w = BURST / len(e)
    for i, v in enumerate(e):
        ax.add_patch(Rectangle((t0 + i * w, y - 0.32), w, 0.64, color=col, alpha=0.25 + 0.6 * v / e.max(), lw=0))

def draw(ax, pattern, title, note):
    n = len(pattern)
    t_final = 1000
    for k, p in enumerate(pattern):
        t = t_final - (n - k) * NOI
        e = env(10)
        for b in range(5):
            off = ORDER[b] * STEP if p == "A" else 0
            burst(ax, t + off, b, SHEAR if p == "A" else SYNC, e)
    e = env(10)
    for b in range(5):
        burst(ax, t_final, b, SYNC, e)
    ax.plot([t_final + 5, t_final + BURST - 5], [2, 2], color=TONE, lw=3, solid_capstyle="butt")
    ax.annotate("tone", (t_final + BURST, 2), (t_final + 85, 2.9), fontsize=8, color=TONE,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=TONE))
    ax.set_xlim(-60, 1160); ax.set_ylim(-0.7, 4.7)
    ax.set_yticks(range(5)); ax.set_yticklabels([f"{f:g}" for f in BANDS], fontsize=8)
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.text(0.0, -0.13, note, transform=ax.transAxes, fontsize=8.5, va="top", color="#444")
    ax.set_xticks([]); [s.set_visible(False) for s in ax.spines.values()]

rows = [("SSSSS", "SSSSS  (Exp 1 sync)", "all five precursors in sync: CMR kept in Exp 1"),
        ("AAAAA", "AAAAA  (Exp 1, 20-ms step)", "all five sheared: CMR lost in Exp 1"),
        ("SSSSA", "SSSSA  (last one sheared)", "does the latest burst decide?"),
        ("AAAAS", "AAAAS  (last one in sync)", "can one synchronous burst restore grouping?"),
        ("S", "S  (one precursor, in sync)", "last block: no beat yet"),
        ("A", "A  (one precursor, sheared)", "lost here = one event splits the bands; rhythm is ruled out")]
fig = plt.figure(figsize=(11, 8.2))
gs = fig.add_gridspec(4, 2, hspace=0.95, wspace=0.12, left=0.06, right=0.98, top=0.855, bottom=0.115)
left = [fig.add_subplot(gs[i, 0]) for i in range(4)]
right = [fig.add_subplot(gs[i, 1]) for i in range(2)]
for ax, (p, t, n) in zip(left + right, rows):
    draw(ax, p, t, n)
for ax in left + right:
    ax.set_ylabel("kHz", fontsize=8)
left[0].text(0, 1.5, "Main block: 5 precursors, all tracks interleaved", transform=left[0].transAxes, fontsize=11.5, color="#1D6E56")
right[0].text(0, 1.5, "Last block: 1 precursor (no beat to break)", transform=right[0].transAxes, fontsize=11.5, color="#1D6E56")
tab = fig.add_subplot(gs[2:, 1]); tab.axis("off")
cells = [["build-up", "kept", "lost", "partly lost"],
         ["latest burst decides", "lost", "kept", "lost"],
         ["reset by any change", "kept", "kept", "lost"],
         ["rhythm (off-beat burst)", "either", "either", "kept"]]
t = tab.table(cellText=cells, colLabels=["account", "SSSSA", "AAAAS", "A alone"], loc="upper left",
              cellLoc="center", colWidths=[0.40, 0.18, 0.18, 0.2])
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#bbb"); cell.set_linewidth(0.5)
    txt = cell.get_text().get_text()
    if r == 0: cell.set_text_props(weight="bold")
    elif txt == "kept": cell.set_facecolor("#E1F5EE")
    elif txt in ("lost", "partly lost"): cell.set_facecolor("#FAECE7")
tab.set_title("What each account predicts for CMR", fontsize=10.5, loc="left", fontweight="bold", pad=4)
fig.text(0.06, 0.015, "Green = bands in sync; orange = sheared (offsets -40 to +40 ms, one shuffled order per interval). "
         "Shading inside a burst = the shared noise envelope.\nEvery row ends in the same synchronous final burst "
         "carrying the 1-kHz tone; 200 ms between bursts. About 43 min, 13 tracks, ~10 usable listeners.",
         fontsize=8.5, color="#555")
fig.suptitle("Exp 2 plan B+: which precursors decide the grouping?", fontsize=14, x=0.06, ha="left", y=0.985)
fig.savefig("literature/tcmr_exp2_bplus_2026-12-07.png", dpi=170)
