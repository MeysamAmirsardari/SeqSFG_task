"""Exp 2 (B+): the asynchrony in a sheared precursor now (20-ms step, tcmr_exp2) and at the 40-ms
step (proposed 2026-12-09). One interval of the all-sheared sequence (AAAAA), drawn from the preset's
own timing: five precursors 200 ms apart, 50-ms bursts, the final burst (with the tone) in sync.
The order shown is one of the 24 (tone band fixed; the four flankers take -2, -1, +1, +2 steps).

Run: .venv/bin/python literature/tcmr_exp2_async_20_vs_40.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcmr import cli  # noqa: E402

cfg = cli._cfg(str(Path(__file__).resolve().parents[1] / "tcmr/configs/tcmr_exp2.json"))
BANDS, TONE = cfg.bands_hz, cfg.target_band
BURST, NOI, NPRE = cfg.burst_ms, cfg.noi_ms, cfg.n_precursors
ORDER = (-2, -1, 0, 1, 2)                       # slots by band (250 .. 4000 Hz); one of the 24
OUT = Path(__file__).with_name("tcmr_exp2_async_20_vs_40_2026-12-09.png")


def overlap_text(off):
    ov = 1 - abs(off) / BURST
    return f"{ov:.0%} overlap" if ov > 0 else f"no overlap ({abs(off) - BURST:.0f}-ms gap)"


fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), sharex=True)
for ax, step, title in [(axes[0], 20.0, "Exp 2 now (tcmr_exp2): 20-ms step"),
                        (axes[1], 40.0, "Proposed: 40-ms step (as Exp 1's 40-ms condition)")]:
    for b, hz in enumerate(BANDS):
        y = len(BANDS) - 1 - b
        off = ORDER[b] * step
        tone = b == TONE
        for j in range(NPRE + 1):
            final = j == NPRE
            on = j * NOI + (0 if final else off)
            ax.add_patch(Rectangle((on, y - 0.32), BURST, 0.64,
                                   color="#2b6cb0" if tone else ("#4a5568" if final else "#a0aec0"),
                                   zorder=2))
        if tone:
            ax.text(NPRE * NOI + BURST / 2, y + 0.42, "tone here", ha="center", fontsize=8, color="#2b6cb0")
        lab = "tone band, never moves" if tone else f"{off:+.0f} ms, {overlap_text(off)}"
        ax.text(NPRE * NOI + BURST + 25, y, lab, va="center", fontsize=9,
                color="#2b6cb0" if tone else "#1a202c")
    for j in range(NPRE + 1):                     # the tone band's onsets, for reference
        ax.axvline(j * NOI, color="#2b6cb0", lw=0.6, ls=":", zorder=1)
    ax.set_yticks(range(len(BANDS)))
    ax.set_yticklabels([f"{hz:g} Hz" for hz in reversed(BANDS)])
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlim(-110, NPRE * NOI + BURST + 300)
    ax.set_ylim(-0.7, len(BANDS) + 0.15)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[1].set_xlabel("time (ms) from the first precursor of the tone band")
axes[0].text(-105, len(BANDS) - 0.45, "5 sheared precursors, 200 ms apart", fontsize=8.5, color="#4a5568")
axes[0].text(NPRE * NOI - 40, len(BANDS) - 0.45, "final burst, in sync", fontsize=8.5, color="#4a5568")
fig.suptitle("One interval of the all-sheared sequence (AAAAA); each 50-ms burst drawn where it plays. "
             "SSSSA shears only the last precursor, AAAAS all but the last.", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT)
