"""Proposal figure (2026-12-08): continuous bands, no onsets or offsets inside the
interval. The 5 bands of Exp 1 (20 Hz wide) run for 1.2 s and all carry the same
envelope; only how the flankers' envelopes line up BEFORE the tone changes.
Panels 2-3 are new (envelope lag only, no gates); panels 1 and 4 are published
endpoints (continuous comodulated masker; independent lead-in, the 'random fringe').
Output: literature/tcmr_continuous_bands_2026-12-08.png"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 2000                      # envelope sampling for drawing only
T, T_TONE, T_REAL = 1.2, 1.0, 0.8   # interval length, tone onset, start of re-alignment (s)
BANDS = [4000, 2000, 1000, 500, 250]
SLOT = {4000: +1, 2000: -2, 1000: 0, 500: +2, 250: -1}   # one example order (Exp 1 style)
rng = np.random.default_rng(3)


def lowpass_env(n_extra=0.5):
    """Smooth random envelope like a 20-Hz-wide noise band (for drawing)."""
    n = int((T + 2 * n_extra) * FS)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    f = np.fft.fftfreq(n, 1 / FS)
    X = np.fft.fft(x) * (np.abs(f) <= 10)
    e = np.abs(np.fft.ifft(X))
    return e / e.max(), n_extra


E0, PAD = lowpass_env()
t = np.arange(int(T * FS)) / FS


def env_at(times):
    return np.interp(times + PAD, np.arange(len(E0)) / FS, E0)


def lagged(lag_s):
    """Envelope shifted by lag_s, shrinking linearly to 0 between T_REAL and T_TONE."""
    d = np.where(t < T_REAL, lag_s, np.clip(lag_s * (T_TONE - t) / (T_TONE - T_REAL), None, None))
    d = np.where(t >= T_TONE, 0.0, d)
    return env_at(t - d)


def independent(seed):
    """Own envelope before the shared one takes over (50-ms cross-fade at T_REAL+0.15)."""
    r = np.random.default_rng(seed)
    n = len(E0)
    x = r.standard_normal(n) + 1j * r.standard_normal(n)
    f = np.fft.fftfreq(n, 1 / FS)
    e = np.abs(np.fft.ifft(np.fft.fft(x) * (np.abs(f) <= 10)))
    own = np.interp(t + PAD, np.arange(n) / FS, e / e.max())
    w = np.clip((t - (T_TONE - 0.05)) / 0.05, 0, 1)
    return (1 - w) * own + w * env_at(t)


PANELS = [
    ("1  Same envelope, in step the whole time", "published endpoint: continuous comodulated masker",
     lambda b: env_at(t), lambda b: "0 ms"),
    ("2  Same envelope, flankers shifted by 10-ms steps, back in step for the tone", "NEW",
     lambda b: lagged(SLOT[b] * 0.010), lambda b: f"{SLOT[b] * 10:+d} ms" if SLOT[b] else "0 (tone band)"),
    ("3  Same envelope, flankers shifted by 40-ms steps, back in step for the tone", "NEW",
     lambda b: lagged(SLOT[b] * 0.040), lambda b: f"{SLOT[b] * 40:+d} ms" if SLOT[b] else "0 (tone band)"),
    ("4  Flankers on their own envelopes, shared envelope only for the tone", "published endpoint: 'random fringe' (Grose, Hall & Buss 2005)",
     lambda b: env_at(t) if b == 1000 else independent(b), lambda b: "own" if b != 1000 else "0 (tone band)"),
]

fig, axs = plt.subplots(len(PANELS), 1, figsize=(10.5, 12.5))
for ax, (title, tag, fn, lab) in zip(axs, PANELS):
    for i, b in enumerate(BANDS):
        y0 = (len(BANDS) - 1 - i) * 1.25
        e = fn(b)
        col = "#c0392b" if b == 1000 else "#4a78b5"
        ax.fill_between(t, y0, y0 + e, color=col, alpha=0.45, lw=0)
        ax.plot(t, y0 + e, color=col, lw=1.0)
        ax.text(-0.015, y0 + 0.45, f"{b} Hz", ha="right", va="center", fontsize=8)
        ax.text(T + 0.015, y0 + 0.45, lab(b), ha="left", va="center", fontsize=8)
    ax.axvspan(T_TONE, T, color="#f1c40f", alpha=0.25, lw=0)
    if "shifted" in title:
        ax.axvspan(T_REAL, T_TONE, color="0.85", alpha=0.6, lw=0)
        ax.text((T_REAL + T_TONE) / 2, 6.35, "shift shrinks\nto 0", ha="center", fontsize=7, color="0.35")
    ax.text((T_TONE + T) / 2, 6.35, "1-kHz tone\n(200 ms)", ha="center", fontsize=7)
    ax.set_xlim(0, T); ax.set_ylim(-0.1, 6.9)
    ax.set_yticks([]); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    col = "#1e8449" if tag == "NEW" else "0.4"
    ax.set_title(f"{title}   [{tag}]", loc="left", fontsize=9.5, color=col if tag == "NEW" else "k")
axs[-1].set_xlabel("time in one interval (s); the bands start together at 0 and stop together at 1.2 s")
fig.text(0.99, 0.995, "flanker shift (example order; the order is drawn per interval as in Exp 1)",
         ha="right", va="top", fontsize=8)
fig.tight_layout(rect=(0.03, 0, 0.93, 0.985))
out = Path(__file__).with_name("tcmr_continuous_bands_2026-12-08.png")
fig.savefig(out, dpi=140)
print(out)
