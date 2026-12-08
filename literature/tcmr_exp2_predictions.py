"""Exp 2 options (2026-12-03): what three accounts of the Exp 1 limit predict for each new design.

Every account is calibrated on the Exp 1 group data only (mean of the listeners' own CMRs, dB):
sync 3.5, 5 ms 3.4, 10 ms 0.4, 20 ms -0.4, 40 ms -1.6 (S103-S113, 8 listeners). Each account reduces a precursor sequence
to one number, and release is read off the Exp 1 curve at that number:

  onset    mean |onset lag| between the tone band and the four flankers (a fixed coincidence window)
  slow     correlation of the band power envelopes after a 8-Hz low-pass (the burst rhythm)
  fast     correlation after a 12-40 Hz band-pass (the fluctuations inside the bursts)
  overlap  mean fraction of the tone band's burst that each flanker's burst covers (burst-relative)

Stimuli follow tcmr/stimulus.py: 20-Hz complex-baseband noise with 1-Hz bins, the same noise in every
band (comodulated), raised-cosine ramps of 10 ms, flankers at -2, -1, +1, +2 steps (tone band at 0),
5 precursors. Only the precursors enter the measures; the final burst is identical everywhere.

Run: .venv/bin/python literature/tcmr_exp2_predictions.py
"""
import math
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 2000                      # envelope sample rate
STEPS = [-2, -1, 1, 2]         # flanker slots; the tone band sits at 0
EXP1 = {0: 3.5, 5: 3.4, 10: 0.4, 20: -0.4, 40: -1.6}  # 8 listeners (S113 flagged), 2026-12-03


def gate(n, ramp):
    t = np.arange(n) / SR
    dur = n / SR
    w = np.ones(n)
    r = t < ramp
    w[r] = np.sin(0.5 * math.pi * t[r] / ramp) ** 2
    f = t > dur - ramp
    w[f] = np.sin(0.5 * math.pi * (dur - t[f]) / ramp) ** 2
    return w


def noise(rng, n_total):
    """20-Hz-wide complex baseband noise, 1-Hz bins, periodic over 1 s (as in band_bursts)."""
    k = np.arange(-10, 11)
    spec = rng.normal(size=k.size) + 1j * rng.normal(size=k.size)
    t = np.arange(n_total) / SR
    return (spec[None, :] * np.exp(2j * math.pi * k[None, :] * t[:, None])).sum(1)


def sequence(rng, burst_ms, noi_ms, step_ms, gate_shift=True, env_shift=True, n_pre=5):
    """Power envelopes (5 bands x time) of the precursors. gate_shift moves each flanker's window,
    env_shift moves the noise it carries; Exp 1 moves both."""
    nb = int(round(burst_ms / 1000 * SR))
    span = int(round((n_pre * noi_ms + 400) / 1000 * SR))
    lead = int(round(0.2 * SR))
    w = gate(nb, 0.010)
    out = np.zeros((5, span))
    for j in range(n_pre):
        z = noise(rng, SR)                        # one shared noise per burst position, 1 s long
        base = lead + int(round(j * noi_ms / 1000 * SR))
        for b, slot in enumerate([0] + STEPS):
            s = int(round(slot * step_ms / 1000 * SR))
            g = s if gate_shift else 0            # where the window sits
            e = s if env_shift else 0             # which part of the noise it carries
            # The window at base+g shows the noise as it is at that absolute time (e = 0: fluctuations
            # aligned with the tone band), or a copy delayed by e (e = g: the whole burst moves, Exp 1).
            seg = z[(500 + g - e + np.arange(nb)) % SR]
            out[b, base + g: base + g + nb] += np.abs(seg) ** 2 * w ** 2
    return out


def corr_after(x, sos):
    y = sosfiltfilt(sos, x, axis=1)
    y = y - y.mean(1, keepdims=True)
    c = [np.dot(y[0], y[b]) / math.sqrt(np.dot(y[0], y[0]) * np.dot(y[b], y[b])) for b in range(1, 5)]
    return float(np.mean(c))


SLOW = butter(4, 8, "lowpass", fs=SR, output="sos")
FAST = butter(4, [12, 40], "bandpass", fs=SR, output="sos")


def measures(burst_ms, noi_ms, step_ms, gate_shift=True, env_shift=True, reps=300, seed=1):
    rng = np.random.default_rng(seed)
    slow, fast = [], []
    for _ in range(reps):
        x = sequence(rng, burst_ms, noi_ms, step_ms, gate_shift, env_shift)
        slow.append(corr_after(x, SLOW))
        fast.append(corr_after(x, FAST))
    onset = float(np.mean([abs(s) * step_ms for s in STEPS])) if gate_shift else 0.0
    overlap = float(np.mean([max(0.0, 1 - abs(s) * step_ms / burst_ms) for s in STEPS])) if gate_shift else 1.0
    return dict(onset=onset, slow=float(np.mean(slow)), fast=float(np.mean(fast)), overlap=overlap)


def calibrate():
    pts = {s: measures(50, 200, s) for s in EXP1}
    return pts


def predict(m, cal, key):
    """Read release off the Exp 1 curve; onset is increasing in the step, correlations decreasing."""
    xs = np.array([cal[s][key] for s in EXP1])
    ys = np.array([EXP1[s] for s in EXP1])
    order = np.argsort(xs)
    return float(np.interp(m[key], xs[order], ys[order]))


if __name__ == "__main__":
    cal = calibrate()
    print("Exp 1 calibration (50-ms bursts, 5 Hz):")
    for s in EXP1:
        c = cal[s]
        print(f"  step {s:>2} ms  release {EXP1[s]:+.1f} dB   onset lag {c['onset']:5.1f} ms   "
              f"slow r {c['slow']:.3f}   fast r {c['fast']:.3f}   overlap {c['overlap']:.2f}")
    designs = {
        "A Stretch (4 Hz)": [
            ("short 50 ms, sync", 50, 250, 0, True, True),
            ("short 50 ms, 10-ms step", 50, 250, 10, True, True),
            ("long 150 ms, sync", 150, 250, 0, True, True),
            ("long 150 ms, 10-ms step", 150, 250, 10, True, True),
            ("long 150 ms, 30-ms step", 150, 250, 30, True, True),
        ],
        "C Gate or envelope (150 ms, 4 Hz, 20-ms step)": [
            ("sync", 150, 250, 0, True, True),
            ("gates shifted, noise aligned", 150, 250, 20, True, False),
            ("gates synchronous, noise delayed", 150, 250, 20, False, True),
            ("both shifted (Exp 1 style)", 150, 250, 20, True, True),
        ],
    }
    for name, rows in designs.items():
        print(f"\n{name}: predicted release (dB) under each account")
        print(f"  {'condition':34s} onset overlap slow  fast    (lag ms, overlap, slow r, fast r)")
        for label, b, n, s, g, e in rows:
            m = measures(b, n, s, g, e)
            p = [predict(m, cal, k) for k in ("onset", "overlap", "slow", "fast")]
            print(f"  {label:34s} {p[0]:+5.1f} {p[1]:+6.1f} {p[2]:+5.1f} {p[3]:+5.1f}    "
                  f"({m['onset']:.0f}, {m['overlap']:.2f}, {m['slow']:.2f}, {m['fast']:.2f})")
