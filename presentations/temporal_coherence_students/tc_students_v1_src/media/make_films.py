"""Films and figures for the students' talk. Dark, cinematic, 1920x1080 H.264 + AAC, no title cards.
car_pass.mp4      a car passes: loudness, pitch (Doppler) and direction change together (synthesised, physics-based)
cmr_demo.mp4      the same tone in noise bands that change independently, then together (real tcmr_exp1 stimuli)
task_trial.mp4    one trial: three sounds, one has the beep (real tcmr_exp1 stimulus)
dt_steps.mp4      the same noise, bands shifted by 0, 5, 10, 20, 40 ms (real tcmr_exp1 stimuli, same noise tokens)
tc_coherence.gif  channels that rise and fall together are bound into one source (illustration)
pred_*.png        what the experiment can show (illustration)
"""
import math, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import butter, sosfiltfilt, stft

REPO = Path("/Users/eminent/Res/SeqSFG"); sys.path.insert(0, str(REPO))
from tcmr.config import Config, Condition
from tcmr.stimulus import build

HERE = Path(__file__).resolve().parent; A = HERE.parent / "assets"
FD = Path.home() / "Library/Fonts"
FP = {k: fm.FontProperties(fname=str(FD / f)) for k, f in {
    "thin": "Raleway-ExtraLight.ttf", "med": "Montserrat-Medium.ttf", "semi": "Montserrat-SemiBold.ttf",
    "light": "Montserrat-Light.ttf", "body": "OpenSans-Regular.ttf", "serif": "PlayfairDisplay-Regular.ttf"}.items()}
BG, PAPER, MUTED, RED, HAIR = "#0E0E0E", "#F4F1EA", "#A9A7A0", "#E5483F", "#3A3A3A"
TONE = "#12c25a"
LEVEL = LinearSegmentedColormap.from_list("lv", ["#1b3350", "#2f5d8a", "#5f9acb", "#a9c8e2", "#e6eef6"])  # quiet -> loud, on dark
GREYMAP = LinearSegmentedColormap.from_list("g", [BG, "#3b3a37", "#9b988f", PAPER])
SR, FPS, W, H = 48000, 30, 19.2, 10.8


def pipe(path, n_frames, draw, fig, audio=None, poster_frame=0):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS), "-i", "-"]
    if audio is not None:
        cmd += ["-i", str(audio), "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n_frames):
        draw(i)
        fig.canvas.draw()
        fr = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if i == poster_frame:
            plt.imsave(str(path).replace(".mp4", "_poster.png"), fr)
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    print("wrote", path.name)


def canvas():
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
    return fig


def write_wav(name, y):
    y = np.asarray(y, float)
    if y.ndim == 1: y = np.stack([y, y], 1)
    p = HERE / f"{name}.wav"; sf.write(p, y.astype(np.float32), SR); return p


# =============================================================================== 1. a car passes
def car_film():
    rng = np.random.default_rng(3)
    T = 11.0; N = int(T * SR); t = np.arange(N) / SR
    c, v, d0, tc = 343.0, 24.0, 6.0, 5.4
    x = v * (t - tc); r = np.hypot(x, d0)
    te0 = -0.8; ts = te0 + np.arange(int((T - te0) * SR) + 1) / SR
    f0 = 92 * (1 + 0.012 * np.sin(2 * np.pi * 0.6 * ts))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    eng = np.zeros_like(ts)
    for k in range(1, 26):
        amp = k ** -0.85 * (1 + 0.8 * np.exp(-((k * 92 - 650) / 300) ** 2))
        eng += amp * np.sin(k * ph + rng.uniform(0, 2 * np.pi))
    wn = rng.standard_normal(len(ts))
    noise = sosfiltfilt(butter(2, [250, 4500], "bandpass", fs=SR, output="sos"), wn)
    src = 0.62 * eng / eng.std() + 0.55 * noise / noise.std()
    src_lp = sosfiltfilt(butter(2, 1100, "lowpass", fs=SR, output="sos"), src)
    th = np.arctan2(x, d0); a = 0.0875; itd = (a / c) * (th + np.sin(th))
    out = []
    for ear, d in (("L", np.maximum(itd, 0)), ("R", np.maximum(-itd, 0))):
        te = t - r / c - d
        y = np.interp(te, ts, src); ylp = np.interp(te, ts, src_lp)
        w = np.clip((r - d0) / 90, 0, 0.85)
        out.append((1 - w) * y + w * ylp)
    gain = (d0 / r) ** 0.9
    s = 0.85 * np.sin(th)
    L = out[0] * gain * np.cos((s + 1) * np.pi / 4) * math.sqrt(2)
    R = out[1] * gain * np.sin((s + 1) * np.pi / 4) * math.sqrt(2)
    fade = np.minimum(1, np.minimum(t / 0.6, (T - t) / 0.9))
    y = np.stack([L * fade, R * fade], 1); y = y / np.abs(y).max() * 0.8
    wav = write_wav("car_pass", y)
    sf.write(A / "car_pass.wav", y.astype(np.float32), SR)
    # the three features, for the traces
    loud = 20 * np.log10(gain); pitch = 92 * c / (c + x * v / r); azim = np.degrees(th)
    mono = y.mean(1)
    f, tt, Z = stft(mono, SR, nperseg=4096, noverlap=4096 - 480)
    S = 20 * np.log10(np.abs(Z) + 1e-9); S -= S.max(); S = np.clip(S, -62, 0)
    keep = f <= 1400; S = S[keep]; f = f[keep]

    fig = canvas()
    # scene (top)
    sc = fig.add_axes([0.04, 0.53, 0.92, 0.43]); sc.set_facecolor(BG)
    sc.set_xlim(-130, 130); sc.set_ylim(-24, 24); sc.set_aspect("equal"); sc.axis("off")
    for yy in (-6.5, 6.5):
        sc.plot([-130, 130], [yy, yy], color="#5a5853", lw=1.2)
    sc.plot([-130, 130], [0, 0], color="#4a4844", lw=1.0, ls=(0, (6, 8)))
    sc.add_patch(Circle((0, -13.0), 1.7, fc=RED, ec="none", zorder=5))
    sc.text(0, -18.6, "you", color=PAPER, fontproperties=FP["med"], fontsize=34, ha="center", va="center")
    car = FancyBboxPatch((0, 0), 13.0, 5.6, boxstyle="round,pad=0,rounding_size=2.2", fc=PAPER, ec="none", zorder=6)
    glass = FancyBboxPatch((0, 0), 3.6, 4.4, boxstyle="round,pad=0,rounding_size=1.2", fc="#2b2a27", ec="none", zorder=7)
    sc.add_patch(car); sc.add_patch(glass)
    rings = [Circle((0, 0), 0.1, fill=False, ec=PAPER, lw=1.4, alpha=0, zorder=3) for _ in range(28)]
    for rr in rings: sc.add_patch(rr)
    VIS_C = 70.0                                       # drawn wavefront speed (slowed so the crowding is visible)
    # spectrogram (bottom left)
    sp = fig.add_axes([0.06, 0.08, 0.40, 0.36]); sp.set_facecolor(BG)
    sp.imshow(S, origin="lower", aspect="auto", extent=[tt[0], tt[-1], f[0], f[-1]], cmap=GREYMAP, vmin=-62, vmax=0, interpolation="bilinear")
    cover = Rectangle((0, 0), T, 1400, fc=BG, ec="none", zorder=4); sp.add_patch(cover)
    sp.set_xlim(0, T); sp.set_ylim(0, 1400)
    for side in ("top", "right"): sp.spines[side].set_visible(False)
    for side in ("left", "bottom"): sp.spines[side].set_color("#55534e")
    sp.tick_params(colors=MUTED, labelsize=22)
    for lab in sp.get_xticklabels() + sp.get_yticklabels(): lab.set_fontproperties(FP["med"]); lab.set_fontsize(22)
    sp.set_yticks([0, 500, 1000]); sp.set_yticklabels(["0", "0.5", "1 kHz"])
    sp.set_xticks([0, 5, 10]); sp.set_xticklabels(["0", "5", "10 s"])
    sp.text(0.0, 1.04, "What reaches your ears", transform=sp.transAxes, color=PAPER, fontproperties=FP["med"], fontsize=28)
    ph_sp = sp.axvline(0, color=RED, lw=1.6, zorder=6)
    # traces (bottom right)
    names = [("Loudness", loud, (-27, 2), "dB"), ("Pitch", pitch, (84, 101), "Hz"), ("Direction", azim, (-95, 95), "°")]
    lines, heads, phs = [], [], []
    for i, (nmz, yv, lim, unit) in enumerate(names):
        ax = fig.add_axes([0.56, 0.33 - i * 0.125, 0.40, 0.095]); ax.set_facecolor(BG)
        ax.set_xlim(0, T); ax.set_ylim(*lim); ax.axis("off")
        ax.plot([0, T], [lim[0], lim[0]], color="#3a3936", lw=1)
        ln, = ax.plot([], [], color=RED, lw=3.2, solid_capstyle="round"); lines.append((ln, yv))
        hd, = ax.plot([], [], "o", color=RED, ms=9); heads.append((hd, yv))
        ax.text(-0.012, 0.5, nmz, transform=ax.transAxes, color=PAPER, fontproperties=FP["med"], fontsize=30, ha="right", va="center")
        phs.append(ax.axvline(0, color="#5a5853", lw=1.0))
    fig.text(0.56, 0.455, "…and what changes as it passes", color=PAPER, fontproperties=FP["med"], fontsize=28)
    side_l = fig.text(0.53, 0.475, "", color=MUTED, fontproperties=FP["body"], fontsize=13)
    lab_l = sc.text(-118, 15, "left", color=MUTED, fontproperties=FP["med"], fontsize=26)
    lab_r = sc.text(118, 15, "right", color=MUTED, fontproperties=FP["med"], fontsize=26, ha="right")
    n_frames = int(T * FPS)
    emit_dt = 0.32

    def draw(i):
        tp = i / FPS; k = min(int(tp * SR), N - 1)
        xc = v * (tp - tc)
        car.set_x(xc - 6.5); car.set_y(2.0 - 2.8); glass.set_x(xc + 1.6); glass.set_y(2.0 - 2.2)
        for j, rr in enumerate(rings):
            te = tp - (len(rings) - j) * emit_dt
            if te < 0: rr.set_alpha(0); continue
            age = tp - te; xe = v * (te - tc)
            rr.center = (xe, 2.0); rr.set_radius(max(0.1, VIS_C * age))
            rr.set_alpha(max(0, 0.42 * (1 - age / 2.2)) * min(1, (d0 / math.hypot(xe, d0)) ** 0.5 * 1.4))
        cover.set_x(tp); ph_sp.set_xdata([tp, tp])
        m = t <= tp
        for (ln, yv), (hd, _) in zip(lines, heads):
            ln.set_data(t[m][::160], yv[m][::160]); hd.set_data([tp], [yv[k]])
        for p in phs: p.set_xdata([tp, tp])
    pipe(A / "car_pass.mp4", n_frames, draw, fig, audio=wav, poster_frame=int(1.6 * FPS))
    plt.close(fig)


# =============================================================================== stimulus helpers (tcmr_exp1)
CFG = Config.load(REPO / "tcmr/configs/tcmr_exp1.json")
NOI, BUR = CFG.noi_ms / 1000, CFG.burst_ms / 1000
BANDS = ["0.25", "0.5", "1", "2", "4 kHz"]


def trial(env, arr, dt, level, n_iv=1, sig=1, seed=(20261129, 1), orders=None):
    tr, buf, stem = build(CFG, Condition(env, arr, float(dt)), level, seed, n_intervals=n_iv,
                          signal_interval=sig if level is not None else None, orders=orders, stems=True)
    nb = int(round(BUR * SR)); bursts = []
    for iv in range(n_iv):
        target = tr.target_on_s[iv]; t0 = target - CFG.n_precursors * NOI
        for j in range(CFG.n_precursors + 1):
            for b in range(5):
                if j == CFG.n_precursors: on = target
                elif tr.slots: on = t0 + j * NOI + tr.slots[iv][j][b] * dt / 1000
                else: on = t0 + j * NOI + tr.offsets_ms[b] / 1000
                i0 = int(round(on * SR)); rms = float(np.sqrt(np.mean(stem[b, i0:i0 + nb] ** 2)))
                bursts.append(dict(iv=iv, j=j, b=b, on=on, rms=rms))
    tone = [(tr.target_on_s[iv], iv) for iv in range(n_iv) if level is not None and iv + 1 == tr.signal_interval]
    return tr, buf[:, 0].astype(float), bursts, tone


def lev_db(bursts, ref):
    return [np.clip(20 * np.log10(bb["rms"] / ref + 1e-12), -16, 0) for bb in bursts]


def rows_axes(fig, rect, xlim, label=None):
    ax = fig.add_axes(rect); ax.set_facecolor(BG); ax.set_xlim(*xlim); ax.set_ylim(-0.7, 4.7); ax.axis("off")
    for b in range(5):
        ax.plot(xlim, [b, b], color="#262624", lw=1, zorder=1)
        ax.text(xlim[0] - 0.012 * (xlim[1] - xlim[0]), b, BANDS[b], color=MUTED, fontproperties=FP["med"], fontsize=24, ha="right", va="center")
    if label:
        ax.text(xlim[0], 5.25, label, color=PAPER, fontproperties=FP["med"], fontsize=34, va="bottom")
    return ax


def add_bursts(ax, bursts, levels, t_shift=0.0, h=0.56):
    pats = []
    for bb, lv in zip(bursts, levels):
        p = Rectangle((bb["on"] - t_shift, bb["b"] - h / 2), BUR, h, fc=LEVEL((lv + 16) / 16), ec="none", alpha=0, zorder=3)
        ax.add_patch(p); pats.append(p)
    return pats


# =============================================================================== 2. CMR demo
def cmr_film():
    lvl = 64.0
    trI, xI, bI, toneI = trial("rand", "sync", 0, lvl, seed=(20261129, 11))
    trC, xC, bC, toneC = trial("co", "sync", 0, lvl, seed=(20261129, 12))
    ref = max(max(bb["rms"] for bb in bI), max(bb["rms"] for bb in bC))
    gap = 1.0; lead = 0.6
    span = len(xI) / SR
    t_I0, t_C0 = lead, lead + span + gap
    T = t_C0 + span + 1.6
    y = np.zeros(int(T * SR)); y[int(t_I0 * SR):int(t_I0 * SR) + len(xI)] += xI; y[int(t_C0 * SR):int(t_C0 * SR) + len(xC)] += xC
    y = y / np.abs(y).max() * 0.7
    wav = write_wav("cmr_demo", y)
    fig = canvas()
    xl = (0.0, span)
    axI = rows_axes(fig, [0.12, 0.56, 0.80, 0.30], xl, "Bands change independently")
    axC = rows_axes(fig, [0.12, 0.12, 0.80, 0.30], xl, "Bands change together")
    pI = add_bursts(axI, bI, lev_db(bI, ref)); pC = add_bursts(axC, bC, lev_db(bC, ref))
    tI = Rectangle((toneI[0][0], 2 - 0.09), BUR, 0.18, fc=TONE, ec="none", alpha=0, zorder=5); axI.add_patch(tI)
    tC = Rectangle((toneC[0][0], 2 - 0.09), BUR, 0.18, fc=TONE, ec="none", alpha=0, zorder=5); axC.add_patch(tC)
    lab = [axI.text(toneI[0][0] + 0.07, 2.62, "the tone", color=TONE, fontproperties=FP["med"], fontsize=28, alpha=0),
           axC.text(toneC[0][0] + 0.07, 2.62, "the tone", color=TONE, fontproperties=FP["med"], fontsize=28, alpha=0)]
    phI = axI.axvline(-1, color=RED, lw=1.8, zorder=6); phC = axC.axvline(-1, color=RED, lw=1.8, zorder=6)
    n_frames = int(T * FPS)

    def draw(i):
        tp = i / FPS
        for pats, bur, t0, phl, tn, lb in ((pI, bI, t_I0, phI, tI, lab[0]), (pC, bC, t_C0, phC, tC, lab[1])):
            loc = tp - t0
            phl.set_xdata([loc, loc] if 0 <= loc <= span else [-1, -1])
            for p, bb in zip(pats, bur):
                p.set_alpha(float(np.clip((loc - bb["on"]) / 0.05, 0, 1)))
            on = tn.get_x(); a = float(np.clip((loc - on) / 0.05, 0, 1)); tn.set_alpha(a); lb.set_alpha(a)
    pipe(A / "cmr_demo.mp4", n_frames, draw, fig, audio=wav, poster_frame=n_frames - 1)
    plt.close(fig)


# =============================================================================== 3. one trial
def task_film():
    tr, x, bur, tone = trial("co", "sync", 0, 72.0, n_iv=3, sig=2, seed=(20261129, 21))
    ref = max(bb["rms"] for bb in bur)
    lead = 0.5; span = len(x) / SR; T = lead + span + 3.0
    y = np.zeros(int(T * SR)); y[int(lead * SR):int(lead * SR) + len(x)] += x; y = y / np.abs(y).max() * 0.7
    wav = write_wav("task_trial", y)
    fig = canvas()
    ax = rows_axes(fig, [0.08, 0.30, 0.88, 0.46], (0, span))
    pats = add_bursts(ax, bur, lev_db(bur, ref), h=0.5)
    tn = Rectangle((tone[0][0], 2 - 0.09), BUR, 0.18, fc=TONE, ec="none", alpha=0, zorder=5); ax.add_patch(tn)
    ph = ax.axvline(-1, color=RED, lw=1.8, zorder=6)
    boxes, nums = [], []
    for iv in range(3):
        a0, a1 = tr.interval_on_s[iv], tr.interval_off_s[iv]
        bx = FancyBboxPatch((a0, -1.55), a1 - a0, 0.62, boxstyle="square,pad=0", fc="none", ec="#4a4844", lw=1.4, zorder=2, clip_on=False)
        ax.add_patch(bx); boxes.append(bx)
        nums.append(ax.text((a0 + a1) / 2, -1.24, str(iv + 1), color=MUTED, fontproperties=FP["semi"], fontsize=44, ha="center", va="center"))
    q = fig.text(0.5, 0.88, "Which one had the beep?", color=PAPER, fontproperties=FP["thin"], fontsize=60, ha="center", alpha=0)
    n_frames = int(T * FPS)

    def draw(i):
        tp = i / FPS; loc = tp - lead
        ph.set_xdata([loc, loc] if 0 <= loc <= span else [-1, -1])
        for p, bb in zip(pats, bur): p.set_alpha(float(np.clip((loc - bb["on"]) / 0.05, 0, 1)))
        tn.set_alpha(float(np.clip((loc - tn.get_x()) / 0.05, 0, 1)))
        for iv in range(3):
            act = tr.interval_on_s[iv] <= loc <= tr.interval_off_s[iv]
            boxes[iv].set_edgecolor(PAPER if act else "#4a4844"); nums[iv].set_color(PAPER if act else MUTED)
        qa = float(np.clip((loc - span + 0.1) / 0.6, 0, 1)); q.set_alpha(qa)
        if loc > span + 1.3:
            boxes[1].set_edgecolor(TONE); nums[1].set_color(TONE); boxes[1].set_linewidth(2.6)
    pipe(A / "task_trial.mp4", n_frames, draw, fig, audio=wav, poster_frame=int(1.85 * FPS))
    plt.close(fig)


# =============================================================================== 4. the onset steps
def dt_film():
    order = CFG.orders()[9]
    steps = [0, 5, 10, 20, 40]
    trials = [trial("co", "frozen", dt, None, seed=(20261129, 31), orders=[order]) for dt in steps]
    ref = max(bb["rms"] for _, _, bur, _ in trials for bb in bur)
    span = len(trials[0][1]) / SR
    slide_t, play_t, rest = 0.7, span, 0.45
    seg = slide_t + play_t + rest; T = 0.5 + seg * len(steps) + 1.2
    y = np.zeros(int(T * SR))
    starts = []
    for k, (_, x, _, _) in enumerate(trials):
        s0 = 0.5 + k * seg + slide_t; starts.append(s0)
        i0 = int(s0 * SR); y[i0:i0 + len(x)] += x
    y = y / np.abs(y).max() * 0.7
    wav = write_wav("dt_steps", y)
    fig = canvas()
    ax = rows_axes(fig, [0.07, 0.18, 0.56, 0.56], (0, span))
    zx = (trials[0][2][10]["on"] - 0.055, trials[0][2][10]["on"] + 0.115)          # zoom on the third repetition
    zz = fig.add_axes([0.70, 0.18, 0.26, 0.56]); zz.set_facecolor(BG); zz.set_xlim(*zx); zz.set_ylim(-0.7, 4.7); zz.axis("off")
    for b in range(5): zz.plot(zx, [b, b], color="#262624", lw=1)
    zz.text(zx[0], 5.25, "zoomed in", color=MUTED, fontproperties=FP["med"], fontsize=26)
    ax.add_patch(Rectangle((zx[0], -0.55), zx[1] - zx[0], 5.1, fill=False, ec="#5a5853", lw=1.2, ls=(0, (3, 3)), zorder=2))
    lev0 = lev_db(trials[0][2], ref)
    pats = add_bursts(ax, trials[0][2], lev0); zp = add_bursts(zz, trials[0][2], lev0, h=0.62)
    for p in pats + zp: p.set_alpha(1)
    ttl = fig.text(0.07, 0.83, "", color=PAPER, fontproperties=FP["light"], fontsize=64)
    sub = fig.text(0.07, 0.79, "same noise, same pattern; only the timing of the bands changes", color=MUTED, fontproperties=FP["body"], fontsize=26)
    ph = ax.axvline(-1, color=RED, lw=1.8, zorder=6)
    ons = [np.array([bb["on"] for bb in bur]) for _, _, bur, _ in trials]
    n_frames = int(T * FPS)

    def draw(i):
        tp = i / FPS
        k = int(np.clip((tp - 0.5) // seg, 0, len(steps) - 1)); loc = tp - 0.5 - k * seg
        a = float(np.clip(loc / slide_t, 0, 1)); a = a * a * (3 - 2 * a)
        prev = ons[max(k - 1, 0)]; cur = prev + (ons[k] - prev) * a
        for p, q_, o in zip(pats, zp, cur): p.set_x(o); q_.set_x(o)
        ttl.set_text(f"ΔT = {steps[k]} ms")
        pl = loc - slide_t
        ph.set_xdata([pl, pl] if 0 <= pl <= span else [-1, -1])
    pipe(A / "dt_steps.mp4", n_frames, draw, fig, audio=wav, poster_frame=int(2.4 * FPS))
    plt.close(fig)


# =============================================================================== 5. coherence GIF (illustration)
def coherence_gif():
    rng = np.random.default_rng(5)
    fps, T = 15, 8.0; n = int(fps * T)
    tt = np.linspace(0, 40, 4000)
    def env(seed, rate):
        r = np.random.default_rng(seed); e = np.zeros_like(tt)
        for f in rate: e += r.uniform(0.4, 1) * (1 + np.sin(2 * np.pi * f * tt / 10 + r.uniform(0, 6.3)))
        return e / e.max()
    eA, eB = env(1, [2.1, 4.3, 0.9]), env(2, [3.3, 1.4, 5.1])
    rows = ["A", "B", "A", "n", "B", "A", "B", "n"]
    envs = [eA if g == "A" else eB if g == "B" else env(10 + i, [2.7, 3.9, 1.7]) for i, g in enumerate(rows)]
    fig = plt.figure(figsize=(14.4, 8.1), dpi=100, facecolor="#FFFFFF")
    ax = fig.add_axes([0.13, 0.08, 0.66, 0.84]); ax.set_xlim(0, 6); ax.set_ylim(-0.6, 8.2); ax.axis("off")
    labels = ["8 kHz", "4", "2", "1.4", "1", "0.7", "0.5", "0.25 kHz"]
    fills, lns = [], []
    for i in range(8):
        y0 = 7.3 - i * 1.0
        ax.text(-0.08, y0 + 0.3, labels[i], ha="right", va="center", fontproperties=FP["med"], fontsize=14, color="#6B6A66")
        fills.append(None); lns.append(ax.plot([], [], lw=2.4, color="#B9B4AA")[0])
    COL = {"A": "#A51E22", "B": "#2166AC", "n": "#B9B4AA"}
    brA = fig.text(0.82, 0.70, "", color=COL["A"], fontproperties=FP["semi"], fontsize=24)
    brB = fig.text(0.82, 0.38, "", color=COL["B"], fontproperties=FP["semi"], fontsize=24)
    frames = []
    for k in range(n):
        tp = k / fps; off = int(tp * 60)
        bind = float(np.clip((tp - 3.0) / 1.5, 0, 1))
        for i, g in enumerate(rows):
            y0 = 7.3 - i * 1.0; seg = envs[i][off:off + 600]; xs = np.linspace(0, 6, len(seg))
            if fills[i] is not None: fills[i].remove()
            c0 = np.array(matplotlib.colors.to_rgb("#B9B4AA")); c1 = np.array(matplotlib.colors.to_rgb(COL[g]))
            col = c0 + (c1 - c0) * bind
            fills[i] = ax.fill_between(xs, y0, y0 + 0.78 * seg, color=col, alpha=0.30 + 0.25 * bind, lw=0)
            lns[i].set_data(xs, y0 + 0.78 * seg); lns[i].set_color(col)
        brA.set_text("source 1" if bind > 0.6 else ""); brB.set_text("source 2" if bind > 0.6 else "")
        brA.set_alpha(bind); brB.set_alpha(bind)
        fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    from PIL import Image
    ims = [Image.fromarray(f).resize((1200, 675), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    out = A / "tc_coherence.gif"
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, disposal=1)
    subprocess.run(["gifsicle", "-O3", "--batch", str(out)], check=False)
    Image.fromarray(frames[-1]).save(A / "tc_coherence_last.png")
    print("wrote", out.name, out.stat().st_size // 1024, "kB")


# =============================================================================== 6. predictions (illustration, on paper)
def predictions():
    dts = np.array([0, 5, 10, 20, 40]); xx = np.linspace(0, 40, 200)
    short = 8 * np.exp(-xx / 6) + 0.6; long_ = 8 * np.exp(-xx / 90) + 0.6
    def base(transparent=False):
        fig = plt.figure(figsize=(7.6, 4.6), dpi=200, facecolor="none" if transparent else "#FFFFFF")
        ax = fig.add_axes([0.14, 0.17, 0.80, 0.76]); ax.set_facecolor("none")
        ax.set_xlim(-2, 42); ax.set_ylim(0, 10); return fig, ax
    fig, ax = base()
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#3a3936")
    ax.set_xticks(dts); ax.set_yticks([0, 5, 10])
    for lab in ax.get_xticklabels() + ax.get_yticklabels(): lab.set_fontproperties(FP["med"]); lab.set_fontsize(12); lab.set_color("#2A2926")
    ax.set_xlabel("ΔT, onset shift between bands (ms)", fontproperties=FP["med"], fontsize=13, color="#2A2926")
    ax.set_ylabel("Benefit of grouping (dB)", fontproperties=FP["med"], fontsize=13, color="#2A2926")
    fig.savefig(A / "pred_axes.png", facecolor="#FFFFFF"); plt.close(fig)
    for name, yv, col, lab, ls in (("pred_short", short, "#A51E22", "a short window: binding breaks within ~10 ms", "-"),
                                   ("pred_long", long_, "#2166AC", "a long window: binding survives 40 ms", (0, (5, 4)))):
        fig, ax = base(transparent=True); ax.axis("off")
        ax.plot(xx, yv, color=col, lw=3.2, ls=ls, solid_capstyle="round")
        yl = 7.75 if name == "pred_long" else 1.75
        ax.text(41.5, yl, lab, color=col, fontproperties=FP["med"], fontsize=12, ha="right", va="bottom")
        fig.savefig(A / f"{name}.png", transparent=True); plt.close(fig)
    print("wrote predictions")


if __name__ == "__main__":
    which = sys.argv[1:] or ["car", "cmr", "task", "dt", "gif", "pred"]
    {"car": car_film, "cmr": cmr_film, "task": task_film, "dt": dt_film, "gif": coherence_gif, "pred": predictions}
    for w in which:
        {"car": car_film, "cmr": cmr_film, "task": task_film, "dt": dt_film, "gif": coherence_gif, "pred": predictions}[w]()
