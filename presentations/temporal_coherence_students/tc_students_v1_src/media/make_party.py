"""Cold-open assets: the reception photo graded dark and warm, a spotlight version, multi-talker babble and a
'focus' version in which one talker comes forward. Voices: macOS `say` (offline speech synthesis)."""
import subprocess, numpy as np, soundfile as sf
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
HERE = Path(__file__).resolve().parent; A = HERE.parent / "assets"; V = HERE / "voices"
SR = 48000

# ---- photo: graded, and a spotlight on one talker (the officer at the centre, facing his partner)
im = Image.open(HERE.parent / "web/party_usnavy.jpg").convert("RGB")
W, H = im.size                                        # 2100 x 1395; slide is 16:9 -> crop top/bottom
ch = int(W * 9 / 16); top = int((H - ch) * 0.55)
im = im.crop((0, top, W, top + ch)).resize((2400, 1350), Image.LANCZOS)
g = ImageEnhance.Color(im).enhance(0.82)
g = ImageEnhance.Brightness(g).enhance(0.72)
g = ImageEnhance.Contrast(g).enhance(1.06)
arr = np.asarray(g).astype(np.float32) / 255
yy, xx = np.mgrid[0:1350, 0:2400]
vig = 1 - 0.55 * np.clip(((xx - 1200) / 1500) ** 2 + ((yy - 640) / 1000) ** 2, 0, 1)   # soft vignette
arr = arr * vig[..., None]
arr[..., 0] *= 1.03; arr[..., 2] *= 0.94                                               # a little warmth
Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(A / "party_graded.jpg", quality=92)
# spotlight: everything blurred and darker except one talker
cx, cy, r = 1150, 690, 230                               # officer's head and shoulders in the 2400x1350 frame
blur = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14))
blur = ImageEnhance.Brightness(blur).enhance(0.42)
sharp = Image.fromarray((np.clip(arr * 1.12, 0, 1) * 255).astype(np.uint8))
d = np.sqrt((xx - cx) ** 2 + ((yy - cy) * 1.05) ** 2)
m = np.clip((r + 90 - d) / 90, 0, 1) ** 1.5
out = np.asarray(blur).astype(np.float32) * (1 - m[..., None]) + np.asarray(sharp).astype(np.float32) * m[..., None]
Image.fromarray(out.astype(np.uint8)).save(A / "party_focus.jpg", quality=92)

# ---- voices
lines = {
    "Daniel": "So I told him, if we leave at six we will miss the traffic, but of course nobody listened to me.",
    "Moira": "Have you tried the little pastries by the window? They are honestly the best thing here tonight.",
    "Fred": "The game went into overtime and then the power went out in the whole building, can you believe it.",
    "Kathy": "She moved to Chicago last spring and she says the winters are not as bad as everyone warned her.",
    "Ralph": "We should really plan the trip before the prices go up again in the summer, I keep saying that.",
    "Karen": "My sister just started a new job at the hospital and she already loves the people she works with.",
    "Albert": "I think the band is going to play again after the speeches, so let us grab a table near the front.",
}
tracks = {}
for v, t in lines.items():
    f = V / f"{v}.aiff"
    if not f.exists():
        subprocess.run(["say", "-v", v, "-r", "175", "-o", str(f), t], check=True)
    x, sr = sf.read(f)
    if x.ndim > 1: x = x.mean(1)
    n = int(len(x) * SR / sr); x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    tracks[v] = x / (np.sqrt(np.mean(x ** 2)) + 1e-9)
rng = np.random.default_rng(7)
DUR = 7.5; N = int(DUR * SR)
def place(x, start):
    y = np.zeros(N); i0 = int(start * SR); y[i0:i0 + len(x)] = x[: max(0, N - i0)]; return y
starts = {v: s for v, s in zip(lines, [0.0, 0.35, 0.15, 0.6, 0.25, 0.5, 0.05])}
pans = {v: p for v, p in zip(lines, [-0.1, 0.55, -0.6, 0.25, 0.8, -0.35, -0.85])}
ir_t = np.arange(int(0.7 * SR)) / SR
ir = rng.standard_normal(len(ir_t)) * np.exp(-ir_t / 0.11); ir[0] = 6.0; ir /= np.sqrt(np.sum(ir ** 2))
def room(x):
    return np.convolve(x, ir)[:len(x)]
def stereo(gains, focus=None, ramp=None):
    L = np.zeros(N); R = np.zeros(N)
    for v in lines:
        x = room(place(tracks[v], starts[v])) * gains[v]
        if ramp is not None and v != focus: x = x * ramp
        if ramp is not None and v == focus: x = x * (1 + 3.0 * (1 - ramp))
        p = pans[v]; L += x * np.cos((p + 1) * np.pi / 4); R += x * np.sin((p + 1) * np.pi / 4)
    # a little room tone: low hum and clinks
    tone = room(rng.standard_normal(N) * 0.05)
    return np.stack([L + tone, R + tone], 1)
gains = {v: 1.0 for v in lines}
babble = stereo(gains)
t = np.arange(N) / SR
ramp = np.clip(1 - (t - 1.0) / 1.6, 0.16, 1.0)            # others fall away from 1.0 s to 2.6 s; one voice rises
focus = stereo(gains, focus="Daniel", ramp=ramp)
for name, y in (("party_babble", babble), ("party_focus", focus)):
    fade = np.minimum(1, np.minimum(t / 0.4, (DUR - t) / 0.8))[:, None]
    y = y * fade; y = y / np.abs(y).max() * 0.71
    sf.write(HERE / f"{name}.wav", y, SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(HERE / f"{name}.wav"), "-c:a", "libmp3lame", "-b:a", "192k", str(A / f"{name}.mp3")], check=True)
print("party assets written")
