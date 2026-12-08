"""Single-interval tcmr_exp1f stimuli for the Viswanathan et al. (2024) model.

One .mat per condition: x (levels+null, tokens, samples) in pascals at 48 kHz.
Level calibration is nominal: bands at band_db (60) dB SPL each, the tone at its
level in dB SPL (sine peak sqrt(2)*20 uPa*10^(L/20)). The same noise token (seed)
is used at every tone level and for the no-tone interval.
"""
import math, sys
from pathlib import Path
import numpy as np
from scipy.io import savemat
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcmr.config import Config, validate
from tcmr.stimulus import build

V2 = len(sys.argv) > 1 and sys.argv[1] == 'v2'   # larger run: 30 tokens, 2.5-dB steps
LEVELS = [55.0 + 2.5 * i for i in range(12)] if V2 else [50.0, 55.0, 60.0, 65.0, 70.0, 75.0]
N_TOK = 30 if V2 else 10
cfg = validate(Config.load(Path(__file__).resolve().parents[2] / 'tcmr/configs/tcmr_exp1f.json'))
pa = lambda f, db: math.sqrt(2) * 20e-6 * 10 ** (db / 20)        # sine peak in Pa
out = Path(__file__).parent / ('stimuli_v2' if V2 else 'stimuli'); out.mkdir(exist_ok=True)
for cond in cfg.condition_list():
    rows, tgt = [], None
    for lev in LEVELS + [None]:
        toks = []
        for k in range(N_TOK):
            tr, buf = build(cfg, cond, lev, (7001, k), n_intervals=1,
                            signal_interval=1 if lev is not None else 0, amplitude=pa, _redraw=99)
            toks.append(buf[:, 0].astype(np.float64)); tgt = tr.target_on_s[0]
        n = max(len(t) for t in toks)
        rows.append(np.stack([np.pad(t, (0, n - len(t))) for t in toks]))
    n = max(r.shape[1] for r in rows)
    x = np.stack([np.pad(r, ((0, 0), (0, n - r.shape[1]))) for r in rows])
    savemat(out / f'{cond.name}.mat', dict(x=x, fs=float(cfg.sample_rate), levels=np.array(LEVELS),
            target_on=tgt, burst_s=cfg.burst_ms / 1000, name=cond.name))
    print(cond.name, x.shape, 'target %.3f s' % tgt, 'rms(null) %.1f dB SPL' % (20*np.log10(np.sqrt(np.mean(x[-1]**2))/20e-6)))
