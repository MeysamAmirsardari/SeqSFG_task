"""d' vs tone level, comodulated vs random, per precursor step (model CN unit and AN at 1 kHz).
Error bars: SE from resampling noise tokens. Dashed line: d' = 1.27 (70.7% in 3AFC)."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = Path(__file__).parent; rng = np.random.default_rng(2)
STEPS = [('sync_0', '0 ms (sync)'), ('frozen_5', '5 ms'), ('frozen_10', '10 ms'),
         ('frozen_20', '20 ms'), ('frozen_40', '40 ms'), ('none_0', 'No precursors (P0)')]
def dcurve(name, key):
    m = loadmat(H / 'results' / f'{name}.mat'); lev = m['levels'].ravel()
    b0 = int(round(float(m['target_on'].squeeze()) / 1e-3)); b1 = b0 + 60
    r = m[key][:, :, b0:b1].mean(2); nt = r.shape[1]
    d = lambda r: (r[:-1].mean(1) - r[-1].mean()) / r[-1].std(ddof=1)
    boot = np.array([d(r[:, rng.integers(0, nt, nt)]) for _ in range(500)])
    return lev, d(r), boot.std(0)
for key, title in [('CN', 'Model CN unit at 1 kHz (Viswanathan et al. 2024)'), ('AN1k', 'Model AN fibre at 1 kHz')]:
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, (s, lab) in zip(axs.ravel(), STEPS):
        for env, col, mk, nm in [('co', '#e07b39', 's', 'Comodulated'), ('rand', '#3b82c4', '^', 'Random')]:
            lev, d, se = dcurve(f'{env}_{s}', key)
            ax.errorbar(lev, d, se, fmt=mk + '-', color=col, mfc='white', capsize=2, label=nm)
        if s == 'sync_0':
            lev, d, se = dcurve('ref_sync_0', key)
            ax.errorbar(lev, d, se, fmt='o:', color='0.5', mfc='white', capsize=2, label='Band alone')
        ax.axhline(1.27, color='0.6', ls='--', lw=0.8); ax.set_title(lab)
    axs[0, 0].legend(frameon=False, fontsize=8)
    for a in axs[1]: a.set_xlabel('Tone level (dB SPL, nominal)')
    for a in axs[:, 0]: a.set_ylabel("d'")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(H / f'dprime_curves_{key}.png', dpi=150)
