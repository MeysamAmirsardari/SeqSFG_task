"""Listener psychometric functions (pooled main trials of the 14 sessions in
pooled_14_noS119), binned in 4-dB bins, as proportion correct and as 3AFC d',
next to the model's CN-unit d' curves. Bins with fewer than 15 trials are dropped."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.io import loadmat
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'figures/tcmr'))
from plot_pooled import load
z = np.load(ROOT / 'figures/tcmr/group/pooled_14_noS119_bootstrap.npz', allow_pickle=True)
folders = json.loads(str(z['key']))[0]
data = {}
for f in folders:
    for k, (L, C) in load(ROOT / f)[2].items():
        a, b = data.setdefault(k, ([], [])); a.extend(L); b.extend(C)
pc_of_d = lambda d: quad(lambda x: norm.pdf(x - d) * norm.cdf(x) ** 2, -10, 15)[0]
def d_of_pc(p):
    p = min(max(p, 0.34), 0.995)
    return brentq(lambda d: pc_of_d(d) - p, -3, 8)
EDGES = np.arange(46, 90, 4.0)
STEPS = [('sync_0', '0 ms (sync)'), ('frozen_5', '5 ms'), ('frozen_10', '10 ms'),
         ('frozen_20', '20 ms'), ('frozen_40', '40 ms'), ('none_0', 'No precursors (P0)')]
def binned(name):
    L, C = map(np.array, data[name]); out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (L >= lo) & (L < hi)
        if m.sum() >= 15:
            p = C[m].mean(); n = m.sum()
            out.append((L[m].mean(), p, np.sqrt(p * (1 - p) / n), n))
    return np.array(out)
def model(name):
    m = loadmat(H / 'results' / f'{name}.mat'); lev = m['levels'].ravel()
    b0 = int(round(float(m['target_on'].squeeze()) / 1e-3)); r = m['CN'][:, :, b0:b0 + 60].mean(2)
    return lev, (r[:-1].mean(1) - r[-1].mean()) / r[-1].std(ddof=1)
fig, axs = plt.subplots(2, 6, figsize=(17, 6), sharey='row')
for j, (s, lab) in enumerate(STEPS):
    for env, col, mk, nm in [('co', '#e07b39', 's', 'Comodulated'), ('rand', '#3b82c4', '^', 'Random')]:
        b = binned(f'{env}_{s}')
        axs[0, j].errorbar(b[:, 0], b[:, 1], b[:, 2], fmt=mk + '-', color=col, mfc='white', capsize=2, label=nm)
        dl = [d_of_pc(p) for p in b[:, 1]]
        axs[1, j].plot(b[:, 0], dl, mk + '-', color=col, mfc='white', label='Listeners, ' + nm.lower())
        lev, dm = model(f'{env}_{s}')
        axs[1, j].plot(lev, dm, mk + ':', color=col, alpha=0.6, label='Model CN, ' + nm.lower())
    axs[0, j].axhline(0.707, color='0.6', ls='--', lw=0.8); axs[0, j].axhline(1/3, color='0.8', lw=0.8)
    axs[1, j].axhline(1.27, color='0.6', ls='--', lw=0.8)
    axs[0, j].set_title(lab); axs[1, j].set_xlabel('Tone level (dB SPL, nominal)')
    for a in axs[:, j]: a.set_xlim(46, 86)
axs[0, 0].set_ylabel('Proportion correct (listeners)'); axs[1, 0].set_ylabel("d'  (listeners: 3AFC from Pc)")
axs[0, 0].legend(frameon=False, fontsize=8); axs[1, 0].legend(frameon=False, fontsize=7)
fig.suptitle('Listeners (n = 14, pooled trials, 4-dB bins, ≥15 trials) vs model CN unit')
fig.tight_layout(); fig.savefig(H / 'listener_vs_model_curves.png', dpi=140)
for s, _ in STEPS:
    print(s, 'co n=%d rand n=%d' % (len(data['co_' + s][0]), len(data['rand_' + s][0])))
