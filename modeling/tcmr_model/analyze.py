"""Model vs listeners for tcmr_exp1f. Model threshold = tone level where d' of the
mean rate in the final-burst window reaches 1.27 (70.7% correct in 3AFC);
d' = (mean tone - mean no tone) / sd(no tone) across noise tokens; CI by
resampling tokens. Listener values: pooled_14_noS119 fits and bootstrap draws."""
import json, os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

H = Path(__file__).parent; ROOT = H.parents[1]
CRIT, NB = 1.27, 1000
STEPS = ['sync_0', 'frozen_5', 'frozen_10', 'frozen_20', 'frozen_40', 'none_0']
LAB = ['0 (sync)', '5', '10', '20', '40', 'P0']
rng = np.random.default_rng(1)

def thresh(r, lev):
    """r: (levels+null, tokens) window rates -> threshold (nan if d' never reaches CRIT)."""
    d = (r[:-1].mean(1) - r[-1].mean()) / r[-1].std(ddof=1)
    for i in range(1, len(d)):
        if d[i-1] < CRIT <= d[i]:
            return lev[i-1] + (CRIT - d[i-1]) / (d[i] - d[i-1]) * (lev[i] - lev[i-1])
    return lev[0] if d[0] >= CRIT else np.nan

model = {}
for f in sorted((H / os.environ.get('TCMR_RES', 'results')).glob('*.mat')):
    m = loadmat(f); lev = m['levels'].ravel(); t0 = float(m['target_on'].squeeze())
    b0 = int(round(t0 / 1e-3)); b1 = b0 + int(round((float(m['burst_s'].squeeze()) + 0.010) / 1e-3))
    res = {}
    for key in ('CN', 'AN1k'):
        r = m[key][:, :, b0:b1].mean(2)
        nt = r.shape[1]
        boot = [thresh(r[:, rng.integers(0, nt, nt)], lev) for _ in range(NB)]
        res[key] = (thresh(r, lev), np.array(boot))
    model[f.stem] = res

z = np.load(ROOT / 'figures/tcmr/group/pooled_14_noS119_bootstrap.npz', allow_pickle=True)
names = list(z['names']); draws = z['draws']; point = json.loads(str(z['key']))[1]
L = {n: (point[n], draws[:, names.index(n)]) for n in names}

def cmr(src, s):
    (c, cb), (r, rb) = src['co_' + s], src['rand_' + s]
    return r - c, np.nanpercentile(rb - cb, [2.5, 97.5])

rows = []
for s, lab in zip(STEPS, LAB):
    lv, lci = cmr(L, s)
    out = [lab, lv, lci]
    for key in ('CN', 'AN1k'):
        src = {n: model[n][key] for n in model}
        out += list(cmr(src, s)) if ('co_' + s) in src else [np.nan, [np.nan] * 2]
    rows.append(out)
print('step      listeners CMR [95% CI]   model CN CMR [CI]       model AN(1 kHz) CMR [CI]')
for lab, lv, lci, cv, cci, av, aci in rows:
    print('%-9s %5.1f [%5.1f %5.1f]      %5.1f [%5.1f %5.1f]      %5.1f [%5.1f %5.1f]' % (lab, lv, *lci, cv, *cci, av, *aci))
print('\nthresholds (dB SPL nominal)    listeners   model CN   model AN1k')
for n in names:
    print('%-16s %8.1f %10.1f %10.1f' % (n, L[n][0], model.get(n, {}).get('CN', [np.nan])[0], model.get(n, {}).get('AN1k', [np.nan])[0]))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(STEPS))
for i, (k, col, mk, lab) in enumerate([(None, 'k', 'o', 'Listeners (n = 14)'), ('CN', '#2b6cb0', 's', 'Model, CN unit (Viswanathan 2024)'), ('AN1k', '#7fa7d6', '^', 'Model, AN fibre at 1 kHz only')]):
    v = [r[1] if k is None else (r[3] if k == 'CN' else r[5]) for r in rows]
    ci = np.array([r[2] if k is None else (r[4] if k == 'CN' else r[6]) for r in rows])
    ax[0].errorbar(x + (i - 1) * 0.12, v, yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], fmt=mk + '-', color=col, label=lab, capsize=2)
ax[0].axhline(0, color='0.6', lw=0.8); ax[0].set_xticks(x, LAB); ax[0].set_xlabel('Precursor step (ms per band)')
ax[0].set_ylabel('CMR = random − comodulated (dB)'); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title('CMR by step')
order = [f'{e}_{s}' for s in STEPS for e in ('co', 'rand')] + ['ref_sync_0']
xx = np.arange(len(order))
ax[1].plot(xx, [L[n][0] for n in order], 'ko', label='Listeners')
ax[1].plot(xx, [model[n]['CN'][0] for n in order], 's', color='#2b6cb0', label='Model CN')
ax[1].set_xticks(xx, [n.replace('_frozen', '').replace('_0', '') for n in order], rotation=60, fontsize=7)
ax[1].set_ylabel('Threshold (dB SPL, nominal)'); ax[1].set_title('Thresholds'); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(H / 'tcmr_model_vs_listeners.png', dpi=160)
