"""Same layout as the pooled-threshold figure: threshold vs shear step, comodulated
and random panels. Listeners: pooled_14_noS119 fits, 95% bootstrap CI. Model: CN-unit
threshold at d' = 1.27, 95% CI from resampling noise tokens; above 75 dB (top tested
level) is shown as an up-arrow at 75."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import analyze as A                                  # reuses its model thresholds
H = Path(__file__).parent
STEPS = ['sync_0', 'frozen_5', 'frozen_10', 'frozen_20', 'frozen_40']; X = np.arange(5)
TOP = 82.5 if os.environ.get('TCMR_RES') == 'results_v2' else 75.0
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, env, ttl in [(axs[0], 'co', 'Comodulated'), (axs[1], 'rand', 'Random')]:
    lv = [A.L[f'{env}_{s}'][0] for s in STEPS]
    lc = np.array([np.nanpercentile(A.L[f'{env}_{s}'][1], [2.5, 97.5]) for s in STEPS])
    ax.errorbar(X - 0.06, lv, [lv - lc[:, 0], lc[:, 1] - lv], fmt='o-', color='k', capsize=3, label='14 listeners')
    mv = np.array([A.model[f'{env}_{s}']['CN'][0] for s in STEPS])
    mc = np.array([np.nanpercentile(A.model[f'{env}_{s}']['CN'][1], [2.5, 97.5]) for s in STEPS])
    ok = ~np.isnan(mv)
    ax.errorbar(X[ok] + 0.06, mv[ok], [mv[ok] - mc[ok, 0], mc[ok, 1] - mv[ok]], fmt='s-', color='#2b6cb0',
                mfc='white', capsize=3, label='Model (CN unit, %s tokens)' % ('30' if os.environ.get('TCMR_RES') == 'results_v2' else '10'))
    for i in np.where(~ok)[0]:
        ax.annotate('', (X[i] + 0.06, TOP + 1.5), (X[i] + 0.06, TOP), arrowprops=dict(arrowstyle='->', color='#2b6cb0'), annotation_clip=False)
        ax.plot(X[i] + 0.06, TOP, 's', color='#2b6cb0', mfc='white')
    ax.axhline(A.L['ref_sync_0'][0], color='k', ls=':', lw=1)
    ax.set_xticks(X, ['sync', '5', '10', '20', '40']); ax.set_xlabel('shear step (ms)'); ax.set_title(ttl)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axs[0].set_ylabel('threshold (dB SPL, nominal)\nlower = easier'); axs[0].legend(frameon=False, fontsize=8)
axs[1].text(4.45, A.L['ref_sync_0'][0], 'tone band alone\n(listeners)', fontsize=7, va='center')
fig.tight_layout(); fig.savefig(H / ('thresholds_model_vs_listeners%s.png' % ('_v2' if os.environ.get('TCMR_RES') == 'results_v2' else '')), dpi=150)
