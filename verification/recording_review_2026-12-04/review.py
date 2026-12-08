"""Read-only audit of recordings; writes derived results only alongside this script."""
from pathlib import Path
import sys, json, csv, hashlib
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tcmr.procedure import fit, Track
from tcmr.config import Config

STEPS = ['sync_0', 'frozen_5', 'frozen_10', 'frozen_20', 'frozen_40']
def interval(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x)-1) * stats.sem(x)
    return dict(n=len(x), mean=float(x.mean()), low=float(x.mean()-h), high=float(x.mean()+h))

audit, records, sources = [], [], {}
for path in sorted((ROOT/'data').glob('S*/tcmr_session_*/session.json')):
    meta = json.loads(path.read_text())
    if meta['status'] != 'complete':
        continue
    folder = path.parent
    for name in ['session.json', 'trials.jsonl', 'summary.json']:
        f = folder/name
        sources[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    summary = json.loads((folder/'summary.json').read_text())
    rows = [json.loads(s)['row'] for s in (folder/'trials.jsonl').read_text().splitlines()]
    main = [r for r in rows if r['phase']=='main' and r['status']=='ok']
    data = {}
    for r in main:
        L,C = data.setdefault(r['condition'], ([],[]))
        L.append(r['level_db']); C.append(bool(r['correct']))
    cfg = Config.from_dict(meta['config'])
    f = fit(data, lapse=cfg.lapse)
    th = {k:min(v,cfg.max_db) for k,v in f['thresholds_db'].items()}
    error = max(abs(th[k]-summary['thresholds_db'][k]) for k in th)
    assert error < .01, (folder, error)
    assert len(main) == cfg.n_tracks*cfg.trials_per_track
    mismatch = 0
    for tid in sorted(set(r['track'] for r in main)):
        rs = [r for r in main if r['track']==tid]
        cond = next(c for c in cfg.condition_list() if c.name==rs[0]['condition'])
        track = Track(cfg,cond,tid)
        for r in rs:
            mismatch += abs(track.level-r['level_db']) > 1e-6
            st = track.update(bool(r['correct']))
            mismatch += abs(st.next_level_db-r['next_level_db']) > 1e-6
    assert mismatch == 0, (folder,mismatch)
    q = np.array_split(main,4)
    rec = dict(code=meta['code'],folder=str(folder.relative_to(ROOT)),preset=cfg.name,
               main_trials=len(main),accuracy=float(np.mean([r['correct'] for r in main])))
    for s in STEPS:
        rec['cmr_'+s] = th['rand_'+s]-th['co_'+s]
    rec['drop_0_40'] = rec['cmr_sync_0']-rec['cmr_frozen_40']
    rec['co_change_40_0'] = th['co_frozen_40']-th['co_sync_0']
    rec['rand_change_40_0'] = th['rand_frozen_40']-th['rand_sync_0']
    rec['ref_minus_co_sync'] = th['ref_sync_0']-th['co_sync_0']
    rev = summary['reversal_thresholds_db']
    needed = ['rand_sync_0','co_sync_0','rand_frozen_40','co_frozen_40']
    rec['reversal_drop_0_40'] = (np.mean(rev[needed[0]])-np.mean(rev[needed[1]])-np.mean(rev[needed[2]])+np.mean(rev[needed[3]])) if all(all(v is not None for v in rev[k]) for k in needed) else None
    rec['reversal_cmr_5'] = np.mean(rev['rand_frozen_5'])-np.mean(rev['co_frozen_5']) if all(v is not None for k in ['rand_frozen_5','co_frozen_5'] for v in rev[k]) else None
    rec['minimum_quarter_accuracy'] = min(np.mean([r['correct'] for r in a]) for a in q)
    rec['rt_over_5s'] = sum(r['rt_ms']>5000 for r in main)
    rec['underflows_valid'] = sum(int(r.get('underflows') or 0) for r in rows if r['status']=='ok')
    commonfit = fit({k:v for k,v in data.items() if '_none_' not in k},lapse=cfg.lapse) if len(data)>11 else f
    t = commonfit['thresholds_db']
    rec['common11_drop_0_40'] = t['rand_sync_0']-t['co_sync_0']-t['rand_frozen_40']+t['co_frozen_40']
    records.append(rec)
    audit.append(dict(**rec,converged=f['converged'],summary_max_error=error,
        track_replay_mismatches=mismatch,thresholds=th,sigma=f['sigma_db'],
        quarter_accuracy=[float(np.mean([r['correct'] for r in a])) for a in q],
        valid_volumes=sorted(set(r['volume'] for r in rows if r['status']=='ok' and r['volume'] is not None)),
        practice=meta.get('practice'),easy=summary.get('easy_correct'),
        attention=summary.get('attention_alerts'),at_ceiling=summary.get('at_ceiling'),
        calibration=meta.get('levels_calibrated'),device=meta.get('audio_device',{}).get('name'),
        missing_reversal_conditions=[k for k,v in rev.items() if any(x is None for x in v)],
        flags=summary.get('flags')))
    print(meta['code'],'validated',flush=True)

cache = np.load(ROOT/'figures/tcmr/group/pooled_10_S115_bootstrap.npz')
pooled_paths = json.loads(str(cache['key']))[0]
pooled_codes = [Path(p).parts[1] for p in pooled_paths]
subsets = {
    'all_complete': records,
    'without_documented_exclusion_S110': [r for r in records if r['code']!='S110'],
    'existing_pooled10_membership': [r for r in records if r['code'] in pooled_codes],
    'without_S110_and_screen_flags_S108_S114_S115': [r for r in records if r['code'] not in ['S110','S108','S114','S115']],
    'without_S110_and_uncertain_observations_S107_S113': [r for r in records if r['code'] not in ['S110','S107','S113']],
}
metrics = ['cmr_'+s for s in STEPS]+['drop_0_40','co_change_40_0','rand_change_40_0','ref_minus_co_sync','common11_drop_0_40']
groups = {name:dict(codes=[r['code'] for r in rs],metrics={k:interval([r[k] for r in rs]) for k in metrics}) for name,rs in subsets.items()}
for name,g in groups.items():
    rs=subsets[name];x=np.array([r['drop_0_40'] for r in rs])
    g['primary_two_sided_t_p']=float(stats.ttest_1samp(x,0).pvalue)
    g['positive_primary']=int(sum(x>0))
    g['positive_cmr5']=sum(r['cmr_frozen_5']>0 for r in rs)
    valid=[r['reversal_drop_0_40'] for r in rs if r['reversal_drop_0_40'] is not None]
    g['reversal_drop_available']=interval(valid)
    print(name,json.dumps(g['metrics']['drop_0_40']), 'p',g['primary_two_sided_t_p'])

for r in records:
    for k,v in r.items():
        if isinstance(v,np.generic): r[k]=v.item()
(OUT/'audit.json').write_text(json.dumps(dict(sources=sources,participants=audit,groups=groups),indent=2,default=lambda x:x.item()))
with (OUT/'participants.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

# Evidence locked above. Figure: all complete sessions, equal participant weights;
# pointwise Student-t 95% intervals, no multiplicity adjustment. Two dot/interval
# panels, 10.5 x 4.7 inches, grayscale + teal; PDF and PNG.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.7),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.08,right=.97,bottom=.27,top=.78,wspace=.38)
fig.text(.08,.95,'Current recordings: a consistent 5-ms benefit, variable 0–40-ms change',fontsize=13)
fig.text(.08,.88,'13 complete sessions · participant-level estimates · descriptive interim analysis',fontsize=10,color='#5E6462')
g=groups['all_complete']['metrics'];rng=np.random.default_rng(20261204)
for j,s in enumerate(STEPS):
    k='cmr_'+s; vals=[r[k] for r in records];a=g[k]
    ax.scatter(j+rng.uniform(-.17,.17,len(vals)),vals,s=18,color='#8D8D88',alpha=.8)
    ax.errorbar(j,a['mean'],yerr=[[a['mean']-a['low']],[a['high']-a['mean']]],fmt='o',color='#1F6F5F',ms=6,capsize=4,lw=1.5)
ax.axhline(0,color='#5E6462',lw=.7)
ax.set_xticks(range(5),['0','5','10','20','40']);ax.set_xlabel('Onset step between bands (ms; equally spaced categories)')
ax.set_ylabel('CMR: random − comodulated (dB)');ax.set_title('Benefit by onset step',loc='left',fontsize=11)
keys=['co_change_40_0','rand_change_40_0','drop_0_40']
for y,k in enumerate(keys):
    a=g[k];col='#1F6F5F' if y==2 else '#404040'
    bx.errorbar(a['mean'],y,xerr=[[a['mean']-a['low']],[a['high']-a['mean']]],fmt='o',color=col,ms=6,capsize=4,lw=1.5)
bx.axvline(0,color='#5E6462',lw=.7);bx.set_yticks(range(3),['Co threshold\n40 − 0 ms','Random threshold\n40 − 0 ms','CMR drop\n0 − 40 ms'])
bx.set_ylim(2.6,-.6);bx.set_xlabel('Within-participant difference (dB)');bx.set_title('Components of the primary contrast',loc='left',fontsize=11)
fig.text(.08,.13,'Gray points: individual fitted CMRs. Whiskers: pointwise 95% t intervals across participants.',fontsize=9)
fig.text(.08,.085,'All complete sessions retained, including flagged S110; presets b–e differ in training, checks and added conditions.',fontsize=9)
fig.text(.08,.04,'Levels are uncalibrated in session metadata. These are relative dB differences, not verified dB SPL.',fontsize=9)
for ext in ['png','pdf']: fig.savefig(OUT/f'overview.{ext}',dpi=200)
from PIL import Image
Image.open(OUT/'overview.png').convert('L').save(OUT/'overview_grayscale.png')
print('Outputs:',OUT)
