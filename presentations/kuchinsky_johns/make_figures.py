from pathlib import Path
import sys,json,csv,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image,ImageChops
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
OUT=Path(__file__).resolve().parent/'assets'
MODEL=Path('/Users/eminent/Projects/Rate_RNN_py')
plt.rcParams.update({'font.family':'Arial','font.size':14,'axes.titlesize':16,'axes.labelsize':14,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'savefig.facecolor':'white','figure.facecolor':'white','text.color':'#252525','axes.labelcolor':'#252525','xtick.color':'#444444','ytick.color':'#444444'})
INK='#282828'; ACC='#995134'; GREY='#939393'
def save(fig,name):
 fig.savefig(OUT/(name+'.png'),dpi=210,bbox_inches='tight'); fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def clean(ax): ax.grid(axis='y',color='#e5e5e5',lw=.7);ax.set_axisbelow(True)
# Crop white margins from supplied figures, retain labels.
for n in [3,4,5,6,7,9,10,11,12,13,14]:
 im=Image.open(OUT/f'image{n}.png').convert('RGB'); arr=np.asarray(im); mask=np.any(arr<235,axis=2); yy,xx=np.where(mask)
 im.crop((max(0,xx.min()-12),max(0,yy.min()-12),min(im.width,xx.max()+13),min(im.height,yy.max()+13))).save(OUT/f'crop{n}.png')
# Actual model output used to introduce learned pre-activation.
r=list(csv.DictReader((MODEL/'final_figures/figure_4_ab_ba/data/model_figure4_mechanism_timecourses.csv').open()))
fig,axs=plt.subplots(1,2,figsize=(10,3.2))
for ax,metric,title in zip(axs,['predicted_minus_unexpected_recurrent_current','unexpected_minus_predicted_excitatory_rate'],['Learned input to the next tone','Response to the next tone']):
 q=[z for z in r if z['metric']==metric]; ts=sorted(set(float(z['time_from_target_ms']) for z in q)); vals=np.array([[float(z['difference']) for z in q if float(z['time_from_target_ms'])==t] for t in ts]);mean=vals.mean(1)
 ax.axvspan(-180,0,color='#f1eeea');ax.axvline(0,color=GREY,lw=1);ax.axhline(0,color='#aaaaaa',lw=.7)
 ax.plot(ts,mean,color=INK,lw=2);ax.set_xlim(-180,180);ax.set_title(title,loc='left');ax.set_xlabel('Time from second-tone onset (ms)');ax.set_ylabel('Predicted − unexpected\nrecurrent input' if 'current' in metric else 'Unexpected − predicted\nresponse (model units)')
 ax.set_xticks([-180,0,180])
fig.tight_layout(w_pad=2);save(fig,'sequence_model')
# Session-matched stimulus examples, regenerated from saved config (not replayed trials).
from seqsfg.config import Config,validate
from seqsfg.asynchrony import build_interval
from seqsfg.stimulus import FIGURE
cfg=Config.from_dict(json.loads((ROOT/'data/P01/session_09/session.json').read_text())['config']);d=validate(cfg)
fig,axs=plt.subplots(1,3,figsize=(12,3.2),sharex=True,sharey=True)
for ax,(step,present) in zip(axs,[(0,True),(12,True),(12,False)]):
 iv=build_interval(cfg,d,1209,step,'rising',present,absent='plain')
 for on,ch,k in zip(iv.onset,iv.channel,iv.kind):
  ax.add_patch(Rectangle((on*cfg.grid_ms/1000,ch-.35),cfg.tone_dur_ms/1000,.7,facecolor=ACC if present and k==FIGURE else '#c9c9c9',edgecolor='none'))
 ax.set(xlim=(0,4.3),ylim=(-1,d.n_channels),xlabel='Time (s)');ax.set_title(f'Step {step} ms' if present else 'No recurring figure',loc='left');ax.set_xticks([0,1,2,3,4]);ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Frequency channel');fig.tight_layout();save(fig,'sfg_scenes')
# Single-group geometry: onset step, total span and overlap.
fig,axs=plt.subplots(1,3,figsize=(10,2.7),sharey=True)
for ax,step in zip(axs,[0,12,20]):
 for i in range(7):ax.add_patch(Rectangle((i*step,i-.25),40,.5,facecolor=INK))
 ax.set(xlim=(-5,170),ylim=(-.8,6.8),xlabel='Time within group (ms)',title=f'Step {step} ms');ax.set_xticks([0,80,160]);ax.set_yticks([])
 ax.spines[['left','top','right']].set_visible(False)
axs[0].set_ylabel('7 components');fig.tight_layout();save(fig,'shear_geometry')
# Figure detection from logged behavioral pilot.
s=json.loads((ROOT/'data/P01/session_09/analysis_review/summary.json').read_text());cells=s['cells'];x=np.array([c['step_ms'] for c in cells])
fig,axs=plt.subplots(1,2,figsize=(10.5,3.8))
for key,lab,col,marker,offset in [('hit','Hits',INK,'o',-.3),('fa','False alarms',ACC,'s',.3)]:
 y=np.array([c['hit_rate' if key=='hit' else 'false_alarm_rate'] for c in cells]);ci=np.array([c[key+'_ci'] for c in cells]);axs[0].errorbar(x+offset,y,yerr=np.array([y-ci[:,0],ci[:,1]-y]),fmt=marker,color=col,ms=6,capsize=2,label=lab)
axs[0].set(xlabel='Component onset step (ms)',ylabel='Response probability',ylim=(0,1.08));axs[0].legend(frameon=False)
y=np.array([c['dprime'] for c in cells]);ci=np.array([c['dprime_interval'] for c in cells]);axs[1].errorbar(x,y,yerr=[y-ci[:,0],ci[:,1]-y],fmt='o',color=INK,capsize=3);axs[1].axhline(0,color=GREY,lw=1,ls=':');axs[1].set(xlabel='Component onset step (ms)',ylabel="Sensitivity (d′)")
for ax in axs:ax.set_xticks(x);clean(ax)
fig.tight_layout(w_pad=3);save(fig,'sfg_behavior')
# Four-tone pilot.
fig,ax=plt.subplots(figsize=(6.5,3.6));x=[0,12.5,25,41.7,62.5,83.3];y=[1.8899,17.9797,16.0181,16.9706,20.1815,20.1815]
ax.plot(x,y,'o-',color=INK,lw=2);ax.axhline(22.653,color=ACC,ls=':',label='Target tone alone');ax.set(xlabel='Adjacent-component onset step (ms)',ylabel='Displacement threshold (ms)',ylim=(0,27));ax.legend(frameon=False,loc='lower right');clean(ax);fig.tight_layout();save(fig,'four_tone')
# AB examples. Layout illustrates the exact session configuration, fresh illustrative schedule.
fig,axs=plt.subplots(3,1,figsize=(9.5,4.2),sharex=True)
starts=np.array([0,342,659,1006,1322,1660])
for ax,lag,title in zip(axs,[0,37.5,75],['0 ms lag: synchronous','37.5 ms lag: partial overlap','75 ms lag: no overlap in the standard']):
 for j,t in enumerate(starts):
  ax.add_patch(Rectangle((t,0),75,.28,facecolor='#b5b5b5'))
  shift=20 if j==4 else 0
  ax.add_patch(Rectangle((t+lag-shift,1),75,.28,facecolor=ACC if shift else INK))
  if shift:ax.add_patch(Rectangle((t+lag,1),75,.28,facecolor='none',edgecolor=ACC,lw=1,linestyle=':'))
 ax.set_yticks([.14,1.14],['A','B']);ax.set_ylim(-.2,1.7);ax.set_title(title,loc='left',fontsize=13);ax.spines[['top','left','right']].set_visible(False)
axs[-1].set_xlabel('Time (ms)');axs[-1].set_xlim(-30,1850);fig.tight_layout(h_pad=.7);save(fig,'ab_design')
# Latest AB staircase and fit dots; omit 75%-of-duration lag only in main view.
r=list(csv.DictReader((ROOT/'data/L01/tpair_session_02/analysis_review/thresholds.csv').open()))
for allpoints in [False,True]:
 rr=[z for z in r if allpoints or z['condition']!='lag_56p25'];fig,(ax,rate)=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[1.65,1]});pair=[z for z in rr if z['condition']!='b_alone'];xp=np.array([float(z['lag_ms']) for z in pair]);yp=np.array([float(z['threshold_ms']) for z in pair]);ax.plot(xp,yp,'o-',color=INK,label='Staircase',lw=1.7);ax.scatter(xp,[float(z['fitted_threshold_ms']) for z in pair],color=ACC,marker='s',s=36,label='Psychometric fit',zorder=4)
 ax.axhline(float(r[-1]['threshold_ms']),color=GREY,ls=':',label='B alone (staircase)');ax.set(xlabel='A-to-B onset lag (ms)',ylabel='Displacement threshold (ms)',ylim=(0,46));ax.set_xticks(xp);ax.legend(frameon=False,fontsize=11,loc='lower right');clean(ax)
 for xx,yy in zip(xp,yp):ax.annotate(f'{yy:.1f}',(xx,yy),xytext=(0,9),textcoords='offset points',ha='center',fontsize=12)
 rate.scatter(range(len(rr)),[100*int(z['correct'])/int(z['n_main']) for z in rr],color=INK,s=42);rate.axhline(50,color=GREY,ls=':');rate.set_xticks(range(len(rr)),[f"{float(z['lag_ms']):g}" if z['lag_ms'] else 'B only' for z in rr],rotation=35,ha='right');rate.set(xlabel='A-to-B onset lag (ms)',ylabel='Correct (%)',ylim=(45,100));clean(rate);fig.tight_layout(w_pad=3);save(fig,'ab_results_all' if allpoints else 'ab_results')
# ABBA recordings: data only, no pooled-trial precision disguised as animal precision.
base=MODEL/'paper_sequences/analysis/paper/ab_ba';c1=json.loads((base/'c1_balanced.json').read_text());c2=json.loads((base/'c2_signed.json').read_text());keys=['D1_zero','D2_zero','D1_gap','D2_gap'];labs=['Day 1\nNo gap','Day 2\nNo gap','Day 1\nGap','Day 2\nGap']
fig,axs=plt.subplots(1,2,figsize=(10.5,3.6))
y=[c1['pairs'][k+'|False']['seq']['acc50'] for k in keys];e=[c1['pairs'][k+'|False']['seq']['sd50'] for k in keys]
axs[0].errorbar(range(4),y,yerr=e,fmt='o',color=INK,capsize=3);axs[0].axhline(.5,color=GREY,ls=':');axs[0].set(ylim=(.35,.72),ylabel='Rare vs regular decoding',title='Balanced across sequence and run');axs[0].set_xticks(range(4),labs)
y=[100*c2['pairs'][k]['effect'] for k in keys];axs[1].scatter(range(4),y,color=INK,s=45);axs[1].axhline(0,color=GREY,lw=1);axs[1].axhline(14.18367,color=ACC,ls=':',label='Mean +14.2%');axs[1].set(ylim=(-5,39),ylabel='Rare − regular GFP (%)',title='Response after the second tone');axs[1].set_xticks(range(4),labs);axs[1].legend(frameon=False,fontsize=11)
for ax in axs:clean(ax)
fig.tight_layout(w_pad=3);save(fig,'abba_recordings')
# Accessible supporting originals, source identities retained in notes.
for src,name in [('tasks/shear/shear_probe.png','model_overlap_probe.png'),('tasks/shear/shear_curves.png','model_shear_full.png'),('paper_sequences/final_plots/paper/ab_ba/ed_ab0_declared_tests.png','abba_full.png')]:shutil.copy2(MODEL/src,OUT/name)
shutil.copy2(ROOT/'data/L01/tpair_session_01/analysis_review/tpair_session01_100ms.png',OUT/'ab_100ms.png')
print('Figures written to',OUT)
# Current SFG export supersedes the older panels embedded in the starting draft.
p=MODEL/'final_figures/figure_4/data';ex=np.load(p/'sfg_exemplar.npz');stim=ex['stim'];dt=float(ex['dt'][0]);figch=set(ex['figure_index'].tolist());rr=[z for z in csv.DictReader((p/'figure_4_summary.csv').open()) if z['preset']=='selective']
fig,axs=plt.subplots(1,2,figsize=(11.2,4),gridspec_kw={'width_ratios':[1.25,1]})
axs[0].axvspan(5,10,color='#f0ebe7')
for ch in range(stim.shape[0]):
 active=np.r_[False,stim[ch]>0,False].astype(int);starts=np.flatnonzero(np.diff(active)==1);stops=np.flatnonzero(np.diff(active)==-1)
 for st,en in zip(starts,stops):axs[0].add_patch(Rectangle((st*dt,ch-.35),(en-st)*dt,.7,facecolor=ACC if ch in figch else '#bbbbbb',edgecolor='none'))
axs[0].set(xlim=(0,15),ylim=(-1,37),xlabel='Time (s)',ylabel='Frequency channel',title='Figure from 5 to 10 s');axs[0].set_xticks([0,5,10,15])
x=[int(z['n_fig']) for z in rr]
for key,label,col in [('fig_figure_mod_pct','During figure',INK),('fig_cloud_mod_pct','During cloud',GREY)]:
 axs[1].errorbar(x,[float(z[key]) for z in rr],yerr=[float(z[key+'_sem']) for z in rr],fmt='o-',color=col,lw=2,capsize=3,label=label)
axs[1].set(xlabel='Figure components',ylabel='Change from frozen control (%)',title='Figure-channel response',ylim=(0,7));axs[1].set_xticks(x);axs[1].legend(frameon=False,fontsize=12);clean(axs[1]);fig.tight_layout(w_pad=2.5);save(fig,'sfg_model_current')
# Recreate shear plot directly from summaries recomputed from saved simulation runs.
ss=json.loads((OUT/'model_shear_summary.json').read_text());fig,axs=plt.subplots(1,2,figsize=(10.5,3.8))
for cond,col,marker in [('ordered',INK,'o'),('shuffled',GREY,'s')]:
 rr=ss[cond];xx=[z['step_ms'] for z in rr]
 axs[0].errorbar(xx,[z['rate']*1e5 for z in rr],yerr=[z['rate_sem']*1e5 for z in rr],fmt=marker+'-',color=col,lw=1.7,capsize=2,label=cond.capitalize())
 axs[1].errorbar(xx,[z['gain'] for z in rr],yerr=[z['gain_sem'] for z in rr],fmt=marker+'-',color=col,lw=1.7,capsize=2)
axs[0].set(xlabel='Component onset step (ms)',ylabel=r'Learning rate ($10^{-5}$ / s)',title='Weight learning');axs[0].legend(frameon=False,fontsize=12)
axs[1].set(xlabel='Component onset step (ms)',ylabel='Gain in leading-eigenvalue fraction',title='Response coherence after exposure')
for ax in axs:ax.set_xticks([0,5,15,25,35]);clean(ax)
fig.tight_layout(w_pad=3);save(fig,'shear_model')
