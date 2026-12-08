"""Proposal schematic, not experimental data. Run with Python + Matplotlib."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/seqsfg-mpl')
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
TEAL, GRAY, INK, MUTED, RULE = '#1F6F5F', '#949994', '#171717', '#565D59', '#DDE2DE'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':13, 'text.color':INK,
                     'svg.fonttype':'none', 'pdf.fonttype':42})
FREQ = [4000, 2000, 1000, 500, 250]
GROUP = {250:'A', 500:'B', 1000:'T', 2000:'A', 4000:'B'}

def envelope(seed, which):
    # Illustrative contours only; not a simulated 20-Hz masker realization.
    t=np.linspace(0,1,100)
    rng=np.random.default_rng(seed+which*1000)
    z=.62+.16*np.sin(2*np.pi*t+rng.uniform(0,6))+.12*np.sin(4*np.pi*t+rng.uniform(0,6))
    gate=np.minimum(np.minimum(t/.2, (1-t)/.2),1).clip(0)
    return t, z*gate

def burst(ax, onset, group, seed, target=False):
    for j,f in enumerate(FREQ):
        shared=GROUP[f] in (group,'T')
        t,z=envelope(seed, 0 if shared else 1)
        base=4-j
        ax.fill_between(onset+50*t, base-.23, base-.23+.55*z,
                        color=TEAL if shared else GRAY, lw=0)
        if target and f==1000:
            ax.plot([onset+8,onset+42],[base-.05,base-.05],color=INK,lw=2.5)

def export(fig, stem):
    fig.savefig(OUT/f'{stem}.png',dpi=200,facecolor='white')
    fig.savefig(OUT/f'{stem}.svg',facecolor='white')
    fig.savefig(OUT/f'{stem}.pdf',facecolor='white')
    im=Image.open(OUT/f'{stem}.png')
    im.resize((1400,round(im.height*1400/im.width))).save(OUT/f'{stem}_preview.png')
    ImageOps.grayscale(im).resize((1400,round(im.height*1400/im.width))).save(OUT/f'{stem}_gray.png')

fig=plt.figure(figsize=(14,10.6),facecolor='white')
fig.text(.055,.956,'Does earlier grouping determine which sounds help detection?',fontsize=22,weight='bold')
fig.text(.055,.920,'Proposed Experiment 2  ·  Four conditions, one tone-detection task',fontsize=15,color=MUTED)
fig.text(.055,.876,'A = 250 + 2000 Hz     B = 500 + 4000 Hz     Target-band masker = 1000 Hz',fontsize=13)
fig.text(.055,.844,'Teal: shares the target-band envelope',color=TEAL,fontsize=12)
fig.text(.365,.844,'Gray: a second, independent envelope',color=MUTED,fontsize=12)
fig.text(.715,.844,'Black line: added target tone',fontsize=12)
fig.text(.195,.803,'Five grouping precursors',weight='bold',fontsize=14)
fig.text(.706,.803,'Final probe',weight='bold',fontsize=14)
fig.text(.842,.803,'Prediction*',weight='bold',fontsize=14)

rows=[('A','A'),('A','B'),('B','A'),('B','B')]
for i,(history,probe) in enumerate(rows):
    bottom=.635-i*.162
    ax=fig.add_axes([.19,bottom,.60,.135])
    ax.set_xlim(-15,1080);ax.set_ylim(-.65,4.65)
    ax.set_yticks(range(5),['250  A','500  B','1000','2000  A','4000  B'])
    ax.tick_params(axis='y',length=0,labelsize=10,pad=9)
    for tick in ax.get_yticklabels():
        if tick.get_text()=='1000': tick.set_weight('bold')
    ax.set_xticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    for k in range(5): burst(ax,k*200,history,13+k)
    burst(ax,1000,probe,88,target=True)
    ax.axvline(940,color=RULE,lw=1)
    fig.text(.055,bottom+.090,f'{history} → {probe}',fontsize=20,weight='bold')
    fig.text(.055,bottom+.055,'History → probe',fontsize=10,color=MUTED)
    match=history==probe
    fig.text(.842,bottom+.085,'Lower threshold' if match else 'Higher threshold',
             fontsize=14,weight='bold',color=TEAL if match else INK)
    fig.text(.842,bottom+.052,'Grouping preserved' if match else 'Grouping switched',fontsize=11,color=MUTED)
    if i==3:
        ax.set_xticks([0,200,400,600,800,1000],['0','200','400','600','800','1000'])
        ax.tick_params(axis='x',length=3,labelsize=10,color=RULE)
        ax.set_xlabel('Time from first precursor onset (ms)',fontsize=11,labelpad=8)

fig.text(.055,.066,'Identical final probe across histories: compare AA with BA, and AB with BB.',fontsize=14,weight='bold')
fig.text(.055,.033,'*Hypothesized pattern, not data. Envelopes are schematic; new noise is drawn for each burst. All gates are synchronous.',fontsize=10.5,color=MUTED)
export(fig,'01_four_conditions')

control=plt.figure(figsize=(14,7.3),facecolor='white')
control.text(.055,.93,'Does the grouping history survive an identical ending?',fontsize=22,weight='bold')
control.text(.055,.878,'Repeat the four conditions after two intervening independent-envelope bursts.',fontsize=15,color=MUTED)
ax=control.add_axes([.055,.28,.89,.51]);ax.set_xlim(0,12);ax.set_ylim(-.1,3.6);ax.axis('off')
xx=np.linspace(3.15,10.85,8)
for row,(label,seq) in enumerate([('Immediate test',['U','U','H','H','H','H','H','P']),
                                 ('Shared-ending test',['H','H','H','H','H','U','U','P'])]):
    y=2.65-row*1.55
    ax.text(0,y+.18,label,fontsize=16,weight='bold',va='center')
    for k,s in enumerate(seq):
        color=TEAL if s=='H' else INK if s=='P' else GRAY
        ax.add_patch(Rectangle((xx[k]-.31,y-.13),.62,.62,facecolor='white',
                              edgecolor=color,lw=1.5,linestyle='--' if s=='U' else '-'))
        ax.text(xx[k],y+.18,s,fontsize=18,color=color,ha='center',va='center',weight='bold')
        if k<7: ax.annotate('',xy=(xx[k+1]-.36,y+.18),xytext=(xx[k]+.36,y+.18),arrowprops={'arrowstyle':'->','color':RULE,'lw':1.2})
    ax.plot([xx[0]-.31,xx[-1]+.31],[y-.38,y-.38],color=RULE,lw=.8)
    if row==1:
        ax.plot([xx[5]-.31,xx[7]+.31],[y-.59,y-.59],color=INK,lw=1)
        ax.text((xx[5]+xx[7])/2,y-.83,'Same ending + probe\nunder histories A and B',ha='center',va='top',fontsize=12)
control.text(.055,.27,'H',fontsize=15,weight='bold',color=TEAL)
control.text(.078,.27,'Grouping burst: target masker shares an envelope with A or B',fontsize=13)
control.text(.055,.22,'U',fontsize=15,weight='bold',color=MUTED)
control.text(.078,.22,'Independent envelopes in all five bands; the same U tokens are moved',fontsize=13)
control.text(.055,.17,'P',fontsize=15,weight='bold')
control.text(.078,.17,'Final probe A or B; the target tone appears here in the signal interval',fontsize=13)
control.text(.055,.095,'Same burst count and duration. Only the placement of the two U bursts changes.',fontsize=14,weight='bold')
control.text(.055,.045,'Persistence here means resistance to intervening sound. U bursts introduce interference; they are not neutral silence.',fontsize=11,color=MUTED)
export(control,'02_shared_ending')
with PdfPages(OUT/'experiment_2_design.pdf') as pdf:
    pdf.savefig(fig);pdf.savefig(control)
print(OUT/'experiment_2_design.pdf')
