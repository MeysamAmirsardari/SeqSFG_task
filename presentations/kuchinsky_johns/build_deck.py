from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN
from PIL import Image
import json
BASE=Path(__file__).resolve().parent; A=BASE/'assets'
R=Presentation();R.slide_width=Inches(13.333);R.slide_height=Inches(7.5)
INK='242424';RUST='995134';GREY='727272';LIGHT='D4D4D4'
notes=[]
def text(s,x,y,w,h,content,size=23,font='Arial',color=INK,bold=False):
 box=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=box.text_frame;tf.word_wrap=True;tf.margin_left=tf.margin_right=0;tf.margin_top=tf.margin_bottom=0
 for i,line in enumerate(content.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name=font;p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(10)
 return box

def line(s,x1,y1,x2,y2,color=LIGHT,width=1):
 z=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2));z.line.color.rgb=RGBColor.from_string(color);z.line.width=Pt(width)

def pic(s,name,x,y,w,h):
 p=A/name;im=Image.open(p);ratio=im.width/im.height
 if w/h>ratio: ww=h*ratio;hh=h
 else: ww=w;hh=w/ratio
 s.shapes.add_picture(str(p),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))

def slide(title,kind,source,seconds,note,backup=False):
 s=R.slides.add_slide(R.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor(255,255,255)
 text(s,.55,.3,12.2,.65,title,30,'Georgia')
 text(s,.57,1.0,12,.25,kind,11,color=RUST)
 line(s,.55,7.05,12.78,7.05)
 text(s,.57,7.15,11.7,.24,source,10,color=GREY)
 num=len(R.slides);text(s,12.25,7.12,.55,.3,str(num),12,color=GREY)
 detail=(f'BACKUP\n' if backup else f'Target time: {seconds} seconds\n')+note+'\n\nSource: '+source
 s.notes_slide.notes_text_frame.text=detail;notes.append({'slide':num,'title':title,'seconds':seconds,'backup':backup,'notes':note,'source':source})
 return s

s=slide('','Discussion with Stefanie E. Kuchinsky and Michael A. Johns','SeqSFG · Working results · October 2026',25,
'We began with a circuit that learns sequences. The question was whether the same process could help components become a stream when they do not start at exactly the same time. I will show the model, the behavioral pilots, and the AB–BA recordings, then ask which experiment would give the clearest answer.')
text(s,.65,1.75,11.8,2.5,'On the Persistence of\nTemporal Coherence Effects\nWith Increased Onset Asynchrony',37,'Georgia')
text(s,.68,4.65,11.8,.7,'From sequence learning to auditory grouping',25)
text(s,.68,5.85,11.7,.7,'How far can the components separate in time\nand still contribute to one percept?',23,color=RUST)

s=slide('We started with a model for sequences','Model','Rate_RNN_py · AB–BA mechanism simulation',60,
'The model has excitatory and inhibitory populations, adaptation, and plastic lateral excitation. With repeated A-to-B exposure, A can recruit the population that responds to B. The left plot shows a positive predicted-minus-unexpected recurrent input before B arrives. The right shows that the response after B can be smaller in the predicted context. These are simulated responses, not the recordings. This mechanism motivated the next question: could learned recruitment also help several components group?\nPlots are averages across the available seeds in final_figures/figure_4_ab_ba/data/model_figure4_mechanism_timecourses.csv. Each panel has its own model-unit scale. Different paradigms use different parameter settings; do not describe them as one fixed configuration.')
text(s,.65,1.55,12,.8,'Repeated A → B strengthens lateral excitation.\nA can then recruit the population representing B before B arrives.',23)
pic(s,'sequence_model.png',.7,2.8,11.9,3.5)
text(s,.7,6.5,12,.35,'Could this learned recruitment also help components form a stream?',23,color=RUST)

s=slide('What if the same learning acts on streams?','Model','Current SFG model export · final_figures/figure_4/data · Physiological reference: Lu et al., iScience, 2025',60,
'We moved from ordered tone pairs to a recurring figure in a tone cloud. Figure channels develop stronger recurrent connections. Compared with a frozen-plasticity control, the model produces a larger response during the figure. These panels are all simulations. Lu and colleagues provide the physiological motivation, not the observations plotted here.\nThere is an important mismatch: this model effect builds across presentations and does not reproduce a clear post-figure step. It is a useful proof of mechanism, not a complete account of the physiology. The plastic-versus-frozen comparison uses the same input. The redrawn chart uses the current figure_4_summary.csv (selective inhibition), not the older numbers in the README or the starting slide. Error bars are SEM over the eight saved simulation seeds. DOI 10.1016/j.isci.2025.111991.')
text(s,.65,1.5,12,.65,'A recurring figure gives the same channels repeated opportunities to interact.',24)
pic(s,'sfg_model_current.png',.7,2.3,11.9,3.85)
text(s,.7,6.5,12,.4,'The model enhances figure responses, but its learning time course remains a limitation.',20)

s=slide('Layer 2 reads structure over several timescales','Model','Original draft · Layer-2 architecture · Rate_RNN_py/tasks/interplay2',55,
'Layer 1 generates channel responses. Layer 2 keeps traces at several rates, computes directional coincidences, and learns readouts for recurring patterns. This gives us a representation of the sequence rather than only a change in single-channel response.\nThis is an additional readout, not a demonstrated biological binding circuit. In this implementation the input transformations and learned masks can produce selectivity without recurrent plasticity in layer 1. The ablation is in the backup slides. The fine detail in the original diagram is there for discussion; explain the pipeline verbally rather than reading each symbol.')
text(s,.65,1.5,12,.75,'Channel responses → temporal traces → directional coincidences → sequence units',22)
pic(s,'crop13.png',.65,2.45,12.0,3.7)
text(s,.65,6.5,12,.4,'The readout asks whether a pattern is represented across time.',22,color=RUST)

s=slide('Two interleaved sequences can have separate readouts','Model','Original draft · Rate_RNN_py/tasks/interplay2 · Five simulation seeds',50,
'This example has AB and CD interleaved in a continuing cloud. All channels have equal tone allocation. The two appropriate layer-2 units become selective for the recurring tokens. With fixed pairs, the mean decoding accuracy is 0.853 across five seeds. Shuffling the pairings reduces it to 0.550. The numbers describe model-unit decoding, not a human task.\nThe stimulus uses 50 ms tones with a 10 ms gap and 60 ms slots. Model kinetics were adjusted for this timescale. Frozen layer 1 still decodes at about 0.840, so this result does not isolate learned recurrent excitation as the necessary mechanism.')
pic(s,'crop14.png',.7,1.55,11.9,4.65)
text(s,.75,6.4,12,.45,'Model decoding: fixed pairs 85%    ·    shuffled pairings 55%',23)

s=slide('Temporal coherence gives us a starting point','Published model','Elhilali, Ma, Micheyl, Oxenham & Shamma · Neuron 61, 317–329 (2009) · Figure 8',65,
'Mounya and colleagues varied the delay between two tone trains. Their coherence analysis changes from a predominantly rank-one representation for synchronous tones toward rank two for alternating tones. This is the figure that motivated the project.\nThe center panel is a model singular-value ratio, not a psychometric function and not a human segregation threshold. The original coherence analysis does not learn recurrent connections. Our extension asks whether learned excitation can maintain response coherence when physical onsets separate. DOI 10.1016/j.neuron.2008.12.005. Figure reproduced from the user-supplied draft.')
pic(s,'crop12.png',.7,1.65,11.9,4.6)
text(s,.75,6.45,12,.45,'Our question: can learning extend coherence beyond simultaneous onsets?',23,color=RUST)

s=slide('Shear the figure, keep the components','Task design','Examples regenerated from P01/session_09 config · Connection: Johns et al., JASA 153, 286–303 (2023)',60,
'Your SFG work gives us a natural starting point: an aperiodically recurring figure within independently varying background tones. Here we separate the onsets of the seven components while retaining a recurring rising pattern. The example panels use the saved session-09 configuration, generated afresh with seed 1209. They are illustrative samples, not replayed logged trials.\nEach tone lasts 40 ms. A 12 ms adjacent-component step spreads seven onsets over 72 ms; the full group lasts 112 ms. Tone counts per frequency are matched. That does not match local envelope peaks or modulation, so a rising-versus-plain detection contrast still permits low-level cues. The right panel has no recurring figure. In Johns et al., greater figure size improved detection; the present extension varies within-group timing instead. DOI 10.1121/10.0016756.')
text(s,.65,1.5,12,.75,'The same seven frequencies recur. Only their within-group onset spacing changes.',23)
pic(s,'sfg_scenes.png',.65,2.4,12,3.3)
text(s,.7,6.0,12,.8,'40 ms tones    ·    8 recurrences    ·    matched tone counts per frequency\nA 12 ms step spans 72 ms from the first onset to the last.',21)

s=slide('In the model, more shear slows learning','Model','Rate_RNN_py/tasks/shear/results_main.pkl · Five seeds · 320 s exposure · 30 ms tones and eligibility trace',65,
'These are the current shear simulations. The learning rate peaks at a small nonzero step and then declines. The gain in the leading eigenvalue fraction also gets smaller as onsets spread apart. Small shifts can therefore retain a coherent response in this model.\nSynchrony is not the fastest condition because the potentiation and depression terms partly cancel there. The result depends on the learning rule. A figure-versus-background weight criterion of 0.010 is reached after 104 seconds at a 5 ms step and 241 seconds at 25 ms; 30 and 35 ms do not reach it within 320 seconds. This is not a hard neural binding limit. The model uses a sparser background than the behavioral pilot and has not been jointly fitted to its thresholds. The plotted values were recomputed from results_main.pkl using summarise(key=excess) and the saved dominance time courses. Error bars are SEM across five seeds. Shuffled means that the component order is redrawn at each recurrence; the channel set remains fixed. The curves coincide at synchrony, where order has no meaning.')
text(s,.65,1.5,12,.55,'Learning can tolerate onset separation, but the benefit shrinks over the tested range.',23)
pic(s,'shear_model.png',.7,2.3,11.9,3.8)
text(s,.7,6.35,12,.55,'This predicts an exposure-dependent effect, not a fixed 200 ms boundary.',22,color=RUST)

s=slide('Sheared SFG: a detection pilot','Behavior · One listener','P01/session_09 · 240 main trials · 20 figure-present and 20 figure-absent trials per step',65,
'This was a yes/no contrast between a recurring rising figure and a plain cloud. The synchronous condition was the clearest. At intermediate steps, hits and false alarms were close, with an apparent recovery at 20 ms that is uncertain. The overall accuracy was 56.25 percent.\nThese data do not establish a smooth onset-asynchrony limit, nor a learning benefit. The synchronous condition also contains an accessible envelope cue. This is why we began looking for a simpler behavioral readout. On the left, intervals are pointwise 95 percent Wilson confidence intervals. On the right, points use log-linear corrected d-prime; intervals are pointwise 95 percent equal-tailed intervals from independent Jeffreys priors, 100,000 draws, as saved in the session review. No population-level inference is available.')
pic(s,'sfg_behavior.png',.7,1.65,11.9,4.4)
text(s,.7,6.15,12,.65,'Clearer at synchrony. The asynchronous conditions do not yet give a stable limit.',23)

s=slide('Four tones gave us a simpler timing readout','Behavior · One listener','L01/tshear_session_01 · 60 ms tones · 255 main trials · One adaptive track per condition',35,
'We next asked which interval contained a displaced component. At synchrony, a small displacement was detectable. Once the components were sheared, thresholds rose close to the target-alone level.\nThis removes the cloud but changes the measurement: we are now measuring timing discrimination, not asking directly whether the components sound like one stream. The target was the third of four tones. It may be difficult to resolve that onset within an overlapping pattern. This motivates reducing the stimulus to two tones, but the four-tone result itself does not prove loss of binding.')
pic(s,'four_tone.png',.6,1.9,7.6,4.35)
text(s,8.65,2.05,3.9,1.5,'Which interval contained a displaced tone?',25,'Georgia')
text(s,8.65,3.7,3.9,2.4,'Threshold:\n1.9 ms at synchrony\nabout 16–20 ms after shear\n22.7 ms for the tone alone',22)

s=slide('The new A–B task isolates one timing relation','Task design','L01/tpair_session_02 · A = 700 Hz, B = 2262 Hz · 75 ms tones · Schematic example',60,
'Each interval contains six A–B pairs. Pair times are jittered, so the listener cannot rely on a perfectly regular beat. In one interval, one late B is advanced. The listener chooses that interval. A separate B-alone condition estimates sensitivity without A. The drawing illustrates a 20 ms advance of B in the fifth pair; dotted outlines show its original position. The actual target is in the last or penultimate pair.\nThe tested A-to-B lags are 0, 18.75, 37.5, 56.25 and 75 ms. Pair-onset jitter is plus or minus 35 ms and is independently generated for the two intervals. A precedes B in this session. At 0 lag the advance creates asynchrony; at positive lags it reduces the lag, and can pass A if the advance is large. At 75 ms it introduces overlap. These are potential cues, not equivalent perturbations of one latent binding variable. This is a pair-train task, not continuous isochronous ABAB.')
pic(s,'ab_design.png',.55,1.65,8.5,4.9)
text(s,9.45,1.85,3.25,1.5,'Two intervals.\nOne B arrives early.\nChoose that interval.',23)
text(s,9.45,4.0,3.25,1.8,'6 pairs per interval\nJittered pair times\nB-alone control',21)
text(s,.7,6.6,12,.3,'The timing task is a candidate readout of grouping; it is not a direct grouping report.',19,color=RUST)

s=slide('A–B timing: a strong synchrony advantage','Behavior · One listener','L01/tpair_session_02 · 246 main trials · Catch trials 15/16 · One track per condition',85,
'Here the staircase threshold is about 1.9 ms at synchrony and 21 to 28 ms at the displayed asynchronous lags. B alone is about 37.8 ms. The black line connects the staircase estimates only; the squares show thresholds from psychometric fits. The right-hand panel shows accuracy as dots, because difficulty was adaptive and accuracy is not a second psychometric function.\nThe 56.25 ms lag, or 75 percent of tone duration, is omitted from this main view as requested and is shown in the all-condition backup. Its staircase reversals are unstable: the reversal estimate is 10.6 ms but the fitted estimate is 23.8 ms. This display choice must not be used as evidence for a monotonic curve. No uncertainty intervals for these threshold estimates have been established.\nThe visible synchrony advantage is a useful result. It does not demonstrate predictive pre-activation or pre-attentive binding. The perturbation changes within-pair overlap and can change order; B-only timing information also remains available. Repeat tracks and a matched perturbation control are the next priorities.')
pic(s,'ab_results.png',.65,1.65,12,4.3)
text(s,.7,6.08,12,.38,'Useful timing sensitivity, but the mechanism is still open.',23,color=RUST)
text(s,.7,6.65,12,.23,'The unstable 56.25 ms lag (75% of duration) is omitted here and shown in backup. Lines are descriptive.',13,color=GREY)

s=slide('AB–BA recordings: what survives the controls?','Neural recordings · One ferret','F1 · Two days, two timings · paper_sequences/analysis/paper/ab_ba · Declared tests, October 2026',80,
'In one context AB is common and BA rare; the other reverses those probabilities. A raw between-run contrast is vulnerable to gain and state differences. The analyses here balance run and sequence and use whole acquisition trials for validation and relabeling.\nThe left plot shows the paired rare-versus-regular decoder. Only day 2 without a gap is above chance individually, with an uncorrected permutation p of 0.014. The pooled within-day accuracy is 0.508, p 0.346. Error bars are standard deviations across 50 train/test splits, not independent-sample confidence intervals. Cross-day decoding with opposite run orders pools to 0.500, p 0.490.\nThe right plot is the relative difference in global field power, rare minus regular, in the 0–150 ms window after the second tone. Its mean is +14.2 percent; the trial-bootstrap interval is +2.2 to +33.4 percent, but the four-pair sign-flip p is 0.0625. Matching predecessor history reduces the mean to +8.4 percent, bootstrap p 0.052. These are one-animal observations, not evidence of a general probability effect. They constrain the model and motivate a better counterbalanced recording design. AB–BA order probability and simultaneous SFG grouping are related questions, not the same test.')
text(s,.65,1.5,12,.55,'AB common / BA rare, then reverse the probabilities. Compare identical pairs across contexts.',21)
pic(s,'abba_recordings.png',.7,2.25,11.9,3.65)
text(s,.75,6.05,6,.7,'Balanced decoding: 51%, p = .35\nCross-day transfer: 50%, p = .49',19)
text(s,7.2,6.05,5.6,.7,'Mean GFP effect: +14.2%\nFour-pair sign-flip p = .0625',19)

s=slide('What I would like to settle next','For discussion','Proposed work · No new data claimed',70,
'I would first choose the behavioral endpoint rather than expand the model further. Is the timing task giving us the grouping measure we want, or would a brief direct report or figure-detection measure be more interpretable? I would run a small feasibility study, not a long population study, to decide this.\nFor the current A–B task, repeat tracks across several listeners and use two tone durations crossed with a small set of absolute onset lags. This includes conditions with equal fractional overlap but different overlap in milliseconds, and conditions with equal absolute overlap but different durations. Duration also changes energy and resolvability, so include per-duration single-tone baselines and a calibrated level control. Explicitly log order crossings and overlap changes.\nOnly once the measure is reliable would I add trained versus untrained patterns or exposure duration, keeping stimulus acoustics matched. That separates a basic overlap effect from a learned extension of the temporal window. In the recordings, interleave or counterbalance probability contexts and match immediate history. I would welcome their advice on the endpoint, workload, and the appropriate bridge back to SFG. This is the final main slide; backups follow only if useful.')
text(s,.8,1.7,.6,.5,'1',28,'Georgia',RUST);text(s,1.6,1.65,10.6,1.1,'Choose the behavioral measure\nDoes timing sensitivity track the percept we care about?',24)
text(s,.8,3.2,.6,.5,'2',28,'Georgia',RUST);text(s,1.6,3.15,10.6,1.1,'Separate onset lag from overlap\nCross tone duration and absolute lag; repeat the critical conditions.',24)
text(s,.8,4.7,.6,.5,'3',28,'Georgia',RUST);text(s,1.6,4.65,10.6,1.1,'Then test the learning hypothesis\nDoes exposure extend the same behavioral window?',24)
text(s,.8,6.3,11.9,.5,'Which of these measures would make the strongest bridge back to SFG?',24,'Georgia',RUST)

# Backup slides.
s=slide('All A–B conditions, including the unstable track','Backup · Behavior','L01/tpair_session_02 · 75 ms tones · All main-trial conditions',0,
'All five pair lags are shown. The 56.25 ms lag corresponds to 75 percent of tone duration. Its final six reversal values were 2.50, 1.77, 28.28, 20.00, 28.28 and 20.00 ms, giving a 10.59 ms geometric mean. The fit gives 23.77 ms and is also unstable. Keep this condition in the record and repeat it rather than treating the displayed main-slide line as a monotonic function.',True)
pic(s,'ab_results_all.png',.65,1.7,12,4.55);text(s,.75,6.4,12,.4,'At 56.25 ms: staircase 10.6 ms, fit 23.8 ms. Repeat this condition.',22)

s=slide('The previous session used 100 ms tones','Backup · Behavior','L01/tpair_session_01 · 18 October 2026 · All tested lags',0,
'This is the requested previous-session figure. B led A, unlike the newer session. Tone duration, ramps and pair-onset jitter also differed, so the two sessions are not a controlled duration comparison. Grey crosses mark reversal summaries affected by the upper staircase boundary. They are not reliable thresholds or exact lower bounds. Threshold and response-rate estimates are based on main trials only.',True)
pic(s,'ab_100ms.png',.6,1.6,12.1,4.95)

s=slide('Onset step, overlap and total span differ','Backup · Stimulus geometry','Session-09 geometry · 7 components, each 40 ms',0,
'For a rising group of N equal-duration tones, adjacent overlap is max(0, duration minus step). The first-to-last onset span is (N minus 1) times step. These are different quantities. All-component common overlap is max(0, duration minus that span). With seven 40 ms tones at a 12 ms step, adjacent overlap is 28 ms, onset span is 72 ms, and there is no time when all seven tones overlap. This is why a claim about onset tolerance needs to specify which geometry is being varied.',True)
pic(s,'shear_geometry.png',.65,1.8,12,3.5)
text(s,.8,5.6,12,.9,'Adjacent overlap = max(0, duration − step)\nFirst-to-last onset span = 6 × step',24)

s=slide('Tone duration and the learning trace both matter','Backup · Model','Rate_RNN_py/tasks/shear/shear_probe.png · Existing model parameter sweeps',0,
'This is the model sweep relevant to Shihab’s overlap question. The full figure is retained for discussion. The effective learning window changes with tone duration and the eligibility trace; matching percentage overlap does not make learning identical. These are model predictions, not behavioral confirmation. Read the original axes and definitions before using a numerical cutoff. The model may learn a chain of nearby components rather than a fully bound chord.',True)
pic(s,'model_overlap_probe.png',.7,1.5,11.9,5.25)

s=slide('Layer-1 plasticity is not required for this L2 result','Backup · Model ablation','Rate_RNN_py/tasks/interplay2/README.md · Five seeds · Mean decoding ± seed SD',0,
'These are the documented ablations for the interleaved AB/CD task, not a new experiment. Raw-input layer 2 decoded at 0.686 ± 0.152; frozen layer 1 with adaptation and inhibition at 0.840 ± 0.032; full layer 1 at 0.853 ± 0.021. Both fixed-layer-1 and full models formed two distinct units in all five seeds. The comparison supports a role for the input transformation but does not identify plastic recurrent excitation as necessary for this readout.',True)
for yy,label,val in [(2,'Raw input to L2','68.6 ± 15.2%'),(3.15,'Frozen L1 → L2','84.0 ± 3.2%'),(4.3,'Plastic L1 → L2','85.3 ± 2.1%')]:
 text(s,.9,yy,7,.7,label,27);text(s,9,yy,3.6,.7,val,27,'Georgia');line(s,.9,yy+.82,12.3,yy+.82)
text(s,.9,6.0,11.8,.8,'Sequence selectivity alone does not demonstrate a plasticity-based binding mechanism.',23,color=RUST)

s=slide('AB–BA: all three declared tests','Backup · Neural recordings','Rate_RNN_py/paper_sequences/final_plots/paper/ab_ba/ed_ab0_declared_tests.png',0,
'Original complete analysis figure, retained for questions. Panel a is balanced paired decoding with standard deviation over 50 splits, panel b the declared response window plus history and tone-1 controls, and panel c cross-day generalization. Across-day recordings are not interpreted as an isolated probability effect because probability and recording day are confounded. The analysis units and p-value definitions are in LEGENDS.md beside this figure. One animal, F1.',True)
pic(s,'abba_full.png',.65,1.8,12,4.55)

s=slide('Sources','Backup','Full source paths and audience background are in meeting_notes.md and sources.md',0,
'The first three references are published work. Everything else shown is a local simulation or a pilot session. The presentation notes identify the provenance and analysis limits on each slide.',True)
text(s,.75,1.65,11.8,1.2,'Elhilali et al. (2009). Temporal Coherence in the Perceptual Organization and Cortical Representation of Auditory Scenes. Neuron 61, 317–329.\nhttps://doi.org/10.1016/j.neuron.2008.12.005',18)
text(s,.75,3.0,11.8,1.25,'Johns et al. (2023). Performance on stochastic figure-ground perception varies with individual differences in speech-in-noise recognition and working memory capacity. JASA 153, 286–303.\nhttps://doi.org/10.1121/10.0016756',18)
text(s,.75,4.5,11.8,1.2,'Lu et al. (2025). Temporal-coherence induces binding of responses to sound sequences in ferret auditory cortex. iScience 28, 111991.\nhttps://doi.org/10.1016/j.isci.2025.111991',18)
text(s,.75,6.1,11.8,.7,'Local sources: SeqSFG pilot logs; Rate_RNN_py models and AB–BA analyses.\nAll main results are labeled as model, behavior or neural recordings.',18)

R.core_properties.title='On the Persistence of Temporal Coherence Effects With Increased Onset Asynchrony'
R.core_properties.subject='Discussion with Stefanie E. Kuchinsky and Michael A. Johns'
R.core_properties.author='SeqSFG';R.core_properties.keywords='temporal coherence, auditory streaming, SFG, AB–BA'
R.save(BASE/'Streaming_SFG_meeting.pptx')
(BASE/'slide_notes.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False))
lines=['# Presentation notes','',f"14 main slides, {sum(z['seconds'] for z in notes)/60:.1f} minutes; 7 backup slides.",'','Use slide 14 to begin the discussion. The backup slides are optional.','']
for z in notes:
 lines.extend([f"## {z['slide']}. {z['title'] or 'Title'}",'',('Backup' if z['backup'] else f"{z['seconds']} seconds"),'',z['notes'],'',f"Source: {z['source']}",''])
(BASE/'speaker_notes.md').write_text('\n'.join(lines))
assert len(R.slides)==21
assert not any('—' in z['notes']+z['title'] for z in notes)
print('Saved',BASE/'Streaming_SFG_meeting.pptx','Main seconds:',sum(z['seconds'] for z in notes))
