# Presentation notes

14 main slides, 13.9 minutes; 7 backup slides.

Use slide 14 to begin the discussion. The backup slides are optional.

## 1. Title

25 seconds

We began with a circuit that learns sequences. The question was whether the same process could help components become a stream when they do not start at exactly the same time. I will show the model, the behavioral pilots, and the AB–BA recordings, then ask which experiment would give the clearest answer.

Source: SeqSFG · Working results · October 2026

## 2. We started with a model for sequences

60 seconds

The model has excitatory and inhibitory populations, adaptation, and plastic lateral excitation. With repeated A-to-B exposure, A can recruit the population that responds to B. The left plot shows a positive predicted-minus-unexpected recurrent input before B arrives. The right shows that the response after B can be smaller in the predicted context. These are simulated responses, not the recordings. This mechanism motivated the next question: could learned recruitment also help several components group?
Plots are averages across the available seeds in final_figures/figure_4_ab_ba/data/model_figure4_mechanism_timecourses.csv. Each panel has its own model-unit scale. Different paradigms use different parameter settings; do not describe them as one fixed configuration.

Source: Rate_RNN_py · AB–BA mechanism simulation

## 3. What if the same learning acts on streams?

60 seconds

We moved from ordered tone pairs to a recurring figure in a tone cloud. Figure channels develop stronger recurrent connections. Compared with a frozen-plasticity control, the model produces a larger response during the figure. These panels are all simulations. Lu and colleagues provide the physiological motivation, not the observations plotted here.
There is an important mismatch: this model effect builds across presentations and does not reproduce a clear post-figure step. It is a useful proof of mechanism, not a complete account of the physiology. The plastic-versus-frozen comparison uses the same input. The redrawn chart uses the current figure_4_summary.csv (selective inhibition), not the older numbers in the README or the starting slide. Error bars are SEM over the eight saved simulation seeds. DOI 10.1016/j.isci.2025.111991.

Source: Current SFG model export · final_figures/figure_4/data · Physiological reference: Lu et al., iScience, 2025

## 4. Layer 2 reads structure over several timescales

55 seconds

Layer 1 generates channel responses. Layer 2 keeps traces at several rates, computes directional coincidences, and learns readouts for recurring patterns. This gives us a representation of the sequence rather than only a change in single-channel response.
This is an additional readout, not a demonstrated biological binding circuit. In this implementation the input transformations and learned masks can produce selectivity without recurrent plasticity in layer 1. The ablation is in the backup slides. The fine detail in the original diagram is there for discussion; explain the pipeline verbally rather than reading each symbol.

Source: Original draft · Layer-2 architecture · Rate_RNN_py/tasks/interplay2

## 5. Two interleaved sequences can have separate readouts

50 seconds

This example has AB and CD interleaved in a continuing cloud. All channels have equal tone allocation. The two appropriate layer-2 units become selective for the recurring tokens. With fixed pairs, the mean decoding accuracy is 0.853 across five seeds. Shuffling the pairings reduces it to 0.550. The numbers describe model-unit decoding, not a human task.
The stimulus uses 50 ms tones with a 10 ms gap and 60 ms slots. Model kinetics were adjusted for this timescale. Frozen layer 1 still decodes at about 0.840, so this result does not isolate learned recurrent excitation as the necessary mechanism.

Source: Original draft · Rate_RNN_py/tasks/interplay2 · Five simulation seeds

## 6. Temporal coherence gives us a starting point

65 seconds

Mounya and colleagues varied the delay between two tone trains. Their coherence analysis changes from a predominantly rank-one representation for synchronous tones toward rank two for alternating tones. This is the figure that motivated the project.
The center panel is a model singular-value ratio, not a psychometric function and not a human segregation threshold. The original coherence analysis does not learn recurrent connections. Our extension asks whether learned excitation can maintain response coherence when physical onsets separate. DOI 10.1016/j.neuron.2008.12.005. Figure reproduced from the user-supplied draft.

Source: Elhilali, Ma, Micheyl, Oxenham & Shamma · Neuron 61, 317–329 (2009) · Figure 8

## 7. Shear the figure, keep the components

60 seconds

Your SFG work gives us a natural starting point: an aperiodically recurring figure within independently varying background tones. Here we separate the onsets of the seven components while retaining a recurring rising pattern. The example panels use the saved session-09 configuration, generated afresh with seed 1209. They are illustrative samples, not replayed logged trials.
Each tone lasts 40 ms. A 12 ms adjacent-component step spreads seven onsets over 72 ms; the full group lasts 112 ms. Tone counts per frequency are matched. That does not match local envelope peaks or modulation, so a rising-versus-plain detection contrast still permits low-level cues. The right panel has no recurring figure. In Johns et al., greater figure size improved detection; the present extension varies within-group timing instead. DOI 10.1121/10.0016756.

Source: Examples regenerated from P01/session_09 config · Connection: Johns et al., JASA 153, 286–303 (2023)

## 8. In the model, more shear slows learning

65 seconds

These are the current shear simulations. The learning rate peaks at a small nonzero step and then declines. The gain in the leading eigenvalue fraction also gets smaller as onsets spread apart. Small shifts can therefore retain a coherent response in this model.
Synchrony is not the fastest condition because the potentiation and depression terms partly cancel there. The result depends on the learning rule. A figure-versus-background weight criterion of 0.010 is reached after 104 seconds at a 5 ms step and 241 seconds at 25 ms; 30 and 35 ms do not reach it within 320 seconds. This is not a hard neural binding limit. The model uses a sparser background than the behavioral pilot and has not been jointly fitted to its thresholds. The plotted values were recomputed from results_main.pkl using summarise(key=excess) and the saved dominance time courses. Error bars are SEM across five seeds. Shuffled means that the component order is redrawn at each recurrence; the channel set remains fixed. The curves coincide at synchrony, where order has no meaning.

Source: Rate_RNN_py/tasks/shear/results_main.pkl · Five seeds · 320 s exposure · 30 ms tones and eligibility trace

## 9. Sheared SFG: a detection pilot

65 seconds

This was a yes/no contrast between a recurring rising figure and a plain cloud. The synchronous condition was the clearest. At intermediate steps, hits and false alarms were close, with an apparent recovery at 20 ms that is uncertain. The overall accuracy was 56.25 percent.
These data do not establish a smooth onset-asynchrony limit, nor a learning benefit. The synchronous condition also contains an accessible envelope cue. This is why we began looking for a simpler behavioral readout. On the left, intervals are pointwise 95 percent Wilson confidence intervals. On the right, points use log-linear corrected d-prime; intervals are pointwise 95 percent equal-tailed intervals from independent Jeffreys priors, 100,000 draws, as saved in the session review. No population-level inference is available.

Source: P01/session_09 · 240 main trials · 20 figure-present and 20 figure-absent trials per step

## 10. Four tones gave us a simpler timing readout

35 seconds

We next asked which interval contained a displaced component. At synchrony, a small displacement was detectable. Once the components were sheared, thresholds rose close to the target-alone level.
This removes the cloud but changes the measurement: we are now measuring timing discrimination, not asking directly whether the components sound like one stream. The target was the third of four tones. It may be difficult to resolve that onset within an overlapping pattern. This motivates reducing the stimulus to two tones, but the four-tone result itself does not prove loss of binding.

Source: L01/tshear_session_01 · 60 ms tones · 255 main trials · One adaptive track per condition

## 11. The new A–B task isolates one timing relation

60 seconds

Each interval contains six A–B pairs. Pair times are jittered, so the listener cannot rely on a perfectly regular beat. In one interval, one late B is advanced. The listener chooses that interval. A separate B-alone condition estimates sensitivity without A. The drawing illustrates a 20 ms advance of B in the fifth pair; dotted outlines show its original position. The actual target is in the last or penultimate pair.
The tested A-to-B lags are 0, 18.75, 37.5, 56.25 and 75 ms. Pair-onset jitter is plus or minus 35 ms and is independently generated for the two intervals. A precedes B in this session. At 0 lag the advance creates asynchrony; at positive lags it reduces the lag, and can pass A if the advance is large. At 75 ms it introduces overlap. These are potential cues, not equivalent perturbations of one latent binding variable. This is a pair-train task, not continuous isochronous ABAB.

Source: L01/tpair_session_02 · A = 700 Hz, B = 2262 Hz · 75 ms tones · Schematic example

## 12. A–B timing: a strong synchrony advantage

85 seconds

Here the staircase threshold is about 1.9 ms at synchrony and 21 to 28 ms at the displayed asynchronous lags. B alone is about 37.8 ms. The black line connects the staircase estimates only; the squares show thresholds from psychometric fits. The right-hand panel shows accuracy as dots, because difficulty was adaptive and accuracy is not a second psychometric function.
The 56.25 ms lag, or 75 percent of tone duration, is omitted from this main view as requested and is shown in the all-condition backup. Its staircase reversals are unstable: the reversal estimate is 10.6 ms but the fitted estimate is 23.8 ms. This display choice must not be used as evidence for a monotonic curve. No uncertainty intervals for these threshold estimates have been established.
The visible synchrony advantage is a useful result. It does not demonstrate predictive pre-activation or pre-attentive binding. The perturbation changes within-pair overlap and can change order; B-only timing information also remains available. Repeat tracks and a matched perturbation control are the next priorities.

Source: L01/tpair_session_02 · 246 main trials · Catch trials 15/16 · One track per condition

## 13. AB–BA recordings: what survives the controls?

80 seconds

In one context AB is common and BA rare; the other reverses those probabilities. A raw between-run contrast is vulnerable to gain and state differences. The analyses here balance run and sequence and use whole acquisition trials for validation and relabeling.
The left plot shows the paired rare-versus-regular decoder. Only day 2 without a gap is above chance individually, with an uncorrected permutation p of 0.014. The pooled within-day accuracy is 0.508, p 0.346. Error bars are standard deviations across 50 train/test splits, not independent-sample confidence intervals. Cross-day decoding with opposite run orders pools to 0.500, p 0.490.
The right plot is the relative difference in global field power, rare minus regular, in the 0–150 ms window after the second tone. Its mean is +14.2 percent; the trial-bootstrap interval is +2.2 to +33.4 percent, but the four-pair sign-flip p is 0.0625. Matching predecessor history reduces the mean to +8.4 percent, bootstrap p 0.052. These are one-animal observations, not evidence of a general probability effect. They constrain the model and motivate a better counterbalanced recording design. AB–BA order probability and simultaneous SFG grouping are related questions, not the same test.

Source: F1 · Two days, two timings · paper_sequences/analysis/paper/ab_ba · Declared tests, October 2026

## 14. What I would like to settle next

70 seconds

I would first choose the behavioral endpoint rather than expand the model further. Is the timing task giving us the grouping measure we want, or would a brief direct report or figure-detection measure be more interpretable? I would run a small feasibility study, not a long population study, to decide this.
For the current A–B task, repeat tracks across several listeners and use two tone durations crossed with a small set of absolute onset lags. This includes conditions with equal fractional overlap but different overlap in milliseconds, and conditions with equal absolute overlap but different durations. Duration also changes energy and resolvability, so include per-duration single-tone baselines and a calibrated level control. Explicitly log order crossings and overlap changes.
Only once the measure is reliable would I add trained versus untrained patterns or exposure duration, keeping stimulus acoustics matched. That separates a basic overlap effect from a learned extension of the temporal window. In the recordings, interleave or counterbalance probability contexts and match immediate history. I would welcome their advice on the endpoint, workload, and the appropriate bridge back to SFG. This is the final main slide; backups follow only if useful.

Source: Proposed work · No new data claimed

## 15. All A–B conditions, including the unstable track

Backup

All five pair lags are shown. The 56.25 ms lag corresponds to 75 percent of tone duration. Its final six reversal values were 2.50, 1.77, 28.28, 20.00, 28.28 and 20.00 ms, giving a 10.59 ms geometric mean. The fit gives 23.77 ms and is also unstable. Keep this condition in the record and repeat it rather than treating the displayed main-slide line as a monotonic function.

Source: L01/tpair_session_02 · 75 ms tones · All main-trial conditions

## 16. The previous session used 100 ms tones

Backup

This is the requested previous-session figure. B led A, unlike the newer session. Tone duration, ramps and pair-onset jitter also differed, so the two sessions are not a controlled duration comparison. Grey crosses mark reversal summaries affected by the upper staircase boundary. They are not reliable thresholds or exact lower bounds. Threshold and response-rate estimates are based on main trials only.

Source: L01/tpair_session_01 · 18 October 2026 · All tested lags

## 17. Onset step, overlap and total span differ

Backup

For a rising group of N equal-duration tones, adjacent overlap is max(0, duration minus step). The first-to-last onset span is (N minus 1) times step. These are different quantities. All-component common overlap is max(0, duration minus that span). With seven 40 ms tones at a 12 ms step, adjacent overlap is 28 ms, onset span is 72 ms, and there is no time when all seven tones overlap. This is why a claim about onset tolerance needs to specify which geometry is being varied.

Source: Session-09 geometry · 7 components, each 40 ms

## 18. Tone duration and the learning trace both matter

Backup

This is the model sweep relevant to Shihab’s overlap question. The full figure is retained for discussion. The effective learning window changes with tone duration and the eligibility trace; matching percentage overlap does not make learning identical. These are model predictions, not behavioral confirmation. Read the original axes and definitions before using a numerical cutoff. The model may learn a chain of nearby components rather than a fully bound chord.

Source: Rate_RNN_py/tasks/shear/shear_probe.png · Existing model parameter sweeps

## 19. Layer-1 plasticity is not required for this L2 result

Backup

These are the documented ablations for the interleaved AB/CD task, not a new experiment. Raw-input layer 2 decoded at 0.686 ± 0.152; frozen layer 1 with adaptation and inhibition at 0.840 ± 0.032; full layer 1 at 0.853 ± 0.021. Both fixed-layer-1 and full models formed two distinct units in all five seeds. The comparison supports a role for the input transformation but does not identify plastic recurrent excitation as necessary for this readout.

Source: Rate_RNN_py/tasks/interplay2/README.md · Five seeds · Mean decoding ± seed SD

## 20. AB–BA: all three declared tests

Backup

Original complete analysis figure, retained for questions. Panel a is balanced paired decoding with standard deviation over 50 splits, panel b the declared response window plus history and tone-1 controls, and panel c cross-day generalization. Across-day recordings are not interpreted as an isolated probability effect because probability and recording day are confounded. The analysis units and p-value definitions are in LEGENDS.md beside this figure. One animal, F1.

Source: Rate_RNN_py/paper_sequences/final_plots/paper/ab_ba/ed_ab0_declared_tests.png

## 21. Sources

Backup

The first three references are published work. Everything else shown is a local simulation or a pilot session. The presentation notes identify the provenance and analysis limits on each slide.

Source: Full source paths and audience background are in meeting_notes.md and sources.md
