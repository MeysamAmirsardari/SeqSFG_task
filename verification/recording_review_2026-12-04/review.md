# Recording review — 4 December 2026

## Scope and verification

13 complete S-coded tcmr sessions (4,704 valid main trials). Immediate quits and practice-only attempts were inventoried but not treated as completed experiments. Earlier P00/DEMO and other tasks are outside this review. Original data, summaries, study configuration and existing plots were not modified.

Every session was independently refitted from valid main-trial responses using the current shared-slope model (guess 1/3, fixed lapse .02, 70.7% threshold). Saved thresholds agree within 0.01 dB. Every staircase was replayed and matched its recorded current and next levels. All fits converged. No valid-trial underflows were logged; each session recorded volume 55. This does not prove acoustic fidelity or verify calibrated SPL.

## Participant estimates

| ID | Preset | CMR 0 | CMR 5 | CMR 10 | CMR 20 | CMR 40 | Drop 0–40 |
|---|---|---:|---:|---:|---:|---:|---:|
| S102 | tcmr_exp1b | -1.21 | +5.30 | +0.99 | +4.54 | -10.30 | +9.09 |
| S103 | tcmr_exp1c | +3.12 | +2.11 | -1.62 | -0.69 | -0.04 | +3.16 |
| S105 | tcmr_exp1c | +5.50 | +4.21 | +0.59 | +2.00 | -4.30 | +9.80 |
| S106 | tcmr_exp1c | +0.50 | +5.98 | -0.27 | -0.39 | +4.52 | -4.02 |
| S107 | tcmr_exp1c | +3.02 | +4.72 | +3.02 | +6.93 | +1.33 | +1.69 |
| S108 | tcmr_exp1c | +8.27 | +4.08 | -2.02 | -3.24 | -9.02 | +17.30 |
| S109 | tcmr_exp1c | +1.76 | +3.65 | +6.74 | +0.44 | +0.53 | +1.22 |
| S110 | tcmr_exp1c | +0.20 | +4.12 | +3.96 | +6.26 | -6.97 | +7.17 |
| S111 | tcmr_exp1d | +0.55 | +3.50 | -0.65 | -2.73 | -1.93 | +2.48 |
| S112 | tcmr_exp1d | +7.44 | +2.10 | -1.26 | -1.55 | +0.56 | +6.88 |
| S113 | tcmr_exp1d | -2.00 | +2.57 | -1.75 | -4.55 | -0.28 | -1.73 |
| S114 | tcmr_exp1e | +3.20 | +2.42 | +0.71 | +5.51 | +5.08 | -1.87 |
| S115 | tcmr_exp1e | +1.59 | +4.97 | +1.43 | -4.94 | +5.33 | -3.74 |

All values are relative dB. CMR = random minus comodulated threshold; positive means lower tone threshold with comodulation. Drop = CMR at synchrony minus CMR at 40 ms.

## Participant-level inference and sensitivity

The participant, not the trial, is the independent unit here. Each person receives equal weight. Intervals are two-sided 95% Student-t intervals across participant estimates. These are descriptive interim analyses of a small, heterogeneous sample, not sequentially adjusted confirmatory tests. Secondary intervals are pointwise, without multiplicity correction. They do not establish a neural mechanism.

| Analysis set | n | Mean drop (dB) | 95% interval | Two-sided t p |
|---|---:|---:|---|---:|
| all_complete | 13 | 3.65 | -0.09 to 7.39 | 0.055 |
| without_documented_exclusion_S110 | 12 | 3.36 | -0.70 to 7.41 | 0.096 |
| existing_pooled10_membership | 10 | 3.52 | -1.00 to 8.04 | 0.112 |
| without_S110_and_screen_flags_S108_S114_S115 | 9 | 3.18 | -0.42 to 6.77 | 0.076 |
| without_S110_and_uncertain_observations_S107_S113 | 10 | 4.03 | -0.82 to 8.88 | 0.093 |

The current documented rule excludes S110; its addition after S102–S110 had already been analyzed is explicitly disclosed in README. All-complete results remain visible as a sensitivity analysis. Other subsets above are sensitivity checks, not new eligibility decisions. Do not choose the subset or estimator with the smallest p value.

The existing pooled-10 plot includes S103, S105, S107, S108, S109, S111–S115; it omits S102, S106 and S110. This audit found a documented exclusion for S110, a different initial training history for S102, but no explicit exclusion rationale for S106 in the files searched. Resolve membership independently of effect direction before a primary report.

## Findings

- Fitted CMR at 5 ms is positive in all 13 sessions: mean 3.83 dB, pointwise 95% interval 3.07–4.58. This is an exploratory pattern noticed after inspecting all steps; it does not establish that 5 ms is optimal or superior to synchrony. The alternative reversal estimator gives positive 5-ms CMR in 11 of 12 available estimates, one negative (S109), with S112 unavailable due to insufficient final-step reversals.
- The all-session primary mean drop is 3.65 dB, interval −0.09 to 7.39; 9/13 individual fitted drops are positive. Without S110: 3.36 dB, interval −0.70 to 7.41. The data support neither a secure primary-effect claim nor a conclusion of no effect.
- Across all 13, the comodulated threshold increases by 4.20 dB from 0 to 40 ms (interval 1.73–6.67), while the random threshold increases by 0.55 dB (−2.24 to 3.34). The interaction is the primary CMR-drop contrast above: one component excluding zero while the other includes it is not itself proof of an interaction.
- The alternative reversal-based mean primary drop is 4.97 dB (0.43–9.52) for all 13 and 4.76 dB (−0.20–9.73) without S110. This estimator sensitivity should be reported, not used to switch the primary analysis after seeing results.
- S114 and S115 both retain approximately 5 dB of CMR at 40 ms, greater than their own synchronous CMR. These are genuine counterexamples to a uniform decreasing curve. Both completed all 416 trials and answered all four easy checks correctly.
- The newly added no-precursor comparison is available only for S114 and S115: fitted P0 CMR is approximately +6.06 and −0.73 dB respectively. Two heterogeneous observations are insufficient to settle precursor benefit.

## Why the existing pooled plot needs a different interpretation

figures/tcmr/plot_pooled.py merges trials across supplied folders, fits one threshold per condition and one slope to the mixture, then bootstraps staircases from that pooled observer. Its original documented use is repeated sessions of one listener with stationary thresholds. Applied across people, this is a pooled-response curve, not the mean within-person effect; its intervals do not represent between-person sampling variation. Preserve it as descriptive if useful, but do not use its bootstrap intervals as group-level evidence. The existing 10-person membership gives participant-level mean drop 3.52 dB, interval −1.00 to 8.04, p=.112.

## Quality and protocol caveats

- S110: documented phone use, lowest-quarter accuracy 0.50, and a primary track at ceiling. This supports the existing quality exclusion; it is not based on low CMR.
- S108: 54 valid responses longer than five seconds, lowest-quarter accuracy 0.591, and a left 2-kHz screen miss. Retained in the current notes; report sensitivity rather than silently remove.
- S107: uncertain observation of sleep in the final trials; uncertainty must not be converted into confirmed noncompliance.
- S113: ten no-answer alerts, but quarter accuracy remains about .76–.78 and easy checks 4/4. The note leaves exclusion undecided; alert count or a negative CMR alone does not resolve that decision.
- S114: right-ear misses at 250–2000 Hz, including the 1-kHz target frequency, even on the recorded 25-dB-HL extension. This is a screen flag, not a diagnosis; hearing status versus headphone fit/setup is unresolved.
- S115: left 2-kHz screening criterion missed, with a response at the recorded 22-dB-HL extension. Preserve the flag and the experimenter’s recorded inclusion decision.
- Training changed from b to c, easy checks were added in d, attention alerts started after S110, and e added two P0 conditions (416 rather than 352 main trials). The common 11 main conditions retain their stimulus/adaptive parameters. Participant and version/date effects cannot be cleanly separated here.
- Refitting only the common 11 conditions in S114/S115 changes the all-13 mean primary drop from 3.650 to 3.666 dB; the difference in the number of conditions sharing a slope does not explain the overall conclusion. This does not rule out behavioral effects of the longer session.
- Every tcmr session still records levels_calibrated=false. Screening files from Dec 2 onward separately reference ear-simulator offsets. These are different records; do not infer that no calibration work occurred, or label tcmr absolute levels as verified dB SPL without linking the appropriate calibration.

## Immediate recommendation

Use participant-level effects for the group report; document sample membership and keep all-data sensitivities. Do not select participants using CMR, switch the primary endpoint to 5 ms, or extend recruitment merely until p<.05. The current findings warrant stimulus/timing and measurement-repeatability checks focused on the 5-ms pattern and divergent 40-ms responses; they do not justify calling the project failed or claiming the intended mechanism demonstrated.

## Files and reproducibility

- review.py: reproducible audit; reads originals and writes derived outputs in this directory only.
- audit.json: source SHA-256 hashes, checks, participant estimates, group estimates and membership.
- participants.csv: all participant estimates and core diagnostics.
- overview.png / overview.pdf: all-session descriptive figure; no participant excluded in that display.

Visual QA: final color and grayscale exports inspected; labels, intervals, units, sample size and mixed-version caveat checked. Quantitative values were checked against independently refitted raw responses.
