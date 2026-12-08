# Experiment 2 proposal: history-dependent selection of across-frequency cues

Date: December 7, 2026. Design proposal; not implemented, piloted, or preregistered.

## Question and contribution

Does preceding acoustic coherence determine **which** frequency components subsequently support tone detection, even when the final probe is physically identical across contexts?

Experiment 1 varies the relative timing of precursor bands. Experiment 2 would hold timing and the number of coherent components constant while changing the identities of the components associated with the target-frequency masker. Together, the experiments could constrain a model of history-dependent, frequency-specific weighting in auditory unmasking.

This is a candidate contribution for JASA, not a prediction of acceptance. The main claim would concern selective contextual weighting. A positive result would not uniquely establish discrete auditory objects, a particular neural locus, or a mechanism underlying speech and music.

## Stimulus construction

Retain the existing three-alternative forced-choice detection task, 1-kHz target, five noise bands, 20-Hz bandwidths, 50-ms bursts, ramps, and 200-ms repetition period. Initially retain five grouping precursors. All gates are synchronous in this experiment.

Split the four flanking bands into two sets:

- A: 250 and 2000 Hz.
- B: 500 and 4000 Hz.

Each set contains one lower and one higher flanker, and one band one octave from the target and one band two octaves away. This balances geometry; it does not establish equal perceptual effectiveness. Include probe-group effects in the analysis and balance assignments/token sets.

For each precursor burst, generate two independent noise envelopes, U and V. Use fresh draws on successive bursts, as in the current experiment.

- History A: target-frequency masker and group A share U; group B shares V.
- History B: target-frequency masker and group B share U; group A shares V.

The on-frequency precursor waveform is literally the same in the paired A/B histories. Only the flanker assignments change. Both histories contain a coherent group of three bands and a coherent group of two bands. Match marginal level, spectrum, and modulation statistics across histories; audit actual synthesized waveforms and auditory-filter outputs. Preserve natural short-burst level variability rather than normalizing every burst separately.

The final probe has a fresh noise realization, independent of the precursor tokens:

- Probe A: target-frequency masker and A share an envelope; B shares a second independent envelope.
- Probe B: target-frequency masker and B share an envelope; A shares a second independent envelope.

The target tone appears only in the final burst of the signal interval. Use the same final-masker token library under both histories, with a large balanced seed pool. At a given target level, a particular probe can therefore be physically identical under history A and history B. Probe A and probe B are not identical to each other. Keep token matching separate from adaptive target-level selection.

## Primary comparison

| Precursor history | Final probe | Membership relation |
|---|---|---|
| A | A | Congruent |
| A | B | Incongruent |
| B | A | Incongruent |
| B | B | Congruent |

The selective-memory hypothesis predicts lower thresholds in the congruent conditions. It predicts that the preferable history reverses when the probe group changes.

For each listener, estimate:

`Congruence benefit = (T_AB + T_BA - T_AA - T_BB) / 2`.

Positive values indicate a detection advantage from matching precursor and probe relationships. This interaction removes additive history and probe-group differences. A lower threshold for one probe group alone would not establish contextual selection.

The interaction is a contextual effect on masked detection. It is not, by itself, a CMR estimate. To report CMR magnitudes, obtain appropriate random-reference probe thresholds under matched histories and endings.

## Persistence after a shared ending

Repeat the four core cells with two intervening bursts whose envelopes are independent across all five bands. Use exactly the same ending tokens under both histories. This makes the recent ending and the final probe identical in the critical history comparison.

Keep burst count and total duration equal by moving the same two independent bursts:

`Immediate test: U U H H H H H P`

`Shared-ending test: H H H H H U U P`

Here H denotes an A or B grouping precursor, U an independent-envelope burst, and P the final probe. The five H bursts and their order remain fixed. The two U bursts retain their order when moved. Do not describe this as identical complete acoustic history; the point is to match the terminal events in the shared-ending comparison.

Independent bursts are interference with the learned relationship, not neutral silence. Their effect tests persistence under intervening sound. A comparison with matched-duration silent delays would be required to distinguish passive time-dependent loss from interference-driven updating. Such a comparison is an extension, not necessary for the first selective-context claim.

## Pilot and main design

Start with six conditions: the four core history/probe cells and two ungrouped-history baselines, one for each probe. The ungrouped history uses independent envelopes throughout. Obtain repeated threshold estimates rather than one short track per cell.

The important feasibility uncertainty is whether two useful flankers retain sufficient masking release in the presence of the other pair. Prior work shows that codeviant flankers can substantially reduce CMR. Include a small calibration/control block with a random-reference probe and an established all-comodulated condition to characterize available unmasking and task reliability.

A compact main design has eight core cells: history A/B × probe A/B × immediate/shared ending, plus two ungrouped-history probe baselines. Additional matched random-probe references are needed if the paper reports CMR separately for these cells. Schedule repeated measurements across visits as needed; do not assume all reliable estimates fit into one hour.

Use pilot data to estimate within-listener interaction variability and simulate precision/power for that interaction and its change after the shared ending. Do not reuse the existing options memo's sample-size calculations: they assume effects and noise levels that have not been established for this design. Prespecify training, reliability criteria, exclusions, and the primary interaction independently of whether an individual displays the expected congruence effect.

## Modeling

Use the actual waveform generator and a common auditory front end. Compare:

1. **Probe-only observer:** analyzes final-probe cues with no contextual memory. It can predict different probe difficulties but no systematic history × probe interaction.
2. **Global-context observer:** retains a scalar measure of preceding coherence. The two histories have the same coherence structure up to frequency membership, so this mechanism alone should not generate selective reversal.
3. **Frequency-specific context observer:** learns target–flanker envelope/power relationships during precursors and uses retained weights to estimate target-band masker fluctuations at the probe. A target produces a deviation from that estimate. Intervening independent bursts can update the weights.
4. **Auditory front end with channel-specific adaptation:** simulate the full waveforms to test whether peripheral interactions and adaptation can account for the result despite matched marginal statistics.

The frequency-specific model should use the same update rule and detection readout across both experiments. Experiment 1 constrains sensitivity to temporal misalignment; Experiment 2 constrains selective transfer and persistence. Experiment 1 alone does not identify every memory parameter because its precursor count and timing range are limited.

Fit constrained shared parameters, simulate parameter/model recovery, and evaluate held-out listeners and/or conditions. In particular, predict the shared-ending conditions rather than giving every condition its own fitted offset. The existing `tcmr_exp2_predictions.py` interpolates old experiment means by construction; it is a design illustration, not this model comparison.

A frequency-specific covariance/cancellation model can produce selective context effects without explicit auditory-object representations. Treat that as a serious mechanistic explanation. Distinguishing it from discrete object inference would require additional conditions with demonstrably different model predictions.

## Interpretation of outcomes

- A reliable crossover supports selective retention of across-frequency relationships.
- A crossover surviving the common ending supports persistence beyond the immediate precursor.
- A crossover only in the immediate condition supports a more local or easily overwritten effect; it does not establish a longer-lived object memory.
- A precise null constrains the tested context weights. A noisy null or weak partial unmasking is not evidence against contextual grouping generally.

The paper's contribution should rest on the discriminating comparison and predictive models, not on obtaining a prescribed positive result.

## Literature positioning

A targeted search did not identify this exact crossed history-membership × probe-membership design with matched terminal stimuli. This is provisional novelty, not an exhaustive priority claim.

- [Christiansen & Oxenham (2014), JASA](https://pmc.ncbi.nlm.nih.gov/articles/PMC4048442/): precursor gating and ongoing-envelope coherence already influence CMR. Their long-noise gating differs from the current code's shifts of both gates and internal fluctuations. A simple gate/envelope dissociation would overlap their question.
- [Hall & Grose (1990), JASA](https://doi.org/10.1121/1.399957): competing comodulated/codeviant components and auditory grouping already have a substantial precedent. Abstract verified; full text was not available in this review.
- [Hall, Grose & Haggard (1990), JASA](https://pubmed.ncbi.nlm.nih.gov/2299038/): deviant flankers can reduce CMR, motivating the feasibility check.
- [Dau, Ewert & Oxenham (2009), JASA](https://pmc.ncbi.nlm.nih.gov/articles/PMC2736735/): subsequent context can alter CMR; object dependence in general is not a new claim.
- [Grose, Buss & Hall (2009), JASA](https://pmc.ncbi.nlm.nih.gov/articles/PMC2677279/): within/across-channel explanations and detection-template alternatives matter when interpreting contextual effects.
- [Sollini et al. (2022), Scientific Reports](https://pmc.ncbi.nlm.nih.gov/articles/PMC9411505/): temporal coherence and predictability shape buildup; generic contextual facilitation/interference already has precedent.
- [Viswanathan, Heinz & Shinn-Cunningham (2024), JASA](https://doi.org/10.1121/10.0034545): a recent example of stimulus-driven CMR modeling with broader predictive tests.

Working title: **History-dependent weighting of across-frequency cues in auditory unmasking**.
