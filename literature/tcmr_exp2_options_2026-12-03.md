# tcmr Exp 2: three options and the Exp 1 controls (2026-12-03)

Figure: `tcmr_exp2_options_2026-12-03.png` (drawn by `tcmr_exp2_timelines.py`).
Predictions: `tcmr_exp2_predictions.py`.

## Decision (2026-12-03)

Exp 2 is Plan B. Plan C follows months later.

B uses longer sessions (about 45 min) and fewer listeners. Proposed design, not yet confirmed:

- **Tracks:** 2 for each comodulated condition (SSSSS, AAAAA, SSSSA, AAAAS, P0) and 1 for each random reference (SSSSS, AAAAA, P0). That makes 13 tracks and 416 trials.
- **Length:** about 45 min at the typical Exp 1 pace, 56 min at the slowest.
- **Stimuli:** a 20-ms step; otherwise the Exp 1 stimuli and timing.
- **Power:** one 32-trial threshold carries 2.2 dB of noise (from Exp 1's random tracks), so a contrast between two comodulated conditions carries 2.2 dB. The 3.2-dB kept-vs-lost effect then gives dz 1.4: 80% power needs 7 listeners, 90% needs 8. Plan 10 usable (recruit about 14). With 10, a half-size effect has about 50% power.
- **Analysis:** test the switch contrasts on comodulated thresholds directly, because random thresholds did not depend on precursor timing in Exp 1. P0 comparisons use CMR, because P0 also removes the precursors from the random condition.
- **Code:** the switch patterns wait until the P0 change for Exp 1 (being built in another session) lands.

For Plan C later, sized for a 50-min session:

- **Tracks:** 2 tracks for sync, gate-only and env-only; 1 for both-20, both-10, the two random references and the two P0s. That makes 12 tracks and 384 trials.
- **Length:** about 50 min typical, 62 min at the slowest Exp 1 pace.
- **Listeners for 80% / 90% power:**

| contrast | 80% | 90% |
|---|---|---|
| crossover, gate-only vs env-only (sized on 2.6 dB, the smaller of its two predicted gaps) | 8 | 10 |
| env-only vs sync | 7 | 8 |
| both-10 vs sync | 9 | 11 |

- **Plan:** 10 usable (recruit about 14). This assumes the sync CMR with 150-ms bursts is like Exp 1's 3.5 dB. If the pilot shows a larger CMR, the effects grow and fewer listeners will do.

If Plans A and C are merged:

- **Tracks (13):** C's nine plus four from A: co 50-sync, co 50-10 and rand 50-sync (50-ms bursts at 4 Hz), and co 150-30. C's sync, both-10, rand sync and P0 already are A's 150-ms conditions. The 50-ms P0 comes from Exp 1e; with no precursors, the rate does not matter.
- **Length:** about 53 min, 67 at the slowest pace.
- **What it adds:** A's test becomes within listeners: is the loss at the 10-ms step smaller at 150 ms than at 50 ms, at the same rate? That difference of differences uses four thresholds, so it carries twice the noise variance of a pair. It needs the most listeners.

| design | A, 50 vs 150 ms at the 10-ms step (3.0 dB): 80% / 90% | C crossover (2.6 dB): 80% / 90% |
|---|---|---|
| one visit, 13 tracks | 19 / 25 | 14 / 18 |
| two visits, the same 13 tracks each time | 11 / 14 | 8 / 10 |

- **Scale check:** 150-30 equal to 50-10 cannot be powered (about 80 listeners). Keep 150-30 anyway: under the overlap account it is the only 150-ms condition with a clear loss, so it shows the shear still works at 150 ms.
- **Open:** interleave the two burst lengths in one run, or block them.

## Where Exp 1 stands

The data are from 8 listeners: S103, S105, S107, S108, S109, S111, S112 and S113 (S113 flagged). Each value is the mean of the listeners' own fits, in dB.

| step (ms) | 0 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| comodulated threshold | 65.3 | 64.8 | 67.2 | 68.5 | 70.6 |
| random threshold | 68.8 | 68.2 | 67.5 | 68.1 | 69.0 |
| CMR | +3.5 | +3.4 | +0.4 | -0.4 | -1.6 |

The random thresholds stay flat (range 1.5 dB), so the timing changes only what comodulation buys. CMR survives the 5-ms step and is gone at 10 ms. At 10 ms the mean lag is 15 ms and the flankers cover 70% of the tone band's 50-ms burst.

Christiansen & Oxenham (2014) used 187.5-ms bursts and delayed only the tone's band. In their data, CMR was not significantly reduced at 20 ms (89% overlap) and was reduced at 40 ms (79%). A fixed coincidence window cannot fit both studies; a burst-relative overlap rule can. But they moved one band against four flankers that kept a common onset, and Exp 1 staggers every flanker. So the two studies cannot settle this between them; it needs one design.

The prediction script reduces each precursor sequence to one number and reads the release off the Exp 1 curve. There are four accounts:

- **onset**: the mean onset lag between the tone band and the flankers (a fixed coincidence window).
- **overlap**: how much of the tone band's burst each flanker covers (relative to the burst).
- **slow**: the envelope correlation below 8 Hz (the burst rhythm).
- **fast**: the envelope correlation at 12-40 Hz (the fluctuations inside the bursts).

All four fit Exp 1 by construction; they disagree once the burst length or the gate-envelope relation changes. The fast account is not monotonic beyond the 10-ms step, so its numbers for strongly sheared conditions are rough.

## Plan A: Stretch (is the limit a fixed lag, or a fraction of the burst?)

All conditions run at 4 Hz with 5 precursors and a synchronous final burst. Bursts are 50 or 150 ms long.

| condition | lag (ms) | overlap | onset | overlap | slow | fast |
|---|---|---|---|---|---|---|
| 50 ms, sync | 0 | 100% | +3.5 | +3.5 | +3.5 | +3.5 |
| 50 ms, 10-ms step | 15 | 70% | +0.4 | +0.4 | +0.5 | +0.4 |
| 150 ms, sync | 0 | 100% | +3.5 | +3.5 | +3.5 | +3.5 |
| **150 ms, 10-ms step** | 15 | 90% | **+0.4** | **+3.4** | +1.6 | +0.8 |
| 150 ms, 30-ms step | 45 | 70% | -1.0 | +0.4 | -0.7 | -1.5 |

- **Decisive contrast:** 150 ms at the 10-ms step. It has the same lag as the Exp 1 condition that lost CMR, but 90% overlap.
- **Scale check:** 150 ms at 30 ms should equal 50 ms at 10 ms if only the fraction matters.
- **Tracks (9):** co 50-sync, 50-10, 150-sync, 150-10, 150-30; rand 50-sync and 150-sync; P0 co and rand. About 38 min.
- **Code:** needs the burst length per condition, plus P0.
- **Support:**
  - Christiansen & Oxenham 2014 against Exp 1 (above).
  - Turgeon et al. 2005 (rhythmic masking release, 48-ms complex tones, read in full). When the captor was delayed, the lag and the overlap changed together, and fusion broke at a lag of 30-40 ms. In Exp 3 (7 listeners), a 96-ms captor started 0-48 ms early, so the 48-ms distractor stayed fully covered; then the lag barely mattered. They conclude that asynchrony separates a brief sound only when it leaves part of it exposed, and suggest longer tones to test how general this is.
  - Grose & Hall 1993: 50 ms or more of asynchrony in the target interval abolished CMR.
- **Novelty (rechecked 2026-12-04):**
  - No CMR study varies burst length at a fixed asynchrony. Read in full: Christiansen & Oxenham 2014 (187.5-ms bursts only) and Grose, Buss & Hall 2009 (280 ms only). Abstracts only: Grose & Hall 1993, Grose & Hall 1996, Hall, Grose & Dev 1997, McFadden & Wright 1992.
  - Turgeon et al. 2005 used one tone length (48 ms) and never crossed lag with duration, so they did not do A. Their Exp 3 sharpens it: if what matters is the exposed part of the burst, A asks whether that is the exposed time or the exposed fraction. In A the exposed time equals the lag (15 ms at both burst lengths), while the exposed fraction falls from 30% to 10%. The onset account here is the exposed-time account.
  - Their fusion limit (30-40 ms for 48-ms tones) is much looser than the CMR limit in Exp 1 (lost at a mean lag of 15 ms with 50-ms bursts), though the layouts differ.
  - Moore & Shailer 1992 (modulation discrimination interference, with duration and asynchrony both varied) is still unread; no copy is available.

## Plan B: Switch (does the last precursor, the majority, or the change set the grouping?)

Plan B uses the Exp 1 stimuli (50-ms bursts, 5 Hz), with the sheared precursors at the **20-ms step**, not 10. In Exp 1 the 20-ms contrasts are about twice as reliable as the 10-ms ones:

- co(20) - co(0) = +3.2 ± 3.0 dB (dz 1.1); co(10) - co(0) gives dz 0.4.
- CMR(0) - CMR(20) gives dz 0.8; CMR(0) - CMR(10) gives dz 0.6.

| condition | build-up | recency | reset |
|---|---|---|---|
| SSSSS (= Exp 1 sync) | kept | kept | kept |
| AAAAA (= Exp 1 20 ms) | lost | lost | lost |
| SSSSA | kept | **lost** | = P0 |
| AAAAS | **lost** | kept | = P0 |
| P0 (no precursors) | baseline | baseline | baseline |

- **Two further contrasts:**
  - P0 against SSSSS: do synchronous precursors enhance CMR?
  - P0 against AAAAA: do sheared ones suppress it?
- **Tracks (8):** co SSSSS, AAAAA, SSSSA, AAAAS, P0; rand SSSSS, AAAAA, P0. About 30 min.
- **Code:** a per-repetition shear pattern (the slots already vary by repetition) and P0.
- **Support (build-up and resetting):**
  - Roberts et al. 2008, with an objective measure: abrupt changes reset build-up.
  - Haywood & Roberts 2010: a single deviant at the end of the inducer resets.
  - Haywood & Roberts 2013: only the final inducer's change resets, not the 4th or 7th, and constant inducers reach their full effect within three tones.
  - Rajasingam et al. 2021: resetting, asymmetries and overshoot.
  - Rankin et al. 2017: some perturbations promote segregation instead.
- **Support (precursors and CMR):**
  - Sollini & Chadderton 2016: priming by comodulated noise in A1.
  - Sollini et al. 2022: precursor coherence and predictability both shape later unmasking.
  - Dau et al. 2009: a flanker postcursor stream cut CMR from 6.1 to 0.25 dB.
  - Verhey et al. 2012: flanker precursors.
- **Support (speed):** Lu et al. 2017 and 2025 found that A1 responses to synchronous tones were rapidly enhanced and those to alternating tones suppressed.
- **Caveat:** after a sheared precursor, the final burst falls off each flanker's own beat. A rhythm account that uses the last interval mimics recency; one that uses the whole sequence mimics build-up. Only the reset outcome rules rhythm out.
- **Novelty:** these searches found no CMR study that switches the precursor timing within a sequence.

## Plan C: Gate or envelope (must the onsets line up, or the fluctuations inside the bursts?)

Plan C uses 150-ms bursts at 4 Hz and the 20-ms step. The shift of a flanker's window (gate) and the shift of the noise it carries (content) are set separately. The noise is already a 1-s periodic token, so each burst is just a slice at offset (gate shift - content shift).

| condition | onset | overlap | slow | fast |
|---|---|---|---|---|
| sync | +3.5 | +3.5 | +3.5 | +3.5 |
| gates shifted, noise aligned | **-0.4** | +2.4 | +0.1 | **+3.0** |
| gates synchronous, noise delayed | **+3.5** | +3.5 | +0.2 | **+0.4** |
| both shifted (Exp 1 style) | -0.4 | +2.4 | -0.1 | -0.4 |
| both shifted, 10-ms step (Plan A's test) | +0.4 | +3.4 | +1.6 | +0.8 |

- **What it decides:**
  - The middle two rows cross over between the onset and the fluctuation accounts. Overlap predicts a partial loss for gates and none for the envelope; slow predicts both lost.
  - Every outcome is interpretable.
  - The envelope-only condition keeps every gate on the beat, so it is the one condition in any plan that can rule out the off-beat (rhythm) reading.
- **Random references:** for random envelopes, the noise-only shift changes nothing and the gate-only shift equals both shifted. Two random tracks are therefore enough.
- **Tracks (9):** co sync, gate-20, env-20, both-20, both-10; rand sync, both-20; P0 co and rand. About 39 min.
- **Code:** the content shift and P0. Pilot the sync CMR with 150-ms bursts first (Christiansen & Oxenham had CMR at 187.5 ms).
- **Support for onsets:**
  - Christiansen & Oxenham 2014 Exp 2: with random-envelope precursors, the timing effect remained (F(1,15) = 26.2). The precursors' gates acted without any envelope coherence.
  - Oxenham & Dau 2001: in MDI, asynchronous carriers released interference, but asynchronous modulators on synchronous carriers did not.
  - Turgeon et al. 2002: onset asynchrony was the dominant cue to fusion; 10-20 ms gave partial fusion, 20-40 ms none. But the lag and the overlap changed together there; Turgeon et al. 2005 (Exp 3) found the lag barely mattered once the distractor stayed fully covered.
- **Support for fluctuations:**
  - Temporal coherence: Elhilali et al. 2009; Shamma et al. 2011; Lu et al. 2017.
  - CMR falls monotonically with envelope correlation (Grose 2013).
  - Envelope delays inside the masker cut CMR, from about 3.5 to 1.5 dB at 20 ms for 25-Hz bands (Moore & Schooneveldt 1990; Verhey 2013).
- **Mixed:** Gockel 2002 found modulator asynchrony mattered for sinusoidal FM but not for noise modulators.
- **Novelty:** these searches found no CMR study that shifts gates and envelope content separately in precursors.

## Reserve: Split (selective grouping)

Two flankers stay synchronous with the tone band and two are sheared at 20 ms. This is compared with the two synchronous flankers alone, and with all four synchronous.

- **Questions:**
  - Does the tone band group only with its synchronous partners, or do two sheared bands break the whole group?
  - Is the negative CMR at 40 ms active interference?
- **Support:**
  - Hall & Grose 1990: two deviant bands cut CMR from about 15 dB to 3-4 dB; they then varied whether the deviants shared an envelope (the result for that is not in the abstract; read the full text before citing it).
  - Dau et al. 2009; Verhey et al. 2012.

## Exp 1 controls

- **Missing: the no-precursor baseline (P0, comodulated and random).** Without it we cannot say whether synchronous precursors enhance CMR or sheared ones suppress it.
  - The negative CMR at 40 ms needs it most.
  - Do not add P0 to Exp 1 mid-sample (new session, new preset hash). Measure it in Exp 2.
  - Option: an "Exp 1b" for returning Exp 1 listeners, with co and rand sync plus co and rand P0 (4 tracks, about 15 min). It gives P0 within the same listeners.
- **Already controlled in Exp 1:**
  - random envelopes at every step (flat, so timing alone does not change masking);
  - the tone band alone;
  - an identical synchronous final burst in every condition;
  - one frozen order within each interval, so every band is isochronous and no irregularity is added;
  - interleaved tracks.
- **Caveats to state; no simple control removes them:**
  1. **Off-beat final burst.** The final burst falls 1-2 steps off each flanker's own beat, which is 5-10% of the 200-ms period at the 10-ms step. Christiansen & Oxenham split this adjustment ±dT/2, and their common ±30-ms jitter control did not reduce CMR significantly. So rhythm alone is unlikely, but it is not excluded for 50-ms bursts. Plan C's envelope-only condition tests it.
  2. **Forward-masking gaps.** Before the final burst, the gaps are 130-170 ms at the 10-ms step but 70-230 ms at 40 ms. This could contribute to the negative CMR at 40 ms. P0 and Split would show whether the flankers actively interfere.

## Power

Kept-against-lost contrasts are 3-4 dB. In Exp 1:

| contrast | mean ± SD (dB) | dz |
|---|---|---|
| CMR(5) - CMR(20) | +3.8 ± 3.1 | 1.2 |
| co(20) - co(0) | +3.2 ± 3.0 | 1.1 |
| CMR(0) - CMR(20) | +3.9 ± 4.7 | 0.8 |

80% power therefore needs 9-14 listeners. Individual CMRs are noisy partly because naive listeners often show little across-channel CMR at 1-octave spacing (Goldman et al. 2012). With 16 usable (as in Exp 1), every plan is powered for the all-or-none patterns that the accounts predict. Graded, half-size differences would need 30-50 listeners.

Session times come from the Exp 1 logs: 6.2 s per main trial, of which 4.34 s is sound. Training takes about 3 min, and breaks add about 15%.

## Recommendation

1. **Exp 2 = Plan C**, with Plan A's 10-ms test (both-10) and P0 included. It asks why the limit is 10 ms, it sets the two main theories against each other, every outcome is interpretable, and it can rule out the rhythm reading. It takes about 39 min. Build and check the content-shift code while Exp 1 finishes.
2. **Plan B next** (Exp 3 or the next paper). It is the cheapest and it is new, but rhythm can mimic its two main outcomes.
3. **Plan A standalone** only if Plan C's both-10 result is ambiguous.

## References

PubMed metadata was checked for all of these. Christiansen & Oxenham 2014, Dau et al. 2009 and Elhilali et al. 2009 were also checked against their full texts, and Grose, Buss & Hall 2009 and Sheft & Yost 2008 were read in full on PMC. Turgeon et al. 2005 was read in full on 2026-12-04.

- Christiansen & Oxenham (2014) JASA 135:3520. doi:10.1121/1.4872300
- Dau, Ewert & Oxenham (2009) JASA 125:2182. doi:10.1121/1.3082121
- Elhilali et al. (2009) Neuron 61:317. doi:10.1016/j.neuron.2008.12.005
- Gockel (2002) JASA 112:2975. doi:10.1121/1.1512291
- Goldman, Baer & Moore (2012) JASA 132:303. doi:10.1121/1.4726074
- Grose (2013) JASA 134:1205. doi:10.1121/1.4812256
- Grose & Hall (1993) JASA 93:2896. doi:10.1121/1.405809
- Grose & Hall (1996) JASA 100:519. doi:10.1121/1.415864
- Grose, Buss & Hall (2009) JASA 125:282. doi:10.1121/1.3023067
- Hall & Grose (1990) JASA 88:119. doi:10.1121/1.399957
- Hall, Grose & Dev (1997) J Speech Lang Hear Res 40:946. doi:10.1044/jslhr.4004.946
- Haywood & Roberts (2010) JASA 128:3019. doi:10.1121/1.3488675
- Haywood & Roberts (2013) JEP:HPP 39:1652. doi:10.1037/a0032562
- Lu (2017) Nat Commun. doi:10.1038/ncomms13900
- Lu (2025) iScience 28:111991. doi:10.1016/j.isci.2025.111991
- McFadden & Wright (1992) JASA 92:144. doi:10.1121/1.404279
- Moore & Schooneveldt (1990) JASA 88:725. doi:10.1121/1.399775
- Moore & Shailer (1992) Phil Trans R Soc B 336:339. doi:10.1098/rstb.1992.0067
- Oxenham & Dau (2001) JASA 110:402. doi:10.1121/1.1373443
- Rajasingam (2021) JASA 149:3769. doi:10.1121/10.0005049
- Rankin (2017) Front Neurosci 11:198. doi:10.3389/fnins.2017.00198
- Roberts (2008) JEP:HPP 34:992. doi:10.1037/0096-1523.34.4.992
- Shamma, Elhilali & Micheyl (2011) Trends Neurosci. doi:10.1016/j.tins.2010.11.002
- Sheft & Yost (2008) JASA 124:EL1. doi:10.1121/1.2918786
- Sollini & Chadderton (2016) J Neurosci. doi:10.1523/JNEUROSCI.0656-16.2016
- Sollini (2022) Sci Rep 12:14493. doi:10.1038/s41598-022-18583-0
- Turgeon (2002) JASA 111:1819. doi:10.1121/1.1453450
- Turgeon (2005) JEP:HPP 31:939. doi:10.1037/0096-1523.31.5.939
- Verhey, Ernst & Yasin (2012) Hear Res 285:77. doi:10.1016/j.heares.2012.01.006
- Verhey (2013) JARO 14:139. doi:10.1007/s10162-012-0351-2
