# tcmr: CMR after precursors sheared across frequency

Does an ordered temporal shear of the precursors break across-frequency grouping less than an
unordered one? The measure is comodulation masking release (CMR): a 1-kHz tone is easier to hear
in a 20-Hz noise band when four remote bands share its envelope, but only if all five bands are
heard as one stream (Christiansen & Oxenham 2014, JASA 135:3520, doi 10.1121/1.4872300).

**Stimulus (as Christiansen & Oxenham 2014, Exp. 1).**
- Five 20-Hz noise bands at 0.25, 0.5, 1, 2 and 4 kHz, 60 dB each on the nominal scale (their measured levels are reported; see `audiometry/README.md`).
- 187.5-ms bursts with 20-ms ramps, one every 250 ms.
- Four precursor bursts, then a final burst that is always synchronous across bands. In one of
  three intervals it carries the 1-kHz tone.

**Shear.** Each band's precursors are offset by k·ΔT, bands listed low to high:

| arrangement | offsets (×ΔT) | |
|---|---|---|
| sync | 0 0 0 0 0 | baseline |
| ascending | −2 −1 0 +1 +2 | ordered sweep, low bands first |
| zigzag | +2 −1 0 +1 −2 | same 1-kHz-to-flank lag at each frequency distance, not monotonic |
| none | (no precursors) | P0: the final burst alone, from `tcmr_exp1e` (2026-12-03) |

The 1-kHz band never moves. Each band's last gap before the final burst absorbs its offset; the
smallest gap at ΔT = 20 ms is 22.5 ms.

**Conditions (8 interleaved tracks × 36 trials).**

| track | envelopes | arrangement | ΔT | tracks |
|---|---|---|---|---|
| baseline | comodulated | sync | 0 | 1 |
| CMR reference | random | sync | 0 | 1 |
| break-point step | comodulated | ascending | 10 ms | 1 |
| key contrast | comodulated | ascending | 20 ms | 2 |
| key contrast | comodulated | zigzag | 20 ms | 2 |
| CMR reference | random | ascending | 20 ms | 1 |

**Task.** Three intervals: which one had the beep? Answer with 1/2/3 or ←/↓/→, with feedback.
- **Tracks:** 2-down 1-up on tone level, steps 8 → 4 → 2 dB (Christiansen & Oxenham's rule),
  interleaved round by round.
- **Thresholds:** a maximum-likelihood fit to every trial, with one slope per listener; reversal
  means are reported too.
- **Ratings:** at the end, 10 precursor-only sequences rated 1 (one sound) to 5 (separate layers).

**Session.** About 36 minutes: questionnaire, two labelled examples, 8 practice trials, 288 main
trials with three breaks, then the ratings. `python -m tcmr design` prints the simulated length.

```bash
python -m tcmr verify              # comodulation, gaps, zigzag matching, headroom, reproducibility
python -m tcmr demo                # one-interval examples as WAV (data_tcmr/demo)
python -m tcmr calibrate           # sine at each band centre, sound level meter + coupler
python -m tcmr run --code P01      # a session (full screen; --windowed, --uncalibrated for pilots)
python -m tcmr run --code P01 --resume data/P01/tcmr_session_01
python -m tcmr analyze data/P01/tcmr_session_01
```

**Output.** `analyze` reports:
- thresholds (dB on the nominal scale, at 70.7%);
- CMR for sync, ascending 10 and 20, and zigzag 20;
- the contrasts in dB, where positive means harder:
  - **shear cost:** ascending vs sync;
  - **order cost:** zigzag vs ascending at 20 ms;
  - **random-baseline shift:** whether the shear moves the random-envelope threshold;
- the mean ratings, plus flags for CMR at sync below 3 dB, volume changes and audio dropouts.

Every trial is in `trials.csv` and `trials.jsonl`, with seed, buffer SHA-256, onset error,
volume and keys.

**Reused from tsync:** the audio engine (one stream, sample-scheduled onsets, dropout detection),
the volume guard, calibration storage, the questionnaire and the screen style.

## Plan C: the frozen-pattern pilot (2026-11-14)

Preset `tcmr_frozen` (design notes: `literature/tcmr_redesign_2026-11-14.md`, section 13; figure:
`literature/tcmr_frozen_paradigm.png`).

- **Bands and bursts.** The same five 20-Hz bands at 60 dB (nominal). Bursts are 50 ms with 10-ms ramps, one per band every 200 ms (5 Hz). Each interval has 5 precursors, then a synchronous final burst that carries the 1-kHz tone. Every burst is new noise at its natural level.
- **The pattern** (`frozen`). The offsets are a staircase (-2, -1, 0, +1, +2) x step with the bands shuffled over it: the tone band keeps 0 and the other four take one of 24 orders.
  - The order is kept for all precursors of an interval and changes between the three intervals of a trial, so the amount heard never depends on where the tone is.
  - Each track uses each of the 24 orders 4 times.
- **The control** (`reordered`). The same offsets, but a different order in every repetition, with at least 25 ms of silence between two bursts of one band.
- **One window for every trial.** Each interval opens 80 ms before the tone band's first burst, so the tone band sits at the same samples in every condition and every trial has the same length (3 x 1.13 s + 2 x 0.4 s).
- **Tracks.** Comodulated and random at sync and at frozen 10, 20 and 40 ms, comodulated and random re-ordered at 40 ms, and band alone: 11 interleaved tracks x 32 trials = 352 trials.
- **Length.** About 40 minutes of trials and 50 minutes in all.
- **Analysis.** `analyze` reports CMR at every step, the drop from sync, and frozen minus re-ordered CMR at 40 ms. The orders of every trial are in the `orders` column of `trials.csv`.

**Seeds are checked before anyone listens.** `check` draws every trial a session with that seed will play and checks each one:
- what is drawn: the examples, the practice, all 352 main trials and their first repeat after a pause, and the ratings;
- what is checked: each band's timing to the sample, the silences, the orders and their balance, comodulation, the tone's place and level, headroom at the lowest and highest tone level (so no trial is ever redrawn), and reproducibility.

`run --seed` refuses a seed whose check is missing or failed.

```bash
python -m tcmr check --config tcmr/configs/tcmr_frozen.json --seed 20261114
python -m tcmr run   --config tcmr/configs/tcmr_frozen.json --code P00 --seed 20261114 --uncalibrated --volume 56
```

## Experiment 1: the ARO study and the JASA paper (`tcmr_exp1`, 2026-11-15)

Preset `tcmr_exp1` (hash `a5099394bbce529d`). It is plan C with three changes, and is frozen: change it only through a new preset.
- The hash was `25ac4a4d62854cc1` until the practice gate was added on 2026-11-15, before any listener. The sounds are the same, sample for sample; the DEMO run of that day is stored under the old hash.

| | `tcmr_frozen` (P00 pilot) | `tcmr_exp1` |
|---|---|---|
| steps (frozen pattern) | 0, 10, 20, 40 ms | **0, 5, 10, 20, 40 ms** |
| re-ordered control at 40 ms | yes | **no** (moves to Experiment 2, the repetitions study) |
| rating block | 6 sequences | **none** (as a listener, P00 found the ratings meaningless) |
| practice gate | none | **at least 6 of the 8 practice trials right**, or the session stops there |
| everything else | | the same: 5 x 20-Hz bands at 60 dB (nominal), 50-ms bursts every 200 ms, 5 precursors, synchronous final burst with the 1-kHz tone, natural burst level, 3 intervals, 2-down 1-up 8/4/2 dB, 32 trials per track |

- **Why the 5-ms step:** the question is how far coherence effects persist. 0 to 10 ms is where P00's release fell and where models with different integration windows disagree. Neighbouring bursts overlap by 100, 90, 80, 60 and 20% at the five steps.
- **Tracks:** comodulated and random at each step, plus the tone's band alone: 11 interleaved tracks x 32 trials = 352 trials. The session lasts about 41 minutes (simulated); P00 took 38.7 minutes for the same length.

**Practice gate.** The session stops after the 8 practice trials if fewer than 6 were right (`practice_min_correct`).
- The screen only thanks the listener ("The practice is over"). The session is stored with status `practice_failed`, and `run` prints the count when it ends.
- A session that stopped at the gate, or before the practice was finished, cannot be continued with `--resume`. The gate has to be passed in the session itself.
- Chance of passing by guessing: 2%. A listener like P00 (random-band threshold near 67 dB) passes more than 99 times in 100.
- The four random-band practice trials go down to 72 dB, so the gate is not only a test of understanding. With a random-band threshold of 74 dB a listener passes 96% of the time, with 76 dB 87%, with 78 dB 67%. If a pilot's random threshold is above about 74 dB, raise the practice levels in a new preset before recording.

**The top of the level range.** A track starts at 75 dB and cannot go above 85 dB.
- When the rule asks for more than 85 dB the track stays at 85 dB and the call is counted. A track with 3 or more such calls is reported as **at ceiling**. In simulated tracks that happens in under 5% of tracks with a true threshold of 80 dB or lower, in about half at 84 dB and in about 90% at 86 dB or higher.
- The fit stays within about 2 dB up to a true threshold of 86 dB and loses precision above it. So a fitted threshold above 85 dB is **entered as 85 dB, a lower bound**, with the fitted value kept beside it; CMR and contrasts that use it are bounds.
- `analyze` flags both, and the session figure marks the track.

**`tcmr_exp1b` (2026-11-30), a gentler start.** As a listener, P00 found the 80-dB examples and practice uncomfortable.
- **What changed:** `tcmr_exp1b.json` lowers the examples to 76 dB and the practice to 76, 76, 74, 74, 72, 72, 70, 70 dB. The new field `example_db` is 80 in exp1.
- **What did not:** the main tracks are exp1's (start 75 dB as in Christiansen & Oxenham 2014, range 20–85 dB), and so is the 6-of-8 gate.
- **Hashes:** exp1b is `f57d9da77f06a478`; exp1 keeps `a5099394bbce529d`.
- **The cost:** the gate is harder for listeners with high random-band thresholds. The chance of passing (6 of 8), with CMR 2–5 dB, at random-band thresholds of 70 / 72 / 74 / 76 dB: exp1 0.99 / 0.97–0.99 / 0.89–0.95 / 0.70–0.83; exp1b 0.95–0.97 / 0.81–0.90 / 0.55–0.72 / 0.29–0.47. P00's random thresholds were 60–70 dB.
- **In the pilots:** watch random-band thresholds above about 72 dB.
- **Seeds:** 20261201–20261226 and the spare 20261299 passed `check` under exp1b.

**`tcmr_exp1c` (2026-11-30), training before the gate.** S102 failed the 6-of-8 gate twice under exp1b, then passed on a third session.
- **Training:** exp1c adds 10 trials with feedback, alternating co and rand sync, at 76 (×4), 74 (×4) and 72 (×2) dB. They are logged as phase `warmup` and never scored.
- **Then:** the 8 practice trials of exp1b, which the gate scores (6 of 8).
- **Re-runs:** after a failed round the screen asks the experimenter. Enter runs the 8 practice trials once more with new sounds, at most 2 times; Q stops the session. Only the last round counts for the gate. Every round is logged (`practice` rows indexed 0–7, 100–107, 200–207; `meta.practice.rounds`). - **Run anyway:** at every failed-round prompt, and after the last round, the experimenter can press C to start the main part anyway. The session records `practice.overridden` and a `practice_gate_overridden` event, `analyze` flags it, and such a listener is reported separately.
- **Exclusion:** a listener who fails all three rounds, without an override, is excluded.
- **Hash:** `88f99b787a2fba3e`. No session was recorded under the earlier exp1c hashes; exp1 and exp1b are unchanged.
- **Seeds:** 20261201–26 and the spare 20261299, checked under exp1c. Seed use is counted per preset, so `--seed next` starts again at 20261201.

**`tcmr_exp1d` (2026-12-02), easy trials.** After S110 (seen on a phone, answering at random), the user asked for "a few easy trials, which if they respond wrong, alerts", adding no more than 30 seconds.
- **What:** exp1c plus 4 easy trials (`easy_trials: 4`, `easy_db: 85`). Each is the comodulated sync condition with the tone at 85 dB, the top of the range.
- **Where:** one in each quarter of the main part, at a place drawn from the session seed, never in the first round and never as the first trial after a break. It looks like any main trial: the same label, progress bar and feedback.
- **A wrong answer** brings up the attention pause (see "Attention alerts" below). An easy trial left unanswered for 5 s is played again, as a main trial is.
- **Why 85 dB:** attentive listeners' `co_sync_0` thresholds so far were 62–67 dB, so 85 dB is 18–23 dB above. On main trials 10 dB or more above their own thresholds, they were right 127 of 131 times (97%).
  - So an attentive listener misses about 1 easy trial in 30. About 1 session in 8 would see one easy alert; 2 misses out of 4 would come in about 0.6% of sessions.
  - Random answers miss 2 in 3, and 2 or more of the 4 in 89% of sessions.
- **They count for nothing else:** phase `easy` (index 0–3, seed tag 9). They never enter a track, a threshold or the accuracy window. `analyze` reports them (`easy_correct`) and flags a miss.
- **Time:** about 26 s (4 trials of 6.5 s).
- **Main trials unchanged:** with the same seed and the same answers, exp1d plays exactly exp1c's main trials (`tests/test_tcmr_easy.py`).
- **Hash:** `cce1c4c110acda8b`; exp1c keeps `88f99b787a2fba3e`.
- **Seeds:** 20261227–20261250, checked under exp1d with uncalibrated levels. They come after exp1c's checked range, so no seed is shared between the two presets.

**`tcmr_exp1e` (2026-12-03), no-precursor baseline (P0), from S114.** Exp 1 had no condition without precursors. So the CMR of the final burst alone was never measured, and a CMR at a step could not be called a gain or a loss caused by the precursors. This gap was found on 2026-12-03 while planning Exp 2.
- **What:** exp1d plus two tracks at the end, `co_none_0` and `rand_none_0` (arrangement `none`). Each interval is the 80-ms lead and the synchronous 50-ms final burst, with the tone in that burst as usual. The two tracks are interleaved with the other 11, 32 trials each.
- **Analysis:** CMR at P0 = rand P0 − co P0, measured against its own random baseline. `analyze` adds:
  - `cmr_vs_p0_{step}`: CMR at a step minus CMR at P0. + means the precursors added release; − means they took it away.
  - `co_vs_p0_{step}`.
  - `random_baseline_shift_none_0`.
  The session figure draws P0 as a dashed line in the CMR panel.
- **The listener** sees one extra sentence before the main part: some trials are shorter, each sound being just the last pulse. Examples, training, practice and easy trials still use sync, never P0.
- **Time:** a P0 trial takes about 3.3 s (1.34 s of sound), so the 64 P0 trials add about 3.5 min. S111 and S112 (exp1d) took 46–48 min in all, so expect about 50 min.
- **Recorded data unchanged:**
  - Every condition with precursors draws and renders exactly as before (golden hashes in `tests/test_tcmr_p0.py`).
  - On 2026-12-03, all 5448 logged tcmr trials were rebuilt with the new code, with the same result as before the change: every listener session bit for bit. P00's sessions 01–04, recorded with pilot code, already differed before.
  - exp1c and exp1d keep their hashes.
  - Track ids 0–10 mean the same in exp1d and exp1e: the same seed, track, trial and level give the same sound.
- **Hash:** `41de918b8ea8720b`.
- **Seeds:** 20261251–20261274, checked under exp1e with uncalibrated levels. They come after exp1d's range, so no seed is shared.

**Seeds.** 20261201 to 20261226 have passed `check` under the present hash (26 seeds: 2 pilots and 24 listeners).
- `run --seed next` takes the lowest checked seed that no session of this preset has used yet.
- A seed another listener already used is refused. A session stopped at the gate has used its seed too.
- A calibrated run needs calibrated checks: after calibrating, check the seeds again with `--calibrated`, which takes about 2 minutes for all 26.
- A calibrated check belongs to the calibration it was made with. After calibrating again, check again; `run` refuses a check made with other levels.

**Since 2026-11-17 the listeners are recorded under `audiometry/README.md` instead:** no ear simulator yet, so every session runs `--uncalibrated` at the rig's fixed volume (`audiometry setup`), the chain is checked on a jig every session day (`audiometry daily`), each listener is screened first (`audiometry screen`), and an IEC 60318-1 ear simulator measures the same chain later, so every session's levels can be reported in dB SPL (`audiometry report`; thresholds relative to the 1-kHz band need no calibration). `calibrate` and calibrated checks are not used for Exp 1; the rule below is kept for reference.

**Calibration (before the first listener whose data will count).**
- Use one pair of wired headphones for every session; the device is always called "External Headphones".
- Put the headphones on an ear coupler with a sound level meter and run `calibrate` at the system volume every session will use. Meter on C or Z weighting, slow. Not A: it reads 8.6 dB low at 250 Hz.
- `calibrate` plays the 1-kHz tone first, then the other four bands, each for a minute at amplitude 0.05. Type the reading; Enter plays the tone again; a mistyped reading is asked again.
- At 1 kHz the tone should read at least 68 dB SPL. Then 60 dB SPL is a sine peak of at most 0.02, the headroom the seeds were checked at. Aim for 72 dB or more: that also leaves room to raise the 85-dB maximum to 90 dB if the pilots need it. Below about 63 dB `calibrate` stops and saves nothing.
- Nothing is saved if the system volume changed during the measurement. Every calibration is also kept as a dated file beside `tcmr_latest.json`.

```bash
python -m tcmr calibrate --config tcmr/configs/tcmr_exp1.json
python -m tcmr check     --config tcmr/configs/tcmr_exp1.json --seed {20261201..20261226} --calibrated
python -m tcmr run       --config tcmr/configs/tcmr_exp1.json --code L01 --seed next --volume <calibrated volume>
python -m tcmr analyze   data/L01/tcmr_session_01
python figures/tcmr/plot_listener.py data/L01/tcmr_session_01
```

For an uncalibrated pilot, add `--uncalibrated` to `run`; the seeds are already checked for that.

**What code ran.** Every new session stores a hash of the tcmr code and presets (`source_tcmr`) and whether the tcmr folder had uncommitted changes (`tcmr_dirty`, with the diff in `code.patch`). `run` warns when it has: commit before a listener whose data will count.

**Continuing a session** (`--resume`) is refused unless the levels are what the session started with: calibrated or not, the same calibration, the same system volume. The trial that was interrupted is drawn anew, as after a pause.

**Planned analysis (a draft: fix it before the first listener).**
- **Primary outcome:** per listener, CMR (random minus comodulated threshold) at synchrony minus CMR at the 40-ms step. Test it across listeners, two-sided, alpha 0.05.
- **Secondary outcomes:**
  - CMR at each step, which gives the shape of the curve;
  - release relative to the tone's band alone, for the comodulated and the random thresholds separately (benefit and interference).
- **Pilots:** the first two seeds. Go if both show at least 3 dB of CMR at synchrony; if only one does, run a third. Report the pilots separately.
  - One 32-trial track gives a threshold to about ±1.5 dB (sd), so CMR from one session is uncertain by about ±2 dB. P00's own two runs gave 10.2 and 2.2 dB at synchrony. Read the 3-dB rule with that in mind.
  - No track of a pilot may be at ceiling. If one is, raise the level range in a new preset before recording.
- **Thresholds above the range:** a fitted threshold above 85 dB is entered as 85 dB (see above). Run the primary test twice, with these values and without the listeners who have one in the four tracks of the primary outcome, and report both.
- **Exclusions:** an incomplete session, fewer than 6 of 8 practice trials correct (the session stops itself), or audio dropouts in valid trials. Never exclude on CMR measured in the same tracks. P00 is reported separately, and so are the experimenter's other sessions (DEMO, S106 and, in Exp 2, S133).
- **Data-quality rule (added 2026-12-02; applies to every listener, past and future).** It never looks at CMR. A complete session is left out of the primary test if any of these holds:
  1. **Observed non-compliance.** The experimenter saw the listener not doing the task during the main part (for example on a phone, or asleep), written in the session's `experimenter_note.txt` the same day. An uncertain observation ("not sure") is a flag, not an exclusion.
  2. **A lapse in attention.** In any quarter of the main trials (88 trials in a row), fewer than 55% are correct. In 20,000 simulated attentive listeners (11 interleaved 2-down 1-up tracks as in the preset, psychometric slopes 4-10 dB, 2% lapses), the lowest quarter fell below 0.557 in 0.1% of sessions; the median was 0.67. A lowest quarter below 0.61 (the 5th percentile) is a flag.
  3. **The primary outcome is censored.** Any of its four tracks (`co_sync_0`, `rand_sync_0`, `co_frozen_40`, `rand_frozen_40`) is at ceiling.
  4. **Trials skipped by pausing (added 2026-12-10).** More than 10% as many main trials were stopped by a pause and replaced (reason `pause`) as valid main trials were completed. A replaced trial is a new trial, so pausing throws away a trial already heard and the track no longer estimates the threshold.
  - Excluded listeners are reported with their data, and the primary test is also reported with them included.
  - **Disclosure:** written after S102-S110 had been recorded and analysed, prompted by S110. The 0.55 limit comes from the simulation, not from these listeners.
  - **Applied on 2026-12-02:** S110 is excluded (rules 1, 2 and 3). Flags: S108 (lowest quarter 0.59), S107 (uncertain observation of sleep). S103, S105 and S109 meet every rule.
  - **Rule 4, disclosure and application (2026-12-10):** written after the data of S102-S134 had been recorded and analysed, prompted by S130 (Exp 2); rules 1-3 do not exclude S130. It applies to both experiments and to every listener. Checked on every complete session: S130 (49 of 448, 10.9%) and S110 (40 of 352, 11.4%; already excluded) are over the limit; the next is S118 (20 of 416, 4.8%). **S130 is excluded.** S130's fitted slope (12.3 dB) is also the widest of all listeners, but the slope is not part of the rule. The Exp 2 tests are also reported with S130 included. Since 2026-12-09 a pause waits for the answer, so later listeners can hardly reach this limit.
  - **Practice gate, applied on 2026-12-11:** S139 (Exp 2) failed all three practice rounds (3, 3 and 5 of 8; 6 needed) and the experimenter started the main part anyway. **S139 is excluded** from the main set under the practice rule of 2026-11-30 (exp1c, above), written before the session. The exclusion was confirmed after S139's results had been seen. Exp 2 is also reported with S139 included.
- **Attention alerts (from 2026-12-02, after S110; on in `tcmr run` unless `--no-attention`).** In the main part, the task pauses and shows "Please stay focused. Please give the listening task your full attention. Press Space to continue." It never says what prompted it. Space works after 1.5 s.
  - **No answer within 5 s** of the end of the third sound: the trial stops (logged as aborted, reason `attention`) and is played again after Space, as after a pause. Attentive listeners answered slower than 5 s 0-5 times a session (S103 0, S105 5, S107 3, S109 3); S108 did 54 times and S110 26 times.
  - **At most 6 right in 20 main trials in a row:** a pause with the same text (the trials stand). In simulated attentive sessions (as for rule 2 above) 1.7% see one; 60 trials of random answers are caught 96% of the time, after a median of 19 trials. None of the listeners so far would have triggered it.
  - **A wrong answer on an easy trial** (`tcmr_exp1d` only, see above): the same pause, trigger `easy`.
  - Neither alert changes a sound, a level or the trial plan, so `tcmr_exp1c` keeps its hash (88f99b787a2fba3e) and its seeds. `session.json` records the settings (`attention`), `events.jsonl` each alert (`attention_alert`, with its trigger), and `analyze` counts them. Sessions before S111 ran without alerts.
- **Pauses wait for the answer once a sound has started (from 2026-12-09, after S130; in the app, every preset).** P or Space before the first sound of a trial pauses at once, and the trial is drawn anew (nothing was heard). Once a sound has started (during the sounds, in the answer window, or during the feedback), the pause is held: the prompt reads "Answer first (1, 2 or 3). The pause comes right after.", and the pause screen comes as soon as the trial is answered. The instructions now add "during a trial, the pause comes right after your answer".
  - **Why:** until now a pause stopped the trial in any state and it was replaced by a new one at the same level. The tone moved to a new random interval in the new trial (the same interval in 72 of 195 replays across all sessions, chance 1 in 3), so a pause gave no second listen; but it let a listener throw away a trial they had heard and found hard, which raises the accuracy the track sees and lowers the threshold. S130 (Exp 2) paused 49 times, starting 20 s after the one no-answer alert, about half after the last sound and the rest during the later sounds; the pauses fell unevenly on the conditions (14 on `co_S_0`, 1 on `rand_S_0`), and refitting without the replaced trials moves S130's thresholds by up to 3 dB. Other listeners paused 0-20 times (S110: 40).
  - **Unchanged:** Esc (the experimenter) still stops a trial at once, and so does the 5-s no-answer alert (an alert screen, which listeners do not seek out); examples still stop at once. No sound, level or trial plan changes, so every preset keeps its hash and its checked seeds. `events.jsonl` logs each held pause (`pause_deferred`, with the state it was asked for in) and each pause screen (`overlay`, why `pause`); `analyze` reports both (`pauses`: shown, after_answer). Before this change a pause in a trial shows up only as an aborted row (reason `pause`).
- **Eligibility is measured, not declared.** The only eligibility criterion is the hearing screen (`audiometry/README.md`); the only performance gate is the practice block above. There is no exclusion on any diagnosis, condition or demographic characteristic, self-reported or documented. In particular, a self-reported neurodevelopmental or auditory-processing condition (ASD, ADHD, APD, dyslexia) is **never** grounds for exclusion. Two reasons: the measure is a level difference at the ear through one fixed chain, which the audiometric screen already bounds; and no principled line separates such a condition from musicianship, bilingualism or anxiety, each of which has its own auditory-attention literature and none of which is screened here.
- **Self-reported conditions are recorded and reported.** Every listener is asked the same intake question, in the same words, before the screen, with "prefer not to say" available; nothing is recorded from an unsolicited disclosure that is not asked of everyone. The answers are stored with the consent records, not in `data/`, and are reported as participant characteristics. Where a listener's self-report is relevant to a primary outcome, run the primary test twice, with and without them, and report both — as for a threshold above the range. Fix this before seeing any listener's d' or CMR.

## Experiment 2: which precursors decide the grouping? (`tcmr_exp2`, plan B+, 2026-12-08)

Preset `tcmr_exp2` (hash `ac04bfdf8271fc60`). In Exp 1, shearing all five precursors at the 20-ms step raised the comodulated threshold by about 3.2 dB, and the release seen at sync (about +3.5 dB) was nearly gone. Exp 2 asks which precursors decide: a build-up over all of them, the latest one, a reset by any change, or the rhythm of the final burst against the precursors' beat. Background: `literature/tcmr_exp2_options_2026-12-03.md` (Plan B) and the sketch `literature/tcmr_exp2_bplus_2026-12-07.png`.

- **Stimuli:** exp1f's, unchanged: five 20-Hz bands, 50-ms bursts every 200 ms at their natural level, the 80-ms lead, a synchronous final burst carrying the 1-kHz tone, 3 intervals, 2-down 1-up, 32 trials per track. Training, practice, the 6-of-8 gate, re-runs and the override are exp1f's too. No easy trials; attention alerts stay on.
- **Precursor sequences (new, `config.py`):** one letter per precursor. S plays the bands in sync. A shears them at the 20-ms step by the interval's shuffled order: the staircase from −40 to +40 ms with the tone band at 0, as in Exp 1's `frozen`.
  - Every A of an interval takes the same order, and the three intervals of a trial take three different ones. Over a track each of the 24 orders comes once in every 8 trials.
  - SSSSS and AAAAA are Exp 1's `sync` and `frozen` sounds, sample for sample (same seed and orders).

| block | condition | tracks | what it asks |
|---|---|---|---|
| main: 5 precursors, interleaved | co SSSSS | 2 | Exp 1 sync: release kept |
| | co AAAAA (20 ms) | 2 | Exp 1 at 20 ms: release lost |
| | co SSSSA | 2 | does the latest precursor decide? |
| | co AAAAS | 2 | can one synchronous precursor at the end restore grouping? |
| | rand SSSSS | 1 | the block's random reference |
| last: 1 precursor | co S | 2 | one synchronous precursor |
| | co A | 2 | one sheared precursor: there is no beat to break, so rhythm cannot explain a loss |
| | rand S | 1 | the block's random reference: is there release after one precursor at all? |

- **Predictions:**
  - build-up: SSSSA kept, AAAAS lost, A partly lost;
  - latest burst decides: SSSSA lost, AAAAS kept, A lost;
  - reset by any change: SSSSA kept, AAAAS kept, A lost;
  - rhythm: SSSSA and AAAAS either way, A kept;
  - asynchrony destroys and the loss sticks (added 2026-12-08: "asynchronous context destroys masking release"): SSSSA lost, AAAAS lost, A lost. It is the only account in which a single A anywhere, even followed by a synchronous precursor, removes the release.
- **Why a final block (`short_last`):** interleaving short trials among long ones produced an artifact in exp1e (checked 2026-12-08):
  - On interleaved P0 trials, listeners answered "interval 1" 44.5% of the time, against 33.6% on the other trials (z = 3.4; 3 of 4 listeners). Accuracy was 87% with the tone in interval 1 and 66% with it in interval 3.
  - With P0 blocked last (exp1f), the bias was gone (37.5% vs 36.4%, z = 0.25; 2 listeners).
  - rand_sync moved only in exp1e: 68.2 dB in exp1c, 68.4 in exp1d (easy trials and alerts, no P0), 64.3 in exp1e, 66.5 in exp1f.
  - So sequences of different lengths are not mixed. Blocking puts the one-precursor block later in the session, but each CMR and each shear cost is a difference within one block, so practice cancels. Only a raw comparison across blocks (`co_vs_full_S_0`) carries the time confound; if it becomes central, counterbalance the block order across listeners rather than interleave. The listener sees a "Last part" screen before the one-precursor block.
- **Why rand S (one track more than the 13 sketched on 12-07):** without it, S = A could mean that one sheared precursor costs nothing, or that there is no release after one precursor at all. It adds about 2 min.
- **Breaks:** in the main block, one every 9 rounds (after 81, 162 and 243 main trials); then the "Last part" screen after 288; and one more halfway through the last block, after 368 of the 448.
- **Time:** the main part is as long as exp1f's, 42 min at a naive pace in both (47 min in all, simulated). S118 to S120 took 55, 48 and 50 min under exp1f; expect the same.
- **Analysis (`analyze`):**
  - CMR per condition against its block's random reference (rand SSSSS or rand S). In Exp 1 the random thresholds did not depend on precursor timing.
  - `shear_cost_{seq}_20`: co minus co of the all-S sequence of the same length. For AAAAA it is Exp 1's kept-vs-lost contrast; also SSSSA, AAAAS and A.
  - `switch_AAAAS_20_vs_AAAAA`: negative means one synchronous last precursor gave release back.
  - `co_vs_full_S_0` and `random_baseline_shift_S_0`: the one-precursor block against the main block.
  - The session figure shows the release in every comodulated condition, block by block.
- **Power:** a contrast between two 2-track conditions carries about 2.2 dB of measurement noise. Exp 1's 3.2-dB effect then gives dz 1.45: 6 listeners for 80% power, 8 for 90%. Plan 10 usable.
- **Older presets:** every one keeps its hash, its sounds and its session plan, including where the breaks fall (`tests/test_tcmr_exp2.py`).
- **Seeds:** 20261301 to 20261326 (2 pilots and 24 listeners). All 26 passed the check under exp2 with uncalibrated levels on 2026-12-08 (932 trials each, tallest peak 0.53 to 0.67). `run --seed next` takes them in order.

**Pilot (proposed 2026-12-08; confirm it before the first naive listener).** The first two seeds. P00 can be one of them, reported separately and never as a naive listener.
- **Go** if each pilot session:
  - ends within about 55 min;
  - has no track at ceiling and passes the practice gate;
  - shows Exp 1's effect: co AAAAA above co SSSSS (`shear_cost_AAAAA_20_db` > 0). With 2 tracks each, a true 3.2-dB effect comes out positive 93% of the time.
- If one pilot misses the last rule, run a third.
- CMR at SSSSS and at S (rand minus co) are reported as they come, with no rule on them.

```bash
python -m tcmr design  --config tcmr/configs/tcmr_exp2.json
python -m tcmr run     --config tcmr/configs/tcmr_exp2.json --code P00 --seed next --uncalibrated --volume 55
python -m tcmr analyze data/P00/tcmr_session_NN
```
