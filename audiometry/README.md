# audiometry: the rig, its level checks and the hearing screen

This is the protocol for recording listeners on one fixed playback chain. It was decided on 2026-11-17, and the jig became optional on 2026-11-19, once the ear simulator was booked for a day before the first listener.

- **Before the first listener:** an IEC 60318-1 ear simulator measures the chain (Matthew Goupell's lab, 2026-11-23). The system volume is chosen on it, and the screen presents on its offsets.
- **During the study:** the sounds play uncalibrated through that chain, which never changes. Every test day starts with the daily check: BSA Stage A, a checklist and listening checks.
- **After the last listener:** the ear simulator measures the same chain again. `report` prints the change between the two days, which is the chain's stability in the paper.
- **The jig is optional.** With one, the daily check also reads the 1-kHz level on it, so a change is caught on the day it happens. Without one, a change between the two ear-simulator days cannot be dated.

CMR, its drop and tinc's d′ are differences between levels played through the same chain, so they do not depend on the absolute level. The absolute levels are measured and reported, not set.

- **Bands:** the five bands have equal digital rms. Their levels at the ear follow the headphone's response, so the flanking bands will differ from the 1-kHz band by a few dB.
- **In the paper:**
  - Report each band's measured long-term level.
  - Report thresholds relative to the 1-kHz band; these need no calibration at all.
  - Never write "presented at 60 dB SPL".

## The rule: one chain, never changed

- **Hardware:** this laptop and one Sennheiser HD 280 Pro.
  - Write a label on the pair, for example `HD280Pro-1`.
  - The 3.5-mm plug goes straight into the headphone jack, with no adapter.
  - Plug it in before the daily check and leave it in until the last session of the day. The Mac re-detects the headphones at every plug-in, so after any re-plug the daily check is run again.
- **Playback:** every session (tcmr, tinc, the screen) runs at the rig's system volume with `--uncalibrated`. Keep this for every Exp 1 listener.
- **Software:** no macOS update and no audio, EQ or "enhancement" apps for any Exp 1 listener: turn automatic macOS updates off. If an update is ever forced, measure the check tones on the ear simulator again before the next listener (or, with a jig, `python -m audiometry levels --coupler jig --frequencies all`).
- **System settings** (yours to set once):
  - Sound effects play through the laptop's own speakers.
  - Bluetooth off.
  - Do Not Disturb on during sessions.
- **Every `levels` command names its coupler** (`--coupler ear-simulator` or `--coupler jig`), so a reading is never filed under the wrong one.

## Before the first listener: the ear-simulator day

About 50 minutes once the lab's simulator is set up. Bring the laptop and its charger, the labelled headphones, and this repo with a working `.venv`.

1. **Set up:**
   - **Meter:** check it with its calibrator, and record the serials and certificate dates of the simulator, adapter, meter and calibrator.
   - **Room:** 21 to 25 °C. Record the temperature, humidity and static pressure.
   - **Coupler and adapter:** an IEC 60318-1 ear simulator with a flat-plate adapter, the setup the HD 280 Pro reference thresholds were measured on (Smull et al. 2019, below).
   - **Force:** the paper gives none. Use the HDA 200 setup of ISO 389-8, 9–10 N: Smull et al. measured the HD 280 Pro on the fixture they used to calibrate an HDA 200, so this is the closest match to their reference thresholds. On a Larson Davis AEC201-A that is the Type 1 adapter plate with the 9–10 N weight. Write down what was applied.
2. **Choose the volume** on the simulator. Repeat with different N until the 1-kHz check tone reads about 68 dB SPL (Z) and every line the command prints ends in ✓.

   ```bash
   python -m audiometry levels --trial --coupler ear-simulator --volume N --frequencies 1000 8000 --reseats 1
   ```

   - At 67.96 dB SPL the program's nominal levels are dB SPL at 1 kHz.
   - 8 kHz is the tight one. The screen and the daily check must reach 60 dB HL, and the HD 280 Pro's reference level there is 22.8 dB SPL, so 60 dB HL needs 82.8 nominal dB minus that cup's 8-kHz offset. The nominal limit is 85 (tcmr's ceiling). If 8 kHz reads more than about 2 dB below 67.96, raise the volume until it fits: aiming the 1-kHz tone up to about 72 dB SPL is fine.
   - Step 4 checks this again, and stops with ✗ if the screen cannot fit.

3. **Fix the rig.** Running it again with the same values changes nothing; a different volume or pair needs `--new-rig`.

   ```bash
   python -m audiometry setup --headphones HD280Pro-1 --volume N
   ```

4. **The check tones,** Z weighting, refitting the cup between readings: 5 seatings at 1 kHz, 3 at the others.

   ```bash
   python -m audiometry levels --coupler ear-simulator --frequencies 1000 --meter "<simulator, adapter, meter, calibrator, serials>"
   ```

   ```bash
   python -m audiometry levels --coupler ear-simulator --frequencies 250 420.45 500 2000 4000 8000 --reseats 3 --meter "<same>"
   ```

5. **Linearity** (BSA Stage B, check 17): 1 kHz, one cup, one seating, at 85, 75, 65, 55, 45, 35 and 25 nominal.

   ```bash
   python -m audiometry levels --coupler ear-simulator --frequencies 1000 --cups left --reseats 1 --nominal 85
   ```

   This command measures only 85 nominal. Repeat it with `--nominal 75`, `65`, `55`, `45`, `35` and `25`, keeping system volume fixed. Ask the lab to identify readings limited by the measurement noise floor; do not enter those as valid tone levels.

6. **Harmonic distortion** (Stage B, check 18): read the lab's analyser while the 85-nominal tone of step 5 plays. The bands are an octave apart, so second-order products of the flanking bands land exactly on 1 kHz (2 × 500, 2000 − 1000). Show they are at least 40 dB down.
7. **The real noise bands.** Read the meter's Leq over at least 30 s for each band, and for the sum of the five:

   ```bash
   python -m audiometry levels --coupler ear-simulator --signal band --frequencies 250 500 1000 2000 4000 --reseats 1
   ```

   ```bash
   python -m audiometry levels --coupler ear-simulator --signal bands-sum --reseats 1
   ```

8. **The calibrator check again.**

Back in the booth, measure its noise. BSA 2018 4.2 sets 35 dB(A). The SL-100 reads only broadband, down to 30 dB, so report "<30 dB(A)" if it reads below its range.

```bash
python -m audiometry ambient
```

### With a jig (optional)

- **Build it:** a rigid block 145 mm wide (the ISO 389-8 cup separation), with the meter's microphone flush in one face (foam ball removed, the gap sealed with putty). The headphones clamp the block with their own headband. Mark the slider position, and each cup's outline and rotation on the block.
- **Its baseline** is its first usable records. Make them after `setup`, before the first listener, and on the ear-simulator day if you can, so the two are tied:

  ```bash
  python -m audiometry levels --coupler jig --frequencies all
  ```

- From then on the daily check reads it at 1 kHz in both cups: up to 0.5 dB from the baseline is fine, 0.5–1 dB a warning, over 1 dB a fail. Once a week, read it at every frequency as well (the command above).
- **A calibrator for the SL-100** (94 dB at 1 kHz, IEC 60942) is then strongly recommended. The SL-100's manual gives it "Class 3" (±2%), and without a calibrator a drift of the meter cannot be told apart from a drift of the chain. The daily check logs its reading. Never touch the SL-100's trim pot.

## Every session day

Before the first listener, run the daily check:

```bash
python -m audiometry daily
```

- **Stage A checks** (BSA 2018 11.1): a checklist, including that this is the labelled pair, the cable, the key and the room.
- **Logged values:** the temperature and the humidity (and, with a jig, the calibrator reading).
- **With a jig:** its 1-kHz level in both cups against the baseline (above).
- **Listening checks you do yourself:**
  - the screen frequencies at 15 dB HL (just audible, no hum or hiss);
  - the same at 60 dB HL (clean);
  - a 1-kHz tone while you move the cable (no crackle).

If the check fails, no listeners that day: the screen will not start unless the last daily check that day passed. A failure that cannot be undone starts a new chain, and that chain needs its own ear-simulator measurement. Readings from failed checks are logged as failed and never become a baseline.

For each listener:

1. **Consent.** It must cover the screen, and, for the primary inclusion rule below, permission to contact them later for a hearing test on a calibrated audiometer.
2. **The screen.** It first asks the BSA 5.1 questions: loud noise in the last 24 hours, tinnitus, a cold or ear pain, the ear examination (or "not done"), and clearing glasses and hair from under the cups. `--better-ear` is the listener's own account (`same` starts with the right ear).
   - **By default it is a fixed-level screen** at 20 dB HL. It takes about 3 minutes; see "The fixed-level screen" below.
   - **`--full-thresholds`** runs the BSA threshold search instead, about 10–15 minutes.

   ```bash
   python -m audiometry screen --code S01 --better-ear right
   ```

3. **The tasks**, at the rig's volume:

   ```bash
   python -m tcmr run --config tcmr/configs/tcmr_exp1.json --code S01 --seed next --uncalibrated --volume N
   ```

Use new codes (`S01`, `S02`, ...): `DEMO`, `L01`, `P00`, `P01`, `PILOT01` and `PILOT03` already exist in `data/`, and the screen asks before adding to an existing folder.

Once a week, screen yourself as `SELF` (BSA check 12, "an audiogram on a known subject"). `report` flags any change of 10 dB or more.

## After the last listener

1. Measure the chain on the ear simulator again: steps 1, 4 and 7 of the ear-simulator day, with the rig as it is (no `--trial`, no `setup`).
2. The conversion:

   ```bash
   python -m audiometry report --csv data/rig/screens.csv
   ```

`report` prints each cup and frequency's change between the first and the latest ear-simulator day, and flags any above 1 dB. It scores with the latest offsets.

How the conversion works, for each cup and frequency:

- offset = the ear simulator's unweighted reading of the check tone − 67.96
- level in dB SPL = nominal level + offset
- hearing level = nominal level + offset − RETSPL

`report` prints:
- tcmr thresholds relative to the 1-kHz band (the primary measure);
- tcmr thresholds in dB SPL per cup, and their mean;
- the band levels;
- the linearity and the measured noise-band levels against the tone offsets;
- the start-to-end change of the ear-simulator offsets (and the jig's drift, if a jig was used);
- every screen re-scored.

Each screen and each tcmr session is scored with the chain (pair and volume) it was recorded on, never with a later one, so a new chain after `setup --new-rig` needs its own ear-simulator measurement.

Suggested wording for the paper:

> Bands had equal digital rms. On an IEC 60318-1 ear simulator (adapter, force), their long-term levels were a to e dB SPL (cups within x dB). Thresholds are given relative to the 1-kHz band. The output, measured on the ear simulator before and after data collection, changed by at most y dB.

## Reference thresholds for the HD 280 Pro

Smull, Madsen and Margolis (2019, Ear Hear 40:177-183, doi 10.1097/AUD.0000000000000585), Table 2, entered in `standards.RETSPL_HD280PRO` on 2026-11-19. The screen presents on these values and `report` scores with them. The paper itself stays out of the repo (`documents/papers/`, ignored by git).

| kHz | 0.125 | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HD 280 Pro (dB SPL) | 37.2 | 13.5 | 6.8 | 1.8 | 1.4 | 3.7 | 1.9 | −3.9 | 2.2 | 13.9 | 22.8 |
| HDA 200, ISO 389-8 | 30.5 | 18.0 | 11.0 | 6.0 | 5.5 | 5.5 | 4.5 | 2.5 | 9.5 | 17.0 | 17.5 |

- **Coupler:** an IEC 60318(-1) ear simulator with a flat-plate adapter. Measure ours on the same setup.
- **Force:** not stated in the paper.
- **How they were found:** automated (AMTAS) thresholds of 9 normal-hearing adults on two HD 280 Pro headsets, against an HDA 200 calibrated to ISO 389-8.
- **Compared with the HDA 200 values:**
  - 4.2 to 7.3 dB lower from 0.25 to 4 kHz;
  - 5.3 dB higher at 8 kHz.
  - So the HDA 200 scale, used before 2026-11-19, would have been too lenient at 0.25–4 kHz and too strict at 8 kHz.
- **Booth noise:** the HD 280 Pro shuts out much less noise at low frequencies than the HDA 200 (about 0 dB at 250 Hz in the paper's Fig. 3). So the booth's low-frequency noise reaches the ear almost unchanged, and 250 Hz is the screen frequency most exposed to it.

## The fixed-level screen (the default since 2026-11-30)

Pass or fail at one level. It measures no thresholds.

| Item | Value | Source |
|---|---|---|
| Level | 20 dB HL at 0.25, 0.5, 1, 2, 4 and 8 kHz, both ears | The usual research criterion; ASHA (1997) screens adults at 25 dB HL |
| Order | Better ear first; 1, 2, 4, 8, 0.5, 0.25 kHz; then the other ear | BSA 2018 6.4 (without the 1-kHz retest, which compares thresholds) |
| Familiarisation | First tone at 1 kHz, 40 dB HL, up 10 dB after a miss; press and release must match the tone | BSA 6.6 |
| Levels | Ascending 18, 20 dB HL at each frequency; stops at the first level passed. A clear listener passes 18 on its first two tones | Ours: the tones are set on the ear-simulator scale since 2026-12-02, and 18 keeps a 2-dB margin for reseating and the simulator's tolerance. Screens up to S109 (2026-11-30 to 12-02) used 15, 17.5, 20 dB HL, for the provisional scale; each `screen.json` records its levels (`plan.screen_levels_db_hl`) |
| Pass at a level | 2 responses in up to 3 tones | Ours, after BSA 6.7's minimum of two responses |
| A miss at 20 dB HL | Re-instruct and test that frequency once more at 20 dB HL; a second miss is a fail | ASHA (1997) |
| After the second miss | The same retest goes on up to 22, then 25 dB HL (same 2-in-3 rule), only to record the level heard: the terminal prints `NO PASS (heard at 22)` or `NO PASS (not heard at 25)` | Ours (2026-12-02), so a near miss has a measured level for an inclusion rule. Screens before this stop at 20 |
| Verdict | Pass only if every frequency passes in both ears | ASHA (1997) |
| Tones, intervals, catch trials, false responses, volume, logging | As in the threshold screen below | |

- **Length:** a clear listener hears 25 tones, about 3 minutes. A near miss adds up to 9 tones at that frequency (retest at 20, then 22 and 25).
- **Reporting levels:** `report` prints, for each ear and frequency, the lowest level passed as it was actually presented on the chain's ear-simulator scale.
  - **pass:** every one of those levels is at or below 20 dB HL.
  - **passed_above_criterion:** the listener passed, but some lowest-passed level turned out above 20 dB HL.
- **Suggested wording:** "All listeners passed a pure-tone screening at 20 dB HL at octave frequencies from 250 to 8000 Hz in both ears, presented through the experimental headphones (calibrated on an IEC 60318-1 ear simulator; reference thresholds from Smull et al., 2019)."

## The threshold screen (`--full-thresholds`)

| Item | Value | Source |
|---|---|---|
| Before the test | Questions on loud noise (24 h), tinnitus, cold, ear examination; cups cleared | BSA 2018 5.1 |
| Instructions | Read aloud; press and hold while the tone is heard, release when it stops; ignore tinnitus; each ear separately; then ask whether it is clear | BSA 6.1, ASHA 2005 |
| Order | Better ear first; 1, 2, 4, 8, 0.5, 0.25 kHz; then 1 kHz again in the first ear | BSA 6.4 |
| Familiarisation | 1 kHz at 40 dB HL; if missed, up in 10-dB steps; press and release must match the tone's onset and offset; twice wrong: re-instruct | BSA 6.6 |
| Search | Down 10 dB after a response, up 5 dB after a miss | BSA 6.7, ASHA 2005 |
| Threshold | Lowest level with responses on at least half of its ascending presentations, at least two responses (2 of 2, 3 or 4) | BSA 6.7. ASHA's minimum is 2 of 3; ISO 8253-1:1989 asks 3 of up to 5 ascents (2 of 3 in its shortened method) |
| Next frequency | Starts 30 dB above the adjacent threshold | BSA 6.7 |
| 1-kHz retest | Within 5 dB: keep the lower. More: re-instruct and repeat that ear once, compare the passes, and if it still differs keep the lower and flag it. Retest the second ear only after such a variation | BSA 6.4, ASHA 2005 |
| Tones | Continuous pure tones of 1 to 2 s, always played in full; not pulsed (BSA 6.8 advises against pulsed tones) | BSA 6.5, 6.8; ASHA |
| Intervals | Random, from the longer of the tones before and after to 3.5 s, and at least 1 s after the key is released | BSA 6.5, ASHA; the 1 s is ours |
| Ramps | 50-ms raised cosine; −20 to −1 dB in 29 ms, no overshoot | Ours (see below) |
| Range | −10 to 60 dB HL (presentation scale) | Ours |
| Response window | A press from 150 ms after onset to 1 s after offset | Ours; comparable to published automated audiometry |
| Anticipations | A press before the tone starts aborts the tone; a press in its first 150 ms voids it; either counts as a false response, and the next tone waits 2 s | Ours |
| Catch trials | Silent presentations (15%, never two in a row) | Ours, as in automated audiometry (e.g. AMTAS) |
| False responses | 3 since the last instructions: re-instruct. 2 or more within one threshold: re-instruct and repeat that frequency once. 2 or more again: that threshold is "unreliable" | Ours; ASHA 2005 on re-instruction |
| Criterion | ≤ 20 dB HL at every octave from 0.25 to 8 kHz in both ears; no response at 60 dB HL is a fail; an unreliable threshold makes the screen incomplete | Ours (the usual research criterion) |

- **Ear-change cues:** the window never changes while a tone plays.
- **Volume:** the system volume is read twice a second, and a tone is scored only after a reading taken after it ended. A changed volume pauses the screen and voids the tone.
- **Held key:** a key held for 10 s with no tone pauses the screen.
- **Saved files:** every tone and catch trial (with the presses and releases during it), every false response (with its press time), void, pause and re-instruction goes to `data/<code>/screen_NN/events.jsonl`. `screen.json` holds the thresholds as provisional hearing levels and as nominal levels, with each frequency's false responses, and which offsets it presented on (`offsets_source`: the ear simulator's latest, or else the jig baseline's).

### Who is included (decided before any data; the PI may change this before the first listener)

1. **Primary:** a calibrated audiometer screen at 20 dB HL, 0.25 to 8 kHz, at a recontact.
2. **Listeners who cannot return:** they are included only if their rig screen, re-scored with the ear-simulator offsets and the HD 280 Pro reference values, passes. The main results are then reported both with and without them.
3. **Never on CMR.**
4. **Agreement:** once 10 listeners have both screens, report how the rig screen agrees with the audiometer.

On the day, run every listener who reports normal hearing. If someone's thresholds are clearly worse than everyone else's, tell them it is not a diagnosis and suggest a clinic.

## What is not standard, said plainly

- **Scope.** BSA 2018 excludes screening and self-recording audiometry (3.2), and ASHA 2005 covers manual audiometry. This is an automated screen that follows their manual procedure. The automatic scoring, catch trials and false-response rules stand in for the tester's judgement.
- **Reference thresholds:** the HD 280 Pro's come from one study of 9 listeners (Smull et al. 2019), not from a standard.
- **Ear examination:** BSA 5.1 asks for an ear examination before testing. If no one qualified can do it, the screen records "not done".
- **Response key:** BSA 6.2 asks for an inaudible response. The space bar makes a faint click, which the closed cups attenuate.
- **Releases** are logged but are used only in the familiarisation check, not to score thresholds.
- **The jig,** if one is used, is not a standard coupler. Its readings are only a stability check, and a provisional scale if the ear simulator has not measured yet.
- **The SL-100** is a class 3 meter by its own manual. It is used only for the broadband booth noise and, with a jig, the jig readings, never for reported levels.
- **Without a jig,** the chain's stability is known only at the two ear-simulator days, with listening checks in between; the software also logs the system volume twice a second and a hash of every sound played.
- **Tone switching.** IEC 60645-1 clause 8.6.3 (rise and fall times) could not be read. The ramps are measured instead (29 ms, in `tests/test_audiometry.py`); secondary sources give 20 to 50 ms.
- **No masking.**
  - **Why it isn't needed:** BSA 8.1 gives 40 to 80 dB interaural attenuation for circumaural earphones (assumed here, not measured for the HD 280 Pro). A response heard through the other ear therefore needs at least 30 dB HL, so an ear above 20 dB HL cannot pass by cross-hearing.
  - **Booth noise:** thresholds at or below 0 dB HL may be limited by the booth noise. The 20-dB criterion is not affected.

## Files

- `standards.py`: every number, with its clause.
- `rig.py`: the level scale, the C-weighting correction and the logs (`data/rig/levels.jsonl`, `daily.jsonl`, `ambient.jsonl`, `rig.json`).
- `tones.py`: the tones and the tcmr-scaled noise bands.
- `procedure.py`: the BSA search and test order, with no sound or screen.
- `screen_app.py`: the booth window.
- `levels.py`: setup, levels, daily, ambient.
- `report.py`: the conversion.
- Tests: `tests/test_audiometry.py`. They never play sound or change the volume. Four of them run the screen headless: an ideal listener, a random presser, a press before the onset, and a volume change.
