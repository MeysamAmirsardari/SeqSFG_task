# Calibration visit — 23 November 2026

Meet Mary Almae Ardita at the 0119 door, LeFrak Hall; knock on arrival.

## What we need from this visit

Measure the actual output of this laptop's headphone jack and this labelled Sennheiser HD 280 Pro, at one fixed macOS volume. Record both earcups, pure-tone levels and experimental noise-band levels. Separately, arrange a dependable hearing-screening route for participants. Headphone output measurements alone do not validate the entire hearing-screening procedure.

Bring the laptop, charger, the exact study headphones, the repository and its working `.venv`. Bring the local Smull paper at `documents/papers/Smull_Madsen_Margolis_2019_EarHear_HD280Pro_RETSPL.pdf`. If available, bring the SL-100 and any existing repeatable jig for advice about daily checks; these are not substitutes for the lab's ear simulator.

## Opening explanation for Mary

“Thank you for helping. I need to measure this HD 280 Pro directly from this laptop, using the same audio path we will use for the study. The script plays one earcup at a time and saves the readings we enter. Could we check the measurement setup, choose a fixed output volume, and measure the tones and noise bands? I would also appreciate your advice on arranging calibrated hearing screening for participants.”

## Before playback

- Ask which ear simulator, adapter, microphone and analyser are available. The code's hearing-level reference is based on HD 280 Pro measurements using an IEC 60318-1 simulator with a flat-plate adapter. If the lab has a different fixture, document it and ask Mary how the measurements can be used; do not assume its SPL readings are interchangeable with those references.
- Ask Mary to verify the microphone/analyser calibration and appropriate unweighted/Z sound-pressure readout. Record model names, serial numbers, calibration dates, seating/adapter details and applied headband force if available. Photograph the fixture with permission.
- Use the laptop headphone jack and the exact study headphones, not the lab's DAC or another headset. Disable audio processing/EQ and interruptions; retain the same channel balance and playback configuration throughout the study.
- Put the headphones on the measurement fixture before playback. The high-level linearity signals are fixture measurements, not listening checks.
- The program plays for 60 seconds per signal, not indefinitely. A blank Enter restarts playback. Enter a numeric measured dB value while playback is still running. Re-seat the earcup between repeated readings. The script handles left and then right unless `--cups` narrows it.

## Commands, in order

Open Terminal:

```bash
cd /Users/eminent/Res/SeqSFG
source .venv/bin/activate
python -m audiometry levels --help
```

**1. Choose a volume with Mary.** Replace `N` with an integer macOS volume, not a dB value. Start conservatively and assess measured output. This command changes system volume and plays audio.

```bash
python -m audiometry levels --trial --coupler ear-simulator --headphones HD280Pro-1 --volume N --frequencies 1000 8000 --reseats 1
```

The code's reference tone is peak 0.05, or 67.96 nominal dB. The repository targets roughly 68 dB SPL at 1 kHz, with some extra output if needed for 8-kHz screening headroom. Confirm acceptable absolute output and measurement quality with Mary. A printed checkmark only checks software headroom; it does not certify acoustic safety, distortion, or audiometer compliance. Trial measurements are logged but excluded from calibration offsets.

**2. Lock the selected volume and headphone identity.** Label this physical pair `HD280Pro-1`.

```bash
python -m audiometry setup --headphones HD280Pro-1 --volume N
```

There was no saved rig when this guide was prepared. If one exists on arrival and the program refuses a change, inspect it before using `--new-rig`. Do not change the volume after the final measurements; a change requires measuring the final chain again.

**3. Measure pure tones in both cups.** Replace the meter-description placeholder with actual equipment information; do not leave it as a placeholder in the saved record.

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 1000 --reseats 5 --meter "ACTUAL EQUIPMENT AND SERIALS" --operator "Meysam"
python -m audiometry levels --coupler ear-simulator --frequencies 250 420.45 500 2000 4000 8000 --reseats 3 --meter "ACTUAL EQUIPMENT AND SERIALS" --operator "Meysam"
```

This is 46 individual readings (10 at 1 kHz plus 36 elsewhere), before extra reseats. Use **420.45**, not 420: the report expects the exact rounded frequency key. The program prompts for temperature and humidity; use `--note` for pressure, seating details or other observations. At the end, ensure the full-frequency range checks do not fail.

**4. Measure the experimental band scale.** Read unweighted equivalent continuous level (Leq), preferably over at least 30 seconds of active playback, with Mary's analyser settings. These are continuous 20-Hz-wide reference bands matching the experiment's digital band scale, not complete task trials. Their measurements do not directly describe the peak or whole-trial Leq of every burst sequence.

```bash
python -m audiometry levels --coupler ear-simulator --signal band --frequencies 250 500 1000 2000 4000 --reseats 1 --meter "ACTUAL EQUIPMENT AND SERIALS"
python -m audiometry levels --coupler ear-simulator --signal bands-sum --reseats 1 --meter "ACTUAL EQUIPMENT AND SERIALS"
```

These add 12 readings across both cups. Record measured levels; do not equalize the bands on the spot. The current experiment preserves equal digital band RMS and reports the acoustic differences.

**5. Check level linearity, and distortion if the lab can measure it.** The existing command does not automatically step through levels. Run once for each `LEVEL`: 85, 75, 65, 55, 45, 35 and 25, subject to Mary's judgement and the measurement system's noise floor.

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 1000 --cups left --reseats 1 --nominal LEVEL --meter "ACTUAL EQUIPMENT AND SERIALS"
```

Keep macOS volume fixed: `--nominal` changes the digital signal level. If a low level cannot be measured reliably, record that limitation separately rather than typing a noise-floor reading as a valid tone measurement. The input parser accepts only readings between 20 and 130 dB.

Ask Mary whether spectral measurements can check distortion at the upper intended levels and relevant frequencies. Save analyser exports or screenshots with stimulus, cup, volume, units and settings. The script does not itself measure or score distortion. A single 1-kHz tone is not a complete test of intermodulation from the multi-band stimuli.

**6. Verify and save before leaving.** Ask for the final calibration check of the lab measurement system.

```bash
python -m audiometry report
```

Check that the report contains BOTH cups at 250, 420.45, 500, 1000, 2000, 4000 and 8000 Hz, plus measured bands and their sum. If it says the ear simulator was not measured, investigate missing frequencies or a headphone/volume identity mismatch before leaving. “Measured on one day only” is expected at this first visit.

Keep a backup of the whole `data/rig/` folder, especially `rig.json` and `levels.jsonl`, plus Mary's measurement exports and equipment notes. Do not delete trial records; the program distinguishes them.

## Hearing screening: leave with a concrete arrangement

Ask whether the lab can offer participant screening on its calibrated audiometer, who can administer it, how to schedule it, and whether there is a cost. Explain the intended research criterion: thresholds no greater than 20 dB HL at 250, 500, 1000, 2000, 4000 and 8000 Hz in each ear. Ask whether their service and your protocol cover this.

Show Mary the software screen and the Smull reference table. Ask about the suitability of the exact headphone/fixture pairing and the study booth's noise, especially at low frequencies. The HD 280 Pro reference values are research-derived; the custom automated screen is not automatically a clinically validated audiometer. A comparison between the software and the lab audiometer on a willing test listener can identify gross discrepancies, but one matching audiogram is not full validation.

The current README proposes later audiometer confirmation as the primary inclusion route. If screening can instead be arranged before participation, agree on that workflow with the PI rather than silently changing inclusion rules. Record the plan, contact person, timing and any cost.

## After returning to the study booth

The calibration visit does not measure the noise in your own booth. Assess that environment separately with appropriate help; a single broadband dBA measurement does not establish compliance at every audiometric frequency.

The project still uses `--uncalibrated` for task playback: this selects its fixed digital scale, not the absence of measured acoustic output. Use the newly measured offsets to report physical levels and to set the screen's scale. Do not substitute `tcmr calibrate`, which follows a different calibration path.

```bash
python -m audiometry ambient
python -m audiometry daily
```

Only after the agreed screening workflow and routine checks are ready, use the normal participant commands. Keep the exact laptop, headphones and fixed volume. Arrange a repeat ear-simulator measurement after data collection.

## Time priorities

Allow roughly an hour or more depending on fixture setup and reseating; the repository's 50-minute estimate is not guaranteed. If time is short: prioritize the final fixed chain's two-cup tone measurements, real band levels, saved metadata, and a concrete hearing-screening arrangement. Ask Mary to identify any essential measurement checks that need a separate follow-up rather than silently omitting them.
