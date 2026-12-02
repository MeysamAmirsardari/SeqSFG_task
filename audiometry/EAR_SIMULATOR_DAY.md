# Ear-simulator day: bench sheet (Wed 2026-12-02)

**Goal:** measure the chain every listener has already heard, so their levels can be reported in dB SPL and the screens re-scored. You are **not** choosing a volume.

**The chain, fixed since 2026-11-29 22:56; S102–S107 recorded on it:**
- MacBook Pro (Mac17,9), macOS 27.2.1 (26B131);
- the built-in jack, with no adapter;
- Sennheiser HD 280 Pro **HD280Pro-1**;
- system volume **55**.

**Never at the lab:**
- `setup`, `--trial`, or changing the volume;
- `--coupler jig`;
- any macOS update.

Every command sets the volume to 55 itself and refuses to measure if it reads anything else.

## Before leaving

- [ ] Laptop, **charger**, the headphones, this sheet, a pen.
- [ ] macOS still 27.2.1. If an update prompt appears, decline it.
- [ ] Bluetooth off, sound effects on the MacBook Pro Speakers, every other app quit.

## 0. At the lab: set up and record (10 min)

```bash
cd /Users/eminent/Res/SeqSFG && source .venv/bin/activate
```

Plug the headphones in, then save the system as it is today:

```bash
python -I data/rig/system_2026-11-29/capture_system.py --out data/rig/system_2026-12-02
```

| Item | Value |
|---|---|
| Ear simulator (model / serial / calibration date) | |
| Ear simulator: Larson Davis **AEC201-A** (IEC 60318-1), serial | |
| Adapter: the AEC201-A's **Type 1 adapter plate** (flat plate, as for the HDA 200) | |
| Microphone: the **377C13** that comes with it (prepolarised: polarisation **0 V**), serial | |
| Larson Davis meter (model / serial / calibration date) | |
| Calibrator (model / serial), reading before | |
| **Weight: the 9–10 N one** (as for the HDA 200; not the 4–5 N one). Write down which | |
| Temperature (°C) / humidity (%) / pressure | |
| People present | |

**Larson Davis meter settings** (menu names differ between models: ask the lab):
- Frequency weighting **Z** (flat) where the floor allows. On 2026-12-02 the sealed cup picked up low-frequency rumble (LCS 57–70 dB against LAS 23 dB), so the readings were taken on **A**, with `--weighting A` on every `levels` command except `bands-sum` (refused on A); the program converts A exactly at each tone's frequency. If the meter only has C, use `--weighting C`.
- Time weighting **Slow**.
- **No microphone correction** (no free-field, random-incidence or windscreen correction): the 377C13 in a coupler reads pressure.
- Polarisation **0 V** for the 377C13. Normal gain or range.
- Calibrate the 377C13 with the calibrator before you start, and check it again at the end.
- How to read:
  - **Tones:** type the slow reading (LZS, or LAS on A) once it settles, to one decimal.
  - **Noise bands:** Reset, then Run; after 30 s or more type the Leq (LZeq, or LAeq on A); then Stop.
  - **Third-octave view (if it has one):** it also gives the distortion in step 4.

**On the AEC201-A:** the HD 280 Pro is **circumaural**. Use the Type 1 plate and the 9–10 N weight, the HDA 200 setup in Larson Davis's table. The "HDA280" row of that table (4–5 N, no plate) is a different, supra-aural earphone. Centre the cup on the plate, with the whole cushion on it.

```bash
export METER="AEC201-A sn ___, Type 1 plate, 10 N weight; 377C13 sn ___; LD ___ sn ___ cal ___; calibrator ___ sn ___"
```

## 1. Check tones, both cups (20–25 min) — essential

Each tone plays for 60 s; press Enter to replay. Refit the cup between readings, then type what the meter shows.

5 fits at 1 kHz:

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 1000 --meter "$METER"
```

3 fits at the other six frequencies. The 420 Hz is tinc's tone, and typing 420 is fine.

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 250 420 500 2000 4000 8000 --reseats 3 --meter "$METER"
```

At the end it should print **"✓ the 20-dB-HL screen fits at every frequency in both cups"**.
- A note about 60 dB HL not fitting somewhere (likely 8 kHz) only means the daily high check plays there as loud as it can. Change nothing.
- If it says the screen **cannot be played**, check the seating and readings before anything else.

## 2. Noise bands (10 min)

Read the meter's **Leq over at least 30 s**. One fit per cup:

```bash
python -m audiometry levels --coupler ear-simulator --signal band --frequencies 250 500 1000 2000 4000 --reseats 1 --meter "$METER"
```

```bash
python -m audiometry levels --coupler ear-simulator --signal bands-sum --reseats 1 --meter "$METER"
```

## 3. Linearity, left cup, one fit (5 min)

Leave the cup seated. Run this with each `--nominal` of 85, 75, 65, 55, 45, 35, 25:

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 1000 --cups left --reseats 1 --nominal 85 --meter "$METER"
```

If the lab says a low reading is limited by the noise floor, write it down and skip it.

## 4. Distortion (5 min, the lab's analyser)

While the **85**-nominal tone of step 3 plays, read the levels at 2 and 3 kHz (on the Larson Davis third-octave view: the 2 kHz and 3.15 kHz bands against the 1 kHz band).
- They should be at least 40 dB below the 1-kHz tone.
- This matters because the bands are an octave apart, so second-order products land on other bands.

2 kHz: ______ dB down   3 kHz: ______ dB down

## 5. Crosstalk (3 min)

**The cup named is the one on the simulator;** the tone plays in the other cup.

```bash
python -m audiometry levels --coupler ear-simulator --signal crosstalk --frequencies 1000 --cups right --nominal 85 --reseats 1 --meter "$METER"
```

```bash
python -m audiometry levels --coupler ear-simulator --signal crosstalk --frequencies 1000 --cups left --nominal 85 --reseats 1 --meter "$METER"
```

Also note the simulator's reading with nothing playing (the floor): ______ dB

## 6. Calibrator again, then the report

Calibrator after: ______ dB. If it moved more than about 0.3 dB from before, repeat step 1.

```bash
python -m audiometry report --csv data/rig/screens.csv
```

Check three things in the report:
- **"Ear-simulator offsets"** lists all seven frequencies.
- The screens now say **"(ear simulator, hd280pro)"**, with the levels actually presented.
- The tcmr thresholds show **dB SPL**.

## Short on time? Priorities

| Order | Step | Can it wait? |
|---|---|---|
| 1 | Check tones, both cups (step 1) | **No.** Without them nothing is in dB SPL. |
| 2 | Noise bands (step 2) | At least one cup. |
| 3 | Linearity 85, 65, 45, 25 | Yes, until the second simulator day. |
| 4 | Crosstalk, distortion | Yes, until the second simulator day. |

## Back at the booth

1. The daily check (it now uses the simulator's levels):
   ```bash
   python -m audiometry daily
   ```
2. **Re-screen S105** (right ear, 250 Hz). Answer `y` to "same person". If they pass, S105 counts. If they miss 250 Hz again, the screen goes on to 22 and 25 dB HL and records the level heard (since 2026-12-02); decide with the same rule as for S108, who was kept with one frequency missed in one ear.
   ```bash
   python -m audiometry screen --code S105 --better-ear right
   ```
3. The report again, for the record:
   ```bash
   python -m audiometry report
   ```

## Later

- After the last listener: a second simulator day with steps 0, 1, 2 and 6. `report` prints the change between the two days, which is the chain's stability in the paper.
- Until then: no macOS update, no other volume, no other headphones.

**Paper wording, once filled in:**
> Stimuli were presented through the built-in output of a MacBook Pro and Sennheiser HD 280 Pro headphones. Levels were measured on an IEC 60318-1 ear simulator with a flat-plate adapter (model, static force ___ N). The five bands had equal digital rms; their long-term levels were ___ to ___ dB SPL. Hearing was screened at 20 dB HL at octave frequencies from 250 to 8000 Hz, with reference thresholds from Smull et al. (2019).
