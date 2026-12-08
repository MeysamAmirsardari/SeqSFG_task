# Ear-simulator day — bench sheet (Goupell lab, Mon 2026-11-23 11:00)

Goal: **leave with a fixed rig.** The chain measured today is the chain all 9 listeners hear
(first listener Wed 2026-11-25). After today, any change to volume, headphones, laptop or macOS
audio needs a new simulator measurement.

Activate the venv first, and put the serials in one variable so every `--meter` can reuse it:

```bash
cd /Users/eminent/Res/SeqSFG && source .venv/bin/activate
```

```bash
export METER="<simulator + adapter; meter + cert date; calibrator — with serials>"
```

## Timing: 68-98 min of bench work, plus the lab's own setup

| Step | Readings | Time |
|---|---|---|
| 0. Serials, room, calibrator check | — | 10 min |
| 1. Volume search (2-3 passes) | 4/pass | 8-12 min |
| 2. `setup` | — | 1 min |
| 3a. 1 kHz, 2 cups x 5 reseats | 10 | 5-6 min |
| 3b. Six frequencies, 2 cups x 3 reseats | 36 | 18-24 min |
| 4. Linearity, 1 cup, 7 levels | 7 | 7-10 min |
| 5. Distortion (their analyser) | — | 5 min |
| 6. Noise bands, 5 + sum, 2 cups | 12 | 12-18 min |
| 7. Calibrator again | — | 2 min |

Each signal plays for 60 s and you read the meter while it plays (Enter replays it), so the cost
is the reseating, about 20-30 s a reading. **If the visit is one hour, use the cut plan at the
bottom.**


---

## 0. Record before touching anything

| Item | Value |
|---|---|
| Ear simulator (model / serial / cert date) | |
| Flat-plate adapter (model / serial) | |
| Meter (model / serial / cert date) | |
| Calibrator (model / serial / cert date) | |
| Calibrator check, before (dB @ 1 kHz) | |
| Temperature (°C, must be 21–25) | |
| Relative humidity (%) | |
| Static pressure | |
| **Force applied (N)** — HD 280 Pro's own ≈6 N, NOT the HDA 200's 10 N | |
| Operator(s) present | |

Smull et al. 2019 states no force, so whatever the lab applies must be written down.

---

## 1. Volume — DO THIS FIRST, INCLUDING 8 kHz

8 kHz is the binding constraint: RETSPL 22.8 dB SPL, so 60 dB HL needs 82.8 nominal against an
85 ceiling. Finding this out at the end means re-measuring everything.

Hunt on one cup (about 2 min a pass):

```bash
python -m audiometry levels --trial --coupler ear-simulator --volume 50 --frequencies 1000 8000 --cups left --reseats 1
```

Press Enter to accept each proposed volume: it sets it and measures again in the same run. When
it settles, confirm on BOTH cups — the worse cup binds the 8-kHz headroom, so never fix the
volume from one cup:

```bash
python -m audiometry levels --trial --coupler ear-simulator --volume N --frequencies 1000 8000 --reseats 1
```

The command **sets the volume itself** and aborts if the system reports a different value or a
mute, so there is nothing to set by hand. It plays each tone, you read the SLM and type the
number, and it prints its own verdict per cup and frequency:

```
The screen's top (60 dB HL) at this volume:
  left    1000 Hz: 58.6 nominal dB (limit 85) ✓
  left    8000 Hz: 83.1 nominal dB (limit 85) ✓
```

It then proposes the next volume itself and, on Enter, sets it and measures again in the same
run. macOS output volume has no documented mapping to dB, so it fits one from your own readings
(`propose_volume`); the meter is still the judge every pass. It never re-proposes a volume
already measured, stops after 8 passes, and if the aim needs more than volume 100 it says so
rather than clamping — that message means the bare jack cannot drive the screen's top at 8 kHz,
which must be fixed today, not after the first listener.

**Do not chase 67.96.** That aim only makes nominal dB equal dB SPL at 1 kHz for convenient
reading; `R.level_scale` applies the measured offsets either way. What must be true is the ✓ lines
(8 kHz headroom under the 85 nominal ceiling). 1 kHz up to ~72 dB SPL is fine. Iterate for
headroom, not for a round number.

Chosen N: ____________   1 kHz reading: ____________   8 kHz reading: ____________

## 2. Fix the rig

```bash
python -m audiometry setup --headphones HD280Pro-1 --volume N
```

A different volume or pair later needs `--new-rig`. From here on every session runs
`--uncalibrated --volume N`.

## 3. Check tones — all frequencies

5 seatings at 1 kHz, refitting the cup between readings:

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 1000 --meter "$METER" --operator "<names>"
```

3 seatings at the rest:

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 250 420.45 500 2000 4000 8000 --reseats 3 --meter "$METER"
```

**Steps 1–3 are the study. Do not leave without them.**

## 4. Linearity (BSA Stage B, check 17)

One cup, one seating, 1 kHz, repeated at each nominal level with system volume untouched:

```bash
python -m audiometry levels --coupler ear-simulator --frequencies 1000 --cups left --reseats 1 --nominal 85
```

Repeat with `--nominal` 75, 65, 55, 45, 35, 25. Short of time: 85, 65, 45, 25.
Ask the lab to flag any reading limited by the measurement noise floor — do not enter those as
valid tone levels.

## 5. Distortion (Stage B, check 18)

Read their analyser while the 85-nominal tone plays. The bands are an octave apart, so
second-order products land exactly on 1 kHz (2×500, 2000−1000). Show they are ≥40 dB down.

Measured: ____________ dB down.  (Deferrable to the second simulator day.)

## 6. Noise bands — the real tcmr levels

Meter Leq over ≥30 s per band:

```bash
python -m audiometry levels --coupler ear-simulator --signal band --frequencies 250 500 1000 2000 4000 --reseats 1
```

```bash
python -m audiometry levels --coupler ear-simulator --signal bands-sum --reseats 1
```

## 7. Calibrator check again

Reading after: ____________  (compare with step 0; a drift means the session's readings are suspect)

## 8. Optional, if the jig exists and there is time

Tie the jig baseline to the simulator on the same day:

```bash
python -m audiometry levels --coupler jig --frequencies all
```

---

## If the visit is one hour

| Clock | Do |
|---|---|
| 0-10 | Serials, room, calibrator check (section 0) |
| 10-20 | Volume search, `--cups left` while hunting, then one both-cup confirming pass |
| 20-21 | `setup` — the moment the ✓ lines are clean |
| 21-50 | Check tones, both cups, all frequencies (section 3) |
| 50-58 | Noise bands, left cup only |
| 58-60 | Calibrator again |

**Never cut** the volume, `setup` and the check tones: without them there is no Wednesday.
**Defer to the second simulator day** (already planned as the stability evidence): linearity,
distortion, the second cup on the bands, and `bands-sum`. None of them blocks a listener.
**Do not cut reseats** — they are the reproducibility evidence, and 3 is already the floor.

## Back in the booth, same day

```bash
python -m audiometry ambient
```

BSA 2018 4.2 sets 35 dB(A). The SL-100 reads broadband only, down to 30 dB; report
"<30 dB(A)" if it reads below its range. Then confirm the rig:

```bash
python -m audiometry report
```

## Before leaving home

- [ ] Automatic macOS updates OFF (an update before Wednesday invalidates the calibration)
- [ ] Bluetooth off, Do Not Disturb on, sound effects on the internal speakers
- [ ] Nothing else to set by hand: `--volume N` sets the system volume and verifies it
- [ ] Headphones physically labelled `HD280Pro-1`, plug straight in, no adapter
- [ ] Laptop + charger, the labelled pair, the Smull 2019 PDF (to match the adapter), a pen
- [ ] `source .venv/bin/activate && python -m pytest tests/test_audiometry.py -q` passes
