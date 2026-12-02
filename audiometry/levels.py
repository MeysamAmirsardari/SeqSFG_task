"""Terminal commands for the rig: setup, levels (jig or ear simulator), daily, ambient.

Every reading is typed by the person holding the meter and appended to data/rig/*.jsonl, failed
checks included (marked passed: false, and never used as a baseline or an offset). Nothing is
saved if the system volume changed during a measurement.
"""
from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import rig as R
from . import standards as S
from .tones import band_noise, tone

Ask = Callable[[str], str]
Say = Callable[[str], None]
LISTEN_GAP_S = 0.8                         # silence between the listening-check tones
SIGNAL_S = 60.0                            # each check signal plays this long
JIG_TEXT = (
    "Jig: a rigid block 145 mm wide (the ISO 389-8 cup separation) with the meter's microphone "
    "flush in one face (foam ball off, gap sealed with fresh putty). The headphones clamp the block "
    "with their own headband at the marked slider position, the cup centred on its outline and at "
    "its marked rotation. Meter: C weighting, slow, Lo range. Never touch the trim pot.")
SIM_TEXT = (
    "Ear simulator: IEC 60318-1 with the Type 1 (flat-plate) adapter and the 9-10 N weight, as "
    "for the HDA 200 (ISO 389-8); on a Larson Davis AEC201-A that is its Type 1 plate and 9-10 N "
    "weight. Room 21-25 °C. Class 1 meter, Z weighting, slow, no microphone correction, checked "
    "with its calibrator before and after. Refit the cup between readings. Write the simulator, "
    "adapter, weight, meter and calibrator with serials in --meter.")


# ---- the audio side ---------------------------------------------------------------------------------
class Output:
    """The headphone output at a fixed system volume, with the shared audio engine."""

    def __init__(self, volume: int, say: Say = print, device_match: Optional[str] = None):
        from tsync.audio import AudioEngine, find_output
        from tsync.system import set_output_volume
        self.say = say
        self.device = find_output(device_match or R.DEVICE_MATCH)
        back = set_output_volume(int(volume))
        if not back.get("readable") or back.get("muted"):
            raise SystemExit(f"✗ the system volume reads {back.get('output_volume')} "
                             f"(muted {back.get('muted')}) after setting {volume}; nothing measured")
        got = int(back.get("output_volume"))
        if got != int(volume):
            # A USB device with its own volume steps: macOS rounds to the nearest one. The level
            # is still fixed and reproducible, so the achieved value becomes the value of record.
            say(f"! this output has its own volume steps: asked {volume}, the system set {got}. "
                f"{got} is what is recorded and what every session must use.")
        self.volume = back
        self.asked_volume = int(volume)
        self.engine = AudioEngine(self.device["index"], R.SAMPLE_RATE, R.CHANNELS, R.BLOCKSIZE,
                                  R.LATENCY)
        self.engine.start()
        self.pb = None

    def volume_unchanged(self) -> bool:
        from tsync.system import volume_settings
        v = volume_settings()
        return (bool(v.get("readable")) and not v.get("muted")
                and v.get("output_volume") == self.volume.get("output_volume"))

    def play_buffer(self, buf) -> None:
        self.stop()
        self.pb = self.engine.play_at(buf, time.perf_counter() + 0.15)

    def play(self, freq: float, cup: str, seconds: float, peak: float = R.TEST_AMP) -> None:
        self.play_buffer(tone(freq, seconds, peak, cup))

    def playing(self) -> bool:
        return self.pb is not None and not self.pb.finished

    def stop(self) -> None:
        if self.pb is not None and not self.pb.finished:
            self.engine.abort(self.pb)
            t_end = time.perf_counter() + 1.0
            while not self.pb.finished and time.perf_counter() < t_end:
                time.sleep(0.01)
        self.pb = None

    def wait(self, timeout_s: float = 10.0) -> None:
        t_end = time.perf_counter() + timeout_s
        while self.pb is not None and not self.pb.finished and time.perf_counter() < t_end:
            time.sleep(0.01)

    def close(self) -> None:
        self.stop()
        self.engine.stop()


def signal_buffer(signal: str, freq: float, cup: str, nominal: float, seconds: float = SIGNAL_S,
                  seed: int = 0):
    if signal == "tone":
        return tone(freq, seconds, R.peak_for(nominal), cup)
    if signal == "crosstalk":                    # the tone in the other cup; `cup` is on the simulator
        return tone(freq, seconds, R.peak_for(nominal), "right" if cup == "left" else "left")
    rng = np.random.default_rng(seed)
    freqs = R.TCMR_BANDS_HZ if signal == "bands-sum" else (freq,)
    return band_noise(freqs, seconds, 60.0, cup, rng)


# ---- measuring ---------------------------------------------------------------------------------------
def measure_one(out: Output, buf, label: str, reseats: int, ask: Ask, say: Say) -> List[float]:
    say(f"\n{label}. The signal plays for {SIGNAL_S:g} s in this cup only; Enter on its own plays "
        f"it again.")
    out.play_buffer(buf)
    got: List[float] = []
    limit = 2 * reseats
    while len(got) < reseats:
        k = len(got) + 1
        what = "Seat the cup" if k == 1 else "Lift the cup off and seat it again"
        txt = ask(f"  {what} ({k} of {reseats}); when the meter settles, type the reading in dB: ")
        if not txt.strip():
            out.play_buffer(buf)
            continue
        if not out.playing():
            say("  the signal had stopped, so that reading is not taken: Enter plays it again")
            continue
        v = R.parse_reading(txt)
        if v is None:
            say("  not a reading between 20 and 130 dB; type it again")
            continue
        got.append(v)
        if len(got) == reseats and max(got) - min(got) > S.RESEAT_RANGE_DB and reseats < limit:
            say(f"  ⚠ the readings spread {max(got) - min(got):.1f} dB (more than "
                f"{S.RESEAT_RANGE_DB:g}): check the seal and the seating, then add readings")
            if ask("  add readings? [y/n] ").strip().lower().startswith("y"):
                reseats = min(limit, reseats + 2)
    out.stop()
    return got


def measure(out: Output, freqs: Sequence[float], cups: Sequence[str], reseats: int, coupler: str,
            fields: dict, ask: Ask, say: Say, signal: str = "tone",
            nominal: float = R.TEST_NOMINAL_DB) -> Optional[List[R.LevelRecord]]:
    recs: List[R.LevelRecord] = []
    for cup in cups:
        for i, f in enumerate(freqs):
            buf = signal_buffer(signal, f, cup, nominal, seed=i)
            what = {"tone": f"{f:g}-Hz tone at {nominal:.2f} nominal dB",
                    "band": f"{f:g}-Hz noise band at 60 nominal dB (read Leq)",
                    "bands-sum": "the five tcmr bands at 60 nominal dB each (read Leq)",
                    "crosstalk": f"CROSSTALK: this cup on the simulator, the {f:g}-Hz tone at "
                                 f"{nominal:.2f} nominal dB in the OTHER cup (read the leak)"}[signal]
            got = measure_one(out, buf, f"{cup} cup: {what}", reseats, ask, say)
            if not out.volume_unchanged():
                say("✗ the system volume changed or was muted during the measurement: "
                    "nothing is saved")
                return None
            recs.append(R.LevelRecord(coupler=coupler, cup=cup,
                                      freq_hz=0.0 if signal == "bands-sum" else R.fkey(f),
                                      readings_db=got, signal=signal,
                                      test_nominal_db=nominal if signal in ("tone", "crosstalk") else 60.0,
                                      **fields))
    return recs


def _freqs(spec: Sequence[str]) -> List[float]:
    if list(spec) == ["daily"]:
        return list(R.DAILY_HZ)
    if list(spec) == ["all"]:
        return list(R.ALL_HZ)
    out = []
    for x in spec:                  # "420" is tinc's 420.45 Hz: snap to a frequency the study uses
        v = float(x)
        near = [f for f in R.ALL_HZ if abs(f - v) <= 0.01 * f]
        out.append(near[0] if near else v)
    return out


def _need_rig(root=None) -> R.Rig:
    rig = R.Rig.load(root)
    if rig is None:
        raise SystemExit("✗ no rig yet: choose the volume with `levels --trial`, then run "
                         "`python -m audiometry setup --headphones LABEL --volume N`")
    return rig


def _optional_number(ask: Ask, q: str, lo: float, hi: float) -> Optional[float]:
    while True:
        t = ask(q).strip()
        if not t:
            return None
        v = R.parse_reading(t, lo, hi)
        if v is not None:
            return v


def _judge(recs: List[R.LevelRecord], previous: List[dict], say: Say) -> bool:
    """Jig check: each record against the first jig record of its cup and frequency. Marks every
    record passed or not; True if all passed."""
    ok = True
    say(f"\n{'cup':6}{'Hz':>9}{'mean':>8}{'spread':>8}{'offset':>8}{'vs first':>10}")
    for r in recs:
        b = R.baseline(previous, r.cup, r.freq_hz)
        d = r.as_dict()
        line = f"{r.cup:6}{r.freq_hz:>9g}{d['mean_db']:>8.1f}{d['range_db']:>8.1f}{d['offset_db']:>+8.1f}"
        if b is None:
            r.passed = True
            line += f"{'(first)':>10}"
        else:
            dv = R.unweighted(r.as_dict()) - R.unweighted(b)     # C and Z readings compare
            r.passed = abs(dv) <= S.DRIFT_LIMIT_DB
            mark = "✓" if abs(dv) <= S.DRIFT_WARN_DB else ("⚠" if r.passed else "✗")
            line += f"{dv:>+9.1f} {mark}"
        ok = ok and bool(r.passed)
        say(line)
    return ok


def _save(recs: List[R.LevelRecord], root) -> None:
    env = R.environment()
    for r in recs:
        d = r.as_dict()
        d["environment"] = env
        R.append_jsonl(R.levels_log(root), d)


# ---- commands -------------------------------------------------------------------------------------------
def cmd_setup(a, ask: Ask = input, say: Say = print, root=None) -> int:
    old = R.Rig.load(root)
    if old is not None and old.headphones == a.headphones and old.volume == a.volume:
        say(f"✓ the rig is already {old.headphones} at volume {old.volume} (since {old.since}); "
            f"nothing changed")
        return 0
    if old is not None:
        if not a.new_rig:
            say(f"✗ the rig is already {old.headphones} at volume {old.volume} (since "
                f"{old.since}). Changing it splits the data: only with --new-rig, and only before "
                f"the first listener or with a new ear-simulator measurement.")
            return 2
        stamp = old.since.replace(":", "").replace("-", "")[:15] or "old"
        R.write_json_atomic(R.rig_dir(root) / f"rig_until_{stamp}.json", old.__dict__)
    if not a.no_audio:
        from tsync.audio import find_output
        from tsync.system import set_output_volume
        dev = find_output(getattr(a, "device", None) or R.DEVICE_MATCH)
        back = set_output_volume(a.volume)
        if not back.get("readable") or back.get("muted"):
            say(f"✗ the volume reads {back.get('output_volume')} (muted {back.get('muted')}) "
                f"after setting {a.volume}: fix the output before fixing the rig")
            return 2
        volume = int(back.get("output_volume"))
        if volume != int(a.volume):
            say(f"! this output has its own volume steps: asked {a.volume}, the system set "
                f"{volume}. The rig records {volume}; use --volume {volume} from now on.")
        device = dev["name"]
    else:
        volume, device = int(a.volume), "External Headphones"
    if old is not None and old.headphones == a.headphones and old.volume == volume:
        say(f"✓ the rig is already {old.headphones} at volume {old.volume}; nothing changed")
        return 0
    rig = R.Rig(a.headphones, volume, device, R.now_iso(), a.note or "")
    rig.save(root)
    say(f"✓ rig: {rig.headphones} on '{rig.device}' at system volume {rig.volume}. Every "
        f"session (tcmr, tinc, the screen) runs at --volume {rig.volume} --uncalibrated.")
    return 0


def _volume_now() -> dict:
    """What the system reports for its output volume right now."""
    from tsync.system import volume_settings
    return volume_settings()


# ---- a bare tone at a chosen volume ------------------------------------------------------------
def cmd_tone(a, ask: Ask = input, say: Say = print, root=None) -> int:
    """Play one steady tone at a system volume you name, and report the volume actually set.

    A bench helper, not a measurement: it writes no record, so it can never define a baseline or
    an offset, and it does not read or need a rig. `--nominal` is the digital level on the
    package's own scale; the system volume is what this command sets.
    """
    vol = int(a.volume)
    if not 1 <= vol <= 100:
        say("✗ --volume must be 1 to 100")
        return 2
    nominal = R.TEST_NOMINAL_DB if getattr(a, "nominal", None) is None else float(a.nominal)
    if nominal > R.NOMINAL_MAX_DB or R.peak_for(nominal) > R.MAX_PEAK:
        say(f"✗ --nominal {nominal:g} is above the {R.NOMINAL_MAX_DB:g}-dB limit")
        return 2
    freq = float(a.frequency)
    seconds = float(a.seconds)
    cups = ["left", "right"] if a.cup == "both" else [a.cup]
    try:
        buf = sum(tone(freq, seconds, R.peak_for(nominal), c) for c in cups)
    except ValueError as e:
        say(f"✗ {e}")
        return 2
    try:
        out = Output(vol, say, getattr(a, "device", None))
    except SystemExit as e:                 # Output refuses a volume it could not set
        say(str(e))
        return 1
    try:
        v = out.volume
        say(f"\n✓ asked for volume {vol}; the system now reads output volume "
            f"{v.get('output_volume')}, muted {bool(v.get('muted'))}, on '{out.device['name']}'.")
        say(f"  {freq:g} Hz, {nominal:.2f} nominal dB (peak {R.peak_for(nominal):.4f}), "
            f"{'both cups' if len(cups) == 2 else cups[0] + ' cup'}, {seconds:g} s.")
        say("  This writes no record: read the meter and enter it with `levels` when you want one "
            "kept.")
        while True:
            out.play_buffer(buf)
            t = ask("\n  playing — Enter to play it again, or 'q' to stop: ").strip()
            if t.lower().startswith("q"):
                break
        after = _volume_now()
        say(f"\n  volume after playing: {after.get('output_volume')} "
            f"(muted {bool(after.get('muted'))})"
            + ("" if out.volume_unchanged() else "  ✗ IT CHANGED WHILE PLAYING: "
               "any reading taken just now is void"))
    finally:
        out.close()
    return 0


# ---- choosing the volume ----------------------------------------------------------------------
AIM_CAP_DB = 72.0        # the 1-kHz check tone may sit this high if 8 kHz needs the headroom
AIM_MARGIN_DB = 1.0      # asked for on top of a shortfall, so the next try clears it
AIM_TOLERANCE_DB = 0.5   # within this of the aim, the volume is accepted
MAX_TRIAL_PASSES = 8


def aim_db(recs: List[R.LevelRecord], top_hl: float) -> Tuple[float, float]:
    """The 1-kHz level to aim for, and the worst screen shortfall in dB.

    The aim is the check tone's own level, so that nominal dB are dB SPL at 1 kHz. If a screen
    frequency cannot reach `top_hl` under the nominal ceiling, the aim rises by the shortfall:
    raising the output by X dB raises that cup's offset by X and so lowers the nominal level it
    needs by X. 8 kHz is normally the binding one.
    """
    screen_f = {R.fkey(f) for f in R.SCREEN_HZ}
    short = 0.0
    for r in recs:
        if R.fkey(r.freq_hz) in screen_f:
            short = max(short, R.nominal_from_hl(top_hl, r.freq_hz, r.offset_db())
                        - R.NOMINAL_MAX_DB)
    if short <= 0.0:
        return R.TEST_NOMINAL_DB, 0.0
    return min(R.TEST_NOMINAL_DB + short + AIM_MARGIN_DB, AIM_CAP_DB), short


def propose_volume(points: Sequence[Tuple[int, float]], aim: float) -> Optional[int]:
    """The next system volume to try, from measured (volume, 1-kHz dB) pairs.

    macOS output volume has no documented mapping to dB, so the level is taken to be linear in
    20*log10(volume): one point assumes a gain proportional to the volume, two or more fit the
    slope by least squares. The meter is the judge either way, so a poor model costs one extra
    pass, never a wrong offset. None means the aim is out of the volume range.
    """
    pts = [(int(v), float(d)) for v, d in points if int(v) > 0]
    if not pts:
        return None
    v0, d0 = pts[-1]
    k = 1.0
    if len(pts) >= 2:
        xs = [20.0 * math.log10(v) for v, _ in pts]
        ys = [d for _, d in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 1e-9:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            if slope > 0.05:                      # a sane, rising fit only
                k = slope
    want = v0 * 10.0 ** ((aim - d0) / (20.0 * k))
    nxt = int(round(want))
    tried = {v for v, _ in pts}
    while nxt in tried and 1 <= nxt <= 100:       # never re-measure the same volume
        nxt += 1 if want >= v0 else -1
    if nxt < 1 or nxt > 100:
        return None
    return nxt


def _volume_search(a, recs: List[R.LevelRecord], r1: R.LevelRecord, top_hl: float, _pass: int,
                   ask: Ask, say: Say, root) -> int:
    """After a trial: judge this volume, propose the next one and, if accepted, measure again.

    Trial records never define a baseline or an offset (`rig.usable`), so a pass here only costs
    bench time. The meter is always the judge: the proposal is a starting point, never a result.
    """
    aim, short = aim_db(recs, top_hl)
    got = r1.mean_db
    here = int(r1.volume)
    # On an output with its own volume steps the aim may sit between two of them. Once the screen
    # fits, a finer step is a convenience, not a requirement, so the grid optimum is accepted.
    want = propose_volume([(here, got)], aim)
    at_grid_optimum = want is None or _achieved(want, here) == here
    if short <= 0.0 and (abs(got - R.TEST_NOMINAL_DB) <= AIM_TOLERANCE_DB or at_grid_optimum):
        why = (f"1 kHz is within {AIM_TOLERANCE_DB:g} dB of {R.TEST_NOMINAL_DB:.1f}"
               if abs(got - R.TEST_NOMINAL_DB) <= AIM_TOLERANCE_DB else
               f"1 kHz reads {got:.1f} dB and this output's volume steps get no closer to "
               f"{R.TEST_NOMINAL_DB:.1f} — which only costs the convenience of nominal dB "
               f"being dB SPL, and the offsets carry it")
        say(f"\n✓ volume {here} works: every screen frequency fits and {why}. Fix it now:\n"
            f"    python -m audiometry setup --headphones {a.headphones or 'LABEL'} "
            f"--volume {here}"
            + (f" --device \"{a.device}\"" if getattr(a, "device", None) else ""))
        return 0
    if short > 0.0:
        say(f"\nThe screen is {short:.1f} dB short at its worst frequency, so aim for "
            f"{aim:.1f} dB SPL at 1 kHz instead of {R.TEST_NOMINAL_DB:.1f} "
            f"(cap {AIM_CAP_DB:g}).")
    if _pass >= MAX_TRIAL_PASSES:
        say(f"\n✗ {_pass} tries without a volume that fits. Stopping. If the proposals have "
            f"stopped moving, the chain cannot reach it: the bare jack may need an amplifier, "
            f"which is a change to make before the first listener, not after.")
        return 1
    pts = _trial_points(root, a.headphones)
    nxt = propose_volume(pts or [(here, got)], aim)
    if nxt is not None:
        snapped = _achieved(nxt, here)
        if snapped != nxt:
            say(f"  (volume {nxt} is not a step this output has; it sets {snapped})")
        nxt = snapped
    if nxt is not None and nxt == here:
        say(f"\n✗ volume {here} is the closest step this output has to {aim:.1f} dB, and the "
            f"screen still does not fit. This chain cannot do it: use a different output or "
            f"lower the screen's top. Deciding that is today's work, not Wednesday's.")
        return 1
    if nxt is None:
        say(f"\n✗ {aim:.1f} dB SPL is out of the volume range (1-100) on this chain. The bare "
            f"jack may not be able to drive the screen's top at 8 kHz; raise it with an "
            f"amplifier before the first listener, or lower the screen's top.")
        return 1
    say(f"\nNext try: volume {nxt} (this was {a.volume}, reading {got:.1f} dB, aim "
        f"{aim:.1f} dB).")
    t = ask("Enter to measure at that volume, a number to use another, or 'n' to stop: ").strip()
    if t.lower().startswith("n"):
        return 0
    if t:
        try:
            nxt = int(round(float(t)))
        except ValueError:
            say("✗ not a number; stopping.")
            return 0
        if not 1 <= nxt <= 100:
            say("✗ a volume must be 1 to 100; stopping.")
            return 0
    import copy
    nxt_args = copy.copy(a)
    nxt_args.volume = nxt
    return cmd_levels(nxt_args, ask=ask, say=say, root=root, _pass=_pass + 1)


def _achieved(volume: int, fallback: int) -> int:
    """The volume this output actually takes when asked for `volume`.

    A USB device may expose its own steps and macOS rounds to them, so a proposal has to be
    checked against the hardware rather than assumed. Leaves the volume where it was asked for:
    the caller is about to measure there, or restores it by asking again.
    """
    try:
        from tsync.system import set_output_volume
        back = set_output_volume(int(volume))
        got = back.get("output_volume")
        return int(got) if got is not None else int(fallback)
    except Exception:
        return int(volume)


def _trial_points(root, headphones) -> List[Tuple[int, float]]:
    """Every 1-kHz trial reading on the ear simulator for this pair, oldest first."""
    out: List[Tuple[int, float]] = []
    for r in R.level_records(root, coupler="ear-simulator", include_trials=True):
        if not r.get("trial") or r.get("signal", "tone") != "tone":
            continue
        if headphones and r.get("headphones") not in (headphones, "?"):
            continue
        if R.fkey(float(r.get("freq_hz", 0))) != R.fkey(1000.0):
            continue
        v, d = r.get("volume"), r.get("mean_db")
        if v is None or d is None:
            continue
        out.append((int(v), float(d)))
    return out


def cmd_levels(a, ask: Ask = input, say: Say = print, root=None, _pass: int = 1) -> int:
    coupler = a.coupler
    reseats = a.reseats or (5 if coupler == "ear-simulator" else 3)
    weighting = a.weighting or ("Z" if coupler == "ear-simulator" else "C")
    signal = getattr(a, "signal", "tone") or "tone"
    nominal = R.TEST_NOMINAL_DB if getattr(a, "nominal", None) is None else float(a.nominal)
    if signal in ("tone", "crosstalk") and (nominal > R.NOMINAL_MAX_DB or R.peak_for(nominal) > R.MAX_PEAK):
        say(f"✗ --nominal {nominal:g} is above the {R.NOMINAL_MAX_DB:g}-dB limit")
        return 2
    if signal == "bands-sum" and weighting == "A":
        say("✗ the five-band sum spans 250 Hz to 4 kHz, so an A reading cannot be converted: use Z or C")
        return 2
    freqs = [0.0] if signal == "bands-sum" else _freqs(a.frequencies)
    cups = list(a.cups)
    if a.trial:
        if a.volume is None:
            say("✗ --trial needs --volume N (the volume to try)")
            return 2
        fields = dict(volume=int(a.volume), headphones=a.headphones or "?", device="?", trial=True)
    else:
        rig = _need_rig(root)
        if a.volume is not None and a.volume != rig.volume:
            say(f"✗ the rig's volume is {rig.volume}; --volume {a.volume} would measure a "
                f"different chain")
            return 2
        fields = dict(volume=rig.volume, headphones=rig.headphones, device=rig.device)
    say(JIG_TEXT if coupler == "jig" else SIM_TEXT)
    fields.update(weighting=weighting, meter=a.meter or "", operator=a.operator or "",
                  note=a.note or "")
    fields["temperature_c"] = _optional_number(ask, "Room temperature in °C (Enter to skip): ",
                                               5, 40)
    fields["humidity_pct"] = _optional_number(ask, "Relative humidity in % (Enter to skip): ", 1, 100)
    out = Output(fields["volume"], say, getattr(a, "device", None))
    fields["volume"] = int(out.volume.get("output_volume"))
    try:
        if fields["device"] == "?":
            fields["device"] = out.device["name"]
        if out.device["name"] != fields["device"]:
            say(f"✗ the output is '{out.device['name']}', the rig's is '{fields['device']}'")
            return 2
        previous = R.level_records(root, headphones=fields["headphones"], volume=fields["volume"])
        recs = measure(out, freqs, cups, reseats, coupler, fields, ask, say, signal, nominal)
    finally:
        out.close()
    if recs is None:
        return 1
    standard = signal == "tone" and abs(nominal - R.TEST_NOMINAL_DB) < 0.01
    if signal == "tone" and not standard:
        say(f"\n! --nominal {nominal:g} is not the check tone's {R.TEST_NOMINAL_DB:.2f} dB, so "
            f"these readings are linearity only: they are saved but will NEVER define a baseline "
            f"or an offset (rig.usable). Drop --nominal to measure the check tone.")
    ok = True
    if coupler == "jig" and standard and not a.trial:
        ok = _judge(recs, previous, say)
    else:
        for r in recs:
            d = r.as_dict()
            say(f"  {r.cup:5} {r.freq_hz:>8g} Hz: mean {d['mean_db']:.1f} dB, spread "
                f"{d['range_db']:.1f}" + ("" if d["offset_db"] is None else
                                          f", offset {d['offset_db']:+.2f} dB"))
    _save(recs, root)
    top = max(S.HIGH_CHECK_DB_HL, S.CAP_DB_HL)
    screen_f = {R.fkey(f) for f in R.SCREEN_HZ}
    if a.trial:
        if standard:
            say(f"\nThe screen's top ({top:g} dB HL) at this volume:")
            for r in recs:
                if R.fkey(r.freq_hz) in screen_f:
                    need = R.nominal_from_hl(top, r.freq_hz, r.offset_db())
                    say(f"  {r.cup:5} {r.freq_hz:>6g} Hz: {need:.1f} nominal dB (limit "
                        f"{R.NOMINAL_MAX_DB:g}) " + ("✓" if need <= R.NOMINAL_MAX_DB
                                                     else "✗ too low: raise the volume"))
        r1 = [r for r in recs if r.freq_hz == 1000.0]
        if r1 and coupler == "ear-simulator":
            say(f"\nAim: the 1-kHz check tone at {R.TEST_NOMINAL_DB:.1f} dB SPL on the ear simulator "
                f"(Z): the nominal levels are then dB SPL at 1 kHz. This try read "
                f"{r1[0].mean_db:.1f} dB at volume {a.volume}.")
        elif r1:
            say(f"\nAim: the 1-kHz check tone at {R.TEST_NOMINAL_DB:.1f} dB on the jig. This try "
                f"read {r1[0].mean_db:.1f} dB at volume {a.volume}.")
        if not (standard and r1):
            return 0
        if coupler == "jig":
            say("\n! the jig fixes the volume provisionally: it gives stability, not dB SPL. "
                "The ear simulator measures the same chain later and `report` converts every "
                "session; until then no level is in dB SPL.")
        return _volume_search(a, recs, r1[0], top, _pass, ask, say, root)
    if not ok:
        say(f"\n✗ drift above {S.DRIFT_LIMIT_DB:g} dB (saved, marked failed). Reseat and measure "
            f"again; if it stays, find what changed (volume, cable, cushion, jig) before any "
            f"listener. A change that cannot be undone starts a new chain: measure it on the ear "
            f"simulator again.")
        return 1
    if coupler == "ear-simulator" and standard:
        scale = R.level_scale(R.level_records(root, headphones=fields["headphones"],
                                              volume=fields["volume"]))
        if scale and scale[1] == "ear-simulator":
            offs = scale[0]
            bad = R.range_problems(offs, tops=R.screen_tops("fixed"))
            if bad:
                say("\n✗ at this volume the 20-dB-HL screen itself cannot be played:\n  " + "\n  ".join(bad)
                    + "\n  Check the seating and the readings. Do not change the volume: listeners "
                    "have already been recorded at it.")
                return 1
            low = [(c, f, R.playable_top_hl(f, offs[c][R.fkey(f)])) for c in R.CUPS for f in R.SCREEN_HZ
                   if R.playable_top_hl(f, offs[c][R.fkey(f)]) < top]
            say("\n✓ the 20-dB-HL screen fits at every frequency in both cups")
            if low:
                say(f"  At these the most the cup can play is below {top:g} dB HL: "
                    + "; ".join(f"{c} {f:g} Hz {v:.1f}" for c, f, v in low)
                    + ". The daily check plays its high check there at that level instead; the screen "
                    "never needs it. Keep the volume as it is.")
    say("\n✓ saved")
    return 0


STEP_DB_PER_VOLUME = 0.43   # measured on the jig around volume 54-57, on 2026-11-29 (both macOS versions)


def cmd_map_scale(a, ask: Ask = input, say: Say = print, root=None) -> int:
    """Give the current rig a provisional scale from an earlier rig's jig baseline (same headphones),
    shifted by (current volume - earlier volume) x step. Written once; never edited."""
    rig = _need_rig(root)
    src = int(a.from_volume)
    old = [r for r in R.rig_history(root) if r.headphones == rig.headphones and r.volume == src]
    if not old:
        say(f"✗ no earlier rig {rig.headphones} at volume {src}")
        return 2
    recs = R.level_records(root, headphones=rig.headphones, volume=src)
    base = R.offsets_for(recs, "jig", R.ALL_HZ, which="first")
    if base is None:
        say(f"✗ the rig at volume {src} has no jig baseline at every frequency")
        return 2
    path = R.mapped_path(rig, root)
    if path.exists():
        say(f"✓ {path.name} already exists; it is never rewritten")
        return 0
    step = float(a.step_db)
    shift = (rig.volume - src) * step
    used = R.pick_records(recs, "jig", "first")
    doc = {"rig": rig.__dict__, "created": R.now_iso(), "source_rig": old[-1].__dict__,
           "source_records": {f"{c} {f:g}": r["time"] for (c, f), r in used.items()},
           "source_macos": sorted({(r.get("environment") or {}).get("macos") for r in used.values()} - {None}),
           "step_db_per_volume": step, "shift_db": round(shift, 3),
           "offsets": {c: {f"{f:g}": round(v + shift, 3) for f, v in d.items()} for c, d in base.items()},
           "note": a.note or ""}
    R.write_json_atomic(path, doc)
    say(f"✓ {path.name}: the volume-{src} jig baseline shifted by {shift:+.2f} dB "
        f"({rig.volume - src:+d} steps x {step:g} dB) for {rig.headphones} at volume {rig.volume}. "
        f"Provisional: the ear simulator replaces it, and `report` re-scores every screen.")
    return 0


def cmd_ambient(a, ask: Ask = input, say: Say = print, root=None) -> int:
    say("Booth closed, everything running as in a session, the meter where the listener's head "
        "will be, slow. Below the meter's range (its Lo range starts at 30 dB) type <30.")

    def read(w):
        while True:
            t = ask(f"  {w}-weighted reading (dB): ").strip()
            if t.replace(" ", "").lower() in ("<30", "lo"):
                return "<30"
            v = R.parse_reading(t, 20.0, 120.0)
            if v is not None:
                return v
            say("  not a reading; again")

    rec = {"time": R.now_iso(), "dBA": read("A"), "dBC": read("C"), "meter": a.meter or "",
           "operator": a.operator or "", "note": a.note or ""}
    A = rec["dBA"]
    rec["ok"] = A == "<30" or float(A) <= S.AMBIENT_MAX_DBA
    R.append_jsonl(R.rig_dir(root) / "ambient.jsonl", rec)
    say(("✓" if rec["ok"] else "✗") + f" {A} dB(A) (BSA 2018 4.2: at most "
        f"{S.AMBIENT_MAX_DBA:g} dB(A)); saved")
    return 0 if rec["ok"] else 1


def _yes(ask: Ask, q: str) -> bool:
    while True:
        t = ask(q + " [y/n] ").strip().lower()
        if t[:1] in ("y", "n"):
            return t[:1] == "y"


def check_levels(offsets: Dict[str, Dict[float, float]], level_hl: float) -> Dict[str, Dict[float, float]]:
    """level_hl in every cup and frequency, or the most that cup can play there if that is less
    (rounded down to 0.1 dB)."""
    return {c: {R.fkey(f): min(level_hl, math.floor(R.playable_top_hl(f, offsets[c][R.fkey(f)]) * 10) / 10)
                for f in R.SCREEN_HZ} for c in R.CUPS}


def listening_check(out: Output, offsets: Dict[str, Dict[float, float]], level_hl: float,
                    ask: Ask, say: Say, question: str) -> Dict[str, bool]:
    res = {}
    lv = check_levels(offsets, level_hl)
    for cup in R.CUPS:
        capped = {f: v for f, v in lv[cup].items() if v < level_hl}
        ask(f"  Press Enter, then listen: {len(R.SCREEN_HZ)} tones in the {cup} cup at "
            f"{level_hl:g} dB HL" + ("" if not capped else " (" + ", ".join(
                f"{f:g} Hz at {v:g}, the most it can play" for f, v in capped.items()) + ")") + ".")
        for f in S.TEST_ORDER_HZ:
            nominal = R.nominal_from_hl(lv[cup][R.fkey(f)], f, offsets[cup][R.fkey(f)])
            out.play(float(f), cup, 1.0, R.peak_for(nominal))
            out.wait()
            time.sleep(LISTEN_GAP_S)
        res[cup] = _yes(ask, f"  {question} ({cup} cup)")
    return res


def cmd_daily(a, ask: Ask = input, say: Say = print, root=None) -> int:
    rig = _need_rig(root)
    recs_all = R.level_records(root, headphones=rig.headphones, volume=rig.volume)
    scale = R.level_scale(recs_all, mapped=R.mapped_scale(rig, root))
    if scale is None:
        say("✗ no level scale yet for this rig. With the jig: `python -m audiometry levels --coupler jig --frequencies all`, then `python -m audiometry daily`. (On a real IEC 60318-1 ear simulator only: `--coupler ear-simulator`.)")
        return 2
    offsets, source = scale
    use_jig = R.jig_in_use(recs_all)
    bad = R.range_problems(offsets, tops=R.screen_tops("fixed"))
    if bad:
        say("✗ the 20-dB-HL screen does not fit this rig:\n  " + "\n  ".join(bad))
        return 2
    high_lv = check_levels(offsets, S.HIGH_CHECK_DB_HL)
    high_capped = {c: {f"{f:g}": v for f, v in d.items() if v < S.HIGH_CHECK_DB_HL} for c, d in high_lv.items()}
    high_capped = {c: d for c, d in high_capped.items() if d}
    full = [r for r in recs_all if r.get("coupler") == "jig" and R.usable(r)
            and R.fkey(r["freq_hz"]) == R.fkey(250.0)]
    if use_jig and full:
        last = R.parse_time(full[-1]["time"])
        if last is not None and (datetime.now().astimezone() - last).days >= S.WEEKLY_FULL_JIG_DAYS:
            say("⚠ the jig has not been read at every frequency for a week: run "
                "`python -m audiometry levels --frequencies all` today as well")
    if use_jig:
        say("Daily check (BSA 2018 11.1, Stage A, plus the level on the jig).")
    else:
        say("Daily check (BSA 2018 11.1, Stage A). No jig is in use: the level is measured on the "
            "ear simulator at the start and again after the last listener.")
    answers = {k: _yes(ask, "  " + text.format(headphones=rig.headphones) + "?")
               for k, text in S.DAILY_CHECKLIST}
    record = {"time": R.now_iso(), "checklist": answers, "operator": a.operator or "",
              "rig": rig.__dict__, "scale": source, "jig": use_jig}
    if high_capped:
        record["high_check_capped_db_hl"] = high_capped
    if not all(answers.values()):
        say("✗ fix the items answered 'n' first; nothing else is checked")
        R.append_jsonl(R.rig_dir(root) / "daily.jsonl", {**record, "ok": False})
        return 1
    cal = None if not use_jig else _optional_number(
        ask, "Sound calibrator on the SL-100 (94 dB, 1 kHz): the reading, or Enter if none: ", 80, 110)
    record["calibrator_reading_db"] = cal
    if cal is not None:
        first = [d["calibrator_reading_db"] for d in R.read_jsonl(R.rig_dir(root) / "daily.jsonl")
                 if d.get("calibrator_reading_db") is not None]
        if first:
            record["calibrator_change_db"] = round(cal - first[0], 2)
            if abs(cal - first[0]) > S.DRIFT_WARN_DB:
                say(f"⚠ the meter reads the calibrator {cal - first[0]:+.1f} dB away from its first "
                    f"reading: the meter itself has drifted; the jig readings today carry that error")
    temp = _optional_number(ask, "Room temperature in °C (Enter to skip): ", 5, 40)
    hum = _optional_number(ask, "Relative humidity in % (Enter to skip): ", 1, 100)
    record.update(temperature_c=temp, humidity_pct=hum)
    fields = dict(volume=rig.volume, headphones=rig.headphones, device=rig.device, weighting="C",
                  meter=a.meter or "", operator=a.operator or "", note="daily",
                  temperature_c=temp, humidity_pct=hum)
    out = Output(rig.volume, say)
    ok = False
    try:
        if out.device["name"] != rig.device:
            say(f"✗ the output is '{out.device['name']}', the rig's is '{rig.device}'")
            return 2
        level_ok = True
        if use_jig:
            say(JIG_TEXT)
            recs = measure(out, R.DAILY_HZ, R.CUPS, a.reseats, "jig", fields, ask, say)
            if recs is None:
                record["why"] = "the volume changed during the jig reading"
                return 1
            level_ok = _judge(recs, recs_all, say)
            _save(recs, root)                      # kept even if a later step fails
            record["drift_db"] = {r.cup: round(R.unweighted(r.as_dict()) - R.unweighted(
                R.baseline(recs_all, r.cup, r.freq_hz)), 2)
                for r in recs if R.baseline(recs_all, r.cup, r.freq_hz)}
        say("\nNow wear the headphones yourself (left cup on the left ear).")
        low = listening_check(out, offsets, S.LOW_CHECK_DB_HL, ask, say,
                              "Heard every tone, each just audible, with no hum, hiss or fan noise")
        high = listening_check(out, offsets, S.HIGH_CHECK_DB_HL, ask, say,
                               "Every tone clean: no distortion, crackle or click")
        nominal = R.nominal_from_hl(S.CABLE_CHECK_DB_HL, 1000.0, offsets["left"][1000.0])
        ask(f"  Press Enter: a 1-kHz tone plays for 10 s in both cups in turn; gently move the "
            f"cable along its length and at the plug.")
        for cup in R.CUPS:
            out.play(1000.0, cup, 10.0, R.peak_for(min(nominal, R.NOMINAL_MAX_DB)))
            out.wait(15.0)
        cable = _yes(ask, "  The tone stayed steady: no crackle or dropout")
        same_volume = out.volume_unchanged()
        ok = level_ok and all(low.values()) and all(high.values()) and cable and same_volume
        record.update(low_check=low, high_check=high, cable_check=cable,
                      volume_unchanged=same_volume, jig_ok=level_ok if use_jig else None)
    finally:
        out.close()
        R.append_jsonl(R.rig_dir(root) / "daily.jsonl", {**record, "ok": ok})
    if ok:
        say("✓ daily check passed and saved")
        return 0
    say("✗ daily check failed (saved as failed): do not test listeners until it passes")
    return 1
