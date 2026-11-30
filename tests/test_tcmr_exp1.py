"""tcmr_exp1 (2026-11-15): the ARO study and Experiment 1 of the JASA paper.

tcmr_frozen with a 5-ms step in place of the re-ordered control, no rating block, and a practice
gate (at least 6 of the 8 practice trials right, or the session stops; tests/test_tcmr_gate.py)."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tcmr import audit
from tcmr.cli import drive, main, next_seed, seed_users, sim_thresholds
from tcmr.config import Config, validate
from tcmr.procedure import SimListener
from tcmr.session import Experiment, Writer

CONFIGS = Path(__file__).resolve().parents[1] / "tcmr" / "configs"
EXP1 = validate(Config.load(CONFIGS / "tcmr_exp1.json"))
FROZEN = Config.load(CONFIGS / "tcmr_frozen.json")


def test_exp1_is_the_pilot_with_a_5ms_step_for_the_control_and_no_ratings():
    # frozen for ARO and JASA. The hash was 25ac4a4d62854cc1 until the practice gate was added on
    # 2026-11-15, before any listener; the sounds are the same (the next test pins one).
    assert EXP1.hash() == "a5099394bbce529d"
    assert FROZEN.hash() == "1c086aee8b19081e"     # the pilot P00 ran is untouched
    assert [c.name for c in EXP1.condition_list()] == [
        "co_sync_0", "rand_sync_0", "co_frozen_5", "rand_frozen_5", "co_frozen_10",
        "rand_frozen_10", "co_frozen_20", "rand_frozen_20", "co_frozen_40", "rand_frozen_40",
        "ref_sync_0"]
    assert EXP1.ratings == () and EXP1.rating_reps == 0
    a, b = EXP1.to_dict(), FROZEN.to_dict()
    assert {k for k in a if a[k] != b[k]} == {"name", "conditions", "ratings", "rating_reps",
                                              "practice_min_correct"}
    assert EXP1.practice_min_correct == 6


def test_the_gate_changed_the_hash_of_exp1_but_not_one_sample_of_it():
    from tcmr.stimulus import build, sha256
    before = EXP1.replace(practice_min_correct=0)          # exp1 as it was checked before the gate
    assert before.hash() == "25ac4a4d62854cc1"
    for c in (EXP1.condition_list()[0], EXP1.condition_list()[9]):
        a = build(EXP1, c, 70.0, (20261201, 6, 0, 0, 0))[1]
        assert sha256(a) == sha256(build(before, c, 70.0, (20261201, 6, 0, 0, 0))[1])


def test_exp1_session_has_no_rating_block_and_the_analysis_covers_every_step(tmp_path):
    from tcmr.analysis import summarize
    w = Writer(tmp_path / "s", {"config": EXP1.to_dict(), "code": "T1", "session_seed": 5})
    drive(Experiment(EXP1, w, 5), SimListener(sim_thresholds(EXP1)), np.random.default_rng(5))
    rows = list(csv.DictReader(open(tmp_path / "s" / "trials.csv")))
    assert {r["phase"] for r in rows} == {"example", "practice", "main"}
    assert sum(r["phase"] == "main" for r in rows) == 352
    assert json.loads((tmp_path / "s" / "session.json").read_text())["status"] == "complete"
    s = summarize(tmp_path / "s")
    assert set(s["cmr_db"]) == {"sync_0", "frozen_5", "frozen_10", "frozen_20", "frozen_40"}
    assert {f"cmr_drop_frozen_{d}_db" for d in (5, 10, 20, 40)} <= set(s["contrasts_db"])
    assert not any(k.startswith("learning") for k in s["contrasts_db"])
    assert set(s["cmr_vs_band_alone_db"]) == {c.name for c in EXP1.condition_list()
                                              if c.envelope != "ref"}


def test_several_seeds_are_checked_in_parallel_and_each_is_handed_out_once(tmp_path):
    tiny = EXP1.replace(name="tiny", trials_per_track=8, conditions=(
        ("co", "sync", 0.0, 1), ("rand", "sync", 0.0, 1), ("co", "frozen", 5.0, 1),
        ("ref", "sync", 0.0, 1)))
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(tiny.to_dict()))
    data = tmp_path / "data"
    with pytest.raises(SystemExit) as e:
        main(["check", "--config", str(path), "--seed", "11", "12", "--data", str(data)])
    assert e.value.code == 0
    for s in (11, 12):
        rep = json.loads(audit.report_path(data, tiny, s).read_text())
        assert rep["ok"] and rep["seed"] == s and rep["amplitude"] == "uncalibrated"
    assert next_seed(data, tiny, "uncalibrated") == 11
    assert next_seed(data, tiny, "calibrated") is None              # checked without calibration
    used = data / "A01" / "tcmr_session_01"
    used.mkdir(parents=True)
    (used / "session.json").write_text(json.dumps(
        {"code": "A01", "session_seed": 11, "config_hash": tiny.hash()}))
    assert seed_users(data, tiny, 11) == [("A01", used)]
    assert next_seed(data, tiny, "uncalibrated") == 12
    assert seed_users(data, EXP1, 11) == []                          # other presets keep their own


def test_exp1b_is_exp1_with_a_gentler_start():
    """2026-11-30: the listener found the 80-dB examples and practice uncomfortable. exp1b lowers
    only them (examples 76, practice 76 -> 70); the main tracks are exp1's (start 75, range 20-85)."""
    b = validate(Config.load(CONFIGS / "tcmr_exp1b.json"))
    assert b.hash() == "f57d9da77f06a478" and EXP1.hash() == "a5099394bbce529d"
    assert {k for k in EXP1.to_dict() if getattr(EXP1, k) != getattr(b, k)} == \
        {"name", "practice_levels_db", "example_db"}
    assert b.example_db == 76.0 and b.practice_levels_db == (76.0, 76.0, 74.0, 74.0, 72.0, 72.0, 70.0, 70.0)
    assert (b.start_db, b.min_db, b.max_db, b.practice_min_correct) == (75.0, 20.0, 85.0, 6)


def test_exp1c_trains_ten_trials_before_the_scored_practice(tmp_path):
    c = validate(Config.load(CONFIGS / "tcmr_exp1c.json"))
    assert c.hash() == "88f99b787a2fba3e" and c.practice_reruns == 2 and c.practice_override
    assert len(c.warmup_levels_db) == 10 and len(c.practice_levels_db) == 8 and c.practice_min_correct == 6
    w = Writer(tmp_path / "s", {"config": c.to_dict(), "code": "T1", "session_seed": 5})
    # a listener who gets every training trial wrong and every practice trial right passes the gate
    sl = SimListener({k: 60.0 for k in [x.name for x in c.condition_list()]})
    exp = Experiment(c, w, 5)
    gen = exp.script()
    act = next(gen)
    n = {"warmup": 0, "practice": 0}
    while True:
        try:
            from tcmr.session import Play, Result
            if isinstance(act, Play):
                ph = act.trial.phase
                if ph in n:
                    n[ph] += 1
                right = act.trial.signal_interval if ph != "warmup" else (act.trial.signal_interval % 3) + 1
                act = gen.send(Result(status="ok", response=right, rt_ms=500.0))
                if ph == "main":
                    break
            else:
                act = gen.send({"values": {}} if getattr(act, "kind", "") == "form" else None)
        except StopIteration:
            break
    assert n == {"warmup": 10, "practice": 8}
    assert w.meta["practice"]["correct"] == 8 and w.meta["practice"]["passed"]



def _drive(c, tmp_path, answer, screen_key="return"):
    """Run a session script up to the first main trial; answer(phase, round_index, signal) -> response."""
    from tcmr.session import Play, Result
    w = Writer(tmp_path / "s", {"config": c.to_dict(), "code": "T1", "session_seed": 5})
    exp = Experiment(c, w, 5)
    gen = exp.script()
    act, seen = next(gen), []
    try:
        while True:
            if isinstance(act, Play):
                ph = act.trial.phase
                if ph == "main":
                    break
                seen.append(ph)
                ix = act.trial.seed[2] if ph == "practice" else 0
                act = gen.send(Result(status="ok", response=answer(ph, ix, act.trial.signal_interval), rt_ms=500.0))
            else:
                kind, name = getattr(act, "kind", ""), getattr(act, "name", "")
                act = gen.send({"values": {}} if kind == "form" else
                               {"key": screen_key} if name == "practice_again" else None)
    except StopIteration:
        pass
    return w, seen


def test_exp1c_practice_reruns_need_the_experimenter(tmp_path):
    c = validate(Config.load(CONFIGS / "tcmr_exp1c.json"))
    wrong = lambda s: (s % 3) + 1
    # fails round 0 and 1, passes round 2 (the second re-run)
    ans = lambda ph, ix, s: wrong(s) if ph == "warmup" or (ph == "practice" and ix < 200) else s
    w, seen = _drive(c, tmp_path / "a", ans)
    assert seen.count("practice") == 24 and w.meta["practice"]["rounds"] == [0, 0, 8]
    assert w.meta["practice"]["passed"]
    # fails every round: after two re-runs the session stops at the gate
    w, seen = _drive(c, tmp_path / "b", lambda ph, ix, s: wrong(s))
    assert seen.count("practice") == 24 and w.meta["status"] == "practice_failed"
    # the experimenter declines the re-run: stops after the first round
    w, seen = _drive(c, tmp_path / "c", lambda ph, ix, s: wrong(s), screen_key="q")
    assert seen.count("practice") == 8 and w.meta["status"] == "practice_failed"



def test_exp1c_experimenter_can_start_the_main_part_anyway(tmp_path):
    from tcmr.analysis import summarize
    c = validate(Config.load(CONFIGS / "tcmr_exp1c.json"))
    wrong = lambda ph, ix, s: (s % 3) + 1
    w, seen = _drive(c, tmp_path / "a", wrong, screen_key="c")          # C at the first re-run prompt
    assert seen.count("practice") == 8 and w.meta["practice"]["overridden"]
    assert w.meta.get("status") != "practice_failed"
    w2, seen2 = _drive(c, tmp_path / "b", wrong, screen_key="return")   # two re-runs, then the last prompt
    assert seen2.count("practice") == 24
