"""tcmr Exp 2 alternative "how many flankers" (preset tcmr_exp2k, 2026-12-08, pilot).

K = 0..4 of the four flankers move together by 40 ms, earlier or later (one direction per trial),
in every precursor; the tone band and the final burst never move. The noise moves with the gate,
as in Exp 1 (the user's choice, 2026-12-08): a moved burst is its burst in sync, played dT earlier
or later. K = 0 is Exp 1's co_sync_0, and every older preset keeps its hash, its sounds and its
session plan."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tcmr import audit
from tcmr.analysis import describe, summarize
from tcmr.config import Condition, Config, ConfigError, validate
from tcmr.procedure import main_block_tracks
from tcmr.session import Experiment, Play, Result, Writer, main_minutes, order_plan
from tcmr.stimulus import build
from tsync.logbook import read_jsonl

CONFIGS = Path(__file__).resolve().parents[1] / "tcmr" / "configs"
EXP1F = validate(Config.load(CONFIGS / "tcmr_exp1f.json"))
EXP2K = validate(Config.load(CONFIGS / "tcmr_exp2k.json"))
SEED = 20261351
NAMES = ["co_sync_0", "co_shift1_40", "co_shift2_40", "co_shift3_40", "co_shift4_40",
         "rand_sync_0", "rand_shift4_40"]
SHIFTS = [n for n in NAMES if "shift" in n]


# ------------------------------------------------------------------------------------ the preset
def test_exp2k_is_exp1f_with_the_shift_conditions():
    assert EXP2K.hash() == "c5d15a16e0439b13"
    assert EXP1F.hash() == "5d83097cb4b2dec7"                          # unchanged
    assert [c.name for c in EXP2K.condition_list()] == NAMES
    assert [c.tracks for c in EXP2K.condition_list()] == [2, 2, 2, 2, 2, 1, 1]
    assert EXP2K.n_tracks == 12 and main_block_tracks(EXP2K) == 12      # all interleaved
    assert EXP2K.replace(name=EXP1F.name, conditions=EXP1F.conditions, p0_last=True) == EXP1F
    assert 38 < main_minutes(EXP2K) < 45


@pytest.mark.parametrize("name,want", [("tcmr_exp1", "a5099394bbce529d"), ("tcmr_exp1b", "f57d9da77f06a478"),
                                       ("tcmr_exp1c", "88f99b787a2fba3e"), ("tcmr_exp1d", "cce1c4c110acda8b"),
                                       ("tcmr_exp1e", "41de918b8ea8720b"), ("tcmr_exp1f", "5d83097cb4b2dec7"),
                                       ("tcmr_exp2", "ac04bfdf8271fc60")])
def test_older_presets_keep_their_hashes(name, want):
    assert validate(Config.load(CONFIGS / f"{name}.json")).hash() == want


@pytest.mark.parametrize("k,n", [(1, 8), (2, 12), (3, 8), (4, 2)])
def test_each_shift_has_every_choice_of_flankers_both_ways(k, n):
    pool = EXP2K.order_pool(f"shift{k}")
    assert len(pool) == len(set(pool)) == n
    for o in pool:                     # the tone band in place, exactly K flankers, one direction
        assert o[EXP2K.target_band] == 0 and sum(v != 0 for v in o) == k and len({v for v in o if v}) == 1
    assert EXP2K.order_pool("frozen") == EXP2K.orders()


# ------------------------------------------------------------------------------------ the sound
@pytest.mark.parametrize("env", ["co", "rand"])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_the_noise_moves_with_the_gate_as_in_exp1(env, k):
    """With one seed the noise is sync's: the tone band, the flankers in place, every final burst
    and the tone are the same sample for sample, and a moved flanker's precursors are its bursts in
    sync played exactly 40 ms earlier or later."""
    sr = EXP2K.sample_rate
    lag = int(round(0.04 * sr))
    seed = (SEED, 5)
    kw = dict(n_intervals=1, signal_interval=1, stems=True)
    _, _, sync = build(EXP2K, Condition(env, "sync", 0.0), 70.0, seed, **kw)
    later = next(o for o in EXP2K.order_pool(f"shift{k}") if 1 in o)
    for pattern in (later, tuple(-v for v in later)):
        tr, _, sh = build(EXP2K, Condition(env, f"shift{k}", 40.0), 70.0, seed, orders=[pattern], **kw)
        assert tuple(tr.seed) == seed
        assert np.array_equal(sh[-1], sync[-1])                        # the tone
        fin = int(round(tr.target_on_s[0] * sr))
        for b, d in enumerate(pattern):
            pre = np.where(np.arange(sh.shape[1]) < fin, sync[b], 0.0)   # sync's precursors
            want = np.roll(pre, d * lag)
            want[fin:] = sync[b, fin:]                                 # the final burst in place
            assert np.array_equal(sh[b], want), (b, d)


def test_a_moved_flanker_is_the_burst_exp1_plays_at_that_offset():
    """Exp 1's frozen order at the 20-ms step puts the 500-Hz flanker at +40 ms (slot +2): with
    one seed it is the same signal, sample for sample, as that flanker moved 40 ms later here."""
    kw = dict(n_intervals=1, signal_interval=1, stems=True)
    _, _, ex1 = build(EXP1F, Condition("co", "frozen", 20.0), 70.0, (SEED, 6), orders=[[-1, 2, 0, -2, 1]], **kw)
    _, _, sh = build(EXP2K, Condition("co", "shift1", 40.0), 70.0, (SEED, 6), orders=[[0, 1, 0, 0, 0]], **kw)
    assert np.array_equal(sh[1], ex1[1]) and np.array_equal(sh[2], ex1[2]) and np.array_equal(sh[-1], ex1[-1])


def test_patterns_drawn_without_a_plan_leave_the_noise_as_in_sync():
    for k in (1, 2, 3, 4):
        tr, _, sh = build(EXP2K, Condition("co", f"shift{k}", 40.0), 70.0, (SEED, 9), stems=True)
        tr0, _, sync = build(EXP2K, Condition("co", "sync", 0.0), 70.0, (SEED, 9), stems=True)
        assert tr.signal_interval == tr0.signal_interval
        assert np.array_equal(sh[EXP2K.target_band], sync[EXP2K.target_band]) and np.array_equal(sh[-1], sync[-1])
        firsts = [tuple(reps[0]) for reps in tr.slots]
        assert len({v for o in firsts for v in o if v}) == 1          # one direction per trial
        assert len(set(firsts)) == (1 if k == 4 else 3)                # different flankers per interval


@pytest.mark.parametrize("name", NAMES)
def test_planned_trials_pass_the_seed_check(name):
    items = [it for it in audit.planned(EXP2K, SEED, attempts=(0,))
             if it["phase"] == "main" and it["cond"].name == name][:3]
    assert items
    for it in items:
        assert audit.check_trial(EXP2K, it)["problems"] == [], name


def test_the_seed_check_catches_noise_that_is_not_syncs(monkeypatch):
    it = next(it for it in audit.planned(EXP2K, SEED, attempts=(0,)) if it["cond"].name == "co_shift2_40")
    real = audit.build

    def other_noise(cfg, cond, lvl, seed, **k):  # drawn from another seed, logged as this one
        if not cond.arrangement.startswith("shift"):
            return real(cfg, cond, lvl, seed, **k)
        out = real(cfg, cond, lvl, tuple(seed) + (5,), **k)
        out[0].seed = tuple(seed)
        return out
    monkeypatch.setattr(audit, "build", other_noise)
    probs = audit.check_trial(EXP2K, it)["problems"]
    assert any("differs from its burst in sync" in p for p in probs)


def test_the_seed_check_catches_flankers_moved_both_ways(monkeypatch):
    it = next(it for it in audit.planned(EXP2K, SEED, attempts=(0,)) if it["cond"].name == "co_shift1_40")
    real = audit.build

    def lying(cfg, cond, lvl, seed, **k):        # the log claims interval 2 moved the other way
        out = real(cfg, cond, lvl, seed, **k)
        if cond.arrangement.startswith("shift"):
            out[0].slots[1] = [[-v for v in r] for r in out[0].slots[1]]
        return out
    monkeypatch.setattr(audit, "build", lying)
    probs = audit.check_trial(EXP2K, it)["problems"]
    assert any("earlier in one interval and later in another" in p for p in probs)
    assert any("outside its scheduled bursts" in p for p in probs)
    assert any("differ from the session plan" in p for p in probs)


# ------------------------------------------------------------------------------------ the plan
def test_shift_tracks_get_balanced_plans():
    plan = order_plan(EXP2K, SEED)
    ids, tid = {}, 0
    for c in EXP2K.condition_list():
        ids[c.name] = list(range(tid, tid + c.tracks))
        tid += c.tracks
    assert sorted(plan) == sorted(t for n in SHIFTS for t in ids[n])
    for name in SHIFTS:
        arr = name.split("_")[1]
        k, pool = int(arr[-1]), EXP2K.order_pool(arr)
        for t in ids[name]:
            trials = plan[t]
            assert len(trials) == EXP2K.trials_per_track == 32
            dirs = []
            for tr in trials:
                pats = [tuple(o) for o in tr]
                assert all(p in pool for p in pats)
                d = {v for p in pats for v in p if v}
                assert len(d) == 1                                     # one direction per trial
                dirs.append(d.pop())
                assert len(set(pats)) == (1 if k == 4 else 3)
            assert dirs.count(-1) == dirs.count(1) == 16
            cnt = Counter(tuple(o) for tr in trials for o in tr)
            assert set(cnt) == set(pool) and set(cnt.values()) == {96 // len(pool)}
    assert order_plan(EXP2K, SEED) == plan                              # fixed by the seed
    assert order_plan(EXP2K, SEED + 1) != plan


# ------------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("bad", [("co", "shift5", 40.0, 1), ("co", "shift2", 0.0, 1), ("ref", "shift2", 40.0, 1),
                                 ("co", "shift0", 40.0, 1), ("co", "shift02", 40.0, 1),
                                 ("co", "shift2", 90.0, 1), ("co", "shift2", 130.0, 1)])
def test_invalid_shift_contexts_are_refused(bad):
    with pytest.raises(ConfigError):
        validate(EXP2K.replace(conditions=tuple(EXP2K.conditions) + (bad,)))


def test_a_shift_needs_only_its_own_lead():
    validate(EXP2K.replace(conditions=tuple(EXP2K.conditions) + (("co", "shift1", 75.0, 1),)))


# ------------------------------------------------------------------------------------ a session
def _run(exp):
    """Drive a session to its end: right outside the main part; in it, right or wrong by the
    sound itself. Returns the screens shown."""
    screens, gen = [], exp.script()
    act = next(gen)
    try:
        while True:
            if isinstance(act, Play):
                s = act.trial.signal_interval
                right = act.trial.phase != "main" or int(act.sha[:8], 16) % 4 != 0
                res = (Result(status="ok") if act.mode != "respond" else
                       Result(status="ok", response=s if right else s % 3 + 1, rt_ms=600.0))
                act = gen.send(res)
            else:
                screens.append(act)
                act = gen.send({"values": {}} if act.kind == "form" else {"key": act.keys[0]})
    except StopIteration:
        pass
    return screens


def test_a_session_logs_the_patterns_and_the_analysis_interpolates_the_random_reference(tmp_path):
    cfg = EXP2K.replace(trials_per_track=8)
    w = Writer(tmp_path / "s", {"config": cfg.to_dict(), "code": "T1", "session_seed": SEED})
    names = [s.name for s in _run(Experiment(cfg, w, SEED))]
    assert "short_block" not in names and "p0_block" not in names
    rows = [x["row"] for x in read_jsonl(tmp_path / "s" / "trials.jsonl")]
    main = [r for r in rows if r["phase"] == "main" and r["status"] == "ok"]
    assert len(main) == 12 * 8 and {r["condition"] for r in main} == set(NAMES)
    for r in main:                         # the logged patterns: K moved, one direction, tone band 0
        if "shift" in r["arrangement"]:
            k = int(r["arrangement"][-1])
            pats = [[int(v) for v in interval.split(",")] for interval in r["orders"].split("|")]
            assert len(pats) == 3
            assert all(p[2] == 0 and sum(v != 0 for v in p) == k for p in pats)
            assert len({v for p in pats for v in p if v}) == 1
    s = summarize(tmp_path / "s")
    th, cmr, con = s["thresholds_db"], s["cmr_db"], s["contrasts_db"]
    r0, r4 = th["rand_sync_0"], th["rand_shift4_40"]
    assert cmr["sync_0"] == pytest.approx(r0 - th["co_sync_0"])
    for k in (1, 2, 3, 4):                 # the random reference, linear in K
        key = f"shift{k}_40"
        assert cmr[key] == pytest.approx(r0 + (r4 - r0) * k / 4 - th[f"co_{key}"]), key
        assert con[f"shear_cost_{key}_db"] == pytest.approx(th[f"co_{key}"] - th["co_sync_0"])
        assert con[f"cmr_drop_{key}_db"] == pytest.approx(cmr["sync_0"] - cmr[key])
    ks = [0, 1, 2, 3, 4]
    ys = [th["co_sync_0"]] + [th[f"co_shift{k}_40"] for k in ks[1:]]
    assert con["shift_cost_per_flanker_40_db"] == pytest.approx(np.polyfit(ks, ys, 1)[0])
    assert con["random_baseline_shift_shift4_40_db"] == pytest.approx(r4 - r0)
    assert "shift2_40" in describe(s)
    from tcmr.plots import session_figure
    assert session_figure(tmp_path / "s", s).exists()
