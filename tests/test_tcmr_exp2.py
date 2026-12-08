"""tcmr Exp 2, plan B+ (preset tcmr_exp2, 2026-12-08): which precursors decide the grouping?

Precursor sequences give each precursor its own timing (S in sync, A sheared by the interval's
frozen order): SSSSS, AAAAA, SSSSA and AAAAS interleaved with five precursors, then a final block
with one precursor (S, A). SSSSS and AAAAA are Exp 1's sync and frozen sounds sample for sample,
and every older preset keeps its hash, its sounds and its session plan."""
from pathlib import Path

import numpy as np
import pytest

from tcmr import audit
from tcmr.analysis import describe, summarize
from tcmr.config import Condition, Config, ConfigError, sync_condition, validate
from tcmr.procedure import main_block_tracks, make_order, rest_points
from tcmr.session import T, Experiment, Play, Result, Writer, main_minutes, order_plan
from tcmr.stimulus import build
from tsync.logbook import read_jsonl

CONFIGS = Path(__file__).resolve().parents[1] / "tcmr" / "configs"
EXP1F = validate(Config.load(CONFIGS / "tcmr_exp1f.json"))
EXP2 = validate(Config.load(CONFIGS / "tcmr_exp2.json"))
SEED = 20261301
MAIN = ["co_SSSSS_0", "co_AAAAA_20", "co_SSSSA_20", "co_AAAAS_20", "rand_SSSSS_0"]
LAST = ["co_S_0", "co_A_20", "rand_S_0"]


# ------------------------------------------------------------------------------------ the preset
def test_exp2_is_exp1f_with_the_b_plus_conditions():
    assert EXP2.hash() == "ac04bfdf8271fc60"
    assert EXP1F.hash() == "5d83097cb4b2dec7"                          # unchanged
    assert [c.name for c in EXP2.condition_list()] == MAIN[:4] + MAIN[4:] + LAST
    assert [c.tracks for c in EXP2.condition_list()] == [2, 2, 2, 2, 1, 2, 2, 1]
    assert EXP2.n_tracks == 14 and main_block_tracks(EXP2) == 9
    assert EXP2.replace(name=EXP1F.name, conditions=EXP1F.conditions, short_last=False,
                        p0_last=True) == EXP1F                       # nothing else differs
    assert 40 < main_minutes(EXP2) < 45


@pytest.mark.parametrize("name,want", [("tcmr_exp1", "a5099394bbce529d"), ("tcmr_exp1b", "f57d9da77f06a478"),
                                       ("tcmr_exp1c", "88f99b787a2fba3e"), ("tcmr_exp1d", "cce1c4c110acda8b"),
                                       ("tcmr_exp1e", "41de918b8ea8720b"), ("tcmr_exp1f", "5d83097cb4b2dec7")])
def test_older_presets_keep_their_hashes(name, want):
    assert validate(Config.load(CONFIGS / f"{name}.json")).hash() == want


def test_examples_training_and_practice_use_five_synchronous_precursors():
    assert sync_condition(EXP2, "co").name == "co_SSSSS_0"
    assert sync_condition(EXP2, "rand").name == "rand_SSSSS_0"
    phases = {it["phase"] for it in audit.planned(EXP2, SEED, attempts=(0,))
              if it["cond"].name in LAST}
    assert phases == {"main"}


# ------------------------------------------------------------------------------------ the sound
@pytest.mark.parametrize("env", ["co", "rand"])
def test_sssss_and_aaaaa_are_exp1_sync_and_frozen_sample_for_sample(env):
    pool = EXP1F.orders()
    for orders in ([pool[3], pool[17], pool[9]], None):
        for seed in ((SEED, 6, 0, 4, 0), (7, 6, 3, 1, 1)):
            for old, new, dt in (("sync", "SSSSS", 0.0), ("frozen", "AAAAA", 20.0)):
                a = build(EXP1F, Condition(env, old, dt), 70.0, seed, orders=orders)
                b = build(EXP2, Condition(env, new, dt), 70.0, seed, orders=orders)
                assert np.array_equal(a[1], b[1]) and a[0].signal_interval == b[0].signal_interval


def _bursts(stem_b, nb):
    """Start sample of every burst in one band's signal (a ramped burst starts at exactly 0)."""
    on = np.flatnonzero(stem_b)
    starts = [on[0]] + [b for a, b in zip(on, on[1:]) if b - a > nb // 2]
    return [int(s) - 1 for s in starts]


@pytest.mark.parametrize("seq", ["SSSSA", "AAAAS", "SASAS", "S", "A"])
def test_each_precursor_sits_where_its_letter_says(seq):
    cfg, sr = EXP2, EXP2.sample_rate
    pool = cfg.orders()
    orders = [pool[5], pool[11], pool[20]]
    dt = 20.0 if "A" in seq else 0.0
    tr, buf, stem = build(cfg, Condition("co", seq, dt), 72.0, (SEED, 6, 4, 2, 0), orders=orders,
                          stems=True)
    nb = int(round(cfg.burst_ms / 1000 * sr))
    lead, noi = cfg.lead_ms / 1000, cfg.noi_ms / 1000
    span = lead + len(seq) * noi + cfg.burst_ms / 1000
    for b in range(5):
        want = []
        for iv in range(3):
            t0 = 0.05 + iv * (span + cfg.isi_ms / 1000) + lead
            for j, ch in enumerate(seq):
                slot = orders[iv][b] if ch == "A" else 0
                want.append(int(round((t0 + j * noi + slot * dt / 1000) * sr)))
            want.append(int(round((t0 + len(seq) * noi) * sr)))      # the final burst, in sync
        assert _bursts(stem[b], nb) == want, b
    assert tr.target_on_s == pytest.approx([0.05 + iv * (span + 0.4) + lead + len(seq) * noi
                                            for iv in range(3)])
    tone = np.flatnonzero(stem[-1])
    i0 = int(round(tr.target_on_s[tr.signal_interval - 1] * sr))
    assert tone.min() >= i0 and tone.max() < i0 + nb
    assert np.allclose(buf[:, 0], stem.sum(axis=0), atol=1e-6)


def test_the_one_precursor_trials_are_shorter_by_four_precursors():
    long_ = build(EXP2, Condition("co", "SSSSA", 20.0), 70.0, (1, 2))[0]
    short = build(EXP2, Condition("co", "A", 20.0), 70.0, (1, 2))[0]
    assert (long_.n_samples - short.n_samples) / EXP2.sample_rate == pytest.approx(3 * 4 * 0.2, abs=1e-4)
    for tr in (long_, short):                   # every interval opens 80 ms before the first precursor
        assert [b - a for a, b in zip(tr.interval_on_s, tr.target_on_s)] == pytest.approx(
            [0.08 + EXP2.precursors(tr.arrangement) * 0.2] * 3)


@pytest.mark.parametrize("name", MAIN + LAST)
def test_planned_trials_pass_the_seed_check(name):
    items = [it for it in audit.planned(EXP2, SEED, attempts=(0,))
             if it["phase"] == "main" and it["cond"].name == name][:3]
    assert items
    for it in items:
        assert audit.check_trial(EXP2, it)["problems"] == [], name


def test_the_seed_check_catches_an_s_precursor_out_of_sync(monkeypatch):
    it = next(it for it in audit.planned(EXP2, SEED, attempts=(0,)) if it["cond"].name == "co_SSSSA_20")
    real = audit.build

    def lying(cfg, cond, lvl, seed, **k):        # the log claims every precursor was sheared
        out = real(cfg, cond, lvl, seed, **k)
        out[0].slots = [[list(o)] * 5 for o in it["orders"]]
        return out
    monkeypatch.setattr(audit, "build", lying)
    probs = audit.check_trial(EXP2, it)["problems"]
    assert any("S precursor is not in sync" in p for p in probs)
    assert any("outside its scheduled bursts" in p for p in probs)


# ------------------------------------------------------------------------------------ the plan
def test_sheared_sequence_tracks_get_balanced_orders():
    plan = order_plan(EXP2, SEED)
    ids = {c.name: [] for c in EXP2.condition_list()}
    tid = 0
    for c in EXP2.condition_list():
        for _ in range(c.tracks):
            ids[c.name].append(tid)
            tid += 1
    with_a = sorted(t for n in ("co_AAAAA_20", "co_SSSSA_20", "co_AAAAS_20", "co_A_20") for t in ids[n])
    assert sorted(plan) == with_a
    pool = {tuple(o) for o in EXP2.orders()}
    for t in with_a:
        trials = plan[t]
        assert len(trials) == EXP2.trials_per_track
        assert all(len({tuple(o) for o in tr}) == 3 for tr in trials)
        for k in range(0, 32, 8):                # each of the 24 orders once in every 8 trials
            assert {tuple(o) for tr in trials[k:k + 8] for o in tr} == pool


def test_the_one_precursor_block_runs_last():
    order = make_order(EXP2, SEED)
    head, tail = order[:9 * 32], order[9 * 32:]
    assert sorted(head) == sorted(list(range(9)) * 32)
    assert sorted(tail) == sorted(list(range(9, 14)) * 32)
    assert all(a != b for a, b in zip(order, order[1:]))
    assert rest_points(EXP2) == ([81, 162, 243, 288 + 80], 288)


@pytest.mark.parametrize("name", ["tcmr_main", "tcmr_frozen", "tcmr_exp1", "tcmr_exp1c", "tcmr_exp1d",
                                  "tcmr_exp1e", "tcmr_exp1f"])
def test_older_presets_pause_where_they_always_did(name):
    cfg = validate(Config.load(CONFIGS / f"{name}.json"))
    n = main_block_tracks(cfg)
    every = n * cfg.break_every_rounds
    rests, block = rest_points(cfg)
    assert rests == list(range(every, n * cfg.trials_per_track, every))
    assert len(rests) == (cfg.trials_per_track - 1) // cfg.break_every_rounds
    assert block == (n * cfg.trials_per_track if cfg.p0_last else None)


# ------------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("bad", [("co", "SSSSA", 0.0, 1), ("co", "SSSSS", 20.0, 1), ("co", "SSSSSS", 0.0, 1),
                                 ("ref", "SSSSS", 0.0, 1), ("co", "SSXSS", 0.0, 1), ("co", "ss", 0.0, 1)])
def test_invalid_sequences_are_refused(bad):
    with pytest.raises(ConfigError):
        validate(EXP2.replace(conditions=EXP2.conditions[:5] + (bad,) + EXP2.conditions[5:]))


def test_short_last_rules():
    with pytest.raises(ConfigError):                          # a short condition before a full one
        validate(EXP2.replace(conditions=EXP2.conditions[5:6] + EXP2.conditions[:5] + EXP2.conditions[6:]))
    with pytest.raises(ConfigError):                          # nothing short
        validate(EXP2.replace(conditions=EXP2.conditions[:5]))
    with pytest.raises(ConfigError):
        validate(EXP2.replace(p0_last=True))
    with pytest.raises(ConfigError):
        validate(EXP2.replace(easy_trials=4))
    validate(EXP2.replace(short_last=False))                  # interleaved is allowed, just not run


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


def test_a_session_runs_the_blocks_in_order_and_the_analysis_uses_each_blocks_reference(tmp_path):
    cfg = EXP2.replace(trials_per_track=8)
    w = Writer(tmp_path / "s", {"config": cfg.to_dict(), "code": "T1", "session_seed": SEED})
    screens = _run(Experiment(cfg, w, SEED))
    names = [s.name for s in screens]
    assert names.count("short_block") == 1 and "p0_block" not in names
    assert names.index("short_block") < len(names) - 2 and names.count("rest") == 1   # halfway in the last block
    assert T["main_p0"] not in next(s for s in screens if s.name == "main").body
    rows = [x["row"] for x in read_jsonl(tmp_path / "s" / "trials.jsonl")]
    main = [r for r in rows if r["phase"] == "main" and r["status"] == "ok"]
    assert len(main) == 14 * 8
    assert {r["condition"] for r in main[:72]} == set(MAIN)
    assert {r["condition"] for r in main[72:]} == set(LAST)
    for r in main:                                   # the logged orders: S in sync, A at one order
        if r["arrangement"] in ("SSSSA", "AAAAS"):
            for interval in r["orders"].split("|"):
                reps = interval.split("/")
                assert len(reps) == 5
                assert [x == "0,0,0,0,0" for x in reps] == [ch == "S" for ch in r["arrangement"]]
    ev = [e for e in read_jsonl(tmp_path / "s" / "events.jsonl") if e["event"] == "short_block"]
    assert [e["main_trial"] for e in ev] == [72]
    s = summarize(tmp_path / "s")
    th, cmr, con = s["thresholds_db"], s["cmr_db"], s["contrasts_db"]
    assert "sync_0" not in cmr
    for key, co, rand in (("SSSSS_0", "co_SSSSS_0", "rand_SSSSS_0"), ("AAAAA_20", "co_AAAAA_20", "rand_SSSSS_0"),
                          ("SSSSA_20", "co_SSSSA_20", "rand_SSSSS_0"), ("AAAAS_20", "co_AAAAS_20", "rand_SSSSS_0"),
                          ("S_0", "co_S_0", "rand_S_0"), ("A_20", "co_A_20", "rand_S_0")):
        assert cmr[key] == pytest.approx(th[rand] - th[co]), key
    assert con["shear_cost_AAAAA_20_db"] == pytest.approx(th["co_AAAAA_20"] - th["co_SSSSS_0"])
    assert con["shear_cost_SSSSA_20_db"] == pytest.approx(th["co_SSSSA_20"] - th["co_SSSSS_0"])
    assert con["shear_cost_AAAAS_20_db"] == pytest.approx(th["co_AAAAS_20"] - th["co_SSSSS_0"])
    assert con["switch_AAAAS_20_vs_AAAAA_db"] == pytest.approx(th["co_AAAAS_20"] - th["co_AAAAA_20"])
    assert con["shear_cost_A_20_db"] == pytest.approx(th["co_A_20"] - th["co_S_0"])
    assert con["co_vs_full_S_0_db"] == pytest.approx(th["co_S_0"] - th["co_SSSSS_0"])
    assert con["random_baseline_shift_S_0_db"] == pytest.approx(th["rand_S_0"] - th["rand_SSSSS_0"])
    assert not any(k.startswith("cmr_drop") for k in con)
    assert "SSSSA_20" in describe(s)
    from tcmr.plots import session_figure
    assert session_figure(tmp_path / "s", s).exists()
