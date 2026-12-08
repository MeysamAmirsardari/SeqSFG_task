"""tcmr, 2026-12-03: the no-precursor baseline (P0, arrangement `none`), in Exp 1 from S114
(preset tcmr_exp1e = exp1d plus a comodulated and a random P0 track at the end). A P0 interval is
the final burst alone. Nothing recorded before changes: every other condition draws and renders
exactly as before, and the older presets keep their hashes."""
from pathlib import Path

import numpy as np
import pytest

from tcmr import audit
from tcmr.analysis import describe, summarize
from tcmr.config import NO_PRECURSORS, Condition, Config, ConfigError, sync_condition, validate
from tcmr.session import (T, Experiment, Play, Result, Writer, main_minutes, order_plan,
                          trial_seconds)
from tcmr.stimulus import build, sha256
from tsync.logbook import read_jsonl

CONFIGS = Path(__file__).resolve().parents[1] / "tcmr" / "configs"
EXP1C = validate(Config.load(CONFIGS / "tcmr_exp1c.json"))
EXP1D = validate(Config.load(CONFIGS / "tcmr_exp1d.json"))
EXP1E = validate(Config.load(CONFIGS / "tcmr_exp1e.json"))
SEED = 20261251
P0 = {env: Condition(env, NO_PRECURSORS, 0.0) for env in ("co", "rand")}

# sha256 (first 16) of build(cfg, condition, 66 dB, seed (12345, 6, 1, 2, 0)), computed with the code
# as it was before P0 was added (2026-12-03)
GOLDEN = {
    ("tcmr_exp1d", "co_sync_0"): "d85554b2f14baf6b", ("tcmr_exp1d", "rand_sync_0"): "126c48e81b553c99",
    ("tcmr_exp1d", "co_frozen_5"): "512f4542f71446e6", ("tcmr_exp1d", "rand_frozen_5"): "3b000f1900e43f6b",
    ("tcmr_exp1d", "co_frozen_10"): "21049cd5239f1c0a", ("tcmr_exp1d", "rand_frozen_10"): "aafdb3797e6197cb",
    ("tcmr_main", "co_sync_0"): "a65198e7015a7156", ("tcmr_main", "rand_sync_0"): "4ea8fc6ea1894b43",
    ("tcmr_main", "co_ascending_10"): "7493fa9d72669dac", ("tcmr_main", "co_ascending_20"): "13b02c8b0347837b",
    ("tcmr_main", "co_zigzag_20"): "802cd0a8f5fe286a", ("tcmr_main", "rand_ascending_20"): "697ba14adb31f418",
}


# ------------------------------------------------------------------------------------ the preset
def test_exp1e_is_exp1d_with_two_p0_tracks_at_the_end():
    assert EXP1C.hash() == "88f99b787a2fba3e" and EXP1D.hash() == "cce1c4c110acda8b"   # unchanged
    assert EXP1E.hash() == "41de918b8ea8720b"
    assert EXP1E.conditions[:-2] == EXP1D.conditions          # track ids 0-10 keep their meaning
    assert [c.name for c in EXP1E.condition_list()[-2:]] == ["co_none_0", "rand_none_0"]
    assert EXP1E.replace(name=EXP1D.name, conditions=EXP1D.conditions) == EXP1D
    extra = (main_minutes(EXP1E) - main_minutes(EXP1D)) * 60
    assert 2 * EXP1E.trials_per_track * 3.0 < extra < 2 * EXP1E.trials_per_track * 4.0   # ~3.5 min


def test_conditions_with_precursors_render_exactly_as_before():
    for (preset, name), want in GOLDEN.items():
        cfg = EXP1D if preset == "tcmr_exp1d" else Config.load(CONFIGS / f"{preset}.json")
        c = {c.name: c for c in cfg.condition_list()}[name]
        assert sha256(build(cfg, c, 66.0, (12345, 6, 1, 2, 0))[1])[:16] == want, name


def test_exp1e_plays_the_same_sounds_as_exp1d_on_the_shared_tracks():
    plan_d, plan_e = order_plan(EXP1D, SEED), order_plan(EXP1E, SEED)
    for t, c in enumerate(EXP1D.condition_list()):
        orders_d = plan_d[t][3] if t in plan_d else None
        orders_e = plan_e[t][3] if t in plan_e else None
        a = build(EXP1D, c, 70.0, (SEED, 6, t, 3, 0), orders=orders_d)[1]
        b = build(EXP1E, c, 70.0, (SEED, 6, t, 3, 0), orders=orders_e)[1]
        assert np.array_equal(a, b), c.name


# ------------------------------------------------------------------------------------ the sound
@pytest.mark.parametrize("env", ["co", "rand"])
def test_a_p0_trial_is_the_final_burst_alone_with_the_tone_inside_it(env):
    cfg, sr = EXP1E, EXP1E.sample_rate
    tr, buf, stem = build(cfg, P0[env], 70.0, (SEED, 6, 11, 0, 0), stems=True)
    lead, dur, isi = cfg.lead_ms / 1000, cfg.burst_ms / 1000, cfg.isi_ms / 1000
    assert abs(tr.n_samples - (0.05 + 3 * (lead + dur) + 2 * isi + 0.1) * sr) <= 1     # 1.34 s
    for iv in range(3):
        on = 0.05 + iv * (lead + dur + isi)
        assert tr.interval_on_s[iv] == pytest.approx(on)
        assert tr.target_on_s[iv] == pytest.approx(on + lead)
        assert tr.interval_off_s[iv] == pytest.approx(on + lead + dur)
    nb = int(round(dur * sr))
    starts = [int(round(t * sr)) for t in tr.target_on_s]
    inside = np.zeros(tr.n_samples, bool)
    for i0 in starts:
        inside[i0:i0 + nb] = True
    for b in range(len(cfg.bands_hz)):                       # every band: the three final bursts
        assert not np.any(stem[b][~inside])
        assert all(np.any(stem[b][i0:i0 + nb]) for i0 in starts)
    tone = stem[-1]
    i0 = starts[tr.signal_interval - 1]
    assert np.any(tone[i0:i0 + nb]) and not np.any(np.delete(tone, np.arange(i0, i0 + nb)))
    assert np.allclose(buf[:, 0], stem.sum(axis=0), atol=1e-6)
    # comodulated bands rise and fall together in every burst, random ones do not
    lv = np.array([[10 * np.log10(np.mean(stem[b][i0:i0 + nb] ** 2)) for b in range(5)]
                   for i0 in starts])
    rel = lv - lv.mean(axis=0)                               # burst-to-burst change per band
    if env == "co":
        assert np.ptp(rel, axis=1).max() < 0.5
    else:
        assert np.ptp(rel, axis=1).max() > 1.0


def test_a_p0_trial_passes_the_seed_check():
    items = [it for it in audit.planned(EXP1E, SEED, attempts=(0,))
             if it["phase"] == "main" and it["cond"].arrangement == NO_PRECURSORS][:4]
    assert {it["cond"].name for it in items} <= {"co_none_0", "rand_none_0"} and items
    for it in items:
        assert audit.check_trial(EXP1E, it)["problems"] == []


def test_p0_is_never_used_for_examples_training_practice_or_easy_trials():
    assert sync_condition(EXP1E, "co").name == "co_sync_0"
    assert sync_condition(EXP1E, "rand").name == "rand_sync_0"
    phases = {it["phase"] for it in audit.planned(EXP1E, SEED, attempts=(0,))
              if it["cond"].arrangement == NO_PRECURSORS}
    assert phases == {"main"}


def test_p0_needs_dt_0_with_co_or_rand_and_cannot_be_rated():
    for bad in ((("co", "none", 5.0, 1),), (("ref", "none", 0.0, 1),)):
        with pytest.raises(ConfigError):
            validate(EXP1E.replace(conditions=EXP1E.conditions + bad))
    with pytest.raises(ConfigError):
        validate(EXP1E.replace(ratings=(("none", 0.0),), rating_reps=1))
    only_p0 = (("co", "none", 0.0, 1), ("rand", "none", 0.0, 1), ("co", "frozen", 5.0, 1),
               ("rand", "frozen", 5.0, 1))
    with pytest.raises(ConfigError):                         # easy trials need co sync, not P0
        validate(EXP1E.replace(conditions=only_p0))


def test_a_p0_trial_is_shorter_by_the_precursors():
    full, p0 = trial_seconds(EXP1E), trial_seconds(EXP1E, cond=P0["co"])
    assert full - p0 == pytest.approx(3 * EXP1E.n_precursors * EXP1E.noi_ms / 1000)
    assert trial_seconds(EXP1E, cond=EXP1E.condition_list()[0]) == full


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


def test_a_session_with_p0_runs_and_the_analysis_pairs_p0_with_its_own_baseline(tmp_path):
    cfg = EXP1E.replace(trials_per_track=8)
    w = Writer(tmp_path / "s", {"config": cfg.to_dict(), "code": "T1", "session_seed": SEED})
    screens = _run(Experiment(cfg, w, SEED))
    main_screen = next(s for s in screens if s.name == "main")
    assert main_screen.body.endswith(T["main_p0"])
    rows = [x["row"] for x in read_jsonl(tmp_path / "s" / "trials.jsonl")]
    main = [r for r in rows if r["phase"] == "main" and r["status"] == "ok"]
    for name in ("co_none_0", "rand_none_0"):
        assert sum(r["condition"] == name for r in main) == 8
    s = summarize(tmp_path / "s")
    th, cmr, con = s["thresholds_db"], s["cmr_db"], s["contrasts_db"]
    assert cmr["none_0"] == pytest.approx(th["rand_none_0"] - th["co_none_0"])
    assert cmr["sync_0"] == pytest.approx(th["rand_sync_0"] - th["co_sync_0"])
    assert con["cmr_vs_p0_sync_0_db"] == pytest.approx(cmr["sync_0"] - cmr["none_0"])
    assert con["cmr_vs_p0_frozen_40_db"] == pytest.approx(cmr["frozen_40"] - cmr["none_0"])
    assert con["co_vs_p0_frozen_40_db"] == pytest.approx(th["co_frozen_40"] - th["co_none_0"])
    assert con["random_baseline_shift_none_0_db"] == pytest.approx(th["rand_none_0"] - th["rand_sync_0"])
    assert "cmr_drop_none_0_db" not in con and "cmr_vs_p0_none_0_db" not in con
    assert "none_0" in describe(s)


def test_older_presets_show_no_p0_line_on_the_main_screen(tmp_path):
    cfg = EXP1D.replace(trials_per_track=8)
    w = Writer(tmp_path / "d", {"config": cfg.to_dict(), "code": "T1", "session_seed": SEED})
    body = next(s for s in _run(Experiment(cfg, w, SEED)) if s.name == "main").body
    assert T["main_p0"] not in body and "short breaks." in body


# ------------------------------------------------------------------- exp1f: P0 as a final block
EXP1F = validate(Config.load(CONFIGS / "tcmr_exp1f.json"))


def test_exp1f_is_exp1c_then_a_p0_block():
    assert EXP1C.hash() == "88f99b787a2fba3e" and EXP1F.hash() == "5d83097cb4b2dec7"
    assert EXP1F.replace(name=EXP1C.name, conditions=EXP1C.conditions, p0_last=False) == EXP1C
    from tcmr.procedure import make_order
    oc, of = make_order(EXP1C, SEED), make_order(EXP1F, SEED)
    assert of[:len(oc)] == oc                                 # the main block: exp1c's order
    tail = of[len(oc):]
    assert sorted(tail) == [11] * 32 + [12] * 32
    assert all(a != b for a, b in zip(tail, tail[1:]))


def test_exp1f_session_runs_the_p0_block_last(tmp_path):
    cfg = EXP1F.replace(trials_per_track=8)
    w = Writer(tmp_path / "f", {"config": cfg.to_dict(), "code": "T1", "session_seed": SEED})
    screens = _run(Experiment(cfg, w, SEED))
    assert T["main_p0"] not in next(s for s in screens if s.name == "main").body
    assert [s.name for s in screens].count("p0_block") == 1
    rows = [x["row"] for x in read_jsonl(tmp_path / "f" / "trials.jsonl")]
    main = [r for r in rows if r["phase"] == "main" and r["status"] == "ok"]
    n = 11 * 8
    assert all(r["condition"] not in ("co_none_0", "rand_none_0") for r in main[:n])
    assert {r["condition"] for r in main[n:]} == {"co_none_0", "rand_none_0"} and len(main) == n + 16
    assert "none_0" in summarize(tmp_path / "f")["cmr_db"]


def test_p0_last_needs_p0_and_no_easy_trials():
    with pytest.raises(ConfigError):
        validate(EXP1C.replace(p0_last=True))
    with pytest.raises(ConfigError):
        validate(EXP1F.replace(easy_trials=4))
