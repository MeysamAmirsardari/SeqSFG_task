"""tcmr, 2026-12-02: easy trials in the main part (exp1d). Four loud comodulated-sync trials, one in
each quarter, shown as main trials; a wrong answer asks for attention. They change no main trial."""
import os
import time
from pathlib import Path

import pytest

from tcmr.analysis import describe, summarize
from tcmr.config import Config, ConfigError, validate
from tcmr.procedure import easy_positions
from tcmr.session import Experiment, Play, Result, Writer, main_minutes, trial_seconds
from tsync.logbook import read_jsonl

CONFIGS = Path(__file__).resolve().parents[1] / "tcmr" / "configs"
EXP1C = validate(Config.load(CONFIGS / "tcmr_exp1c.json"))
EXP1D = validate(Config.load(CONFIGS / "tcmr_exp1d.json"))
SHORT = EXP1D.replace(trials_per_track=8)          # 88 main trials: an easy one in every 22
SEED = 20261227


def _run(exp, answer, resume_key="space"):
    """Drive a session script to its end. Returns what it showed, in order: ("screen", name) or
    (phase, seed) for every sound."""
    seq, gen = [], exp.script()
    act = next(gen)
    try:
        while True:
            if isinstance(act, Play):
                seq.append((act.trial.phase, tuple(act.trial.seed)))
                act = gen.send(answer(act))
            else:
                seq.append(("screen", act.name))
                act = gen.send({"values": {}} if act.kind == "form" else {"key": act.keys[0]})
    except StopIteration:
        pass
    return seq


def _answers(wrong_easy=(), plays=None):
    """Right outside the main part; in it, right or wrong by the sound itself, so the same main
    trial gets the same answer in every run; easy trials in wrong_easy are answered wrong."""
    def answer(play):
        if plays is not None:
            plays.append(play)
        s = play.trial.signal_interval
        if play.mode != "respond":
            return Result(status="ok")
        if play.trial.phase == "easy":
            right = play.trial.seed[2] not in wrong_easy
        else:
            right = play.trial.phase != "main" or int(play.sha[:8], 16) % 4 != 0
        return Result(status="ok", response=s if right else s % 3 + 1, rt_ms=600.0)
    return answer


def _session(tmp_path, name, cfg, wrong_easy=(), attention=True, plays=None):
    w = Writer(tmp_path / name, {"config": cfg.to_dict(), "code": "T1", "session_seed": SEED})
    seq = _run(Experiment(cfg, w, SEED, attention=attention), _answers(wrong_easy, plays))
    rows = [x["row"] for x in read_jsonl(tmp_path / name / "trials.jsonl")]
    ev = [e for e in read_jsonl(tmp_path / name / "events.jsonl") if e.get("event") == "attention_alert"]
    return seq, rows, ev


# ------------------------------------------------------------------------------------ the preset
def test_exp1d_is_exp1c_with_four_easy_trials_that_add_under_30_s():
    assert EXP1C.hash() == "88f99b787a2fba3e" and EXP1C.easy_trials == 0     # exp1c is unchanged
    assert EXP1D.replace(name=EXP1C.name, easy_trials=0) == EXP1C
    assert EXP1D.hash() != EXP1C.hash()
    assert EXP1D.easy_trials == 4 and EXP1D.easy_db == EXP1D.max_db == 85.0
    assert EXP1D.easy_trials * trial_seconds(EXP1D) <= 30.0
    assert (main_minutes(EXP1D) - main_minutes(EXP1C)) * 60 <= 30.0
    for bad in (dict(easy_trials=9), dict(easy_trials=-1), dict(easy_db=90.0),
                dict(trials_per_track=4)):                 # 44 main trials: too few for 4
        with pytest.raises(ConfigError):
            validate(EXP1D.replace(**bad))


def test_one_easy_trial_per_quarter_never_in_the_first_round_or_right_after_a_break():
    total, n = EXP1D.n_tracks * EXP1D.trials_per_track, EXP1D.n_tracks
    brk = n * EXP1D.break_every_rounds
    seen = set()
    for seed in range(20261227, 20261251):
        pos = easy_positions(EXP1D, seed)
        assert pos == easy_positions(EXP1D, seed)                     # fixed by the seed
        assert [p * 4 // total for p in pos] == [0, 1, 2, 3]
        assert all(p >= n and p % brk for p in pos)
        seen.add(tuple(pos))
    assert len(seen) > 20                                            # not the same places for all
    assert easy_positions(EXP1C, SEED) == []


# ------------------------------------------------------------------------------------ the session
def test_easy_trials_are_loud_co_sync_trials_and_only_a_miss_asks_for_attention(tmp_path):
    plays = []
    seq, rows, ev = _session(tmp_path, "easy", SHORT, wrong_easy=(1, 3), plays=plays)
    easy = [x for x in rows if x["phase"] == "easy"]
    assert [x["index"] for x in easy] == [0, 1, 2, 3]
    assert all(x["condition"] == "co_sync_0" and x["level_db"] == 85.0 and x["track"] is None
               and x["status"] == "ok" for x in easy)
    assert [x["correct"] for x in easy] == [True, False, True, False]
    # each comes right before its main trial and looks like one
    pos = easy_positions(SHORT, SEED)
    for x, p in zip(easy, pos):
        nxt = rows[rows.index(x) + 1]
        assert nxt["phase"] == "main" and nxt["index"] == p
    shown = [pl for pl in plays if pl.trial.phase == "easy"]
    nexts = [plays[plays.index(pl) + 1] for pl in shown]
    assert all(pl.label == "Main part" and pl.mode == "respond" and pl.feedback for pl in shown)
    assert [pl.progress for pl in shown] == [nx.progress for nx in nexts]
    # a miss: the attention screen right after it; a hit: straight on
    after = [seq[seq.index(("easy", (SEED, 9, q, 0))) + 1] for q in range(4)]
    assert [a == ("screen", "attention") for a in after] == [False, True, False, True]
    easy_ev = [e for e in ev if e["trigger"] == "easy"]
    assert [(e["easy_trial"], e["main_trial"]) for e in easy_ev] == [(1, pos[1]), (3, pos[3])]


def test_the_main_part_is_the_same_trial_for_trial_with_or_without_easy_trials(tmp_path):
    _, rows, _ = _session(tmp_path, "with", SHORT, wrong_easy=(0, 1, 2, 3))
    _, rows0, ev0 = _session(tmp_path, "without", SHORT.replace(easy_trials=0))
    key = lambda rr: [(x["index"], x["track"], x["seed"], x["level_db"], x["sha256"], x["correct"])
                      for x in rr if x["phase"] != "easy"]
    assert key(rows) == key(rows0) and sum(x["phase"] == "main" for x in rows) == 88
    assert not [x for x in rows0 if x["phase"] == "easy"]
    assert not [e for e in ev0 if e["trigger"] == "easy"]


def test_without_attention_alerts_the_easy_trials_still_play_but_never_alert(tmp_path):
    seq, rows, ev = _session(tmp_path, "off", SHORT, wrong_easy=(0, 1, 2, 3), attention=False)
    assert sum(x["phase"] == "easy" for x in rows) == 4
    assert ("screen", "attention") not in seq and not ev


def test_an_easy_trial_is_played_once_across_a_resume(tmp_path):
    _, rows, _ = _session(tmp_path, "full", SHORT)
    easy = [x for x in rows if x["phase"] == "easy"]
    cut = rows.index(easy[1])
    later = [x for x in rows[cut + 1:] if x["phase"] == "main"]
    for name, kept, first in (
            ("quit_in_it", rows[:cut] + [dict(easy[1], status="aborted", reason="operator_quit",
                                              response=None, correct=None)], 1),
            ("quit_before", rows[:cut], 0)):
        exp = Experiment(SHORT, Writer(tmp_path / name, {"config": SHORT.to_dict()}), SEED,
                         resume_rows=kept)
        seq = _run(exp, _answers())
        assert seq[0] == ("screen", "resume")
        assert seq[1] == ("easy", (SEED, 9, 1, first))       # the interrupted one, drawn anew
        assert seq[2] == ("main", tuple(int(v) for v in later[0]["seed"].split("-")))
        assert [s for ph, s in seq if ph == "easy"] == [(SEED, 9, 1, first), (SEED, 9, 2, 0),
                                                        (SEED, 9, 3, 0)]


# ----------------------------------------------------------------------- the check and the summary
def test_the_seed_check_draws_and_checks_the_easy_trials():
    from tcmr import audit
    items = [it for it in audit.planned(EXP1D, SEED) if it["phase"] == "easy"]
    assert [it["seed"] for it in items] == [(SEED, 9, q, a) for q in range(4) for a in (0, 1)]
    assert all(it["levels"] == (85.0,) and it["cond"].name == "co_sync_0" for it in items)
    assert not [it for it in audit.planned(EXP1C, SEED) if it["phase"] == "easy"]
    assert audit.check_trial(EXP1D, items[0])["problems"] == []


def test_the_summary_counts_the_easy_trials_and_flags_a_miss(tmp_path):
    _session(tmp_path, "s", SHORT, wrong_easy=(2,))
    s = summarize(tmp_path / "s")
    assert s["easy_correct"] == [3, 4] and s["main_trials"] == [88, 88]
    assert any(f.startswith("easy trials: 1 of 4 wrong") for f in s["flags"])
    assert "easy trials 3/4 right" in describe(s)
    _session(tmp_path, "clean", SHORT)
    s = summarize(tmp_path / "clean")
    assert s["easy_correct"] == [4, 4] and not any("easy" in f for f in s["flags"])


# ------------------------------------------------------------------------------------------ the app
def test_in_the_app_an_easy_trial_left_unanswered_is_played_again_and_a_miss_alerts(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt
    from tcmr.app import Runner, Window
    from tsync.selftest import SilentEngine

    cfg = validate(Config().replace(trials_per_track=2, n_precursors=1, practice_levels_db=(80.0,),
                                    practice_min_correct=1, ratings=(), rating_reps=0, ready_ms=30,
                                    feedback_ms=30, blank_ms=30, isi_ms=100.0, break_every_rounds=1,
                                    easy_trials=1))
    w = Writer(tmp_path / "s", {"config": cfg.to_dict(), "code": "BOT"})
    exp = Experiment(cfg, w, 11, attention=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = Window()
    win.resize(1000, 700)
    win.show()
    done = {}
    r = Runner(win, exp, SilentEngine(cfg.sample_rate), None, lambda why: done.update(why=why),
               read_volume=lambda: {"output_volume": 50, "muted": False, "readable": True},
               no_answer_s=0.3)
    keys = {"space": Qt.Key.Key_Space, "escape": Qt.Key.Key_Escape,
            "1": Qt.Key.Key_1, "2": Qt.Key.Key_2, "3": Qt.Key.Key_3}

    def press(k):
        QtWidgets.QApplication.sendEvent(win, QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, keys[k], Qt.KeyboardModifier.NoModifier,
            k if len(k) == 1 else ""))

    st = {"last": None, "silenced": None, "screens": []}

    def bot():
        s = r.state
        if s == "form":
            for f in win.form.fields:
                wd = win.form.widgets[f["name"]]
                if f["type"] == "int":
                    wd.setValue(int(f.get("min", 0)) + 4)
                elif f["type"] == "choice":
                    wd.setCurrentIndex(1)
            win.form.try_submit()
        elif s == "overlay":
            press("space")
        elif s == "screen":
            if not st["screens"] or st["screens"][-1] != r.action.name:
                st["screens"].append(r.action.name)
            press(r.action.keys[0] if r.action.keys[0] in keys else "space")
        elif s == "respond" and st["last"] is not r.play:
            right = r.play.trial.signal_interval
            if r.play.trial.phase == "easy":
                if st["silenced"] is None:
                    st["silenced"] = r.play               # no answer the first time
                if st["silenced"] is r.play:
                    return
                st["last"] = r.play
                press(str(right % 3 + 1))                # then a wrong one
                return
            st["last"] = r.play
            press(str(right))

    t = QtCore.QTimer()
    t.timeout.connect(bot)
    t.start(15)
    QtCore.QTimer.singleShot(10, r.start)
    t_end = time.time() + 180
    while "why" not in done and time.time() < t_end:
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.002)
    t.stop()
    assert done.get("why") == "complete"
    ev = [e for e in read_jsonl(tmp_path / "s" / "events.jsonl") if e.get("event") == "attention_alert"]
    assert [e["trigger"] for e in ev] == ["no_answer", "easy"]
    assert "attention" in st["screens"]
    rows = [x["row"] for x in read_jsonl(tmp_path / "s" / "trials.jsonl")]
    easy = [x for x in rows if x["phase"] == "easy"]
    assert [(x["status"], x["reason"], x["attempt"], x["correct"]) for x in easy] == \
        [("aborted", "attention", 0, None), ("ok", "", 1, False)]
    assert sum(1 for x in rows if x["phase"] == "main" and x["status"] == "ok") == 16
