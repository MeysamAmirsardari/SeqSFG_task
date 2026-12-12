"""The session as a script (a generator), plus the on-disk log. Shared by the app and the simulator.

The script yields Screen or Play and receives what happened. It owns every decision (which track,
which level, repeats after a pause or an audio fault, the rating block) and writes every trial to
disk (fsync) before asking for the next one, so a crash loses at most the trial in flight and a
session can resume where it stopped.

The practice gate (cfg.practice_min_correct): a listener with fewer correct practice trials than
that is stopped right after the practice. The session is closed as "practice_failed", the screen
only thanks the listener, and the main part never starts; such a session cannot be resumed.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np

from tsync.logbook import now_iso, read_jsonl, write_json_atomic
from tsync.text import QUESTIONNAIRE

from .config import (ARRANGEMENTS, NO_PRECURSORS, PATTERNS, Condition, Config, is_shift,
                     sync_condition, uses_orders)
from .procedure import Track, easy_positions, make_order, make_tracks, rest_points
from .stimulus import build, order_code, sha256

FIELDS = ["row", "phase", "index", "attempt", "status", "reason", "condition", "envelope",
          "arrangement", "dt_ms", "orders", "tone_hz", "track", "track_trial", "level_db",
          "signal_interval",
          "response", "correct", "rating", "rt_ms", "step_db", "reversal", "next_level_db",
          "seed", "sha256", "onset_error_ms", "underflows", "volume", "muted", "wall", "t_s"]


@dataclass
class Screen:
    name: str
    title: str = ""
    body: str = ""
    keys: Tuple[str, ...] = ("space",)
    kind: str = "message"            # message | form | alert | end
    fields: Tuple[dict, ...] = ()
    min_s: float = 0.0
    progress: Optional[float] = None


@dataclass
class Play:
    trial: object
    buffer: np.ndarray
    sha: str
    mode: str = "respond"            # respond | listen | rate
    feedback: bool = True
    label: str = ""
    progress: Optional[float] = None
    caption: str = ""


@dataclass
class Result:
    status: str = "ok"
    reason: str = ""
    response: Optional[int] = None
    rt_ms: Optional[float] = None
    keys: List[dict] = field(default_factory=list)
    audio: dict = field(default_factory=dict)
    system: dict = field(default_factory=dict)


class Writer:
    def __init__(self, folder: Path, meta: dict, resume: bool = False, fields=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.t0 = time.perf_counter()
        mp = self.folder / "session.json"
        if resume:
            self.meta = json.loads(mp.read_text())
            self.meta.setdefault("resumes", []).append(now_iso())
            self.meta["status"] = "running"
        else:
            if mp.exists():
                raise FileExistsError(f"{self.folder} already holds a session")
            self.meta = dict(meta, status="running", created=now_iso())
        self.save()
        new = not (self.folder / "trials.csv").exists()
        names = list(fields) if fields else FIELDS
        if not new:                                   # a log started under an older column list
            with open(self.folder / "trials.csv", newline="") as fh:   # keeps its own header
                names = next(csv.reader(fh), names) or names
        self._csv_f = open(self.folder / "trials.csv", "a", newline="")
        self._csv = csv.DictWriter(self._csv_f, fieldnames=names, extrasaction="ignore")
        if new:
            self._csv.writeheader()
        self._js = open(self.folder / "trials.jsonl", "a")
        self._ev = open(self.folder / "events.jsonl", "a")
        self.rows = len(read_jsonl(self.folder / "trials.jsonl"))
        self.closed = False

    @staticmethod
    def _sync(f):
        f.flush()
        os.fsync(f.fileno())

    def save(self):
        write_json_atomic(self.folder / "session.json", self.meta)

    def event(self, what: str, /, **kw):
        if self.closed:
            return
        self._ev.write(json.dumps({"t": now_iso(), "event": what, **kw}, default=str) + "\n")
        self._sync(self._ev)

    def trial(self, row: dict, detail: dict):
        self.rows += 1
        row = dict(row, row=self.rows, wall=now_iso(), t_s=round(time.perf_counter() - self.t0, 3))
        self._js.write(json.dumps(dict(detail, row=row), default=float) + "\n")
        self._sync(self._js)
        self._csv.writerow({k: ("" if v is None else v) for k, v in row.items()})
        self._sync(self._csv_f)

    def close(self, status: str):
        if self.closed:
            return
        self.meta.update(status=status, ended=now_iso())
        self.save()
        self.closed = True
        for f in (self._csv_f, self._js, self._ev):
            try:
                self._sync(f)
                f.close()
            except (OSError, ValueError):
                pass


# OURS (2026-12-02): attention alerts in the main part, on in `tcmr run` unless --no-attention.
# Neither changes a sound or the trial plan, so a preset keeps its hash. The screen only asks for
# attention and focus; it never says what prompted it.
ATTENTION_NO_ANSWER_S = 5.0     # no answer this long after the third sound: the app stops the trial,
                                # asks for focus and plays it again after Space (as after a pause)
ATTENTION_WINDOW = 20           # main trials in a row with at most ATTENTION_MAX_RIGHT right: a
ATTENTION_MAX_RIGHT = 6         # pause asking for focus. Simulated attentive listeners: 1.7% of
                                # sessions see one; 60 trials of random answers: 96% caught
ATTENTION_MIN_S = 1.5           # Space continues only after this long


def attention_meta(on: bool) -> dict:
    return {"on": bool(on), "no_answer_s": ATTENTION_NO_ANSWER_S, "window": ATTENTION_WINDOW,
            "max_right": ATTENTION_MAX_RIGHT, "since": "2026-12-02"}


T = {
    "intro1": ("Listening for a tone in noise",
               "Each trial has three sounds, one after the other. Each is about a second of "
               "pulsing, rushing noise and ends with one last pulse.\n\nIn ONE of the three, a "
               "steady beep (a pure tone) is hidden in that last pulse. Your task: say which of the "
               "three had the beep."),
    "intro2": ("How to answer",
               "The three boxes on the screen light up in turn, one for each sound.\n\n"
               "Press 1, 2 or 3 (or ← ↓ →) for the sound with the beep. After each "
               "answer you will see whether it was right.\n\nThe beep gets quieter when you are "
               "right and louder when you are wrong, so many trials will be hard. When you are not "
               "sure, guess. Press Space or P at any time to pause; during a trial, the pause "
               "comes right after your answer."),
    "examples": ("Two examples", "Listen: the beep is easy to hear in these. The box with the "
                 "beep is marked after each example."),
    "practice": ("Practice", "Eight practice trials. Answer with 1, 2 or 3."),
    "warmup": ("Training", "{n} training trials with feedback, to get used to the sounds. They do not "
               "count. Answer with 1, 2 or 3."),
    "practice_after_warmup": ("Practice", "Now eight practice trials. Answer with 1, 2 or 3."),
    "practice_again": ("Practice", "That practice did not go well enough yet.\n\nExperimenter: press "
                       "Enter to run the eight practice trials once more ({left} left), or Q to stop."),
    "practice_again_override": ("Practice", "That practice did not go well enough yet.\n\nExperimenter: "
                                "press Enter to run the eight practice trials once more ({left} left), "
                                "C to start the main part anyway, or Q to stop."),
    "practice_override": ("Practice", "That practice did not go well enough.\n\nExperimenter: press C to "
                          "start the main part anyway, or Q to stop."),
    "practice_rerun": ("Practice again", "Eight practice trials, once more. Answer with 1, 2 or 3."),
    "main": ("The main part", "About {minutes} minutes, with {breaks} short breaks."),
    "main_p0": "\n\nSome trials are shorter: each of the three sounds is just that last pulse. "
               "The task is the same: which one had the beep?",       # P0 presets only
    "rest": ("Short break", "Take a moment. Press Space when you are ready."),
    "p0_block": ("Last part", "Almost done. In this last part each of the three sounds is just the final "
                 "pulse, with no pulses before it. The task is the same: which sound had the beep? "
                 "Press Space when you are ready."),                     # p0_last presets only
    "short_block": ("Last part", "Almost done. In this last part the three sounds are shorter, with "
                    "fewer pulses before the last one. The task is the same: which sound had the "
                    "beep? Press Space when you are ready."),            # short_last presets only
    "attention": ("Please stay focused", "Please give the listening task your full attention."),
    # OURS (2026-12-09): a pause asked for once a sound has started comes after the answer
    # (app.Runner._pause_request); the response prompt says so. (respond, rate)
    "pause_after": ("Answer first (1, 2 or 3). The pause comes right after.",
                    "Answer first (1 to 5). The pause comes right after."),
    "rate": ("Last part: how did the noise sound?",
             "You will hear single noise sequences, without a beep. After each one, tell us how it "
             "sounded:\n\n1 = one single sound that pulses together\n5 = separate layers that "
             "pulse on their own\n\nUse 2, 3 and 4 for in between. There are no right answers."),
    "end": ("Thank you!", "That is the end. Please let the experimenter know."),
    "stopped": ("Thank you!", "The practice is over. Please let the experimenter know."),
    "resume": ("Welcome back", "We will continue where you left off."),
}


def order_plan(cfg: Config, seed: int, n_intervals: int = 3) -> Dict[int, List[list]]:
    """The orders of every frozen track's trials, fixed by the session seed: per track, each of the
    24 orders once in every 8 trials (24 = 8 trials x 3 intervals), so the three intervals of a
    trial always get three different orders. A trial played again after a pause keeps its orders.
    A precursor sequence with a sheared precursor (A) gets a plan the same way (Exp 2), and so
    does a shift context (see shift_plan)."""
    pool = cfg.orders()
    plan: Dict[int, List[list]] = {}
    for t in make_tracks(cfg):
        if not uses_orders(t.cond.arrangement):
            continue
        rng = np.random.default_rng([int(seed), 43, t.id])
        if is_shift(t.cond.arrangement):
            plan[t.id] = shift_plan(cfg, t.cond.arrangement, rng, n_intervals)
            continue
        seq: List = []
        while len(seq) < cfg.trials_per_track * n_intervals:
            seq += [pool[i] for i in rng.permutation(len(pool))]
        plan[t.id] = [[list(o) for o in seq[k * n_intervals:(k + 1) * n_intervals]]
                      for k in range(cfg.trials_per_track)]
    return plan


def shift_plan(cfg: Config, arrangement: str, rng: np.random.Generator,
               n_intervals: int = 3) -> List[list]:
    """The patterns of one shift track's trials (shift1 .. shift4): half the trials move the K
    flankers earlier, half later (one direction per trial), in random order; within a direction
    every choice of K flankers equally often, and different in the intervals of a trial whenever
    there are at least as many choices as intervals (K = 1, 3: four choices; K = 2: six; K = 4:
    one, so every interval the same). With 32 trials: 12, 8, 12 and 48 intervals per choice and
    direction. Choices are dealt in blocks of whole shuffles, a block drawn again until no trial
    repeats a choice."""
    n = cfg.trials_per_track
    dirs = rng.permutation([-1] * (n // 2) + [1] * (n - n // 2))
    per_dir: Dict[int, List[list]] = {}
    for d in (-1, 1):
        pool = [o for o in cfg.order_pool(arrangement) if d in o]
        m = len(pool)
        block = m * n_intervals // math.gcd(m, n_intervals)       # whole shuffles, whole trials
        trials: List[list] = []
        need = int(np.sum(dirs == d))
        while len(trials) < need:
            while True:
                seq = [pool[i] for p in range(block // m) for i in rng.permutation(m)]
                chunk = [seq[k:k + n_intervals] for k in range(0, block, n_intervals)]
                if m < n_intervals or all(len(set(c)) == n_intervals for c in chunk):
                    break
            trials += [[list(o) for o in c] for c in chunk]
        per_dir[d] = trials[:need]
    used = {-1: 0, 1: 0}
    out = []
    for d in dirs:
        out.append(per_dir[int(d)][used[int(d)]])
        used[int(d)] += 1
    return out


PRACTICE_ROUND = 100      # practice trial index = round x 100 + trial (round 0, then re-runs 1, 2, ...)


def last_practice_round(rows) -> list:
    """The valid practice trials of the last round run (a re-run replaces the round before it)."""
    ok = [r for r in rows if r["phase"] == "practice" and r["status"] == "ok"]
    if not ok:
        return ok
    rnd = lambda r: int(r["index"]) // PRACTICE_ROUND
    last = max(rnd(r) for r in ok)
    return [r for r in ok if rnd(r) == last]


def practice_state(cfg: Config, rows) -> dict:
    """The practice block as it stands in a log: valid trials done, how many were right, and
    whether the gate is passed (always, when the configuration has none). Only the last round counts."""
    ok = last_practice_round(rows)
    n, need = len(cfg.practice_levels_db), int(cfg.practice_min_correct)
    right = sum(bool(r["correct"]) for r in ok)
    return {"correct": right, "trials": len(ok), "planned": n, "needed": need,
            "passed": need == 0 or (len(ok) >= n and right >= need)}


def resume_blocked(cfg: Config, meta: dict, rows) -> str:
    """Why a session must not be continued ('' if it may): the practice gate has to be passed in
    the session itself, so a session that stopped at or before the gate starts again as a new one."""
    if meta.get("status") == "complete":
        return "this session is complete"
    st = practice_state(cfg, rows)
    if st["passed"] or (meta.get("practice") or {}).get("overridden"):
        return ""
    if st["trials"] < st["planned"]:
        return (f"this session ended before the practice was finished ({st['trials']} of "
                f"{st['planned']} trials): start a new session instead")
    return (f"this session stopped at the practice gate ({st['correct']} of {st['trials']} correct, "
            f"{st['needed']} needed): it cannot be continued")


def trial_seconds(cfg: Config, overhead_s: float = 2.3, cond: Optional[Condition] = None) -> float:
    """One main trial: the sound (three intervals and the gaps) plus the box, answer, feedback and
    blank (2.3 s at a naive pace; P00 measured 1.9 s). With `cond`, that condition's trial: a P0
    trial (no precursors) is shorter."""
    lead = cfg.lead_ms if cfg.lead_ms is not None else max(
        [-min(cfg.offsets_ms(c.arrangement, c.dt_ms)) for c in cfg.condition_list()] + [0.0])
    n_pre = cfg.n_precursors if cond is None else cfg.precursors(cond.arrangement)
    span = lead + n_pre * cfg.noi_ms + cfg.burst_ms
    return (3 * span + 2 * cfg.isi_ms) / 1000 + overhead_s


def main_minutes(cfg: Config) -> float:
    per_round = sum(c.tracks * trial_seconds(cfg, cond=c) for c in cfg.condition_list())
    return (per_round * cfg.trials_per_track + cfg.easy_trials * trial_seconds(cfg)) / 60


class Experiment:
    def __init__(self, cfg: Config, writer: Writer, seed: int, amplitude=None,
                 resume_rows: Optional[List[dict]] = None, attention: bool = False):
        self.cfg, self.w, self.seed, self.amp = cfg, writer, int(seed), amplitude
        self.attention = bool(attention)       # the accuracy alert; the app does the no-answer one
        self.recent: List[bool] = []           # the last main trials, right or wrong
        self.tracks = make_tracks(cfg)
        self.order = make_order(cfg, self.seed)
        self.order_plan = order_plan(cfg, self.seed)
        self.easy_at = easy_positions(cfg, self.seed)   # the main trial each easy trial precedes
        self.easy_done: set = set()
        self.easy_attempts: Dict[int, int] = {}          # aborted tries of an easy trial (resume)
        self.co0 = sync_condition(cfg, "co")
        self.done = 0
        self.rated = 0
        self.first_attempt = 0             # attempt number of the first main trial after a resume
        self.resumed = resume_rows is not None
        overridden = bool(((getattr(writer, "meta", None) or {}).get("practice") or {}).get("overridden"))
        if self.resumed and not practice_state(cfg, resume_rows)["passed"] and not overridden:
            raise ValueError("the practice gate was not passed in this session: it cannot be resumed")
        if resume_rows:
            per: Dict[int, List[bool]] = {}
            for r in resume_rows:
                if r["phase"] == "main" and r["status"] == "ok":
                    per.setdefault(int(r["track"]), []).append(bool(r["correct"]))
                if r["phase"] == "rating" and r["status"] == "ok":
                    self.rated += 1
                if r["phase"] == "easy":
                    q = int(r["index"])
                    if r["status"] == "ok":
                        self.easy_done.add(q)
                    else:
                        self.easy_attempts[q] = self.easy_attempts.get(q, 0) + 1
            for t in self.tracks:
                t.__init__(cfg, t.cond, t.id)
                for c in per.get(t.id, []):
                    t.update(c)
            self.done = sum(len(v) for v in per.values())
            # the trial that was interrupted is drawn anew, as after a pause: its earlier attempts
            # (logged as aborted) were heard at least in part
            self.first_attempt = sum(1 for r in resume_rows if r["phase"] == "main"
                                     and r["status"] != "ok" and r["index"] == self.done)

    # ------------------------------------------------------------------------------------------
    def _play(self, phase, cond, level, sd, *, mode="respond", label="", progress=None,
              n_intervals=3, signal_interval=None, caption="", orders=None):
        tr, buf = build(self.cfg, cond, level, sd, phase=phase, n_intervals=n_intervals,
                        signal_interval=signal_interval, amplitude=self.amp, orders=orders)
        return Play(tr, buf, sha256(buf), mode, mode == "respond", label, progress, caption)

    def _log(self, play: Play, res: Result, index, attempt, track=None, step=None, rating=None):
        tr = play.trial
        correct = (res.response == tr.signal_interval) if (play.mode == "respond"
                                                           and res.status == "ok") else None
        a, s = res.audio, res.system
        row = {"phase": tr.phase, "index": index, "attempt": attempt, "status": res.status,
               "reason": res.reason, "condition": tr.condition, "envelope": tr.envelope,
               "arrangement": tr.arrangement, "dt_ms": tr.dt_ms,
               "orders": order_code(tr.slots) if getattr(tr, "slots", None) else None,
               "tone_hz": getattr(tr, "tone_hz", None),
               "track": track.id if track else None,
               "track_trial": step.index if step else None, "level_db": tr.level_db,
               "signal_interval": tr.signal_interval, "response": res.response,
               "correct": correct, "rating": rating, "rt_ms": res.rt_ms,
               "step_db": step.step_db if step else None,
               "reversal": step.reversal if step else None,
               "next_level_db": step.next_level_db if step else None,
               "seed": "-".join(map(str, tr.seed)), "sha256": play.sha,
               "onset_error_ms": a.get("onset_error_ms"), "underflows": a.get("underflows"),
               "volume": s.get("output_volume"), "muted": s.get("muted")}
        self.w.trial(row, {"trial": tr.summary(), "result": asdict(res), "mode": play.mode})
        return correct

    def _until_ok(self, make, log, attempt: int = 0):
        while True:
            play = make(attempt)
            res = yield play
            if res.status != "ok":
                log(play, res, attempt)
                self.w.event("repeat", reason=res.reason)
                attempt += 1
                continue
            return play, res, attempt

    def _easy(self, i: int, total: int):
        """The easy trials due before main trial i (procedure.easy_positions): the comodulated sync
        condition at easy_db, shown as a main trial. A wrong answer asks for attention, as the
        other alerts do; the trial enters no track, no threshold and no accuracy window."""
        for q, p in enumerate(self.easy_at):
            if p > i or q in self.easy_done:
                continue
            make = lambda a, q=q: self._play("easy", self.co0, self.cfg.easy_db, (self.seed, 9, q, a),
                                             label="Main part", progress=i / total)
            play, res, att = yield from self._until_ok(
                make, lambda p_, r, a, q=q: self._log(p_, r, q, a), self.easy_attempts.get(q, 0))
            right = self._log(play, res, q, att)
            self.easy_done.add(q)
            if not right and self.attention:
                self.w.event("attention_alert", trigger="easy", easy_trial=q, main_trial=i)
                yield Screen("attention", *T["attention"], min_s=ATTENTION_MIN_S)

    # ------------------------------------------------------------------------------------------
    def script(self) -> Generator:
        cfg = self.cfg
        cmap = {c.name: c for c in cfg.condition_list()}
        co0, r0 = sync_condition(cfg, "co"), sync_condition(cfg, "rand")
        total = len(self.order)
        if not self.resumed:
            res = yield Screen("about", "A few questions first", "Press Enter when you are done.",
                               ("return",), "form", QUESTIONNAIRE)
            self.w.meta["participant_answers"] = (res or {}).get("values")
            self.w.save()
            for k in ("intro1", "intro2", "examples"):
                yield Screen(k, *T[k], min_s=1.5 if k != "examples" else 0)
            for i, (c, iv) in enumerate(((co0, 2), (r0, 3))):
                make = lambda a, i=i, c=c, iv=iv: self._play(
                    "example", c, cfg.example_db, (self.seed, 1, i, a), mode="listen", label="Example",
                    signal_interval=iv, caption=f"The beep was in sound {iv}")
                play, res, att = yield from self._until_ok(make, lambda p, r, a: self._log(p, r, i, a))
                self._log(play, res, i, att)
            if cfg.warmup_levels_db:                # training: feedback, never scored
                nw = len(cfg.warmup_levels_db)
                yield Screen("warmup", T["warmup"][0], T["warmup"][1].format(n=nw))
                for i, lvl in enumerate(cfg.warmup_levels_db):
                    c = co0 if i % 2 == 0 else r0
                    make = lambda a, i=i, c=c, lvl=lvl: self._play(
                        "warmup", c, lvl, (self.seed, 3, i, a), label=f"Training {i + 1} of {nw}",
                        progress=(i + 1) / nw)
                    play, res, att = yield from self._until_ok(make, lambda p, r, a: self._log(p, r, i, a))
                    self._log(play, res, i, att)
            yield Screen("practice", *T["practice_after_warmup" if cfg.warmup_levels_db else "practice"])
            need = int(cfg.practice_min_correct)
            rounds, override = [], False
            for rnd in range(1 + int(cfg.practice_reruns)):
                if rnd:
                    left = int(cfg.practice_reruns) - rnd + 1
                    k = "practice_again_override" if cfg.practice_override else "practice_again"
                    keys = ("return", "c", "q") if cfg.practice_override else ("return", "q")
                    ans = yield Screen("practice_again", T[k][0], T[k][1].format(left=left), keys, min_s=1.0)
                    key = (ans or {}).get("key")
                    if key == "c":
                        override = True
                        break
                    if key != "return":
                        self.w.event("practice_rerun_declined", round=rnd)
                        break
                    self.w.event("practice_rerun", round=rnd)
                    yield Screen("practice_rerun", *T["practice_rerun"])
                right = 0
                for i, lvl in enumerate(cfg.practice_levels_db):
                    c = co0 if i % 2 == 0 else r0
                    ix = rnd * PRACTICE_ROUND + i
                    make = lambda a, ix=ix, i=i, c=c, lvl=lvl: self._play(
                        "practice", c, lvl, (self.seed, 2, ix, a), label=f"Practice {i + 1} of "
                        f"{len(cfg.practice_levels_db)}", progress=(i + 1) / len(cfg.practice_levels_db))
                    play, res, att = yield from self._until_ok(make, lambda p, r, a, ix=ix: self._log(p, r, ix, a))
                    right += bool(self._log(play, res, ix, att))
                rounds.append(right)
                if right >= need:
                    break
            if right < need and cfg.practice_override and not override and len(rounds) == 1 + int(cfg.practice_reruns):
                ans = yield Screen("practice_override", *T["practice_override"], ("c", "q"), min_s=1.0)
                override = (ans or {}).get("key") == "c"
            self.w.meta["practice"] = {"correct": right, "trials": len(cfg.practice_levels_db),
                                       "needed": need, "passed": right >= need, "rounds": rounds}
            if override:
                self.w.meta["practice"]["overridden"] = True
                self.w.event("practice_gate_overridden", correct=right, needed=need, rounds=rounds)
            self.w.save()
            if right < need and not override:      # the gate: no main part for this listener
                self.w.event("practice_gate", correct=right, needed=need)
                self.w.close("practice_failed")
                yield Screen("stopped", *T["stopped"], ("escape",), "end")
                return
            n_breaks = len(rest_points(cfg)[0])
            p0 = any(c.arrangement == NO_PRECURSORS for c in cfg.condition_list())
            yield Screen("main", T["main"][0], T["main"][1].format(
                minutes=int(round(main_minutes(cfg) / 5.0) * 5) or 5, breaks=n_breaks)
                + (T["main_p0"] if p0 and not cfg.p0_last else ""))
        else:
            yield Screen("resume", *T["resume"])
        rests, block_start = rest_points(cfg)    # block_start: the final block (p0_last, short_last)
        rests = set(rests)
        last = "short_block" if cfg.short_last else "p0_block"
        while self.done < total:
            i = self.done
            if i == block_start and self.w.meta.get("last_break") != i:   # the final block
                self.w.meta["last_break"] = i
                self.w.event(last, main_trial=i)
                yield Screen(last, *T[last], min_s=5.0, progress=i / total)
            elif i in rests and self.w.meta.get("last_break") != i:
                self.w.meta["last_break"] = i
                yield Screen("rest", *T["rest"], min_s=5.0, progress=i / total)
            yield from self._easy(i, total)
            track = self.tracks[self.order[i]]
            k = len(track.steps)
            make = lambda a, track=track, k=k: self._play(
                "main", track.cond, track.level, (self.seed, 6, track.id, k, a),
                label="Main part", progress=i / total,
                orders=self.order_plan.get(track.id, [None] * (k + 1))[k])
            play, res, att = yield from self._until_ok(
                make, lambda p, r, a: self._log(p, r, i, a, track), self.first_attempt)
            self.first_attempt = 0
            step = track.update(res.response == play.trial.signal_interval)
            self._log(play, res, i, att, track, step)
            self.done += 1
            if self.attention:
                self.recent = (self.recent + [res.response == play.trial.signal_interval])[-ATTENTION_WINDOW:]
                if len(self.recent) == ATTENTION_WINDOW and sum(self.recent) <= ATTENTION_MAX_RIGHT:
                    self.w.event("attention_alert", trigger="accuracy", right=int(sum(self.recent)),
                                 of=ATTENTION_WINDOW, main_trial=i)
                    self.recent = []
                    yield Screen("attention", *T["attention"], min_s=ATTENTION_MIN_S)
        self.w.meta["tracks"] = {t.id: {"condition": t.cond.name, "final_level_db": t.level,
                                       "reversal_threshold_db": t.reversal_threshold(),
                                       "calls_above_max": t.calls_above_max}
                                 for t in self.tracks}
        self.w.save()
        # ratings: one sequence (precursors + final burst, no tone) per item
        items = [(a, d) for a, d in cfg.ratings for _ in range(cfg.rating_reps)]
        rng = np.random.default_rng([self.seed, 77])
        items = [items[j] for j in rng.permutation(len(items))]
        if self.rated < len(items):
            yield Screen("rate", *T["rate"], min_s=2.0)
        for j in range(self.rated, len(items)):
            a, d = items[j]
            c = Condition("co", a, d)
            make = lambda att, j=j, c=c: self._play(
                "rating", c, None, (self.seed, 8, j, att), mode="rate", n_intervals=1,
                label=f"Sound {j + 1} of {len(items)}")
            play, res, att = yield from self._until_ok(make, lambda p, r, a_: self._log(p, r, j, a_))
            self._log(play, res, j, att, rating=res.response)
        self.w.close("complete")
        yield Screen("end", *T["end"], ("escape",), "end")
