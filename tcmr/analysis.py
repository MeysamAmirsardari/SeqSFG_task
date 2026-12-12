"""Thresholds, CMR and the shear contrasts for one session; a table across sessions.

CMR is threshold(random) minus threshold(comodulated). Random baselines exist at sync and at
ascending 20 ms; zigzag 20 shares the ascending-20 baseline (same set of onset offsets), and
ascending 10 uses the mean of the two. The key contrasts do not need a baseline at all:
co_ascending_20 - co_sync (does shear cost release?) and co_zigzag_20 - co_ascending_20 (does
order matter?), both in dB of tone level (positive = harder).

Patterns (frozen, reordered; see config.py): each has its own random baseline at the same step.
Reported as well: the drop in CMR from sync to each step (positive = release lost) and, where both
exist at a step, frozen minus re-ordered CMR (positive = the repeating pattern kept more release),
with the same contrast on the comodulated thresholds alone.

No precursors (P0, arrangement `none`, from S114 / tcmr_exp1e, 2026-12-03): the final burst alone,
comodulated and random. Its CMR uses its own random baseline (rand_none_0), never an interpolated
one. Reported against it: cmr_vs_p0_{key} = CMR at {key} minus CMR at P0 (positive = the precursors
added release, negative = they took release away) and co_vs_p0_{key} = the comodulated threshold at
{key} minus co at P0 (positive = harder than with no precursors); random_baseline_shift_none_0 is
rand P0 minus rand sync.

Precursor sequences (Exp 2, plan B+, preset tcmr_exp2, 2026-12-08; see config.py). Each block has
one random reference, the all-S sequence of its length (rand_SSSSS_0 for five precursors, rand_S_0
for one), used for every comodulated sequence of that length unless it has its own: random
thresholds did not depend on precursor timing in Exp 1. Reported (dB, + = harder):

    shear_cost_{seq}_{dT}      co threshold minus co of the all-S sequence of the same length:
                               AAAAA (Exp 1's kept-vs-lost contrast), SSSSA (the last precursor
                               sheared), AAAAS (only the last one in sync), A (one precursor)
    switch_AAAAS_{dT}_vs_AAAAA co AAAAS minus co AAAAA: negative = one synchronous last precursor
                               gave release back (a mixed sequence against the uniform sequence of
                               its first letter, when that is not all-S)
    co_vs_full_{S...}_0        co of a shorter all-S sequence minus co SSSSS (fewer precursors,
                               measured in another block)
    random_baseline_shift_{S...}_0   the same for the random references

With one random reference per block, a CMR drop within a block equals the shear cost, so it is not
reported twice.

Shift contexts (Exp 2 alternative "how many flankers", preset tcmr_exp2k, 2026-12-08; see
config.py): K of the four flankers moved together by dT, K = 0 being co_sync_0. The random
reference at K is linear in K between the measured random conditions at the same dT (rand_sync_0
counts as K = 0; the preset measures K = 0 and K = 4). Reported (dB, + = harder):

    shear_cost_shiftK_{dT}     co with K flankers moved minus co_sync_0
    cmr_drop_shiftK_{dT}       CMR at sync minus CMR with K moved
    shift_cost_per_flanker_{dT}  the slope of the co threshold over K = 0..4 (least squares, with
                               at least three of them measured): release lost per flanker moved
    random_baseline_shift_shift4_{dT}  rand with all four moved minus rand_sync_0

The top of the level range (2026-11-15). A track cannot go above max_db, so a listener whose
threshold is near or above it is not measured like the others. Two things are reported:

    at_ceiling        conditions with a track on which the rule asked for more than max_db
                      CEILING_CALLS times or more (procedure.py): the threshold is at the top of
                      the range. The fitted value is kept.
    censored_at_max   conditions whose fitted threshold is above max_db, the highest level ever
                      played. Such a value is an extrapolation along the shared slope, so the
                      threshold is entered as max_db (a lower bound); the fitted value is kept
                      beside it. CMR and every contrast that uses it are then bounds, not estimates.

Both are flagged. Also flagged: a session that is not complete, a practice gate that was not
passed, a fit that did not converge, attention alerts, and a wrong answer on an easy trial (phase
"easy", 2026-12-02: the comodulated sync condition at easy_db; never part of a threshold).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from tsync.logbook import read_jsonl

from .config import NO_PRECURSORS, Condition, Config, is_sequence, shift_count, sync_condition
from .procedure import CEILING_CALLS, Track, fit


def summarize(folder: Path) -> dict:
    folder = Path(folder)
    meta = json.loads((folder / "session.json").read_text())
    cfg = Config.from_dict(meta["config"])
    rows = [r["row"] for r in read_jsonl(folder / "trials.jsonl")]
    main = [r for r in rows if r["phase"] == "main" and r["status"] == "ok"]
    data: Dict[str, tuple] = {}
    for r in main:
        L, C = data.setdefault(r["condition"], ([], []))
        L.append(r["level_db"])
        C.append(bool(r["correct"]))
    f = fit(data, lapse=cfg.lapse)
    th = f["thresholds_db"]
    censored = {k: v for k, v in th.items() if v > cfg.max_db}      # the fitted values, kept
    for k in censored:                                             # above every level played:
        th[k] = float(cfg.max_db)                                  # a lower bound from here on
    # with the tone's band randomised, a threshold per band as well (fewer trials each)
    by_band: Dict[str, float] = {}
    if len({r.get("tone_hz") for r in main}) > 1:
        bd: Dict[str, tuple] = {}
        for r in main:
            L, C = bd.setdefault(f"{r['condition']}@{r['tone_hz']:g}", ([], []))
            L.append(r["level_db"])
            C.append(bool(r["correct"]))
        by_band = fit(bd, lapse=cfg.lapse)["thresholds_db"]
    rev, calls, at_max = {}, {}, {}
    for tid in sorted({int(r["track"]) for r in main}):
        rs = [r for r in main if int(r["track"]) == tid]
        c = next(c for c in cfg.condition_list() if c.name == rs[0]["condition"])
        t = Track.replay(cfg, c, tid, [r["correct"] for r in rs])
        rev.setdefault(c.name, []).append(t.reversal_threshold())
        calls.setdefault(c.name, []).append(t.calls_above_max)
        at_max.setdefault(c.name, []).append(sum(1 for r in rs if r["level_db"] >= cfg.max_db))
    at_ceiling = {k: max(v) for k, v in calls.items() if max(v) >= CEILING_CALLS}

    def g(k):
        return th.get(k)

    def d(a, b):
        return None if g(a) is None or g(b) is None else g(a) - g(b)

    # random-envelope baseline at any step: measured where available, otherwise linear in dT
    # between the measured random conditions of the same arrangement (sync counts as dT = 0)
    def rand_at(arr, dt):
        if arr == NO_PRECURSORS:                  # P0: its own baseline, or none
            return th.get(f"rand_{NO_PRECURSORS}_0")
        pts = sorted({(0.0, th["rand_sync_0"])} if "rand_sync_0" in th else set())
        pts = sorted(set(pts) | {(c.dt_ms, th[c.name]) for c in cfg.condition_list()
                                 if c.envelope == "rand" and c.arrangement == arr and c.name in th})
        if not pts:
            return None
        xs, ys = zip(*pts)
        return float(np.interp(dt, xs, ys))

    def seq_rand(c):                              # Exp 2: the block's random reference
        own = f"rand_{c.arrangement}_{c.dt_ms:g}"
        return th[own] if own in th else th.get(f"rand_{'S' * len(c.arrangement)}_0")

    def shift_rand(c):                            # shift contexts: linear in K at the same dT
        pts = {0: th["rand_sync_0"]} if "rand_sync_0" in th else {}
        for r in cfg.condition_list():
            if r.envelope == "rand" and shift_count(r.arrangement) and r.dt_ms == c.dt_ms and r.name in th:
                pts[shift_count(r.arrangement)] = th[r.name]
        if not pts:
            return None
        ks = sorted(pts)
        return float(np.interp(shift_count(c.arrangement), ks, [pts[k] for k in ks]))

    cmr, contrasts = {}, {}
    co_sync = g("co_sync_0")
    co0 = sync_condition(cfg, "co")
    sync_key = f"{co0.arrangement}_{co0.dt_ms:g}" if co0 is not None else "sync_0"
    for c in cfg.condition_list():
        if c.envelope != "co" or c.name not in th:
            continue
        key = f"{c.arrangement}_{c.dt_ms:g}"
        if is_sequence(c.arrangement):            # precursor sequences (Exp 2)
            n = len(c.arrangement)
            r = seq_rand(c)
            cmr[key] = None if r is None else r - th[c.name]
            all_s = g(f"co_{'S' * n}_0")
            if "A" in c.arrangement and all_s is not None:
                contrasts[f"shear_cost_{key}_db"] = th[c.name] - all_s
            first = c.arrangement[0] * n
            if first != c.arrangement and "A" in first:
                u = g(f"co_{first}_{c.dt_ms:g}")
                if u is not None:
                    contrasts[f"switch_{key}_vs_{first}_db"] = th[c.name] - u
            if "A" not in c.arrangement and n < cfg.n_precursors and g(f"co_{'S' * cfg.n_precursors}_0") is not None:
                contrasts[f"co_vs_full_{key}_db"] = th[c.name] - th[f"co_{'S' * cfg.n_precursors}_0"]
            continue
        if shift_count(c.arrangement):            # K flankers moved (Exp 2, how many)
            r = shift_rand(c)
            cmr[key] = None if r is None else r - th[c.name]
            if co_sync is not None:
                contrasts[f"shear_cost_{key}_db"] = th[c.name] - co_sync
            continue
        arr = c.arrangement if c.arrangement == NO_PRECURSORS else "sync" if c.dt_ms == 0 else c.arrangement
        r = rand_at(arr, c.dt_ms)
        cmr[key] = None if r is None else r - th[c.name]
        if c.dt_ms > 0 and co_sync is not None:
            contrasts[f"shear_cost_{key}_db"] = th[c.name] - co_sync
    for dt in sorted({c.dt_ms for c in cfg.condition_list() if shift_count(c.arrangement)}):
        pts = [(0, co_sync)] if co_sync is not None else []
        pts += [(shift_count(c.arrangement), th[c.name]) for c in cfg.condition_list()
                if c.envelope == "co" and shift_count(c.arrangement) and c.dt_ms == dt and c.name in th]
        if len(pts) >= 3:
            contrasts[f"shift_cost_per_flanker_{dt:g}_db"] = float(np.polyfit(*zip(*pts), 1)[0])
    for c in cfg.condition_list():
        if c.envelope == "co" and c.arrangement == "zigzag" and c.name in th:
            a = g(f"co_ascending_{c.dt_ms:g}")
            if a is not None:
                contrasts[f"order_cost_zigzag_vs_ascending_{c.dt_ms:g}_db"] = th[c.name] - a
    p0 = f"{NO_PRECURSORS}_0"
    for key, v in list(cmr.items()):
        if key not in ("sync_0", p0) and v is not None and cmr.get("sync_0") is not None \
                and not is_sequence(key.rsplit("_", 1)[0]):
            contrasts[f"cmr_drop_{key}_db"] = cmr["sync_0"] - v
    for c in cfg.condition_list():            # against no precursors (P0), where it was measured
        key = f"{c.arrangement}_{c.dt_ms:g}"
        if c.envelope != "co" or key == p0 or c.name not in th:
            continue
        if cmr.get(key) is not None and cmr.get(p0) is not None:
            contrasts[f"cmr_vs_p0_{key}_db"] = cmr[key] - cmr[p0]
        if g(f"co_{p0}") is not None:
            contrasts[f"co_vs_p0_{key}_db"] = th[c.name] - th[f"co_{p0}"]
    for c in cfg.condition_list():
        if c.envelope == "co" and c.arrangement == "reordered":
            k_f, k_r = f"frozen_{c.dt_ms:g}", f"reordered_{c.dt_ms:g}"
            if cmr.get(k_f) is not None and cmr.get(k_r) is not None:
                contrasts[f"learning_cmr_frozen_minus_reordered_{c.dt_ms:g}_db"] = cmr[k_f] - cmr[k_r]
            if g(f"co_frozen_{c.dt_ms:g}") is not None and g(c.name) is not None:
                contrasts[f"learning_co_reordered_minus_frozen_{c.dt_ms:g}_db"] = \
                    th[c.name] - th[f"co_frozen_{c.dt_ms:g}"]
    for c in cfg.condition_list():
        if c.envelope == "rand" and (c.dt_ms > 0 or c.arrangement == NO_PRECURSORS) \
                and c.name in th and "rand_sync_0" in th:
            contrasts[f"random_baseline_shift_{c.arrangement}_{c.dt_ms:g}_db"] = \
                th[c.name] - th["rand_sync_0"]
    full_rand = f"rand_{'S' * cfg.n_precursors}_0"
    for c in cfg.condition_list():            # Exp 2: the random reference of a shorter block
        if c.envelope == "rand" and is_sequence(c.arrangement) and c.name in th \
                and c.name != full_rand and full_rand in th:
            contrasts[f"random_baseline_shift_{c.arrangement}_{c.dt_ms:g}_db"] = th[c.name] - th[full_rand]
    cmr.setdefault(sync_key, None)
    # the standard CMR reference: the tone's band alone (no flanking bands)
    cmr_ref = {}
    if "ref_sync_0" in th:
        for c in cfg.condition_list():
            if c.envelope in ("co", "rand") and c.name in th:
                cmr_ref[c.name] = th["ref_sync_0"] - th[c.name]
    ratings: Dict[str, List[int]] = {}
    for r in rows:
        if r["phase"] == "rating" and r["status"] == "ok":
            ratings.setdefault(f"{r['arrangement']}_{r['dt_ms']:g}", []).append(r["rating"])
    from .session import last_practice_round
    prac = last_practice_round(rows)
    n_rounds = len({int(r["index"]) // 100 for r in rows if r["phase"] == "practice" and r["status"] == "ok"})
    n_right = sum(bool(r["correct"]) for r in prac)
    flags = []
    planned = cfg.n_tracks * cfg.trials_per_track
    if meta.get("status") != "complete":
        flags.append(f"the session is not complete (status {meta.get('status')}): {len(main)} of "
                     f"{planned} main trials")
    need = int(cfg.practice_min_correct)
    gate = None if need == 0 else bool(len(prac) >= len(cfg.practice_levels_db) and n_right >= need)
    overridden = bool((meta.get("practice") or {}).get("overridden"))
    if gate is False and overridden:
        flags.append(f"practice gate NOT passed ({n_right} of {len(prac)} correct, {need} needed): the "
                     f"experimenter started the main part anyway; report this listener separately")
    elif gate is False:
        flags.append(f"practice gate not passed: {n_right} of {len(prac)} correct ({need} needed)")
    for k, n in at_ceiling.items():
        flags.append(f"{k} is at ceiling: the rule asked for more than {cfg.max_db:g} dB on {n} "
                     f"trials ({max(at_max[k])} trials were played at {cfg.max_db:g} dB)")
    for k, v in censored.items():
        flags.append(f"{k}: the fitted threshold ({v:.1f} dB) is above the highest level played; it "
                     f"is entered as {cfg.max_db:g} dB, a lower bound, and what is computed from it "
                     f"is a bound too")
    if f.get("converged") is False:
        flags.append("the threshold fit did not converge")
    if cmr[sync_key] is not None and cmr[sync_key] < 3:
        flags.append(f"CMR at sync is {cmr[sync_key]:.1f} dB (< 3 dB): little across-band release")
    vols = sorted({r["volume"] for r in rows if r["status"] == "ok" and r["volume"] is not None})
    if len(vols) > 1:
        flags.append(f"system volume varied: {vols}")
    under = sum(int(r["underflows"] or 0) for r in rows if r["status"] == "ok")
    if under:
        flags.append(f"{under} audio underflows in valid trials")
    if meta["config"].get("burst_level", "equalised") != "natural":
        flags.append("bursts were equalised in level (the default before 2026-11-14): thresholds "
                     "and CMR are not comparable with natural-level sessions")
    rep = {}
    for r in rows:
        if r["status"] != "ok":
            rep[r["reason"]] = rep.get(r["reason"], 0) + 1
    alerts = {}
    pauses = {"shown": 0, "after_answer": 0}    # pause screens; asked for during a trial (2026-12-09)
    ev_path = Path(folder) / "events.jsonl"
    for e in (read_jsonl(ev_path) if ev_path.exists() else []):
        if e.get("event") == "attention_alert":
            alerts[e.get("trigger")] = alerts.get(e.get("trigger"), 0) + 1
        elif e.get("event") == "overlay" and e.get("why") == "pause":
            pauses["shown"] += 1
        elif e.get("event") == "pause_deferred":
            pauses["after_answer"] += 1
    if alerts:
        flags.append("attention alerts: " + ", ".join(f"{k} {v}" for k, v in sorted(alerts.items())))
    easy = [r for r in rows if r["phase"] == "easy" and r["status"] == "ok"]
    easy_right = sum(bool(r["correct"]) for r in easy)
    if easy_right < len(easy):
        flags.append(f"easy trials: {len(easy) - easy_right} of {len(easy)} wrong (at "
                     f"{cfg.easy_db:g} dB, which an attentive listener almost never misses)")
    out = {"code": meta.get("code"), "status": meta.get("status"), "thresholds_db": th,
           "slope_sigma_db": f["sigma_db"], "reversal_thresholds_db": rev, "cmr_db": cmr, "cmr_vs_band_alone_db": cmr_ref, "thresholds_by_band_db": by_band,
           "contrasts_db": contrasts,
           "ratings_mean": {k: float(np.mean(v)) for k, v in ratings.items()},
           "practice_correct": f"{n_right}/{len(prac)}" + (f" (round {n_rounds})" if n_rounds > 1 else ""), "practice_gate_passed": gate,
           "main_trials": [len(main), planned], "max_db": cfg.max_db,
           "calls_above_max": calls, "at_ceiling": sorted(at_ceiling),
           "censored_at_max": {k: float(v) for k, v in censored.items()},
           "repeated": rep, "attention_alerts": alerts, "pauses": pauses,
           "easy_correct": [easy_right, len(easy)] if easy else None,
           "attention": meta.get("attention"), "volumes": vols, "flags": flags,
           "duration_min": rows[-1]["t_s"] / 60 if rows else None}
    (folder / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    with open(folder / "thresholds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "condition", "threshold_db", "reversal_thresholds_db"])
        for k, v in th.items():
            w.writerow([out["code"], k, v, " ".join(f"{x:.1f}" for x in rev.get(k, []) if x)])
    return out


def describe(s: dict) -> str:
    f = lambda v, p=1: "--" if v is None else f"{v:+.{p}f}" if isinstance(v, float) else str(v)
    lines = [f"{s['code']}  status {s['status']}  slope {f(s['slope_sigma_db'])} dB",
             "  thresholds (dB SPL, 70.7%):"]
    cens, ceil_ = s.get("censored_at_max") or {}, s.get("at_ceiling") or []
    for k, v in s["thresholds_db"].items():
        mark = (f"   AT LEAST this (fit {cens[k]:.1f})" if k in cens else
                "   at ceiling" if k in ceil_ else "")
        lines.append(f"    {k:<20} {v:6.1f}   reversals {s['reversal_thresholds_db'].get(k)}{mark}")
    if s.get("cmr_vs_band_alone_db"):
        lines.append("  release vs the tone's band alone (dB, + = easier than alone): " + ", ".join(
            f"{k} {f(v)}" for k, v in s["cmr_vs_band_alone_db"].items()))
    if s.get("thresholds_by_band_db"):
        lines.append("  by tone band (dB SPL): " + ", ".join(
            f"{k} {v:.1f}" for k, v in s["thresholds_by_band_db"].items()))
    lines.append("  CMR (dB): " + ", ".join(f"{k} {f(v)}" for k, v in s["cmr_db"].items()))
    lines.append("  contrasts (dB, + = harder): " +
                 ", ".join(f"{k} {f(v)}" for k, v in s["contrasts_db"].items()))
    if s["ratings_mean"]:
        lines.append("  ratings (1 one sound .. 5 separate): " +
                     ", ".join(f"{k} {v:.1f}" for k, v in s["ratings_mean"].items()))
    easy = s.get("easy_correct")
    lines.append(f"  practice {s['practice_correct']}; "
                 + (f"easy trials {easy[0]}/{easy[1]} right; " if easy else "")
                 + f"repeated {s['repeated'] or 'none'}; volumes {s['volumes']}")
    pz = s.get("pauses") or {}
    if pz.get("shown") or pz.get("after_answer"):
        lines.append(f"  pauses {pz.get('shown', 0)}"
                     + (f" ({pz['after_answer']} asked for during a trial, held until the answer)"
                        if pz.get("after_answer") else ""))
    if s["duration_min"]:
        lines.append(f"  duration {s['duration_min']:.1f} min")
    lines += [f"  ! {x}" for x in s["flags"]]
    return "\n".join(lines)
