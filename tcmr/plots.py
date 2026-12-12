"""One-page figure for a tcmr session: tracks, thresholds, psychometric data, CMR, volume, ratings."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from tsync.logbook import read_jsonl  # noqa: E402

from .config import NO_PRECURSORS, Config, Condition, is_sequence, is_shift, shift_count  # noqa: E402
from .procedure import GUESS, Track  # noqa: E402

SEQ_COL = {"SSSSS": "#1b4f9c", "AAAAA": "#b5532a", "SSSSA": "#e3963e", "AAAAS": "#4f8fd1",
           "S": "#7fa6d9", "A": "#e8b48a"}


def _seq_style(cfg):
    """Precursor sequences (Exp 2): blue for in sync, orange for sheared, lighter for one
    precursor; greys for the random references. In the order of the preset, co first."""
    col, lab, order = {}, {}, []
    conds = cfg.condition_list()
    for c in sorted(conds, key=lambda c: (c.envelope != "co", conds.index(c))):
        lab[c.name] = f"{c.envelope} {c.arrangement}" + (f" {c.dt_ms:g}" if c.dt_ms else "")
        if c.envelope == "rand":
            col[c.name] = "#9aa4b2" if cfg.precursors(c.arrangement) == cfg.n_precursors else "#c9ced6"
        else:
            col[c.name] = SEQ_COL.get(c.arrangement, "#d0682e" if "A" in c.arrangement else "#1b4f9c")
        order.append(c.name)
    return col, lab, order


def _style(cfg):
    """Colour and label for every condition: blues for comodulated ascending (darker = larger
    step), orange for zigzag, greys for random envelopes, near-black and grey for no precursors (P0)."""
    if any(is_sequence(c.arrangement) for c in cfg.condition_list()):
        return _seq_style(cfg)
    if any(is_shift(c.arrangement) for c in cfg.condition_list()):
        return _shift_style(cfg)
    col, lab, order = {}, {}, []
    conds = cfg.condition_list()
    asc = sorted({c.dt_ms for c in conds if c.envelope == "co" and c.arrangement in ("ascending", "frozen")})
    cmap = matplotlib.colormaps["viridis"]
    for c in sorted(conds, key=lambda c: (c.envelope == "ref", c.envelope != "co",
                                          c.arrangement != NO_PRECURSORS, c.arrangement != "sync",
                                          c.arrangement, c.dt_ms)):
        short = {"sync": "sync", "ascending": "asc", "zigzag": "zig", "frozen": "frozen",
                 "reordered": "reord", NO_PRECURSORS: "P0"}[c.arrangement]
        lab[c.name] = f"{c.envelope} {short}" + (f" {c.dt_ms:g}" if c.dt_ms else "")
        if c.envelope == "ref":
            col[c.name] = "#7a5bbf"
            lab[c.name] = "band alone"
        elif c.arrangement == NO_PRECURSORS:
            col[c.name] = "#222222" if c.envelope == "co" else "#8c8c8c"
        elif c.envelope == "rand":
            col[c.name] = "#9aa4b2" if c.arrangement == "sync" else "#c9b28a"
        elif c.arrangement == "sync":
            col[c.name] = "#1b4f9c"
        elif c.arrangement in ("zigzag", "reordered"):
            col[c.name] = "#d0682e"
        else:
            i = asc.index(c.dt_ms)
            col[c.name] = matplotlib.colors.to_hex(cmap(0.25 + 0.6 * i / max(1, len(asc) - 1)))
        order.append(c.name)
    return col, lab, order


def _shift_style(cfg):
    """Shift contexts (Exp 2, how many): comodulated from dark blue (sync, none moved) to light
    (all four moved); greys for the random references. In the order of the preset, co first."""
    col, lab, order = {}, {}, []
    conds = cfg.condition_list()
    cmap = matplotlib.colormaps["Blues"]
    for c in sorted(conds, key=lambda c: (c.envelope != "co", conds.index(c))):
        k = shift_count(c.arrangement)
        lab[c.name] = f"{c.envelope} " + (f"{k} moved {c.dt_ms:g}" if k else c.arrangement)
        if c.envelope == "rand":
            col[c.name] = "#9aa4b2" if not k else "#c9ced6"
        else:
            col[c.name] = matplotlib.colors.to_hex(cmap(0.95 - 0.15 * k))
        order.append(c.name)
    return col, lab, order


def session_figure(folder: Path, summ: dict, out: Path = None) -> Path:
    folder = Path(folder)
    cfg = Config.from_dict(json.loads((folder / "session.json").read_text())["config"])
    rows = [r["row"] for r in read_jsonl(folder / "trials.jsonl")]
    main = [r for r in rows if r["phase"] == "main" and r["status"] == "ok"]
    th = summ["thresholds_db"]
    COL, LAB, ORDER = _style(cfg)
    conds = [c for c in ORDER if c in th]
    tracks = sorted({int(r["track"]) for r in main})
    nrow = (min(len(tracks), 16) + 3) // 4
    fig = plt.figure(figsize=(15, 3.4 * (nrow + 1)))
    gs = fig.add_gridspec(nrow + 1, 4, hspace=0.55, wspace=0.35)

    # A: every track, level by trial
    for i, tid in enumerate(tracks):
        ax = fig.add_subplot(gs[i // 4, i % 4]) if i < 16 else None
        if ax is None:
            break
        rs = [r for r in main if int(r["track"]) == tid]
        c = rs[0]["condition"]
        L = np.array([r["level_db"] for r in rs])
        C = np.array([bool(r["correct"]) for r in rs])
        x = np.arange(len(L))
        ax.plot(x, L, "-", color=COL.get(c, "k"), lw=1)
        ax.scatter(x[C], L[C], s=12, color=COL.get(c, "k"), zorder=3)
        ax.scatter(x[~C], L[~C], s=16, facecolor="white", edgecolor=COL.get(c, "k"), zorder=3)
        rev = [j for j, r in enumerate(rs) if r["reversal"]]
        ax.scatter(rev, L[rev], s=45, facecolor="none", edgecolor="0.3", lw=0.8)
        if c in th:
            ax.axhline(th[c], color="0.35", ls="--", lw=0.9)
        capped = c in (summ.get("at_ceiling") or []) or c in (summ.get("censored_at_max") or {})
        if L.max() >= cfg.max_db - 2 or capped:      # the top of the level range, when a track gets there
            ax.axhline(cfg.max_db, color="#b03a2e", ls=":", lw=1.0)
        ax.set_title(f"track {tid}: {LAB.get(c, c)}" + ("  (AT CEILING)" if capped else ""),
                     fontsize=9, color="#b03a2e" if capped else "black")
        ax.set_ylim(min(45, L.min() - 3), max(80, L.max() + 3))
        ax.tick_params(labelsize=7)
        if i % 4 == 0:
            ax.set_ylabel("tone level (dB SPL)", fontsize=8)
        ax.set_xlabel("trial in track", fontsize=7)

    # B: thresholds
    ax = fig.add_subplot(gs[nrow, 0])
    for k, c in enumerate(conds):
        ax.plot(k, th[c], "o", ms=9, color=COL[c])
        revs = [v for v in summ["reversal_thresholds_db"].get(c, []) if v]
        ax.plot([k + 0.18] * len(revs), revs, "x", color="0.4", ms=6)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([LAB[c] for c in conds], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("threshold (dB SPL, 70.7%)", fontsize=8)
    ax.set_title("Thresholds (o fit, x reversal means)", fontsize=9)
    ax.grid(alpha=0.25)

    # C: psychometric data and the shared-slope fit
    ax = fig.add_subplot(gs[nrow, 1])
    s = summ["slope_sigma_db"] or 3.0
    z = stats.norm.ppf((0.707 - GUESS) / (1 - GUESS - cfg.lapse))
    xs = np.linspace(45, max(80.0, max(th.values()) + 5.0) if th else 80.0, 200)
    for c in conds:
        rs = [r for r in main if r["condition"] == c]
        L = np.array([r["level_db"] for r in rs])
        C = np.array([bool(r["correct"]) for r in rs])
        for lv in np.unique(np.round(L / 4) * 4):
            m = np.round(L / 4) * 4 == lv
            if m.sum() >= 3:
                ax.scatter(lv, C[m].mean(), s=6 + 5 * m.sum(), color=COL[c], alpha=0.55)
        mu = th[c] - s * z
        ax.plot(xs, GUESS + (1 - GUESS - cfg.lapse) * stats.norm.cdf((xs - mu) / s), color=COL[c],
                lw=1.5, label=LAB[c])
    ax.axhline(0.707, color="0.6", ls=":", lw=0.8)
    ax.set_ylim(0.2, 1.02)
    ax.set_xlabel("tone level (dB SPL, 4-dB bins)", fontsize=8)
    ax.set_ylabel("proportion correct", fontsize=8)
    ax.set_title("Psychometric data and fit", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")

    # D: masking release against the step (ascending), zigzag and sync as markers; for precursor
    # sequences (Exp 2), the release in every comodulated condition, block by block
    ax = fig.add_subplot(gs[nrow, 2])
    cmr = summ["cmr_db"]
    seqs = [c for c in cfg.condition_list() if c.envelope == "co" and is_sequence(c.arrangement)]
    if seqs:
        xs_, x = [], 0
        for k, c in enumerate(seqs):
            if k and cfg.precursors(c.arrangement) != cfg.precursors(seqs[k - 1].arrangement):
                ax.axvline(x - 0.5, color="0.7", ls=":", lw=1)
            v = cmr.get(f"{c.arrangement}_{c.dt_ms:g}")
            if v is not None:
                ax.bar(x, v, color=COL[c.name], width=0.7)
            xs_.append(c.arrangement)
            x += 1
        ax.set_xticks(range(len(xs_)))
        ax.set_xticklabels(xs_, fontsize=8, rotation=35, ha="right")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("CMR (dB) = random - comodulated", fontsize=8)
        ax.set_title("Masking release by precursor sequence (S sync, A sheared)", fontsize=9)
    shifts = [c for c in cfg.condition_list() if c.envelope == "co" and is_shift(c.arrangement)]
    if shifts:                               # shift contexts: release against the flankers moved
        for dt in sorted({c.dt_ms for c in shifts}):
            pts = [(0, cmr.get("sync_0"))] + [(shift_count(c.arrangement), cmr.get(f"{c.arrangement}_{dt:g}"))
                                              for c in shifts if c.dt_ms == dt]
            pts = sorted((k, v) for k, v in pts if v is not None)
            if pts:
                ax.plot(*zip(*pts), "o-", color="#2f6f9f", lw=2, label=f"moved by {dt:g} ms")
        ax.set_xticks(range(5))
        ax.axhline(0, color="k", lw=0.8)
        ax.axhspan(4, 7, color="0.85", alpha=0.6, zorder=0)
        ax.set_xlabel("flankers moved together (of 4); 0 = sync", fontsize=8)
        ax.set_ylabel("CMR (dB) = random - comodulated", fontsize=8)
        ax.set_title("Masking release vs flankers moved (grey: typical at sync)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    pts = [] if seqs or shifts else sorted((float(k.split("_")[1]), v) for k, v in cmr.items()
                 if v is not None and k.split("_")[0] in ("ascending", "sync", "frozen"))
    if pts:
        ax.plot([x for x, _ in pts], [y for _, y in pts], "o-", color="#2f6f9f", lw=2,
                label="sync / ascending / frozen")
    zz = [(float(k.split("_")[1]), v) for k, v in cmr.items()
          if (k.startswith("zigzag") or k.startswith("reordered")) and v is not None]
    if zz:
        ax.plot([x for x, _ in zz], [y for _, y in zz], "s", color="#d0682e", ms=8,
                label="re-ordered" if any(k.startswith("reordered") for k in cmr) else "zigzag")
    p0 = cmr.get(f"{NO_PRECURSORS}_0")
    if p0 is not None:                       # no precursors: the final burst alone
        ax.axhline(p0, color="#222222", ls="--", lw=1.4, label=f"no precursors (P0) {p0:+.1f}")
    if not seqs and not shifts:
        ax.axhline(0, color="k", lw=0.8)
        ax.axhspan(4, 7, color="0.85", alpha=0.6, zorder=0)
        ax.set_xlabel("step per row dT (ms); largest shift = 2 dT", fontsize=8)
        ax.set_ylabel("CMR (dB) = random - comodulated", fontsize=8)
        ax.set_title("Masking release vs shear (grey: typical at sync)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)

    # E: volume over the session, and ratings
    ax = fig.add_subplot(gs[nrow, 3])
    ok = [r for r in rows if r["status"] == "ok" and r["volume"] is not None]
    ax.plot([r["row"] for r in ok], [r["volume"] for r in ok], ".", ms=3, color="0.4")
    ax.set_xlabel("trial (in order, all phases)", fontsize=8)
    ax.set_ylabel("system volume", fontsize=8)
    rat = summ.get("ratings_mean", {})
    if rat:
        txt = "ratings (1 one sound, 5 separate)\n" + "\n".join(f"{k}: {v:.1f}" for k, v in rat.items())
        ax.text(0.98, 0.04, txt, transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
                bbox=dict(facecolor="white", edgecolor="0.8"))
    ax.set_title("Volume during the session", fontsize=9)
    fig.suptitle(f"{summ['code']}  tcmr session  (status {summ['status']}; "
                 f"slope {summ['slope_sigma_db']:.1f} dB)", fontsize=12)
    out = Path(out) if out else folder / "summary.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out
