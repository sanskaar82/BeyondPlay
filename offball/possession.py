"""Confidence-based possession estimation.

Proximity alone is *not* treated as possession. For every analysed frame and every
player we combine

* **proximity** - distance from the ball to the player's lower body box, measured in
  player heights (scale independent);
* **height cue** - a ball far above the player's waist is probably in the air;
* **relative motion** - a ball moving much faster than the player is in flight
  (pass / shot / clearance), not under control;
* **detection quality** - interpolated ball positions count less than detections;

and then smooth the per-player evidence over time (two-sided exponential window), so
one noisy frame cannot flip the estimate. The best player's evidence, discounted by
how close the runner-up is, becomes the confidence. Output status:

``confirmed``  high confidence and stable for a minimum duration,
``uncertain``  plausible carrier but contested / short / low evidence,
``none``       ball visible but nobody plausibly controls it (or ball not visible).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class PossessionParams:
    tau_s: float = 0.5  # temporal smoothing scale
    prox_scale: float = 0.28  # player heights at which proximity evidence drops to 0.37
    flight_speed: float = 7.0  # player-heights/s relative speed halving the evidence
    confirm_conf: float = 0.55
    uncertain_conf: float = 0.25
    min_confirm_s: float = 0.4
    interp_discount: float = 0.6


def _rect_distance(bx: float, by: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = max(x1 - bx, 0.0, bx - x2)
    dy = max(y1 - by, 0.0, by - y2)
    return float(np.hypot(dx, dy))


def frame_evidence(
    players: pd.DataFrame,
    ball_px: tuple[float, float],
    rel_speed: dict[int, float],
    ball_source: str,
    p: PossessionParams,
) -> dict[int, float]:
    """Per-player instantaneous evidence in [0, 1] for one frame."""
    out: dict[int, float] = {}
    box = players[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    ids = players["track_id"].to_numpy()
    for (x1, y1, x2, y2), tid in zip(box, ids, strict=True):
        h = max(y2 - y1, 1.0)
        # contact zone: lower 40% of the box, widened slightly (feet reach out)
        pad = 0.12 * h
        d = _rect_distance(ball_px[0], ball_px[1], x1 - pad, y1 + 0.62 * h, x2 + pad, y2 + 0.08 * h)
        prox = float(np.exp(-((d / h / p.prox_scale) ** 2)))
        height_factor = 1.0 if ball_px[1] >= y1 + 0.45 * h else 0.4
        v = rel_speed.get(int(tid), 0.0)
        motion_factor = 1.0 / (1.0 + (v / p.flight_speed) ** 2)
        q = p.interp_discount if ball_source != "detected" else 1.0
        out[int(tid)] = prox * height_factor * motion_factor * q
    return out


def _smoothed_velocity(df: pd.DataFrame, xcol: str, ycol: str) -> pd.DataFrame:
    """Central-difference velocity per track (units / s) on ``df`` sorted by time."""
    out = np.zeros((len(df), 2))
    pos = {idx: i for i, idx in enumerate(df.index)}
    for _, g in df.groupby("track_id"):
        if len(g) < 2:
            continue
        t = g["t"].to_numpy()
        vx = np.gradient(g[xcol].to_numpy(), t)
        vy = np.gradient(g[ycol].to_numpy(), t)
        for idx, a, b in zip(g.index, vx, vy, strict=True):
            out[pos[idx]] = (a, b)
    return pd.DataFrame(out, index=df.index, columns=["vx", "vy"])


def estimate_possession(
    tracks: pd.DataFrame,
    ball: pd.DataFrame,
    params: PossessionParams | None = None,
) -> pd.DataFrame:
    """Return one row per analysed frame: carrier, team, confidence, status.

    ``tracks`` needs frame_idx, t, track_id, team, x1..y2, ref_x, ref_y;
    ``ball`` needs frame_idx, px, py, ref_x, ref_y, source.
    """
    p = params or PossessionParams()
    cols = ["frame_idx", "t", "track_id", "team", "confidence", "status"]
    if tracks.empty:
        return pd.DataFrame(columns=cols)
    frames = tracks[["frame_idx", "t"]].drop_duplicates().sort_values("frame_idx")
    f_idx = frames["frame_idx"].to_numpy()
    f_t = frames["t"].to_numpy()
    n = len(f_idx)
    ball_by_frame = {int(r.frame_idx): r for r in ball.itertuples(index=False)}

    tr = tracks.sort_values(["track_id", "t"]).copy()
    vel_p = _smoothed_velocity(tr, "ref_x", "ref_y")
    tr["pvx"], tr["pvy"] = vel_p["vx"], vel_p["vy"]
    if not ball.empty:
        b = ball.sort_values("t").copy()
        bv = np.stack(
            [np.gradient(b["ref_x"].to_numpy(), b["t"].to_numpy()) if len(b) > 1 else [0.0],
             np.gradient(b["ref_y"].to_numpy(), b["t"].to_numpy()) if len(b) > 1 else [0.0]],
            axis=1,
        )  # fmt: skip
        ball_vel = {int(f): v for f, v in zip(b["frame_idx"], bv, strict=True)}
    else:
        ball_vel = {}

    by_frame = {int(f): g for f, g in tr.groupby("frame_idx")}
    ids_all = sorted(tr["track_id"].unique().tolist())
    col = {tid: i for i, tid in enumerate(ids_all)}
    ev = np.zeros((n, len(ids_all)))
    for i, f in enumerate(f_idx):
        br = ball_by_frame.get(int(f))
        g = by_frame.get(int(f))
        if br is None or g is None:
            continue
        bvel = ball_vel.get(int(f), np.zeros(2))
        rel: dict[int, float] = {}
        for r in g.itertuples(index=False):
            h = max(r.y2 - r.y1, 1.0)
            rel[int(r.track_id)] = float(np.hypot(bvel[0] - r.pvx, bvel[1] - r.pvy)) / h
        for tid, val in frame_evidence(g, (br.px, br.py), rel, br.source, p).items():
            ev[i, col[tid]] = val

    # two-sided exponential smoothing in time
    smooth = np.zeros_like(ev)
    for i in range(n):
        w = np.exp(-np.abs(f_t - f_t[i]) / p.tau_s)
        w[w < 0.02] = 0
        smooth[i] = (w[:, None] * ev).sum(axis=0) / w.sum()

    team_of = tr.groupby("track_id")["team"].agg(lambda s: int(s.dropna().mode().iloc[0]) if s.notna().any() else -1)
    rows = []
    best_idx = np.full(n, -1)
    conf = np.zeros(n)
    for i in range(n):
        if len(ids_all) == 0:
            continue
        order = np.argsort(smooth[i])[::-1]
        e1 = smooth[i, order[0]]
        e2 = smooth[i, order[1]] if len(order) > 1 else 0.0
        if e1 <= 1e-3:
            continue
        best_idx[i] = order[0]
        conf[i] = float(np.clip(e1, 0, 1) * (1.0 - 0.6 * e2 / e1))
    status = np.array(["none"] * n, dtype=object)
    status[(best_idx >= 0) & (conf >= p.uncertain_conf)] = "uncertain"
    strong = (best_idx >= 0) & (conf >= p.confirm_conf)
    status[strong] = "confirmed"
    # demote confirmed runs shorter than min_confirm_s
    i = 0
    while i < n:
        if status[i] != "confirmed":
            i += 1
            continue
        j = i
        while j + 1 < n and status[j + 1] == "confirmed" and best_idx[j + 1] == best_idx[i]:
            j += 1
        dur = f_t[j] - f_t[i] + (f_t[1] - f_t[0] if n > 1 else 0)
        if dur < p.min_confirm_s:
            status[i : j + 1] = "uncertain"
        i = j + 1
    for i in range(n):
        if status[i] == "none":
            rows.append((int(f_idx[i]), float(f_t[i]), -1, -1, float(conf[i]), "none"))
        else:
            tid = ids_all[best_idx[i]]
            rows.append((int(f_idx[i]), float(f_t[i]), int(tid), int(team_of.get(tid, -1)), float(conf[i]), status[i]))
    return pd.DataFrame(rows, columns=cols)


def possession_spells(poss: pd.DataFrame, max_gap_s: float = 1.5, min_len_s: float = 0.6) -> list[dict]:
    """Group confirmed possession into team spells and derive possession-change events.

    Brief non-confirmed gaps (<= ``max_gap_s``) between confirmed frames of the *same*
    team are bridged (the ball is typically in flight between teammates).
    """
    if poss.empty:
        return []
    conf = poss[(poss["status"] == "confirmed") & (poss["team"] >= 0)].sort_values("t")
    spells: list[dict] = []
    for r in conf.itertuples(index=False):
        if spells and spells[-1]["team"] == r.team and r.t - spells[-1]["t_end"] <= max_gap_s:
            s = spells[-1]
            s["t_end"] = float(r.t)
            s["frame_end"] = int(r.frame_idx)
            s["players"].add(int(r.track_id))
        else:
            spells.append(
                dict(team=int(r.team), t_start=float(r.t), t_end=float(r.t),
                     frame_start=int(r.frame_idx), frame_end=int(r.frame_idx),
                     players={int(r.track_id)})
            )  # fmt: skip
    step = float(np.median(np.diff(poss["t"].to_numpy()))) if len(poss) > 1 else 0.2
    out = []
    for s in spells:
        s["t_end"] += step
        if s["t_end"] - s["t_start"] >= min_len_s:
            s["players"] = sorted(s["players"])
            out.append(s)
    return out


def possession_changes(spells: list[dict], max_gap_s: float = 4.0) -> list[dict]:
    """Events where the confirmed possessing team switches between consecutive spells."""
    ev = []
    for a, b in zip(spells, spells[1:], strict=False):
        if a["team"] != b["team"] and b["t_start"] - a["t_end"] <= max_gap_s:
            ev.append(
                dict(t=b["t_start"], frame_idx=b["frame_start"], kind="possession_change",
                     team=b["team"], detail=dict(from_team=a["team"], to_team=b["team"],
                                                 gap_s=round(b["t_start"] - a["t_end"], 2)))
            )  # fmt: skip
    return ev


def possession_distribution(poss: pd.DataFrame) -> dict[str, float]:
    """Share of analysed time per category - confirmed vs uncertain kept separate."""
    if poss.empty:
        return {}
    n = len(poss)
    d: dict[str, float] = {}
    for team, name in ((0, "team_a"), (1, "team_b")):
        d[f"{name}_confirmed"] = float(((poss["status"] == "confirmed") & (poss["team"] == team)).sum() / n)
        d[f"{name}_uncertain"] = float(((poss["status"] == "uncertain") & (poss["team"] == team)).sum() / n)
    d["no_estimate"] = float(1.0 - sum(d.values()))
    return d
