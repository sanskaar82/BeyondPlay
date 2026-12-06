"""Clearly-labelled SYNTHETIC demonstration data.

A rule-based simulator produces two 11-player teams, a ball, scripted forward runs,
passes, turnovers, occlusions and ID switches. The result is rendered to a video and
pushed through the *same* post-detection pipeline (stitching, possession estimation,
tactical engine, rendering) as real footage - but object detection is skipped because
there is nothing for a camera-trained detector to see. Everything produced from it is
stored with ``is_synthetic = 1`` and shown with a "SYNTHETIC" banner in the UI/report.

It demonstrates the application's visualisations; it says nothing about real matches.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from . import config, db, video_io
from .camera import CoordinateSystem
from .config import AnalysisConfig
from .pipeline import finalize_session

log = logging.getLogger(__name__)

L, W = 105.0, 68.0
PX = 8.0  # pixels per metre in the rendered synthetic video
IMG_W, IMG_H = int(L * PX), int(W * PX)
FORMATION = [(0.05, 0.5)] + [(0.22, y) for y in (0.15, 0.38, 0.62, 0.85)] + [
    (0.45, y) for y in (0.15, 0.36, 0.64, 0.85)
] + [(0.62, 0.38), (0.62, 0.62)]  # fmt: skip


def _anchor(team: int, role: int, ball_x: float) -> np.ndarray:
    xf, yf = FORMATION[role]
    # two midfielders deliberately share space (to demonstrate the congestion detector)
    if team == 0 and role == 6:
        yf = 0.40
    x = xf * L if team == 0 else L - xf * L
    shift = 0.0 if role == 0 else float(np.clip((ball_x - L / 2) * 0.45, -22, 22))
    return np.array([float(np.clip(x + shift, 2, L - 2)), yf * W])


def simulate_match(seed: int = 7, duration_s: float = 75.0, hz: float = 10.0) -> dict[str, Any]:
    """Simulate a match; returns tracks/ball tables in pixel and metre space."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / hz
    n_steps = int(duration_s * hz)
    pos = np.zeros((2, 11, 2))
    for tm in (0, 1):
        for r in range(11):
            pos[tm, r] = _anchor(tm, r, L / 2) + rng.normal(0, 0.5, 2)
    team, carrier = 0, 8  # team 0 starts with a midfielder
    ball = pos[team, carrier].copy()
    flight: dict[str, Any] | None = None
    hold_until = 2.0
    runs: dict[tuple[int, int], dict[str, Any]] = {}
    next_run = {0: 4.0, 1: 9.0}
    occl: dict[tuple[int, int], float] = {}
    id_of = {(tm, r): tm * 11 + r + 1 for tm in (0, 1) for r in range(11)}
    next_new_id = 100
    ball_gap_until = -1.0
    track_rows: list[dict] = []
    ball_rows: list[dict] = []
    truth_rows: list[dict] = []

    for step in range(n_steps):
        t = step * dt
        att_dir = 1 if team == 0 else -1
        # --- scripted runs for the team in possession --------------------------
        if t >= next_run[team] and flight is None:
            cands = [r for r in range(5, 11) if r != carrier]
            weights = np.array([3.0 if (team == 0 and r == 10) else 1.0 for r in cands])
            r = int(rng.choice(cands, p=weights / weights.sum()))
            dur = float(rng.uniform(2.2, 3.0))
            ahead = float(rng.uniform(14, 22))
            ty = float(np.clip(pos[team, r, 1] + rng.choice([-1, 1]) * rng.uniform(2, 8), 4, W - 4))
            tx = float(np.clip(pos[team, r, 0] + att_dir * ahead, 4, L - 3))
            runs[(team, r)] = dict(t0=t, dur=dur, start=pos[team, r].copy(), target=np.array([tx, ty]))
            next_run[team] = t + (6.0 if (team == 0 and r == 10) else float(rng.uniform(7, 11)))
        # --- ball / possession ------------------------------------------------
        if flight is not None:
            f = (t - flight["t0"]) / flight["dur"]
            ball = flight["a"] + (flight["b"] - flight["a"]) * min(f, 1.0)
            if f >= 1.0:
                team, carrier = flight["to"]
                flight = None
                hold_until = t + float(rng.uniform(1.4, 3.2))
        else:
            ball = pos[team, carrier] + np.array([0.7 * att_dir, -0.4])
            if t >= hold_until:
                mates = [r for r in range(11) if r != carrier and r != 0]
                run_targets = [r for r in mates if (team, r) in runs and t - runs[(team, r)]["t0"] < runs[(team, r)]["dur"]]
                if run_targets and rng.random() < 0.45:
                    r = int(rng.choice(run_targets))
                else:
                    fwd = np.array([max(0.2, 1 + 0.04 * (pos[team, m, 0] - pos[team, carrier, 0]) * att_dir) for m in mates])
                    dist = np.array([np.linalg.norm(pos[team, m] - pos[team, carrier]) for m in mates])
                    w = fwd * np.exp(-(((dist - 16) / 14) ** 2))
                    r = int(rng.choice(mates, p=w / w.sum()))
                dest_team, dest = team, r
                if rng.random() < 0.13:  # turnover: nearest opponent intercepts
                    opp = 1 - team
                    k = int(np.argmin(np.linalg.norm(pos[opp, 1:] - pos[team, r], axis=1))) + 1
                    dest_team, dest = opp, k
                a, b = ball.copy(), pos[dest_team, dest].copy()
                d = float(np.linalg.norm(b - a))
                flight = dict(t0=t, dur=max(0.5, d / 17.0), a=a, b=b, to=(dest_team, dest))
        # --- player movement ----------------------------------------------------
        speed_cap = 4.2
        for tm in (0, 1):
            order = np.argsort(np.linalg.norm(pos[tm, 1:] - ball, axis=1)) + 1 if tm != team else []
            pressers = set(int(x) for x in order[:1]) if len(order) else set()
            for r in range(11):
                p = pos[tm, r]
                if tm == team and r == carrier and flight is None:
                    target = p + np.array([att_dir * 3.0, 0.0])
                    vmax = 3.0
                elif (tm, r) in runs and t - runs[(tm, r)]["t0"] <= runs[(tm, r)]["dur"] + 0.3:
                    run = runs[(tm, r)]
                    f = min((t - run["t0"]) / run["dur"], 1.0)
                    target = run["start"] + (run["target"] - run["start"]) * f
                    pos[tm, r] = target + rng.normal(0, 0.05, 2)
                    continue
                elif r in pressers:
                    away = p - ball
                    n_away = float(np.linalg.norm(away))
                    # close the ball down but keep a realistic ~2.5 m gap instead of standing on the carrier
                    target = ball + (away / n_away * 2.5 if n_away > 1e-6 else np.array([2.5, 0.0]))
                    vmax = 5.0
                else:
                    target, vmax = _anchor(tm, r, ball[0]), speed_cap
                    if tm == 0 and r == 7:  # drift into the same area as player 7's neighbour
                        target = _anchor(0, 6, ball[0]) + np.array([2.0, 1.5])
                v = target - p
                n = np.linalg.norm(v)
                v = v / n * min(vmax, n * 1.2) if n > 1e-6 else v * 0
                pos[tm, r] = np.clip(p + v * dt + rng.normal(0, 0.03, 2), [0.5, 0.5], [L - 0.5, W - 0.5])
        # --- observation model ------------------------------------------------
        for tm in (0, 1):
            for r in range(11):
                key = (tm, r)
                if key in occl and t < occl[key]:
                    continue
                if key in occl and t >= occl[key]:
                    del occl[key]
                    if rng.random() < 0.5:  # ID switch after the occlusion
                        id_of[key] = next_new_id
                        next_new_id += 1
                elif rng.random() < 0.004:
                    occl[key] = t + float(rng.uniform(0.4, 1.0))
                    continue
                x, y = pos[tm, r] + rng.normal(0, 0.15, 2)
                fx, fy = x * PX, y * PX
                h = 26.0 + y * 0.12
                track_rows.append(dict(
                    frame_idx=step, t=t, track_id=id_of[key], team=tm,
                    x1=fx - 7, y1=fy - h, x2=fx + 7, y2=fy, conf=0.9,
                    ref_x=fx, ref_y=fy, orientation=np.nan,
                ))  # fmt: skip
                truth_rows.append(dict(frame_idx=step, true_id=key[0] * 11 + key[1] + 1, x=x, y=y))
        in_gap = t < ball_gap_until
        if not in_gap and rng.random() < 0.01:
            ball_gap_until = t + float(rng.uniform(0.4, 1.0))
        if not in_gap and rng.random() > 0.08:
            bx, by = ball + rng.normal(0, 0.1, 2)
            ball_rows.append(dict(
                frame_idx=step, t=t, px=bx * PX, py=by * PX, ref_x=bx * PX, ref_y=by * PX,
                conf=0.8, source="detected",
            ))  # fmt: skip
    return dict(
        tracks=pd.DataFrame(track_rows), ball=pd.DataFrame(ball_rows), truth=pd.DataFrame(truth_rows),
        n_steps=n_steps, hz=hz, seed=seed,
    )  # fmt: skip


def _draw_pitch() -> np.ndarray:
    img = np.full((IMG_H, IMG_W, 3), (60, 120, 50), np.uint8)
    for k in range(0, IMG_W, int(10 * PX)):
        if (k // int(10 * PX)) % 2 == 0:
            img[:, k : k + int(10 * PX)] = (66, 128, 56)
    line = (230, 230, 230)
    cv2.rectangle(img, (2, 2), (IMG_W - 3, IMG_H - 3), line, 2)
    cv2.line(img, (IMG_W // 2, 0), (IMG_W // 2, IMG_H), line, 2)
    cv2.circle(img, (IMG_W // 2, IMG_H // 2), int(9.15 * PX), line, 2)
    for sx in (0, 1):
        x0 = 0 if sx == 0 else IMG_W - int(16.5 * PX)
        cv2.rectangle(img, (x0, int(IMG_H / 2 - 20.15 * PX)), (x0 + int(16.5 * PX), int(IMG_H / 2 + 20.15 * PX)), line, 2)
    cv2.putText(img, "SYNTHETIC DEMONSTRATION DATA - NOT A REAL MATCH", (IMG_W // 2 - 270, IMG_H - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
    return img


def render_synthetic_video(sim: dict[str, Any], out_path: Path) -> None:
    pitch = _draw_pitch()
    tracks = sim["tracks"]
    ball = sim["ball"]
    by_f = {f: g for f, g in tracks.groupby("frame_idx")}
    ball_f = {int(r.frame_idx): r for r in ball.itertuples(index=False)}
    colours = {0: (230, 150, 40), 1: (50, 50, 220)}
    with video_io.H264Writer(out_path, (IMG_W, IMG_H), sim["hz"]) as w:
        for step in range(sim["n_steps"]):
            img = pitch.copy()
            for r in by_f.get(step, pd.DataFrame()).itertuples(index=False):
                cx = int((r.x1 + r.x2) / 2)
                cv2.rectangle(img, (int(r.x1) + 2, int(r.y1) + 8), (int(r.x2) - 2, int(r.y2) - 6), colours[int(r.team)], -1)
                cv2.circle(img, (cx, int(r.y1) + 5), 4, (200, 170, 140), -1)
            b = ball_f.get(step)
            if b is not None:
                cv2.circle(img, (int(b.px), int(b.py)), 4, (250, 250, 250), -1)
                cv2.circle(img, (int(b.px), int(b.py)), 4, (20, 20, 20), 1)
            w.write(img)


def create_demo_session(db_path: Path | None = None, seed: int = 7, duration_s: float = 75.0) -> int:
    """Build (or rebuild) the synthetic sample and return its session id."""
    config.ensure_dirs()
    db.init_db(db_path)
    out = config.SAMPLE_DIR / "synthetic_demo.mp4"
    sim = simulate_match(seed, duration_s)
    render_synthetic_video(sim, out)
    meta = video_io.probe_video(out)
    meta.update(original_name="SYNTHETIC demo match.mp4", sha256=None, kind="sample")
    vid = db.add_video(meta, path=db_path, is_synthetic=True)
    cfg = AnalysisConfig(
        frame_stride=1, camera_motion=False, attack_direction=1,
        calibration=dict(image_points=[[0, 0], [IMG_W, 0], [IMG_W, IMG_H], [0, IMG_H]],
                         pitch_points=[[0, 0], [L, 0], [L, W], [0, W]]),
    )  # fmt: skip
    sid = db.create_session(vid, cfg, path=db_path, is_synthetic=True)
    db.update_session(sid, db_path, status="running", message="Processing synthetic data", started_at=0.0)
    coord = CoordinateSystem.from_calibration(cfg.calibration["image_points"], cfg.calibration["pitch_points"], L, W)
    meta_df = pd.DataFrame([dict(frame_idx=i, t=i / sim["hz"], m0=1, m1=0, m2=0, m3=0, m4=1, m5=0) for i in range(sim["n_steps"])])
    try:
        summary = finalize_session(
            sid, sim["tracks"], sim["ball"], meta_df, coord, cfg, video_path=str(out), video_meta=meta,
            extra_summary=dict(
                synthetic_notice="SYNTHETIC DATA: produced by a rule-based simulator, not by analysing real footage.",
                video=dict(fps=meta["fps"], frames=meta["frame_count"], duration_s=meta["duration_s"],
                           width=meta["width"], height=meta["height"]),
                frames_analysed=sim["n_steps"], frame_stride=1, effective_fps=meta["fps"],
                analysed_seconds=sim["n_steps"] / sim["hz"], model={"detector": "none (synthetic)"},
                warnings=["SYNTHETIC DATA - detection was not run; analytics and rendering are real."],
            ),
            is_synthetic=True, db_path=db_path,
        )  # fmt: skip
        db.update_session(sid, db_path, status="completed", progress=1.0, message="Synthetic demo ready")
        log.info("Demo session %d: %s", sid, {k: summary[k] for k in ("final_track_ids", "insights")})
    except Exception as exc:
        db.update_session(sid, db_path, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    return sid
