"""Annotated-video rendering from stored analysis data (no model inference needed)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from . import camera, video_io

log = logging.getLogger(__name__)

TEAM_COLORS = {0: (235, 160, 40), 1: (60, 60, 235), -1: (170, 170, 170)}  # BGR
CONFIRMED = (80, 220, 120)
UNCERTAIN = (40, 190, 250)
BANNER_BG = (30, 24, 20)


def _label_team(team: int) -> str:
    return {0: "Team A", 1: "Team B"}.get(team, "?")


def draw_dashed_circle(img: np.ndarray, centre: tuple[int, int], radius: int, color, thickness: int = 2) -> None:
    for a in range(0, 360, 30):
        cv2.ellipse(img, centre, (radius, radius), 0, a, a + 16, color, thickness, cv2.LINE_AA)


def draw_frame(
    frame: np.ndarray,
    t: float,
    rows: pd.DataFrame,
    ball: pd.Series | None,
    poss: pd.Series | None,
    trails: dict[int, list[tuple[float, float]]],
    banners: list[str],
    highlight: set[int],
    synthetic: bool = False,
) -> np.ndarray:
    """Draw boxes, IDs, trails, ball marker, possession indicator and HUD on ``frame``."""
    img = frame.copy()
    carrier = int(poss["track_id"]) if poss is not None and poss["track_id"] >= 0 else -1
    status = str(poss["status"]) if poss is not None else "none"
    for tid, pts in trails.items():
        if len(pts) < 2:
            continue
        sel = rows.loc[rows["track_id"] == tid, "team"]
        team = int(sel.iloc[0]) if len(sel) and pd.notna(sel.iloc[0]) else -1
        arr = np.array(pts, np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [arr], False, TEAM_COLORS.get(team, TEAM_COLORS[-1]), 2, cv2.LINE_AA)
    for r in rows.itertuples(index=False):
        team = int(r.team) if pd.notna(r.team) else -1
        col = TEAM_COLORS.get(team, TEAM_COLORS[-1])
        p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        th = 3 if int(r.track_id) in highlight else 2
        cv2.rectangle(img, p1, p2, col, th, cv2.LINE_AA)
        if int(r.track_id) in highlight:
            cv2.rectangle(img, (p1[0] - 3, p1[1] - 3), (p2[0] + 3, p2[1] + 3), (255, 255, 255), 1, cv2.LINE_AA)
        label = f"{int(r.track_id)}"
        (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (p1[0], p1[1] - th_ - 6), (p1[0] + tw + 6, p1[1]), col, -1)
        cv2.putText(img, label, (p1[0] + 3, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if int(r.track_id) == carrier and status in ("confirmed", "uncertain"):
            c = ((p1[0] + p2[0]) // 2, p2[1])
            rad = max(12, (p2[0] - p1[0]) // 2 + 6)
            if status == "confirmed":
                cv2.ellipse(img, c, (rad, max(5, rad // 3)), 0, 0, 360, CONFIRMED, 3, cv2.LINE_AA)
            else:
                for a in range(0, 360, 40):
                    cv2.ellipse(img, c, (rad, max(5, rad // 3)), 0, a, a + 22, UNCERTAIN, 3, cv2.LINE_AA)
    if ball is not None:
        c = (int(ball["px"]), int(ball["py"]))
        if ball["source"] == "detected":
            cv2.circle(img, c, 7, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.circle(img, c, 2, (0, 220, 255), -1, cv2.LINE_AA)
        else:  # interpolated: dashed marker so it is never mistaken for a detection
            draw_dashed_circle(img, c, 8, (0, 160, 255), 2)
    # HUD
    team_txt = "no possession estimate"
    if poss is not None and status in ("confirmed", "uncertain") and poss["team"] >= 0:
        team_txt = f"{_label_team(int(poss['team']))} {status} ({float(poss['confidence']) * 100:.0f}%)"
    hud = f"{int(t // 60):02d}:{t % 60:04.1f}  |  possession: {team_txt}"
    if synthetic:
        hud = "SYNTHETIC DEMO  |  " + hud
    (tw, th_), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (8, 8), (20 + tw, 16 + th_ + 8), BANNER_BG, -1)
    cv2.putText(img, hud, (14, 16 + th_), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    h = img.shape[0]
    for k, b in enumerate(banners[:2]):
        y = h - 14 - 30 * k
        (tw, th_), _ = cv2.getTextSize(b, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (8, y - th_ - 8), (22 + tw, y + 8), (20, 90, 200), -1)
        cv2.putText(img, b, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def short_banner(ins: dict[str, Any]) -> str:
    label = {"Potential opportunity": "OPPORTUNITY", "Potential weakness": "WEAKNESS",
             "Positive pattern": "POSITIVE", "Observation": "NOTE"}.get(ins.get("label", ""), "NOTE")  # fmt: skip
    pl = ",".join(str(p) for p in ins.get("players", [])[:3])
    kind = str(ins["kind"]).replace("_", " ")
    return f"{label}: {kind}" + (f" [P{pl}]" if pl else "")


def render_annotated_video(
    video_path: str | Path,
    out_path: str | Path,
    tracks: pd.DataFrame,
    ball: pd.DataFrame,
    poss: pd.DataFrame,
    frame_meta: pd.DataFrame,
    insights: list[dict[str, Any]],
    *,
    stride: int,
    fps: float,
    max_width: int = 1280,
    trail_seconds: float = 2.0,
    synthetic: bool = False,
    progress: Callable[[float], None] | None = None,
    frame_source: Any = None,
) -> Path | None:
    """Re-read the source video and write an H.264 annotated copy of the analysed frames.

    Trails are stored in reference-frame coordinates and mapped back into the current
    frame with the inverse of the stored camera matrix, so they stay glued to the pitch
    when the camera pans. ``frame_source`` lets tests/demos supply frames instead of a file.
    """
    if tracks.empty:
        return None
    frames_idx = sorted(tracks["frame_idx"].unique().tolist())
    first, last = frames_idx[0], frames_idx[-1]
    by_f = {f: g for f, g in tracks.groupby("frame_idx")}
    ball_by = {int(r["frame_idx"]): r for _, r in ball.iterrows()} if not ball.empty else {}
    poss_by = {int(r["frame_idx"]): r for _, r in poss.iterrows()} if not poss.empty else {}
    meta_by = {int(r.frame_idx): camera.row_to_matrix((r.m0, r.m1, r.m2, r.m3, r.m4, r.m5)) for r in frame_meta.itertuples(index=False)}
    ins_sorted = sorted(insights, key=lambda i: i["t_start"])
    hist: dict[int, list[tuple[float, float, float]]] = {}  # tid -> [(t, ref_x, ref_y)]
    writer: video_io.H264Writer | None = None
    out_fps = max(1.0, fps / max(stride, 1))
    n_total = len(frames_idx)
    done = 0
    it = (
        frame_source if frame_source is not None else video_io.iter_frames(video_path, stride=stride, start_frame=first, end_frame=last + 1)
    )
    try:
        for f_idx, frame in it:
            if f_idx not in by_f:
                continue
            g = by_f[f_idx]
            t = float(g["t"].iloc[0])
            scale = min(1.0, max_width / frame.shape[1]) if max_width else 1.0
            m_cur = meta_by.get(f_idx, camera.IDENTITY)
            for r in g.itertuples(index=False):
                if pd.notna(r.ref_x):
                    hist.setdefault(int(r.track_id), []).append((t, r.ref_x, r.ref_y))
            inv = np.linalg.inv(m_cur)
            trails: dict[int, list[tuple[float, float]]] = {}
            present = set(g["track_id"].astype(int))
            for tid in present:
                pts = [(a, b) for (tt, a, b) in hist[tid] if t - tt <= trail_seconds]
                if len(pts) >= 2:
                    q = camera.apply_matrix(inv, np.array(pts))
                    trails[tid] = [(float(x) * scale, float(y) * scale) for x, y in q]
            active = [i for i in ins_sorted if i["t_start"] - 0.5 <= t <= i["t_end"] + 1.0 and i.get("scope") == "episode"]
            banners = [short_banner(i) for i in active[:2]]
            highlight = {int(p) for i in active for p in i.get("players", [])}
            fr = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
            rows = g.copy()
            for c in ("x1", "y1", "x2", "y2"):
                rows[c] = rows[c] * scale
            b = ball_by.get(f_idx)
            if b is not None:
                b = b.copy()
                b["px"], b["py"] = b["px"] * scale, b["py"] * scale
            img = draw_frame(fr, t, rows, b, poss_by.get(f_idx), trails, banners, highlight, synthetic)
            if writer is None:
                writer = video_io.H264Writer(out_path, (img.shape[1], img.shape[0]), out_fps)
            writer.write(img)
            done += 1
            if progress and done % 25 == 0:
                progress(min(1.0, done / n_total))
    finally:
        if writer is not None:
            writer.close()
    return Path(out_path) if writer is not None else None
