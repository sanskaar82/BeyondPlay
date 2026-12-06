"""Multi-object tracking (ByteTrack) and post-hoc tracklet stitching."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class _Dets:
    """Minimal results object accepted by Ultralytics' ``BYTETracker.update``."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.conf = conf.astype(np.float32)
        self.xyxy = xyxy.astype(np.float32)
        self.cls = np.zeros(len(conf), dtype=np.float32)
        if len(xyxy):
            cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
            cy = (xyxy[:, 1] + xyxy[:, 3]) / 2
            w = xyxy[:, 2] - xyxy[:, 0]
            h = xyxy[:, 3] - xyxy[:, 1]
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.zeros((0, 4), np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: Any) -> _Dets:
        """Boolean/integer indexing, as required by Ultralytics' tracker."""
        sub = _Dets.__new__(_Dets)
        sub.conf, sub.xyxy, sub.cls, sub.xywh = self.conf[idx], self.xyxy[idx], self.cls[idx], self.xywh[idx]
        return sub


class PlayerTracker:
    """ByteTrack (Zhang et al., 2022) via Ultralytics' implementation.

    ``update`` returns ``(xyxy, conf, track_id)`` rows for every confirmed track of
    the frame. ``frame_rate`` should be the *effective* rate (source fps / stride) so
    the track buffer is expressed in seconds, not frames.
    """

    def __init__(self, frame_rate: float = 25.0, track_buffer_s: float = 2.0):
        import inspect

        from ultralytics.trackers.byte_tracker import BYTETracker

        rate = max(1, int(round(frame_rate)))
        frames = max(5, int(track_buffer_s * frame_rate))  # lost-track memory, in analysed frames
        takes_rate = "frame_rate" in inspect.signature(BYTETracker.__init__).parameters
        args = SimpleNamespace(
            track_high_thresh=0.35,
            track_low_thresh=0.1,
            new_track_thresh=0.4,
            # Older Ultralytics rescales the buffer by frame_rate/30; newer versions use frames directly.
            track_buffer=max(5, int(frames * 30 / rate)) if takes_rate else frames,
            match_thresh=0.8,
            fuse_score=True,
        )
        self._tracker: Any = BYTETracker(args, frame_rate=rate) if takes_rate else BYTETracker(args)

    def update(self, boxes: np.ndarray, scores: np.ndarray, frame: np.ndarray | None = None):
        dets = _Dets(boxes, scores)
        tracks = self._tracker.update(dets, frame)
        if tracks is None or len(tracks) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        tracks = np.asarray(tracks)
        # columns: x1 y1 x2 y2 id score cls idx
        return tracks[:, :4].astype(np.float32), tracks[:, 5].astype(np.float32), tracks[:, 4].astype(int)


@dataclass
class _Tracklet:
    tid: int
    t0: float
    t1: float
    start: np.ndarray
    end: np.ndarray
    start_vel: np.ndarray
    end_vel: np.ndarray
    team: int


def _tracklets(df: pd.DataFrame) -> dict[int, _Tracklet]:
    out: dict[int, _Tracklet] = {}
    for tid, g in df.groupby("track_id"):
        g = g.sort_values("t")
        pts = g[["ax", "ay"]].to_numpy()
        ts = g["t"].to_numpy()
        k = min(5, len(g))

        def vel(p: np.ndarray, t: np.ndarray) -> np.ndarray:
            if len(p) < 2 or t[-1] - t[0] <= 1e-6:
                return np.zeros(2)
            return (p[-1] - p[0]) / (t[-1] - t[0])

        team_vals = g["team"].dropna()
        team = int(team_vals.mode().iloc[0]) if len(team_vals) else -1
        out[int(tid)] = _Tracklet(int(tid), ts[0], ts[-1], pts[0], pts[-1], vel(pts[:k], ts[:k]), vel(pts[-k:], ts[-k:]), team)
    return out


def stitch_tracklets(
    df: pd.DataFrame, max_gap_s: float = 2.0, max_speed: float = 12.0, base_radius: float = 3.0
) -> tuple[pd.DataFrame, dict[int, int]]:
    """Greedily merge a track's end with a later track's start to repair ID switches.

    A link is accepted when the gap is short, teams agree, the tracks do not overlap
    in time and the later start lies near the position extrapolated from the earlier
    end (distance <= base_radius + max_speed*gap, scored against constant velocity).
    Returns the relabelled frame and the ``old_id -> new_id`` mapping.
    """
    if df.empty:
        return df, {}
    tl = _tracklets(df)
    ends = sorted(tl.values(), key=lambda x: x.t1)
    starts = sorted(tl.values(), key=lambda x: x.t0)
    candidates: list[tuple[float, int, int]] = []
    for a in ends:
        for b in starts:
            if b.tid == a.tid:
                continue
            gap = b.t0 - a.t1
            if gap <= 0 or gap > max_gap_s:
                continue
            if a.team >= 0 and b.team >= 0 and a.team != b.team:
                continue
            pred = a.end + a.end_vel * gap
            d = float(np.linalg.norm(b.start - pred))
            d_raw = float(np.linalg.norm(b.start - a.end))
            if d_raw > base_radius + max_speed * gap or d > base_radius + 0.5 * max_speed * gap:
                continue
            candidates.append((d + 2.0 * gap, a.tid, b.tid))
    candidates.sort()
    parent: dict[int, int] = {t: t for t in tl}
    has_next: set[int] = set()
    has_prev: set[int] = set()

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    intervals: dict[int, list[tuple[float, float]]] = {t: [(v.t0, v.t1)] for t, v in tl.items()}
    for _, ta, tb in candidates:
        if ta in has_next or tb in has_prev:
            continue
        ra, rb = root(ta), root(tb)
        if ra == rb:
            continue
        # no temporal overlap between the two merged groups
        if any(s1 <= e2 and s2 <= e1 for s1, e1 in intervals[ra] for s2, e2 in intervals[rb]):
            continue
        parent[rb] = ra
        intervals[ra] += intervals[rb]
        has_next.add(ta)
        has_prev.add(tb)
    mapping = {t: root(t) for t in tl}
    out = df.copy()
    out["track_id"] = out["track_id"].map(mapping)
    merged = sum(1 for k, v in mapping.items() if k != v)
    log.info("Tracklet stitching merged %d fragments", merged)
    return out, mapping


def filter_short_tracks(df: pd.DataFrame, min_seconds: float, min_points: int = 3) -> pd.DataFrame:
    """Drop tracks that live shorter than ``min_seconds`` (typically false positives)."""
    if df.empty:
        return df
    g = df.groupby("track_id")["t"]
    span = g.max() - g.min()
    cnt = g.count()
    keep = span[(span >= min_seconds) & (cnt >= min_points)].index
    return df[df["track_id"].isin(keep)].copy()
