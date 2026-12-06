"""Ball tracking: candidate association with motion gating, then gap interpolation.

The COCO "sports ball" class is weak on small, motion-blurred, far-away balls, so the
detector yields many misses and some false positives. The tracker therefore

1. gates candidates against a constant-velocity prediction (in camera-compensated
   reference pixels) so isolated false positives are rejected,
2. requires two consistent hits before a new ball track is accepted,
3. linearly interpolates short gaps (clearly flagged ``interpolated``), and
4. never extrapolates beyond the last real detection.

When the ball is genuinely not visible the output simply has no row for that frame;
nothing downstream assumes the ball exists.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class _Obs:
    frame_idx: int
    t: float
    px: np.ndarray  # pixel centre in the frame
    ref: np.ndarray  # pixel centre in the reference frame
    conf: float


@dataclass
class BallTracker:
    ref_width: float = 1920.0
    min_init_conf: float = 0.15
    max_lost_s: float = 1.5
    max_interp_gap_s: float = 1.5
    max_speed_ref: float = 0.0  # reference px / s; 0 -> derived from width

    _accepted: list[_Obs] = field(default_factory=list)
    _pending: _Obs | None = None
    _last: _Obs | None = None
    _vel: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def __post_init__(self) -> None:
        if self.max_speed_ref <= 0:
            # ~35 m/s on a pitch spanning about a third of the frame width
            self.max_speed_ref = self.ref_width * 1.2

    # -------------------------------------------------------------- online step
    def update(
        self,
        frame_idx: int,
        t: float,
        centres_px: np.ndarray,
        centres_ref: np.ndarray,
        scores: np.ndarray,
    ) -> None:
        if len(scores) == 0:
            return
        last = self._last
        if last is not None and t - last.t > self.max_lost_s:
            self._last = last = None
            self._vel = np.zeros(2)
        if last is None:
            self._start_or_confirm(frame_idx, t, centres_px, centres_ref, scores)
            return
        dt = max(t - last.t, 1e-3)
        pred = last.ref + self._vel * dt
        gate = 0.03 * self.ref_width + min(np.linalg.norm(self._vel) * dt * 0.6, 0.25 * self.ref_width)
        gate += 0.02 * self.ref_width * dt  # drift allowance while unseen
        d = np.linalg.norm(centres_ref - pred, axis=1)
        valid = np.where(d <= gate)[0]
        if len(valid) == 0:
            return
        weight = scores[valid] * np.exp(-0.5 * (d[valid] / (gate / 2.0)) ** 2)
        k = int(valid[int(np.argmax(weight))])
        if np.linalg.norm(centres_ref[k] - last.ref) / dt > self.max_speed_ref:
            return
        obs = _Obs(frame_idx, t, centres_px[k].copy(), centres_ref[k].copy(), float(scores[k]))
        new_vel = (obs.ref - last.ref) / dt
        self._vel = 0.6 * self._vel + 0.4 * new_vel if dt < 0.6 else new_vel
        self._accepted.append(obs)
        self._last = obs

    def _start_or_confirm(self, frame_idx, t, centres_px, centres_ref, scores) -> None:
        pend = self._pending
        if pend is not None and t - pend.t <= 0.8:
            dt = max(t - pend.t, 1e-3)
            d = np.linalg.norm(centres_ref - pend.ref, axis=1)
            ok = np.where(d / dt <= self.max_speed_ref * 0.6)[0]
            ok = ok[d[ok] <= 0.08 * self.ref_width + 0.3 * self.ref_width * dt * 0.2]
            if len(ok):
                k = int(ok[int(np.argmax(scores[ok]))])
                obs = _Obs(frame_idx, t, centres_px[k].copy(), centres_ref[k].copy(), float(scores[k]))
                self._accepted.extend([pend, obs])
                self._vel = (obs.ref - pend.ref) / dt
                self._last = obs
                self._pending = None
                return
        best = int(np.argmax(scores))
        if scores[best] >= self.min_init_conf:
            self._pending = _Obs(frame_idx, t, centres_px[best].copy(), centres_ref[best].copy(), float(scores[best]))

    # ----------------------------------------------------------- post-processing
    def finalize(self, frame_times: list[tuple[int, float]]) -> pd.DataFrame:
        """Return per-frame ball rows: detected observations plus interpolated gaps."""
        cols = ["frame_idx", "t", "px", "py", "ref_x", "ref_y", "conf", "source"]
        if not self._accepted:
            return pd.DataFrame(columns=cols)
        acc = {o.frame_idx: o for o in self._accepted}
        rows: list[dict] = []
        obs_sorted = sorted(acc.values(), key=lambda o: o.t)
        times = np.array([o.t for o in obs_sorted])
        for f, t in frame_times:
            if f in acc:
                o = acc[f]
                rows.append(
                    dict(frame_idx=f, t=t, px=o.px[0], py=o.px[1], ref_x=o.ref[0], ref_y=o.ref[1],
                         conf=o.conf, source="detected")
                )  # fmt: skip
                continue
            i = int(np.searchsorted(times, t))
            if i == 0 or i >= len(times):
                continue
            a, b = obs_sorted[i - 1], obs_sorted[i]
            if b.t - a.t > self.max_interp_gap_s:
                continue
            w = (t - a.t) / (b.t - a.t)
            px = a.px * (1 - w) + b.px * w
            ref = a.ref * (1 - w) + b.ref * w
            rows.append(
                dict(frame_idx=f, t=t, px=px[0], py=px[1], ref_x=ref[0], ref_y=ref[1],
                     conf=0.5 * min(a.conf, b.conf), source="interpolated")
            )  # fmt: skip
        return pd.DataFrame(rows, columns=cols)
