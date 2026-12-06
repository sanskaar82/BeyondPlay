"""Camera-motion compensation and image -> analysis-plane coordinate mapping.

Analysis plane
--------------
* **Calibrated** (>= 4 image/pitch point pairs given): a homography maps the reference
  frame (first analysed frame) to pitch metres, so units are real metres.
* **Uncalibrated**: positions are expressed in *view units* - the reference frame is
  scaled so that its width is 100 units. These are **not metres**; speeds/distances are
  reported in view-units and labelled as such throughout the application.

Camera motion
-------------
A similarity transform (translation + zoom + small rotation) between consecutive
analysed frames is estimated from sparse optical flow on background features (player
boxes masked out) and chained back to the reference frame. This handles a panning /
zooming broadcast camera approximately. It cannot model strong perspective change or
cuts (cuts are detected and reset the chain, flagged in the session summary).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

IDENTITY = np.eye(3, dtype=np.float64)


def affine_to_row(m: np.ndarray) -> tuple[float, float, float, float, float, float]:
    return (m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2])


def row_to_matrix(row: tuple[float, ...] | np.ndarray) -> np.ndarray:
    m = np.eye(3, dtype=np.float64)
    m[0, :] = row[0:3]
    m[1, :] = row[3:6]
    return m


@dataclass
class CoordinateSystem:
    """Maps reference-frame pixels to the analysis plane."""

    calibrated: bool
    length: float  # extent of the plane along x
    width: float  # extent along y
    homography: np.ndarray  # 3x3: reference pixels -> analysis plane
    units: str  # "m" | "view"

    @property
    def unit_label(self) -> str:
        return "m" if self.calibrated else "view units"

    def to_plane(self, pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros((0, 2))
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)

    @classmethod
    def uncalibrated(cls, ref_width: int, ref_height: int) -> CoordinateSystem:
        s = 100.0 / max(ref_width, 1)
        h = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)
        return cls(False, 100.0, ref_height * s, h, "view")

    @classmethod
    def from_calibration(cls, image_pts: list[list[float]], pitch_pts: list[list[float]], length: float, width: float) -> CoordinateSystem:
        src = np.asarray(image_pts, dtype=np.float64)
        dst = np.asarray(pitch_pts, dtype=np.float64)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[0] < 4 or src.shape[1] != 2:
            raise ValueError("Calibration needs >= 4 matching (x, y) image/pitch point pairs.")
        h, _ = cv2.findHomography(src, dst, 0)
        if h is None or not np.isfinite(h).all():
            raise ValueError("Calibration points are degenerate (e.g. collinear).")
        return cls(True, length, width, h, "m")


def pitch_template_points(length: float = 105.0, width: float = 68.0) -> dict[str, list[float]]:
    """Named pitch landmarks (metres) users can map to image points when calibrating."""
    return {
        "Top-left corner": [0.0, 0.0],
        "Top-right corner": [length, 0.0],
        "Bottom-right corner": [length, width],
        "Bottom-left corner": [0.0, width],
        "Halfway line / top touchline": [length / 2, 0.0],
        "Halfway line / bottom touchline": [length / 2, width],
        "Centre circle centre": [length / 2, width / 2],
        "Left penalty spot": [11.0, width / 2],
        "Right penalty spot": [length - 11.0, width / 2],
    }


class CameraMotionEstimator:
    """Chains frame-to-frame similarity transforms back to the first frame."""

    def __init__(self, analysis_width: int = 480, enabled: bool = True):
        self.enabled = enabled
        self.analysis_width = analysis_width
        self._prev_gray: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self._scale = 1.0
        self._to_ref = IDENTITY.copy()  # current frame px -> reference px
        self.cuts: list[int] = []
        self.failures = 0

    def _prep(self, frame: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        self._scale = self.analysis_width / w if w > self.analysis_width else 1.0
        small = cv2.resize(frame, None, fx=self._scale, fy=self._scale) if self._scale != 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes * self._scale:
            mask[max(0, int(y1) - 4) : int(y2) + 4, max(0, int(x1) - 4) : int(x2) + 4] = 0
        return gray, mask

    def update(self, frame: np.ndarray, boxes: np.ndarray, frame_idx: int) -> np.ndarray:
        """Return the 3x3 matrix mapping this frame's pixels to the reference frame."""
        if not self.enabled:
            return IDENTITY.copy()
        gray, mask = self._prep(frame, boxes)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray, self._prev_mask = gray, mask
            return self._to_ref.copy()
        m_small = self._estimate(self._prev_gray, gray, self._prev_mask)
        if m_small is None:
            self.failures += 1
        else:
            s = self._scale
            scale_up = np.diag([1 / s, 1 / s, 1.0])
            scale_dn = np.diag([s, s, 1.0])
            # m_small maps previous-small -> current-small coordinates; invert for cur -> prev
            cur_to_prev_small = np.linalg.inv(m_small)
            cur_to_prev = scale_up @ cur_to_prev_small @ scale_dn
            if self._is_cut(cur_to_prev):
                self.cuts.append(frame_idx)
                log.warning("Possible camera cut at frame %d; resetting motion chain", frame_idx)
                self._to_ref = IDENTITY.copy()
            else:
                self._to_ref = self._to_ref @ cur_to_prev
        self._prev_gray, self._prev_mask = gray, mask
        return self._to_ref.copy()

    @staticmethod
    def _is_cut(m: np.ndarray) -> bool:
        tx, ty = m[0, 2], m[1, 2]
        scale = float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
        return bool(np.hypot(tx, ty) > 400 or abs(scale - 1) > 0.25)

    @staticmethod
    def _estimate(prev: np.ndarray, cur: np.ndarray, mask: np.ndarray | None) -> np.ndarray | None:
        pts = cv2.goodFeaturesToTrack(prev, 300, 0.01, 8, mask=mask)
        if pts is None or len(pts) < 12:
            return None
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None)
        if nxt is None:
            return None
        good = st.reshape(-1) == 1
        if good.sum() < 12:
            return None
        a, b = pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
        m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if m is None or inl is None or inl.sum() < 10:
            return None
        full = np.eye(3)
        full[:2, :] = m
        # dead-band: sensor noise on a static camera must not accumulate as fake drift
        scale = float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
        rot = abs(np.arctan2(m[1, 0], m[0, 0]))
        if np.hypot(m[0, 2], m[1, 2]) < 0.25 and abs(scale - 1) < 0.0015 and rot < 0.0015:
            return np.eye(3)
        return full


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box: the point where the player touches the pitch."""
    if len(boxes) == 0:
        return np.zeros((0, 2))
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3]], axis=1)


def apply_matrix(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2))
    p = np.asarray(pts, dtype=np.float64)
    ones = np.ones((len(p), 1))
    q = (m @ np.hstack([p, ones]).T).T
    return q[:, :2] / q[:, 2:3]
