"""Team assignment from jersey colour (unsupervised, two clusters)."""

from __future__ import annotations

import logging

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

log = logging.getLogger(__name__)


def jersey_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Mean Lab colour of the torso region of a player box (grass pixels suppressed)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 14:
        return None
    # torso: central 50% of the width, 18%-55% of the height
    tx1, tx2 = x1 + int(bw * 0.25), x2 - int(bw * 0.25)
    ty1, ty2 = y1 + int(bh * 0.18), y1 + int(bh * 0.55)
    tx1, ty1 = max(0, tx1), max(0, ty1)
    tx2, ty2 = min(w, tx2), min(h, ty2)
    if tx2 - tx1 < 2 or ty2 - ty1 < 2:
        return None
    patch = frame[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # suppress green pitch pixels
    grass = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    keep = ~grass
    if keep.sum() < 8:
        keep = np.ones_like(keep)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[keep].mean(axis=0)


class TeamClassifier:
    """Collects jersey colours during the run, then clusters them into two teams."""

    def __init__(self, max_samples: int = 6000, seed: int = 7):
        self._samples: list[np.ndarray] = []
        self._track_ids: list[int] = []
        self.max_samples = max_samples
        self.centroids: np.ndarray | None = None
        self._rng = np.random.default_rng(seed)

    def add(self, track_id: int, feature: np.ndarray | None) -> None:
        if feature is None:
            return
        if len(self._samples) < self.max_samples:
            self._samples.append(feature)
            self._track_ids.append(track_id)
        else:  # reservoir-style replacement keeps memory bounded
            j = int(self._rng.integers(0, self.max_samples))
            self._samples[j] = feature
            self._track_ids[j] = track_id

    def fit(self) -> bool:
        if len(self._samples) < 20:
            log.warning("Too few jersey samples (%d) for team clustering", len(self._samples))
            return False
        x = np.asarray(self._samples, dtype=np.float64)
        # Emphasise chroma (a, b) over lightness: lighting varies across the pitch.
        w = np.array([0.5, 1.0, 1.0])
        np.random.seed(7)
        cent, _ = kmeans2(x * w, 2, minit="++", seed=7)
        if np.linalg.norm(cent[0] - cent[1]) < 6.0:
            log.warning("Jersey colours of both clusters are nearly identical; teams unreliable")
        self.centroids = cent / w
        return True

    def assign_tracks(self, tracks: pd.DataFrame) -> dict[int, int]:
        """Majority vote of per-sample cluster labels for every track id (0/1)."""
        if self.centroids is None or not self._samples:
            return {}
        x = np.asarray(self._samples)
        d = np.linalg.norm(x[:, None, :] - self.centroids[None, :, :], axis=2)
        labels = d.argmin(axis=1)
        votes: dict[int, list[int]] = {}
        for tid, lab in zip(self._track_ids, labels, strict=True):
            votes.setdefault(tid, []).append(int(lab))
        return {tid: int(round(np.mean(v))) for tid, v in votes.items()}
