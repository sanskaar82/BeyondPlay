"""Shared fixtures. All runtime data is redirected to a temporary directory *before* the
application modules are imported, so tests never touch the real database or models."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="offball_tests_"))
os.environ["OFFBALL_DATA_DIR"] = str(_TMP / "data")
os.environ["OFFBALL_MODELS_DIR"] = str(_TMP / "models")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from offball import config, db  # noqa: E402
from offball.detection import FrameDetections  # noqa: E402


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    p = tmp_path / "test.sqlite3"
    db.init_db(p)
    return p


@pytest.fixture(scope="session")
def sim() -> dict:
    from offball.demo import simulate_match

    return simulate_match(seed=7, duration_s=40.0)


@pytest.fixture(scope="session")
def synthetic_video(sim, tmp_path_factory) -> Path:
    from offball.demo import render_synthetic_video

    p = tmp_path_factory.mktemp("vid") / "synthetic.mp4"
    render_synthetic_video(sim, p)
    return p


@pytest.fixture()
def tiny_video(tmp_path: Path) -> Path:
    """A 30-frame mp4v clip (valid file, no people) for validation/streaming tests."""
    p = tmp_path / "tiny.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(30):
        w.write(np.full((120, 160, 3), i * 8 % 255, np.uint8))
    w.release()
    return p


class SimDetector:
    """Mock detector replaying simulator ground truth (with the frame order it is called in)."""

    name = "mock-sim"

    def __init__(self, sim: dict, stride: int = 1):
        self.by_f = {f: g for f, g in sim["tracks"].groupby("frame_idx")}
        self.ball = {int(r.frame_idx): r for r in sim["ball"].itertuples(index=False)}
        self.stride = stride
        self.n = 0

    def info(self) -> dict:
        return {"detector": "mock-sim"}

    def detect(self, frames: list[np.ndarray]) -> list[FrameDetections]:
        out = []
        for _ in frames:
            f = self.n * self.stride
            self.n += 1
            g = self.by_f.get(f, pd.DataFrame(columns=["x1", "y1", "x2", "y2", "conf"]))
            boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32) if len(g) else np.zeros((0, 4), np.float32)
            scores = g["conf"].to_numpy(np.float32) if len(g) else np.zeros(0, np.float32)
            b = self.ball.get(f)
            bb = np.array([[b.px - 4, b.py - 4, b.px + 4, b.py + 4]], np.float32) if b is not None else np.zeros((0, 4), np.float32)
            bs = np.array([0.7], np.float32) if b is not None else np.zeros(0, np.float32)
            out.append(FrameDetections(boxes, scores, bb, bs))
        return out


@pytest.fixture()
def sim_detector(sim) -> SimDetector:
    return SimDetector(sim)


@pytest.fixture(scope="session", autouse=True)
def _dirs() -> None:
    config.ensure_dirs()
