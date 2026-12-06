"""Object detection interfaces and the YOLO implementation.

``Detector`` is the seam used by the pipeline; unit tests plug in mock
detectors, the application uses :class:`YoloDetector` (Ultralytics YOLO11,
COCO-pretrained: class 0 = person, class 32 = sports ball).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import config

log = logging.getLogger(__name__)

COCO_PERSON = 0
COCO_BALL = 32


class ModelLoadError(RuntimeError):
    """Raised when model weights cannot be found, downloaded or loaded."""


@dataclass
class FrameDetections:
    """Detections of one frame, in the pixel space of the frame that was passed in."""

    person_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    person_scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    ball_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    ball_scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    keypoints: np.ndarray | None = None  # (N, 17, 3) aligned with person_boxes (optional)

    def scaled(self, factor: float) -> FrameDetections:
        k = None if self.keypoints is None else self.keypoints * np.array([factor, factor, 1])
        return FrameDetections(
            self.person_boxes * factor,
            self.person_scores,
            self.ball_boxes * factor,
            self.ball_scores,
            k,
        )


class Detector(Protocol):
    """Anything that turns a batch of BGR frames into per-frame detections."""

    name: str

    def detect(self, frames: list[np.ndarray]) -> list[FrameDetections]: ...

    def info(self) -> dict[str, Any]: ...


def resolve_device(requested: str = "auto") -> str:
    """Pick 'cuda:0' when a CUDA build of torch sees a GPU, else 'cpu'."""
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def ensure_weights(name: str, models_dir: Path | None = None) -> Path:
    """Return a local path to ``name``, downloading official Ultralytics weights if needed."""
    models_dir = models_dir or config.MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    direct = Path(name)
    if direct.exists():
        return direct
    local = models_dir / direct.name
    if local.exists():
        return local
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        got = Path(attempt_download_asset(str(local)))
    except Exception as exc:
        raise ModelLoadError(
            f"Could not download weights '{name}': {exc}. Check your internet connection or place the file manually in {models_dir}."
        ) from exc
    if not got.exists():
        raise ModelLoadError(f"Weights '{name}' unavailable. Place the file in {models_dir}.")
    return got


class YoloDetector:
    """Person + ball detector backed by a COCO-pretrained Ultralytics YOLO model."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        device: str = "auto",
        imgsz: int = 960,
        person_conf: float = 0.3,
        ball_conf: float = 0.08,
        with_pose: bool = False,
    ):
        self.name = model_name
        self.imgsz = imgsz
        self.person_conf = person_conf
        self.ball_conf = ball_conf
        self.device = resolve_device(device)
        self.with_pose = with_pose
        self._model: Any = None
        self._weights: Path | None = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO

                self._weights = ensure_weights(self.name)
                self._model = YOLO(str(self._weights))
                log.info("Loaded %s on %s", self._weights, self.device)
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(f"Failed to load model '{self.name}': {exc}") from exc
        return self._model

    def info(self) -> dict[str, Any]:
        return {
            "detector": "ultralytics-yolo",
            "weights": self.name,
            "device": self.device,
            "imgsz": self.imgsz,
            "license": "AGPL-3.0 (Ultralytics) - see docs/MODELS.md",
        }

    def detect(self, frames: list[np.ndarray]) -> list[FrameDetections]:
        if not frames:
            return []
        model = self._load()
        conf = min(self.person_conf, self.ball_conf)
        try:
            results = model.predict(
                frames,
                imgsz=self.imgsz,
                conf=conf,
                classes=[COCO_PERSON, COCO_BALL],
                device=self.device,
                half=self.device.startswith("cuda"),
                verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Detector inference failed: {exc}") from exc
        out: list[FrameDetections] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append(FrameDetections())
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            scores = r.boxes.conf.cpu().numpy().astype(np.float32)
            cls = r.boxes.cls.cpu().numpy().astype(int)
            pm = (cls == COCO_PERSON) & (scores >= self.person_conf)
            bm = (cls == COCO_BALL) & (scores >= self.ball_conf)
            out.append(FrameDetections(xyxy[pm], scores[pm], xyxy[bm], scores[bm]))
        return out


class PoseEstimator:
    """Optional COCO-keypoint model used to estimate body orientation (experimental)."""

    def __init__(self, model_name: str = "yolo11n-pose.pt", device: str = "auto", imgsz: int = 960):
        self.name = model_name
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(ensure_weights(self.name)))
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(f"Failed to load pose model '{self.name}': {exc}") from exc
        return self._model

    def estimate(self, frames: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return per frame ``(boxes_xyxy (N,4), keypoints (N,17,3))``."""
        model = self._load()
        results = model.predict(frames, imgsz=self.imgsz, conf=0.25, device=self.device, verbose=False)
        out = []
        for r in results:
            if r.boxes is None or r.keypoints is None or len(r.boxes) == 0:
                out.append((np.zeros((0, 4), np.float32), np.zeros((0, 17, 3), np.float32)))
                continue
            kp = r.keypoints.data.cpu().numpy().astype(np.float32)
            out.append((r.boxes.xyxy.cpu().numpy().astype(np.float32), kp))
        return out


def facing_from_keypoints(kp: np.ndarray, min_conf: float = 0.4) -> float:
    """Estimate left/right facing in the image plane from one skeleton.

    Returns a value in [-1, 1]: +1 facing image-right, -1 facing image-left, NaN when
    the nose or shoulders are not visible. This is a coarse 2-D cue, not a 3-D heading.
    """
    nose, ls, rs = kp[0], kp[5], kp[6]
    if nose[2] < min_conf or ls[2] < min_conf or rs[2] < min_conf:
        return float("nan")
    mid_x = (ls[0] + rs[0]) / 2.0
    width = abs(ls[0] - rs[0]) + 1e-6
    return float(np.clip((nose[0] - mid_x) / width * 2.0, -1.0, 1.0))
