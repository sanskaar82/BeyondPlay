"""Central configuration: paths, environment overrides and analysis settings."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


DATA_DIR = _env_path("OFFBALL_DATA_DIR", PROJECT_ROOT / "data")
MODELS_DIR = _env_path("OFFBALL_MODELS_DIR", PROJECT_ROOT / "models")
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
SAMPLE_DIR = DATA_DIR / "samples"
DB_PATH = _env_path("OFFBALL_DB_PATH", DATA_DIR / "offball.sqlite3")

SUPPORTED_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
MAX_UPLOAD_MB = int(os.environ.get("OFFBALL_MAX_UPLOAD_MB", "2000"))


def ensure_dirs() -> None:
    """Create all runtime directories."""
    for d in (DATA_DIR, MODELS_DIR, UPLOAD_DIR, OUTPUT_DIR, SAMPLE_DIR):
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class AnalysisConfig:
    """User-tunable settings of one analysis session (persisted as JSON)."""

    # --- detection / performance -------------------------------------------------
    model_name: str = "yolo11n.pt"
    device: str = "auto"  # "auto" | "cpu" | "cuda:0"
    imgsz: int = 960  # YOLO inference size (long side); larger helps the ball
    frame_stride: int = 2  # analyse every Nth frame
    max_width: int = 0  # downscale frames wider than this before inference (0 = off)
    batch_size: int = 8
    person_conf: float = 0.30
    ball_conf: float = 0.08
    start_s: float = 0.0
    end_s: float = 0.0  # 0 = until the end
    max_frames: int = 0  # cap on analysed frames (0 = no cap)
    # --- camera / pitch ----------------------------------------------------------
    camera_motion: bool = True  # compensate panning broadcast cameras (translation+zoom)
    calibration: dict[str, Any] | None = None  # {"image_points", "pitch_points"}
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    attack_direction: int = 1  # +1: team A attacks towards +x of the analysis plane
    # Only used for *thresholds* when uncalibrated: how many metres the reference frame
    # width roughly spans. Never used to report metres.
    assumed_view_width_m: float = 50.0
    # --- optional modules ----------------------------------------------------
    use_pose: bool = False
    pose_model: str = "yolo11n-pose.pt"
    # --- track post-processing ---------------------------------------------------
    min_track_seconds: float = 1.0
    stitch_max_gap_s: float = 2.0
    # --- output ------------------------------------------------------------------
    render_video: bool = True
    video_kind: str = "match"  # "match" | "training"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str | None) -> AnalysisConfig:
        if not text:
            return cls()
        data = json.loads(text)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class TacticalThresholds:
    """Off-ball engine thresholds in metre-equivalents (scaled to view units if uncalibrated)."""

    analysis_hz: float = 5.0
    max_interp_gap_s: float = 1.0
    run_min_speed: float = 3.0  # units/s along the attacking axis
    run_min_duration_s: float = 1.2
    run_space_radius: float = 7.0  # nearest opponent distance at the run target
    lane_clear_radius: float = 2.5
    option_min_score: float = 0.55
    option_min_duration_s: float = 1.5
    option_min_forward: float = 4.0
    congestion_radius: float = 4.0
    congestion_min_duration_s: float = 2.5
    cover_radius: float = 6.0
    overlap_max_duration_s: float = 5.0
    min_confidence: float = 0.35  # insights below this are discarded
    possession_min_confidence: float = 0.5
    extra: dict[str, Any] = field(default_factory=dict)
