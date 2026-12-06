"""Load everything stored for a session and rebuild the analytic scene on demand."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from . import db
from .analytics import EngineResult, build_scene, run_engine
from .config import AnalysisConfig


@dataclass
class SessionBundle:
    session: dict[str, Any]
    video: dict[str, Any]
    cfg: AnalysisConfig
    summary: dict[str, Any]
    tracks: pd.DataFrame
    ball: pd.DataFrame
    poss: pd.DataFrame
    events: list[dict[str, Any]]
    insights: list[dict[str, Any]]
    engine: EngineResult | None

    @property
    def is_synthetic(self) -> bool:
        return bool(self.session.get("is_synthetic"))

    @property
    def unit(self) -> str:
        return str(self.summary.get("units", "view units"))


def load_bundle(session_id: int, db_path: Path | None = None, with_engine: bool = True) -> SessionBundle | None:
    sess = db.get_session(session_id, db_path)
    if sess is None:
        return None
    video = db.get_video(sess["video_id"], db_path) or {}
    summary = json.loads(sess["summary_json"]) if sess.get("summary_json") else {}
    cfg = AnalysisConfig.from_json(sess["config_json"])
    tracks = db.load_tracks(session_id, db_path)
    ball = db.load_ball(session_id, db_path)
    poss = db.load_possession(session_id, db_path)
    engine = None
    if with_engine and not tracks.empty and sess["status"] == "completed":
        pitch = summary.get("pitch", {})
        scene = build_scene(
            tracks, ball, poss,
            length=float(pitch.get("length", 100.0)), width=float(pitch.get("width", 60.0)),
            calibrated=bool(summary.get("calibrated", False)),
            attack_direction=cfg.attack_direction, assumed_view_width_m=cfg.assumed_view_width_m,
        )  # fmt: skip
        if scene is not None:
            engine = run_engine(scene)
    return SessionBundle(
        sess, video, cfg, summary, tracks, ball, poss,
        db.load_events(session_id, db_path), db.load_insights(session_id, db_path), engine,
    )  # fmt: skip
