"""Orchestrates the tactical analysis of a session."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..config import TacticalThresholds
from . import offball as ob
from .frames import Scene
from .insights import build_insights
from .stats import compute_player_stats, compute_team_stats

log = logging.getLogger(__name__)


@dataclass
class EngineResult:
    scene: Scene
    episodes: list[ob.Episode]
    option_scores: np.ndarray
    insights: list[dict[str, Any]]
    player_stats: pd.DataFrame
    team_stats: dict[str, dict[str, float]] = field(default_factory=dict)


def run_engine(scene: Scene, thr: TacticalThresholds | None = None) -> EngineResult:
    """Run every detector, aggregate to insights and compute statistics."""
    thr = thr or TacticalThresholds()
    runs = ob.detect_runs(scene, thr)
    opt = ob.option_series(scene, thr)
    episodes: list[ob.Episode] = []
    episodes += runs
    episodes += ob.detect_option_episodes(scene, thr, opt)
    episodes += ob.detect_overlaps(scene, thr)
    episodes += ob.detect_beyond_line(scene, thr)
    episodes += ob.detect_congestion(scene, thr)
    episodes += ob.detect_uncovered_advances(scene, thr, runs)
    episodes += ob.detect_stretch(scene, thr)
    episodes += ob.detect_transitions(scene, thr, runs)
    log.info("Detected %d raw episodes", len(episodes))
    insights = build_insights(scene, thr, episodes, opt)
    stats = compute_player_stats(scene, thr, opt, episodes)
    return EngineResult(scene, episodes, opt, insights, stats, compute_team_stats(scene))
