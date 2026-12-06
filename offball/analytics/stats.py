"""Per-player and per-team movement statistics derived from a Scene."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import TacticalThresholds
from .frames import Scene
from .offball import Episode
from .spatial import voronoi_control

REGION_ROWS = ("defensive third", "middle third", "attacking third")
REGION_COLS = ("left channel", "central", "right channel")


def team_name(team: int) -> str:
    return {0: "Team A", 1: "Team B"}.get(int(team), "Unassigned")


def player_name(track_id: int, team: int | None = None) -> str:
    base = f"Player {track_id}"
    return f"{base} ({team_name(team)})" if team is not None and team >= 0 else base


def region_shares(scene: Scene, j: int) -> pd.DataFrame:
    """Share of observed time in a 3x3 grid (thirds along the attack axis x channels)."""
    team = int(scene.teams[j])
    p = scene.pos[:, j]
    ok = np.isfinite(p).all(axis=1)
    grid = np.zeros((3, 3))
    if ok.sum() == 0:
        return pd.DataFrame(grid, index=REGION_ROWS, columns=REGION_COLS)
    d = np.asarray(scene.depth(p[ok, 0], team if team >= 0 else 0))
    r = np.clip((d / scene.length * 3).astype(int), 0, 2)
    c = np.clip((p[ok, 1] / scene.width * 3).astype(int), 0, 2)
    for ri, ci in zip(r, c, strict=True):
        grid[ri, ci] += 1
    grid /= grid.sum()
    return pd.DataFrame(grid, index=REGION_ROWS, columns=REGION_COLS)


def compute_player_stats(scene: Scene, thr: TacticalThresholds, opt: np.ndarray, episodes: list[Episode]) -> pd.DataFrame:
    """One row per tracked player. Distances/speeds are in ``scene.unit_label``."""
    m = scene.m2u
    rows = []
    # Voronoi space share (subsampled in time for speed)
    area_acc = np.zeros(len(scene.ids))
    area_n = np.zeros(len(scene.ids))
    for i in range(0, scene.n_t, max(1, scene.n_t // 400)):
        a, _ = voronoi_control(scene.pos[i], scene.teams, scene.length, scene.width, cell=2.5)
        ok = np.isfinite(scene.pos[i]).all(axis=1)
        area_acc[ok] += a[ok]
        area_n[ok] += 1
    for j, tid in enumerate(scene.ids):
        team = int(scene.teams[j])
        p = scene.pos[:, j]
        ok = np.isfinite(p).all(axis=1)
        if ok.sum() < 2:
            continue
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        valid = np.isfinite(step) & (step / scene.dt <= 12.5 * m)
        dist = float(step[valid].sum())
        speed = np.linalg.norm(scene.vel[:, j], axis=1)
        speed = speed[np.isfinite(speed)]
        first_t, last_t = float(scene.times[ok][0]), float(scene.times[ok][-1])
        seen = float(ok.sum() * scene.dt)
        in_poss = ok & (scene.state_team == team) & (team >= 0)
        out_poss = ok & (scene.state_team == 1 - team) & (team >= 0)
        d_all = np.asarray(scene.depth(p[:, 0], team if team >= 0 else 0))
        opt_j = opt[:, j]
        opt_valid = np.isfinite(opt_j)
        mine = [e for e in episodes if j in e.get("player_idx", [])[:1]]

        def n_of(kind: str, mine: list[Episode] = mine) -> int:
            return sum(1 for e in mine if e["kind"] == kind)

        dist_ball = np.linalg.norm(p - scene.ball, axis=1)
        rows.append(
            dict(
                track_id=int(tid), team=team, first_t=first_t, last_t=last_t, seen_s=seen,
                coverage=float(seen / max(last_t - first_t + scene.dt, 1e-6)),
                distance=dist, avg_speed=float(np.mean(speed)) if len(speed) else float("nan"),
                top_speed=float(np.percentile(speed, 95)) if len(speed) else float("nan"),
                time_carrying_s=float((scene.carrier == j).sum() * scene.dt),
                in_possession_s=float(in_poss.sum() * scene.dt),
                out_of_possession_s=float(out_poss.sum() * scene.dt),
                mean_depth_in_poss=float(np.nanmean(d_all[in_poss])) if in_poss.any() else float("nan"),
                mean_depth_out_poss=float(np.nanmean(d_all[out_poss])) if out_poss.any() else float("nan"),
                option_share=float(np.mean(opt_j[opt_valid] >= thr.option_min_score)) if opt_valid.sum() >= 5 else float("nan"),
                option_mean=float(np.nanmean(opt_j)) if opt_valid.sum() >= 5 else float("nan"),
                option_steps=int(opt_valid.sum()),
                runs=n_of("run"), overlaps=n_of("overlap"),
                beyond_line_s=float(sum(e["metrics"]["duration_s"] for e in mine if e["kind"] == "beyond_line")),
                congestion_s=float(sum(e["metrics"]["duration_s"] for e in episodes if e["kind"] == "congestion" and j in e["player_idx"])),
                unused_options=n_of("option_unused"),
                space_owned=float(area_acc[j] / max(area_n[j], 1) / (scene.length * scene.width)),
                mean_ball_distance=float(np.nanmean(dist_ball) / m) if np.isfinite(dist_ball).any() else float("nan"),
            )
        )  # fmt: skip
    return pd.DataFrame(rows).sort_values("track_id").reset_index(drop=True)


def compute_team_stats(scene: Scene) -> dict[str, dict[str, float]]:
    from .spatial import team_extent

    out: dict[str, dict[str, float]] = {}
    n = scene.n_t
    for team in (0, 1):
        ext = np.array([team_extent(scene, i, team) for i in range(0, n, 2)]) / scene.m2u
        out[team_name(team)] = dict(
            mean_depth_extent=float(np.nanmean(ext)) if np.isfinite(ext).any() else float("nan"),
            possession_s=float((scene.state_team == team).sum() * scene.dt),
        )
    return out
