"""Spatial primitives: space control, lane clearance, defensive line, congestion."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .frames import Scene


def voronoi_control(
    points: np.ndarray, teams: np.ndarray, length: float, width: float, cell: float = 2.0
) -> tuple[np.ndarray, dict[int, float]]:
    """Nearest-player (Voronoi) space control on a regular grid.

    Returns the per-player owned area (plane units^2) and per-team share in [0, 1].
    Rows of ``points`` with NaN are ignored. A simple approximation of pitch control:
    it ignores velocities and player reaction times.
    """
    ok = np.isfinite(points).all(axis=1)
    area = np.zeros(len(points))
    if ok.sum() < 2:
        return area, {}
    xs = np.arange(cell / 2, length, cell)
    ys = np.arange(cell / 2, width, cell)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    idx = np.where(ok)[0]
    _, nn = cKDTree(points[idx]).query(grid)
    counts = np.bincount(nn, minlength=len(idx)).astype(float) * cell * cell
    area[idx] = counts
    total = counts.sum()
    share: dict[int, float] = {}
    for team in (0, 1):
        m = teams[idx] == team
        share[team] = float(counts[m].sum() / total) if total > 0 else float("nan")
    return area, share


def nearest_distance(point: np.ndarray, others: np.ndarray) -> tuple[float, int]:
    """Distance from ``point`` to the closest finite row of ``others`` and its row index."""
    if not np.isfinite(point).all():
        return float("nan"), -1
    ok = np.isfinite(others).all(axis=1)
    if not ok.any():
        return float("inf"), -1
    d = np.linalg.norm(others[ok] - point, axis=1)
    k = int(np.argmin(d))
    return float(d[k]), int(np.where(ok)[0][k])


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances from rows of ``p`` to segment ab and their projection parameter t."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-9:
        return np.linalg.norm(p - a, axis=1), np.zeros(len(p))
    t = ((p - a) @ ab) / denom
    proj = a + np.clip(t, 0, 1)[:, None] * ab
    return np.linalg.norm(p - proj, axis=1), t


def lane_score(a: np.ndarray, b: np.ndarray, opponents: np.ndarray, clear_radius: float) -> tuple[float, int]:
    """Openness in [0, 1] of the straight passing lane a->b, and the closest blocker's row.

    Only opponents whose projection falls between 10 % and 90 % of the lane count (a
    defender pressing the passer or the receiver does not block the lane itself).
    Score 0 when a defender sits on the line, 1 once all are >= 1.6 * ``clear_radius`` away.
    """
    ok = np.isfinite(opponents).all(axis=1)
    if not ok.any():
        return 1.0, -1
    o = opponents[ok]
    d, t = point_segment_distance(o, a, b)
    mid = (t >= 0.1) & (t <= 0.9)
    if not mid.any():
        return 1.0, -1
    dm = np.where(mid, d, np.inf)
    k = int(np.argmin(dm))
    lo = 0.4 * clear_radius
    hi = 1.6 * clear_radius
    return float(np.clip((dm[k] - lo) / (hi - lo), 0, 1)), int(np.where(ok)[0][k])


def defensive_line_depth(scene: Scene, i: int, defending_team: int) -> float:
    """Depth (in the attackers' frame) of the defending team's last outfield line.

    The deepest tracked player is assumed to be the goalkeeper when >= 6 defenders are
    tracked; the line is then the next deepest. The assumption is documented and
    reported as a limitation (goalkeepers are not classified).
    """
    members = scene.team_members(defending_team)
    p = scene.pos[i, members]
    ok = np.isfinite(p).all(axis=1)
    if ok.sum() < 3:
        return float("nan")
    attacking_team = 1 - defending_team
    d = np.sort(np.asarray(scene.depth(p[ok, 0], attacking_team)))[::-1]
    return float(d[1] if ok.sum() >= 6 else d[0])


def team_extent(scene: Scene, i: int, team: int) -> float:
    """Depth span (deepest minus most advanced outfield player) of a team at step ``i``."""
    members = scene.team_members(team)
    p = scene.pos[i, members]
    ok = np.isfinite(p).all(axis=1)
    if ok.sum() < 5:
        return float("nan")
    d = np.sort(np.asarray(scene.depth(p[ok, 0], team)))  # ascending: own goal first
    if ok.sum() >= 6:
        d = d[1:]  # drop the presumed goalkeeper (closest to own goal)
    return float(d[-1] - d[0])


def congestion_density(
    scene: Scene, step_mask: np.ndarray, team: int | None = None, cell: float = 3.0, sigma: float = 4.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-smoothed player occupancy over the chosen time steps (counts / step)."""
    xs = np.arange(cell / 2, scene.length, cell)
    ys = np.arange(cell / 2, scene.width, cell)
    gx, gy = np.meshgrid(xs, ys)
    dens = np.zeros_like(gx)
    members = list(range(len(scene.ids))) if team is None else [int(m) for m in scene.team_members(team)]
    steps = np.where(step_mask)[0]
    if len(steps) == 0 or not members:
        return xs, ys, dens
    s2 = 2 * (sigma * 1.0) ** 2
    for i in steps:
        for j in members:
            p = scene.pos[i, j]
            if np.isfinite(p).all():
                dens += np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / s2)
    dens /= len(steps)
    return xs, ys, dens
