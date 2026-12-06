"""Resample raw tracking output into a regular-time :class:`Scene` for analytics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import TacticalThresholds


@dataclass
class Scene:
    """Regular-time-grid view of one session in the analysis plane.

    All geometric thresholds used by the engine are written in *metres*; ``m2u``
    converts them to plane units (1.0 when calibrated, ``100 / assumed_view_width_m``
    otherwise). ``unit_label`` is what must be displayed to users.
    """

    times: np.ndarray  # (T,)
    frame_idx: np.ndarray  # (T,) nearest analysed frame
    ids: list[int]
    teams: np.ndarray  # (P,) 0 / 1 / -1 unknown
    pos: np.ndarray  # (T, P, 2) NaN where unobserved
    vel: np.ndarray  # (T, P, 2) units / s
    ball: np.ndarray  # (T, 2)
    carrier: np.ndarray  # (T,) player index or -1 (confirmed only)
    carrier_conf: np.ndarray  # (T,)
    poss_status: np.ndarray  # (T,) 'confirmed' | 'uncertain' | 'none'
    state_team: np.ndarray  # (T,) team in possession (confirmed, bridged), else -1
    length: float
    width: float
    calibrated: bool
    unit_label: str
    m2u: float
    attack_dir: dict[int, int] = field(default_factory=lambda: {0: 1, 1: -1})
    dt: float = 0.2

    @property
    def n_t(self) -> int:
        return len(self.times)

    def index_of(self, track_id: int) -> int:
        return self.ids.index(track_id)

    def depth(self, x: np.ndarray | float, team: int) -> np.ndarray | float:
        """Position along the attacking axis of ``team``: grows towards the opponent goal."""
        return x if self.attack_dir.get(team, 1) > 0 else self.length - x

    def axis_speed(self, vx: np.ndarray | float, team: int) -> np.ndarray | float:
        return vx * self.attack_dir.get(team, 1)

    def team_members(self, team: int) -> np.ndarray:
        return np.where(self.teams == team)[0]

    def frame_at(self, i: int) -> int:
        return int(self.frame_idx[i])


def _nan_smooth(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    out = np.full_like(a, np.nan)
    pad = k // 2
    n = len(a)
    for i in range(n):
        w = a[max(0, i - pad) : min(n, i + pad + 1)]
        if np.isfinite(w).any():
            out[i] = np.nanmean(w)
    return np.where(np.isfinite(a), out, np.nan)


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def build_scene(
    tracks: pd.DataFrame,
    ball: pd.DataFrame,
    poss: pd.DataFrame,
    *,
    length: float,
    width: float,
    calibrated: bool,
    attack_direction: int = 1,
    assumed_view_width_m: float = 50.0,
    thr: TacticalThresholds | None = None,
) -> Scene | None:
    """Return a Scene, or ``None`` when there is not enough data to analyse."""
    thr = thr or TacticalThresholds()
    if tracks.empty or tracks["track_id"].nunique() < 2:
        return None
    t_all = np.sort(tracks["t"].unique())
    step = float(np.median(np.diff(t_all))) if len(t_all) > 1 else 0.2
    dt = max(step, 1.0 / thr.analysis_hz)
    times = np.arange(t_all[0], t_all[-1] + 1e-9, dt)
    if len(times) < 5:
        return None
    frame_times = tracks[["frame_idx", "t"]].drop_duplicates().sort_values("t")
    nearest = np.searchsorted(frame_times["t"].to_numpy(), times).clip(0, len(frame_times) - 1)
    frame_idx = frame_times["frame_idx"].to_numpy()[nearest]

    ids = sorted(int(i) for i in tracks["track_id"].unique())
    teams = np.full(len(ids), -1, dtype=int)
    pos = np.full((len(times), len(ids), 2), np.nan)
    m2u = 1.0 if calibrated else 100.0 / max(assumed_view_width_m, 1.0)
    gap = thr.max_interp_gap_s
    k_smooth = 3
    for _j, (tid, g) in enumerate(tracks.groupby("track_id")):
        g = g.sort_values("t")
        tv = g["t"].to_numpy()
        tm = g["team"].dropna()
        teams[ids.index(int(tid))] = int(tm.mode().iloc[0]) if len(tm) else -1
        col = ids.index(int(tid))
        lo = np.searchsorted(times, tv[0] - 1e-9)
        hi = np.searchsorted(times, tv[-1] + 1e-9)
        if hi <= lo:
            continue
        tg = times[lo:hi]
        xi = np.interp(tg, tv, g["ax"].to_numpy())
        yi = np.interp(tg, tv, g["ay"].to_numpy())
        right = np.searchsorted(tv, tg).clip(1, len(tv) - 1) if len(tv) > 1 else np.zeros(len(tg), int)
        span = tv[right] - tv[right - 1] if len(tv) > 1 else np.zeros(len(tg))
        near = np.minimum(np.abs(tg - tv[right]), np.abs(tg - tv[(right - 1).clip(0)]))
        ok = (span <= gap) | (near <= dt * 0.6)
        xi[~ok], yi[~ok] = np.nan, np.nan
        pos[lo:hi, col, 0] = _nan_smooth(xi, k_smooth)
        pos[lo:hi, col, 1] = _nan_smooth(yi, k_smooth)

    vel = np.full_like(pos, np.nan)
    for c in range(2):
        a = pos[:, :, c]
        v2 = (_shift(a, -2) - _shift(a, 2)) / (4 * dt)
        v1 = (_shift(a, -1) - _shift(a, 1)) / (2 * dt)
        vel[:, :, c] = np.where(np.isfinite(v2), v2, v1)
    speed = np.linalg.norm(vel, axis=2)
    bad = speed > 12.5 * m2u  # faster than a sprinter: tracking glitch, not movement
    vel[bad] = np.nan

    bpos = np.full((len(times), 2), np.nan)
    if not ball.empty and {"ax", "ay"} <= set(ball.columns):
        b = ball.dropna(subset=["ax", "ay"]).sort_values("t")
        if len(b) >= 2:
            bt = b["t"].to_numpy()
            bi = np.interp(times, bt, b["ax"].to_numpy())
            bj = np.interp(times, bt, b["ay"].to_numpy())
            near_idx = np.searchsorted(bt, times).clip(1, len(bt) - 1)
            span = bt[near_idx] - bt[near_idx - 1]
            ok = (span <= 1.6) & (times >= bt[0]) & (times <= bt[-1])
            bpos[ok, 0], bpos[ok, 1] = bi[ok], bj[ok]

    carrier = np.full(len(times), -1, dtype=int)
    conf = np.zeros(len(times))
    status = np.array(["none"] * len(times), dtype=object)
    if not poss.empty:
        pt = poss["t"].to_numpy()
        ix = np.searchsorted(pt, times).clip(0, len(pt) - 1)
        left = (ix - 1).clip(0)
        ix = np.where(np.abs(pt[left] - times) < np.abs(pt[ix] - times), left, ix)
        valid = np.abs(pt[ix] - times) <= dt * 1.1
        tid_arr = poss["track_id"].to_numpy()[ix]
        st_arr = poss["status"].to_numpy()[ix]
        cf_arr = poss["confidence"].to_numpy()[ix]
        id_to_col = {t: c for c, t in enumerate(ids)}
        for i in range(len(times)):
            if not valid[i]:
                continue
            status[i] = st_arr[i]
            conf[i] = cf_arr[i]
            if st_arr[i] == "confirmed" and int(tid_arr[i]) in id_to_col:
                carrier[i] = id_to_col[int(tid_arr[i])]

    state = np.full(len(times), -1, dtype=int)
    for i in range(len(times)):
        if carrier[i] >= 0:
            state[i] = teams[carrier[i]]
    # bridge short non-confirmed gaps between confirmed frames of the same team
    last_i, last_team = -1, -1
    max_bridge = int(round(1.5 / dt))
    for i in range(len(times)):
        if state[i] >= 0:
            if last_i >= 0 and last_team == state[i] and 1 < i - last_i <= max_bridge + 1:
                state[last_i + 1 : i] = state[i]
            last_i, last_team = i, state[i]

    scene = Scene(
        times=times,
        frame_idx=frame_idx,
        ids=ids,
        teams=teams,
        pos=pos,
        vel=vel,
        ball=bpos,
        carrier=carrier,
        carrier_conf=conf,
        poss_status=status,
        state_team=state,
        length=length,
        width=width,
        calibrated=calibrated,
        unit_label="m" if calibrated else "view units",
        m2u=m2u,
        attack_dir={0: 1 if attack_direction >= 0 else -1, 1: -1 if attack_direction >= 0 else 1},
        dt=dt,
    )
    return scene
