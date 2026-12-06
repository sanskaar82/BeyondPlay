"""Off-ball movement detectors.

Every detector works on a regular-time :class:`Scene` and returns *episodes*: plain
dicts with ``kind``, ``team``, ``players`` (track ids), ``i0``/``i1`` (grid indices),
``t_start``/``t_end``, ``metrics`` and ``quality`` in [0, 1] (strength of the supporting
evidence, before tracking-coverage / possession-confidence adjustments done in
:mod:`insights`). Detectors only ever look at geometry they actually observed; any
step with missing positions simply cannot contribute.

All thresholds are metre-equivalents scaled with ``scene.m2u``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..config import TacticalThresholds
from .frames import Scene
from .spatial import (
    defensive_line_depth,
    lane_score,
    nearest_distance,
    team_extent,
)

Episode = dict[str, Any]


def find_segments(mask: np.ndarray, min_len: int, bridge: int = 1) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True-runs, bridging gaps of <= ``bridge``."""
    segs: list[list[int]] = []
    i, n = 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if segs and i - segs[-1][1] - 1 <= bridge:
            segs[-1][1] = j
        else:
            segs.append([i, j])
        i = j + 1
    return [(a, b) for a, b in segs if b - a + 1 >= min_len]


def _steps(seconds: float, scene: Scene) -> int:
    return max(1, int(math.ceil(seconds / scene.dt)))


def _coverage(scene: Scene, j: int, i0: int, i1: int) -> float:
    seg = scene.pos[i0 : i1 + 1, j]
    return float(np.isfinite(seg).all(axis=1).mean())


def _ep(scene: Scene, kind: str, team: int, players: list[int], i0: int, i1: int, quality: float,
        metrics: dict[str, Any], peak: int | None = None) -> Episode:  # fmt: skip
    pk = i0 if peak is None else peak
    return dict(
        kind=kind,
        team=team,
        players=[int(scene.ids[p]) for p in players],
        player_idx=list(players),
        i0=int(i0),
        i1=int(i1),
        peak=int(pk),
        t_start=float(scene.times[i0]),
        t_end=float(scene.times[i1]),
        frame_idx=scene.frame_at(pk),
        quality=float(np.clip(quality, 0, 1)),
        metrics=metrics,
    )


def _later_carrier_is(scene: Scene, j: int, after: int, window_s: float) -> bool:
    hi = min(scene.n_t, after + _steps(window_s, scene) + 1)
    return bool((scene.carrier[after:hi] == j).any())


# --------------------------------------------------------------------------- runs
def detect_runs(scene: Scene, thr: TacticalThresholds) -> list[Episode]:
    """Forward runs by off-ball players of the team in possession."""
    out: list[Episode] = []
    m = scene.m2u
    speed_thr = thr.run_min_speed * m
    min_len = _steps(thr.run_min_duration_s, scene)
    for j in range(len(scene.ids)):
        team = int(scene.teams[j])
        if team < 0:
            continue
        fs = np.asarray(scene.axis_speed(scene.vel[:, j, 0], team))
        mask = np.isfinite(fs) & (fs >= speed_thr) & (scene.state_team == team) & (scene.carrier != j)
        opp = scene.team_members(1 - team)
        for i0, i1 in find_segments(mask, min_len, bridge=1):
            p0, p1 = scene.pos[i0, j], scene.pos[i1, j]
            if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
                continue
            d0 = float(scene.depth(p0[0], team))
            d1 = float(scene.depth(p1[0], team))
            gain = (d1 - d0) / m
            if gain < 5.0:
                continue
            dur = float(scene.times[i1] - scene.times[i0]) + scene.dt
            end_nn, nn_idx = nearest_distance(p1, scene.pos[i1, opp])
            start_nn, _ = nearest_distance(p0, scene.pos[i0, opp])
            end_nn_m, start_nn_m = end_nn / m, start_nn / m
            line = defensive_line_depth(scene, i1, 1 - team)
            beyond = bool(np.isfinite(line) and d1 > line)
            crossed = bool(np.isfinite(line) and d0 <= line < d1)
            into_space = end_nn_m >= thr.run_space_radius
            if not (into_space or crossed or beyond):
                continue
            ci = int(scene.carrier[min(i1, scene.n_t - 1)])
            if ci < 0:  # nearest confirmed carrier within 1 s of the end of the run
                w = scene.carrier[max(0, i1 - 2) : i1 + 3]
                ci = int(w[w >= 0][0]) if (w >= 0).any() else -1
            lane, lane_blocker = 0.0, -1
            carrier_dist = float("nan")
            if ci >= 0 and np.isfinite(scene.pos[i1, ci]).all():
                lane, lane_blocker = lane_score(scene.pos[i1, ci], p1, scene.pos[i1, opp], thr.lane_clear_radius * m)
                carrier_dist = float(np.linalg.norm(scene.pos[i1, ci] - p1)) / m
            received = _later_carrier_is(scene, j, i1, 2.0)
            avg_fs = float(np.nanmean(fs[i0 : i1 + 1])) / m
            q = (
                0.35 * min(1.0, dur / 2.5)
                + 0.25 * min(1.0, avg_fs / (2 * thr.run_min_speed))
                + 0.25 * float(np.clip(end_nn_m / (2 * thr.run_space_radius), 0, 1))
                + 0.15 * (1.0 if (beyond or crossed) else 0.0)
            )
            out.append(
                _ep(scene, "run", team, [j], i0, i1, q * _coverage(scene, j, i0, i1) ** 0.5, dict(
                    distance_forward=round(gain, 1), duration_s=round(dur, 2),
                    avg_forward_speed=round(avg_fs, 2), nearest_opponent_start=round(start_nn_m, 1),
                    nearest_opponent_end=round(end_nn_m, 1),
                    nearest_opponent_id=int(scene.ids[opp[nn_idx]]) if nn_idx >= 0 else None,
                    crossed_line=crossed, beyond_line=beyond, into_space=bool(into_space),
                    carrier=int(scene.ids[ci]) if ci >= 0 else None,
                    lane_to_runner=round(lane, 2), carrier_distance=round(carrier_dist, 1),
                    ball_received_within_2s=bool(received),
                ), peak=i1)
            )  # fmt: skip
    return out


# ----------------------------------------------------------------- passing options
def option_series(scene: Scene, thr: TacticalThresholds) -> np.ndarray:
    """Passing-option score of every teammate of the confirmed carrier, shape (T, P).

    ``score = range * lane * receiver_space * forwardness`` in [0, 1]; NaN when there is
    no confirmed carrier or positions are missing.
    """
    m = scene.m2u
    res = np.full((scene.n_t, len(scene.ids)), np.nan)
    for i in range(scene.n_t):
        c = int(scene.carrier[i])
        if c < 0 or not np.isfinite(scene.pos[i, c]).all():
            continue
        team = int(scene.teams[c])
        opp = scene.team_members(1 - team)
        opp_pos = scene.pos[i, opp]
        cp = scene.pos[i, c]
        for j in scene.team_members(team):
            if j == c or not np.isfinite(scene.pos[i, j]).all():
                continue
            pj = scene.pos[i, j]
            dist = float(np.linalg.norm(pj - cp)) / m
            if dist < 6:
                rng = dist / 6.0
            elif dist <= 30:
                rng = 1.0
            else:
                rng = max(0.0, 1.0 - (dist - 30) / 20.0)
            ls, _ = lane_score(cp, pj, opp_pos, thr.lane_clear_radius * m)
            nn, _ = nearest_distance(pj, opp_pos)
            space = float(np.clip(nn / m / 6.0, 0, 1)) if np.isfinite(nn) else 1.0
            fwd = (float(scene.depth(pj[0], team)) - float(scene.depth(cp[0], team))) / m
            forwardness = float(np.clip(0.5 + fwd / 30.0, 0.3, 1.0))
            res[i, j] = rng * ls * (0.5 + 0.5 * space) * forwardness
    return res


def detect_option_episodes(scene: Scene, thr: TacticalThresholds, opt: np.ndarray) -> list[Episode]:
    """Sustained open, forward passing options - flagged ``used`` or ``unused``."""
    out: list[Episode] = []
    m = scene.m2u
    min_len = _steps(thr.option_min_duration_s, scene)
    for j in range(len(scene.ids)):
        team = int(scene.teams[j])
        if team < 0:
            continue
        col = opt[:, j]
        mask = np.isfinite(col) & (col >= thr.option_min_score)
        for i0, i1 in find_segments(mask, min_len, bridge=0):
            carriers = scene.carrier[i0 : i1 + 1]
            if len(set(carriers.tolist())) != 1 or carriers[0] < 0:
                continue  # carrier changed: not a single decision moment
            c = int(carriers[0])
            fwd = np.array(
                [
                    (float(scene.depth(scene.pos[i, j, 0], team)) - float(scene.depth(scene.pos[i, c, 0], team))) / m
                    for i in range(i0, i1 + 1)
                    if np.isfinite(scene.pos[i, j]).all() and np.isfinite(scene.pos[i, c]).all()
                ]
            )
            if len(fwd) == 0 or float(np.median(fwd)) < thr.option_min_forward:
                continue
            dur = float(scene.times[i1] - scene.times[i0]) + scene.dt
            received = _later_carrier_is(scene, j, i1, 1.5)
            nxt = scene.carrier[i1 + 1 : i1 + 1 + _steps(2.0, scene)]
            nxt = nxt[(nxt >= 0) & (nxt != c)]
            other = int(scene.ids[nxt[0]]) if len(nxt) else None
            kept = bool((scene.carrier[i1 : i1 + 1 + _steps(1.0, scene)] == c).all())
            pk = i0 + int(np.nanargmax(col[i0 : i1 + 1]))
            q = 0.5 * float(np.nanmean(col[i0 : i1 + 1])) + 0.3 * min(1.0, dur / 3.0) + 0.2 * min(1.0, float(np.median(fwd)) / 15.0)
            out.append(
                _ep(scene, "option_used" if received else "option_unused", team, [j, c], i0, i1,
                    q * _coverage(scene, j, i0, i1) ** 0.5, dict(
                        mean_option_score=round(float(np.nanmean(col[i0 : i1 + 1])), 2),
                        peak_option_score=round(float(np.nanmax(col[i0 : i1 + 1])), 2),
                        duration_s=round(dur, 2), median_forward_gain=round(float(np.median(fwd)), 1),
                        carrier=int(scene.ids[c]), receiver=int(scene.ids[j]),
                        pass_made_elsewhere_to=other, carrier_kept_ball=kept,
                        received=bool(received),
                    ), peak=pk)
            )  # fmt: skip
    return out


# ------------------------------------------------------------------------ overlaps
def detect_overlaps(scene: Scene, thr: TacticalThresholds) -> list[Episode]:
    """Teammate runs from behind the carrier to ahead of them on the outside."""
    out: list[Episode] = []
    m = scene.m2u
    win = _steps(thr.overlap_max_duration_s, scene)
    n = scene.n_t
    i = 0
    while i < n:
        c = int(scene.carrier[i])
        if c < 0:
            i += 1
            continue
        j_end = i
        while j_end + 1 < n and scene.carrier[j_end + 1] == c:
            j_end += 1
        if j_end - i + 1 >= _steps(1.0, scene):
            team = int(scene.teams[c])
            for j in scene.team_members(team):
                if j == c:
                    continue
                r = np.asarray(scene.depth(scene.pos[i : j_end + 1, j, 0], team)) - np.asarray(
                    scene.depth(scene.pos[i : j_end + 1, c, 0], team)
                )
                behind = np.where(np.isfinite(r) & (r <= -1.0 * m))[0]
                if len(behind) == 0:
                    continue
                ahead_all = np.where(np.isfinite(r) & (r >= 3.0 * m))[0]
                k_skip = -1
                for b in behind:
                    if b <= k_skip:
                        continue
                    cand = ahead_all[(ahead_all > b) & (ahead_all <= b + win)]
                    if len(cand) == 0:
                        continue
                    a = int(cand[0])
                    cross = b + int(np.argmin(np.abs(r[b : a + 1])))
                    gi = i + cross
                    pc, pj = scene.pos[gi, c], scene.pos[gi, j]
                    if not (np.isfinite(pc).all() and np.isfinite(pj).all()):
                        continue
                    outer = -1.0 if pc[1] < scene.width / 2 else 1.0
                    lateral_out = (pj[1] - pc[1]) * outer / m
                    dist = float(np.linalg.norm(pj - pc)) / m
                    if lateral_out < 1.0 or dist > 15.0:
                        continue
                    sp_j = float(np.nanmean(np.asarray(scene.axis_speed(scene.vel[i + b : i + a + 1, j, 0], team)))) / m
                    sp_c = float(np.nanmean(np.asarray(scene.axis_speed(scene.vel[i + b : i + a + 1, c, 0], team)))) / m
                    if not np.isfinite(sp_j) or sp_j < 0.8 * thr.run_min_speed or sp_j - (sp_c if np.isfinite(sp_c) else 0) < 1.5:
                        continue
                    q = 0.4 * min(1.0, sp_j / (2 * thr.run_min_speed)) + 0.3 * min(1.0, lateral_out / 5.0) + 0.3 * (1 - dist / 15.0)
                    received = _later_carrier_is(scene, j, i + a, 2.0)
                    out.append(
                        _ep(scene, "overlap", team, [j, c], i + b, i + a,
                            q * _coverage(scene, j, i + b, i + a) ** 0.5, dict(
                                runner=int(scene.ids[j]), carrier=int(scene.ids[c]),
                                runner_speed=round(sp_j, 2), carrier_speed=round(float(sp_c) if np.isfinite(sp_c) else 0.0, 2),
                                lateral_offset=round(lateral_out, 1), distance_at_crossing=round(dist, 1),
                                duration_s=round((a - b + 1) * scene.dt, 2), ball_received_within_2s=bool(received),
                            ), peak=gi)
                    )  # fmt: skip
                    k_skip = a
        i = j_end + 1
    return out


# --------------------------------------------------------- beyond the defensive line
def detect_beyond_line(scene: Scene, thr: TacticalThresholds) -> list[Episode]:
    """Attackers positioned beyond the opposing last line while their team has the ball."""
    out: list[Episode] = []
    m = scene.m2u
    lines = {team: np.array([defensive_line_depth(scene, i, 1 - team) for i in range(scene.n_t)]) for team in (0, 1)}
    for j in range(len(scene.ids)):
        team = int(scene.teams[j])
        if team < 0:
            continue
        d = np.asarray(scene.depth(scene.pos[:, j, 0], team))
        mask = (
            np.isfinite(d) & np.isfinite(lines[team]) & (d > lines[team] + 0.5 * m)
            & (scene.state_team == team) & (scene.carrier != j)
        )  # fmt: skip
        for i0, i1 in find_segments(mask, _steps(1.5, scene), bridge=1):
            margin = float(np.nanmean(d[i0 : i1 + 1] - lines[team][i0 : i1 + 1])) / m
            dur = float(scene.times[i1] - scene.times[i0]) + scene.dt
            q = 0.5 * min(1.0, dur / 4.0) + 0.5 * min(1.0, margin / 6.0)
            out.append(
                _ep(scene, "beyond_line", team, [j], i0, i1, q * _coverage(scene, j, i0, i1) ** 0.5, dict(
                    margin_beyond_line=round(margin, 1), duration_s=round(dur, 2)),
                    peak=i0 + int(np.nanargmax(d[i0 : i1 + 1] - lines[team][i0 : i1 + 1])))
            )  # fmt: skip
    return out


# ---------------------------------------------------------------------- congestion
def detect_congestion(scene: Scene, thr: TacticalThresholds) -> list[Episode]:
    """Two off-ball teammates occupying (almost) the same space in their attacking phase."""
    out: list[Episode] = []
    m = scene.m2u
    radius = thr.congestion_radius * m
    for team in (0, 1):
        mem = scene.team_members(team)
        for a_i in range(len(mem)):
            for b_i in range(a_i + 1, len(mem)):
                ja, jb = int(mem[a_i]), int(mem[b_i])
                d = np.linalg.norm(scene.pos[:, ja] - scene.pos[:, jb], axis=1)
                mask = (
                    np.isfinite(d) & (d <= radius) & (scene.state_team == team)
                    & (scene.carrier != ja) & (scene.carrier != jb)
                )  # fmt: skip
                for i0, i1 in find_segments(mask, _steps(thr.congestion_min_duration_s, scene), bridge=1):
                    dur = float(scene.times[i1] - scene.times[i0]) + scene.dt
                    mean_d = float(np.nanmean(d[i0 : i1 + 1])) / m
                    q = 0.5 * min(1.0, dur / 6.0) + 0.5 * (1 - mean_d / thr.congestion_radius)
                    cov = min(_coverage(scene, ja, i0, i1), _coverage(scene, jb, i0, i1))
                    out.append(
                        _ep(scene, "congestion", team, [ja, jb], i0, i1, q * cov**0.5, dict(
                            mean_separation=round(mean_d, 1), duration_s=round(dur, 2)))
                    )  # fmt: skip
    return out


# -------------------------------------------------------------- defensive coverage
def detect_uncovered_advances(scene: Scene, thr: TacticalThresholds, runs: list[Episode]) -> list[Episode]:
    """Advancing opponents with no defender close, seen from the defending side."""
    out: list[Episode] = []
    m = scene.m2u
    for r in runs:
        att_team = r["team"]
        def_team = 1 - att_team
        j = r["player_idx"][0]
        defenders = scene.team_members(def_team)
        if len(defenders) < 3:
            continue
        i0, i1 = r["i0"], r["i1"]
        half = i0 + (i1 - i0) // 2
        nn_series, goalside_counts = [], []
        for i in range(half, i1 + 1):
            pj = scene.pos[i, j]
            if not np.isfinite(pj).all():
                continue
            dd, _ = nearest_distance(pj, scene.pos[i, defenders])
            nn_series.append(dd / m)
            ds = np.asarray(scene.depth(scene.pos[i, defenders, 0], att_team))
            dj = float(scene.depth(pj[0], att_team))
            near = np.linalg.norm(scene.pos[i, defenders] - pj, axis=1) / m <= thr.cover_radius * 1.6
            goalside_counts.append(int(np.sum(np.isfinite(ds) & (ds > dj) & near)))
        if not nn_series:
            continue
        min_nn = float(np.min(nn_series))
        if min_nn < thr.cover_radius or max(goalside_counts) > 0:
            continue
        _, nn_i = nearest_distance(scene.pos[i1, j], scene.pos[i1, defenders])
        nearest_def = int(scene.ids[defenders[nn_i]]) if nn_i >= 0 else None
        q = 0.5 * float(np.clip(min_nn / (2 * thr.cover_radius), 0, 1)) + 0.5 * r["quality"]
        out.append(
            dict(r, kind="uncovered_advance", team=def_team,
                 players=[int(scene.ids[j])] + ([nearest_def] if nearest_def is not None else []),
                 quality=float(np.clip(q, 0, 1)),
                 metrics=dict(attacker=int(scene.ids[j]), attacker_team=att_team,
                              nearest_defender=nearest_def, min_defender_distance=round(min_nn, 1),
                              advance=r["metrics"]["distance_forward"], duration_s=r["metrics"]["duration_s"],
                              goalside_defenders=0))
        )  # fmt: skip
    return out


def detect_stretch(scene: Scene, thr: TacticalThresholds) -> list[Episode]:
    """Defending team's depth span much larger than its own typical value while out of possession."""
    out: list[Episode] = []
    m = scene.m2u
    for team in (0, 1):
        ext = np.array([team_extent(scene, i, team) for i in range(scene.n_t)]) / m
        valid = np.isfinite(ext)
        if valid.sum() < _steps(10.0, scene):
            continue
        base = float(np.nanmedian(ext))
        hi = float(np.nanpercentile(ext, 85))
        floor = max(hi, 1.25 * base, 18.0)
        mask = valid & (ext >= floor) & (scene.state_team == 1 - team)
        for i0, i1 in find_segments(mask, _steps(2.0, scene), bridge=2):
            peak = i0 + int(np.nanargmax(ext[i0 : i1 + 1]))
            q = float(np.clip((ext[peak] - base) / max(base, 1.0), 0, 1))
            out.append(
                _ep(scene, "stretch", team, [], i0, i1, 0.5 + 0.5 * q if q > 0 else 0.4, dict(
                    peak_extent=round(float(ext[peak]), 1), median_extent=round(base, 1),
                    duration_s=round(float(scene.times[i1] - scene.times[i0]) + scene.dt, 2)),
                    peak=peak)
            )  # fmt: skip
    return out


# --------------------------------------------------------------------- transitions
def possession_segments(scene: Scene) -> list[tuple[int, int, int]]:
    """(team, i0, i1) runs of ``state_team``."""
    segs = []
    i, n = 0, scene.n_t
    while i < n:
        t = int(scene.state_team[i])
        if t < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and scene.state_team[j + 1] == t:
            j += 1
        segs.append((t, i, j))
        i = j + 1
    return segs


def detect_transitions(scene: Scene, thr: TacticalThresholds, runs: list[Episode]) -> list[Episode]:
    """Behaviour of both teams in the 3 s after each confirmed possession change."""
    out: list[Episode] = []
    m = scene.m2u
    w = _steps(3.0, scene)
    segs = possession_segments(scene)
    for (t_a, _, e_a), (t_b, s_b, _) in zip(segs, segs[1:], strict=False):
        if t_a == t_b or (s_b - e_a) * scene.dt > 4.0:
            continue
        i_c = s_b
        i_after = min(scene.n_t - 1, i_c + w)
        if i_after - i_c < w // 2:
            continue
        loser, winner = t_a, t_b

        # reference point: ball if visible, otherwise the new carrier
        def ref_point(i: int) -> np.ndarray | None:
            if np.isfinite(scene.ball[i]).all():
                return scene.ball[i]
            c = int(scene.carrier[i])
            return scene.pos[i, c] if c >= 0 and np.isfinite(scene.pos[i, c]).all() else None

        r0, r1 = ref_point(i_c), ref_point(i_after)
        if r0 is None or r1 is None:
            continue
        mem = scene.team_members(loser)
        closing, cands = 0, 0
        d0s, d1s = [], []
        depth0, depth1 = [], []
        for j in mem:
            p0, p1 = scene.pos[i_c, j], scene.pos[i_after, j]
            if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
                continue
            d0 = float(np.linalg.norm(p0 - r0)) / m
            d1 = float(np.linalg.norm(p1 - r1)) / m
            d0s.append(d0)
            d1s.append(d1)
            depth0.append(float(scene.depth(p0[0], loser)))
            depth1.append(float(scene.depth(p1[0], loser)))
            if d0 <= 25.0:
                cands += 1
                if d0 - d1 >= 2.0:
                    closing += 1
        if len(d0s) < 4:
            continue
        runs_after = [
            r for r in runs
            if r["team"] == winner and scene.times[i_c] <= r["t_start"] <= scene.times[i_after]
        ]  # fmt: skip
        out.append(
            _ep(scene, "transition", loser, [], i_c, i_after, 0.5, dict(
                losing_team=loser, winning_team=winner,
                players_within_25m=cands, players_closing_ball=closing,
                mean_ball_distance_start=round(float(np.mean(d0s)), 1),
                mean_ball_distance_end=round(float(np.mean(d1s)), 1),
                mean_depth_change=round(float(np.mean(depth1) - np.mean(depth0)) / m, 1),
                winner_forward_runs=[int(r["players"][0]) for r in runs_after],
                n_players=len(d0s),
            ))
        )  # fmt: skip
    return out
