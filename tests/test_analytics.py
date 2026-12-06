"""Off-ball engine tests on hand-built scenarios (ground truth known) and the simulator."""

import numpy as np
import pandas as pd
import pytest

from offball.analytics import build_scene, run_engine
from offball.analytics import offball as ob
from offball.analytics.spatial import lane_score, voronoi_control
from offball.config import TacticalThresholds

DT = 0.2
THR = TacticalThresholds()


def make_tables(positions, carrier_by_step, n_steps, ball_offset=(0.5, 0.0), teams=None):
    """positions: {tid: callable(step)->(x, y)}; carrier_by_step: callable(step)->tid|None."""
    rows, ball_rows, poss_rows = [], [], []
    for s in range(n_steps):
        t = s * DT
        for tid, fn in positions.items():
            x, y = fn(s)
            rows.append(dict(frame_idx=s, t=t, track_id=tid, team=teams[tid], ax=x, ay=y))
        c = carrier_by_step(s)
        if c is not None:
            cx, cy = positions[c](s)
            ball_rows.append(dict(frame_idx=s, t=t, ax=cx + ball_offset[0], ay=cy + ball_offset[1]))
            poss_rows.append(dict(frame_idx=s, t=t, track_id=c, team=teams[c], confidence=0.9, status="confirmed"))
        else:
            poss_rows.append(dict(frame_idx=s, t=t, track_id=-1, team=-1, confidence=0.0, status="none"))
    return pd.DataFrame(rows), pd.DataFrame(ball_rows), pd.DataFrame(poss_rows)


def scene_from(positions, carrier, n_steps, teams):
    tr, ba, po = make_tables(positions, carrier, n_steps, teams=teams)
    return build_scene(tr, ba, po, length=105, width=68, calibrated=True, attack_direction=1)


def _static(x, y):
    return lambda s: (x, y)


def _teams_base():
    """Team A (0): carrier 1, runner 2, plus fillers; team B (1): 5 defenders in a line at x=60."""
    pos = {
        1: _static(40, 34),
        3: _static(30, 20),
        4: _static(30, 48),
        5: _static(25, 34),
        6: _static(20, 10),
        11: _static(60, 14),
        12: _static(60, 26),
        13: _static(60, 42),
        14: _static(60, 54),
        15: _static(75, 34),
        16: _static(52, 34),
    }
    teams = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 11: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1}
    return pos, teams


def test_unused_run_into_space_is_reported_with_evidence():
    pos, teams = _teams_base()
    # runner starts level with the carrier and sprints 24 m ahead on the side between defenders
    pos[2] = lambda s: (44 + 5.0 * min(s, 25) * DT * 1.0, 8.0) if s < 26 else (44 + 25 * DT * 5, 8.0)
    sc = scene_from(pos, lambda s: 1, 60, teams)
    runs = ob.detect_runs(sc, THR)
    assert runs, "a 5 m/s sustained forward run into free space must be detected"
    r = [x for x in runs if x["players"] == [2]][0]
    assert r["metrics"]["distance_forward"] > 15
    assert r["metrics"]["into_space"] and not r["metrics"]["ball_received_within_2s"]
    res = run_engine(sc)
    kinds = {i["kind"] for i in res.insights}
    assert "run_unused" in kinds or "run_into_space" in kinds
    ins = next(i for i in res.insights if i["players"][:1] == [2] and i["kind"].startswith("run"))
    assert 0 < ins["confidence"] <= 0.9
    assert ins["evidence"]["snapshot"]["frame_idx"] >= 0 and ins["why"] and ins["observation"]


def test_stationary_and_backward_players_are_not_flagged():
    pos, teams = _teams_base()
    pos[2] = _static(35, 8)  # stationary teammate, no movement at all
    pos[7] = lambda s: (45 - 0.8 * s * DT * 2, 50)  # slowly drifting backwards
    teams[7] = 0
    sc = scene_from(pos, lambda s: 1, 80, teams)
    res = run_engine(sc)
    assert not [e for e in res.episodes if e["kind"] in ("run", "overlap")]
    bad = [i for i in res.insights if i["category"] == "weakness" and (2 in i["players"] or 7 in i["players"])]
    assert not bad, f"inactivity must not be auto-classified as a mistake: {[b['observation'] for b in bad]}"


def test_open_forward_lane_unused_and_used():
    pos, teams = _teams_base()
    pos[2] = _static(58, 48)  # free forward option, lane to it is clear of defenders
    sc = scene_from(pos, lambda s: 1, 40, teams)
    opt = ob.option_series(sc, THR)
    j = sc.index_of(2)
    assert np.nanmean(opt[:, j]) > 0.55
    eps = ob.detect_option_episodes(sc, THR, opt)
    assert [e["kind"] for e in eps if e["players"][0] == 2] == ["option_unused"]
    # now the same geometry but the receiver gets the ball at step 30
    sc2 = scene_from(pos, lambda s: 1 if s < 30 else 2, 40, teams)
    eps2 = ob.detect_option_episodes(sc2, THR, ob.option_series(sc2, THR))
    assert any(e["kind"] == "option_used" and e["players"][0] == 2 for e in eps2)


def test_blocked_lane_scores_low():
    a, b = np.array([40.0, 34.0]), np.array([70.0, 34.0])
    blocked, _ = lane_score(a, b, np.array([[55.0, 34.5]]), 2.5)
    clear, _ = lane_score(a, b, np.array([[55.0, 45.0]]), 2.5)
    assert blocked < 0.1 and clear == 1.0
    assert lane_score(a, b, np.zeros((0, 2)), 2.5)[0] == 1.0


def test_congestion_between_two_offball_attackers():
    pos, teams = _teams_base()
    pos[2] = _static(50, 20)
    pos[7] = _static(52, 21.5)
    teams[7] = 0
    sc = scene_from(pos, lambda s: 1, 60, teams)
    eps = ob.detect_congestion(sc, THR)
    assert any(set(e["players"]) == {2, 7} for e in eps)
    res = run_engine(sc)
    assert any(i["kind"] == "congestion_pattern" and set(i["players"]) == {2, 7} for i in res.insights)


def test_overlapping_run_detected():
    pos, teams = _teams_base()
    pos[1] = lambda s: (40 + 1.0 * s * DT, 20.0)  # carrier jogs along the left channel
    pos[2] = lambda s: (34 + 6.0 * s * DT, 12.0)  # overlapper starts behind and outside, runs past
    sc = scene_from(pos, lambda s: 1, 30, teams)
    eps = ob.detect_overlaps(sc, THR)
    assert eps and eps[0]["players"][0] == 2 and eps[0]["metrics"]["lateral_offset"] >= 1


def test_voronoi_and_segments():
    pts = np.array([[10.0, 34.0], [90.0, 34.0], [np.nan, np.nan]])
    area, share = voronoi_control(pts, np.array([0, 1, 0]), 105, 68)
    assert area[2] == 0 and share[0] == pytest.approx(0.5, abs=0.05)
    mask = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], bool)
    assert ob.find_segments(mask, 2, bridge=1) == [(1, 6)]
    assert ob.find_segments(mask, 2, bridge=0) == [(1, 2), (4, 6)]


def test_build_scene_requires_enough_data():
    assert (
        build_scene(pd.DataFrame(columns=["track_id", "t"]), pd.DataFrame(), pd.DataFrame(), length=105, width=68, calibrated=True) is None
    )


def test_uncalibrated_scene_scales_thresholds_not_units():
    pos, teams = _teams_base()
    tr, ba, po = make_tables(pos, lambda s: 1, 30, teams=teams)
    sc = build_scene(tr, ba, po, length=100, width=56, calibrated=False, assumed_view_width_m=50)
    assert sc.unit_label == "view units" and sc.m2u == pytest.approx(2.0)
    assert not sc.calibrated


def test_engine_on_simulated_match(sim):
    """Full analytics on the simulator: ball/possession come from the real estimator."""
    from offball.possession import estimate_possession

    tracks = sim["tracks"].copy()
    tracks["ax"], tracks["ay"] = tracks["ref_x"] / 8.0, tracks["ref_y"] / 8.0
    ball = sim["ball"].copy()
    ball["ax"], ball["ay"] = ball["ref_x"] / 8.0, ball["ref_y"] / 8.0
    from offball.tracking import stitch_tracklets

    tracks, _ = stitch_tracklets(tracks)
    poss = estimate_possession(tracks, ball)
    assert (poss.status == "confirmed").mean() > 0.3
    sc = build_scene(tracks, ball, poss, length=105, width=68, calibrated=True)
    res = run_engine(sc)
    assert len(res.insights) > 0
    for i in res.insights:
        assert 0 < i["confidence"] <= 0.9
        assert i["observation"] and i["why"] and i["evidence"] and i["t_end"] >= i["t_start"]
        assert i["label"] in ("Potential opportunity", "Potential weakness", "Positive pattern", "Observation")
    assert not res.player_stats.empty and (res.player_stats["distance"] > 0).all()
