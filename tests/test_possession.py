import pandas as pd

from offball.possession import (
    PossessionParams,
    estimate_possession,
    possession_changes,
    possession_distribution,
    possession_spells,
)

DT = 0.2


def _players(n_frames: int, positions: dict[int, tuple[float, float, int]]) -> pd.DataFrame:
    rows = []
    for f in range(n_frames):
        for tid, (x, y, team) in positions.items():
            rows.append(dict(frame_idx=f, t=f * DT, track_id=tid, team=team, x1=x - 10, y1=y - 80, x2=x + 10, y2=y, ref_x=x, ref_y=y))
    return pd.DataFrame(rows)


def _ball(points: list[tuple[float, float] | None], source="detected") -> pd.DataFrame:
    rows = [
        dict(frame_idx=f, t=f * DT, px=p[0], py=p[1], ref_x=p[0], ref_y=p[1], source=source, conf=0.7)
        for f, p in enumerate(points)
        if p is not None
    ]
    return pd.DataFrame(rows)


def test_ball_at_feet_of_stationary_player_is_confirmed():
    tracks = _players(30, {1: (200, 300, 0), 2: (600, 300, 1)})
    ball = _ball([(205, 298)] * 30)
    p = estimate_possession(tracks, ball)
    assert (p.status == "confirmed").mean() > 0.9
    assert (p.track_id[p.status == "confirmed"] == 1).all()
    assert (p.team[p.status == "confirmed"] == 0).all()


def test_proximity_alone_is_not_possession_when_ball_is_flying():
    tracks = _players(30, {1: (200, 300, 0), 2: (700, 300, 1)})
    ball = _ball([(100 + 45 * f, 296) for f in range(30)])  # passes right at foot level at high speed
    p = estimate_possession(tracks, ball)
    assert (p.status == "confirmed").sum() == 0, "a fast ball sweeping past must not be confirmed possession"


def test_contested_ball_is_not_confirmed():
    tracks = _players(30, {1: (200, 300, 0), 2: (232, 300, 1)})
    ball = _ball([(216, 298)] * 30)
    p = estimate_possession(tracks, ball)
    assert (p.status == "confirmed").mean() < 0.2
    assert p.confidence.max() < 0.55


def test_missing_ball_and_aerial_ball_give_no_confirmation():
    tracks = _players(20, {1: (200, 300, 0)})
    none = estimate_possession(
        tracks, _ball([None] * 20).reindex(columns=["frame_idx", "t", "px", "py", "ref_x", "ref_y", "source", "conf"])
    )
    assert (none.status == "none").all()
    aerial = estimate_possession(tracks, _ball([(200, 150)] * 20))  # ball at head height or above
    assert (aerial.status == "confirmed").sum() == 0


def test_interpolated_ball_is_discounted():
    tracks = _players(30, {1: (200, 300, 0)})
    det = estimate_possession(tracks, _ball([(205, 298)] * 30, "detected"))
    itp = estimate_possession(tracks, _ball([(205, 298)] * 30, "interpolated"))
    assert itp.confidence.mean() < det.confidence.mean()


def test_short_confirmed_runs_are_demoted():
    tracks = _players(30, {1: (200, 300, 0), 2: (800, 300, 1)})
    pts = [(900, 100)] * 12 + [(205, 298)] * 1 + [(900, 100)] * 17
    p = estimate_possession(tracks, _ball(pts), PossessionParams(min_confirm_s=0.6))
    assert (p.status == "confirmed").sum() == 0


def test_spells_changes_and_distribution():
    tracks = _players(60, {1: (200, 300, 0), 2: (700, 300, 1)})
    ball = _ball([(205, 298)] * 30 + [(705, 298)] * 30)
    p = estimate_possession(tracks, ball)
    spells = possession_spells(p)
    assert [s["team"] for s in spells] == [0, 1]
    ev = possession_changes(spells)
    assert len(ev) == 1 and ev[0]["detail"]["from_team"] == 0 and ev[0]["detail"]["to_team"] == 1
    dist = possession_distribution(p)
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    assert dist["team_a_confirmed"] > 0.3 and dist["team_b_confirmed"] > 0.3


def test_no_tracks_is_safe():
    out = estimate_possession(pd.DataFrame(columns=["frame_idx", "t", "track_id", "team"]), pd.DataFrame())
    assert out.empty
    assert possession_spells(out) == []
    assert possession_distribution(out) == {}
