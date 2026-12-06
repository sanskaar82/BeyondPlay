import numpy as np

from offball.ball import BallTracker

DT = 0.2


def _feed(bt: BallTracker, frames: dict[int, list[tuple[float, float, float]]]):
    times = []
    for f in range(max(frames) + 1):
        t = f * DT
        times.append((f, t))
        cands = frames.get(f)
        if cands:
            pts = np.array([[c[0], c[1]] for c in cands])
            bt.update(f, t, pts, pts.copy(), np.array([c[2] for c in cands]))
    return bt.finalize(times)


def test_follows_true_ball_and_rejects_false_positive():
    bt = BallTracker(ref_width=1920)
    frames = {}
    for f in range(30):
        x, y = 200 + 25 * f, 500 + 3 * f
        frames[f] = [(x, y, 0.6)]
        if f in (10, 11, 20):  # spurious detection far away
            frames[f].append((1700, 100, 0.55))
    df = _feed(bt, frames)
    assert len(df) == 30
    truth_x = 200 + 25 * df["frame_idx"]
    assert (abs(df["ref_x"] - truth_x) < 1).all()


def test_interpolates_short_gap_but_not_long_gap():
    bt = BallTracker(ref_width=1920, max_interp_gap_s=1.5)
    frames = {f: [(100 + 20 * f, 400, 0.7)] for f in range(0, 6)}
    frames.update({f: [(100 + 20 * f, 400, 0.7)] for f in range(9, 12)})  # 0.6 s gap
    df = _feed(bt, frames)
    gap_rows = df[(df.frame_idx >= 6) & (df.frame_idx <= 8)]
    assert len(gap_rows) == 3 and (gap_rows.source == "interpolated").all()
    assert abs(gap_rows.loc[gap_rows.frame_idx == 7, "ref_x"].iloc[0] - (100 + 20 * 7)) < 1
    assert gap_rows.conf.max() < 0.7

    bt2 = BallTracker(ref_width=1920, max_interp_gap_s=1.0, max_lost_s=5.0)
    frames2 = {f: [(100 + 5 * f, 400, 0.7)] for f in range(0, 4)}
    frames2.update({f: [(100 + 5 * f, 400, 0.7)] for f in range(20, 24)})  # 3.2 s gap
    df2 = _feed(bt2, frames2)
    assert not ((df2.frame_idx > 3) & (df2.frame_idx < 20)).any()


def test_isolated_detection_is_not_a_track_and_no_detections_is_safe():
    bt = BallTracker(ref_width=1920)
    df = _feed(bt, {5: [(300, 300, 0.9)], 12: [(1500, 700, 0.9)]})
    assert df.empty
    empty = BallTracker(ref_width=1920).finalize([(0, 0.0), (1, 0.2)])
    assert empty.empty and "ref_x" in empty.columns


def test_track_is_dropped_after_long_loss_and_restarts():
    bt = BallTracker(ref_width=1920, max_lost_s=1.0)
    frames = {f: [(100 + 10 * f, 300, 0.6)] for f in range(5)}
    frames.update({f: [(1500 - 10 * f, 600, 0.6)] for f in range(30, 35)})  # far away, much later
    df = _feed(bt, frames)
    assert (df.frame_idx < 5).sum() == 5 and (df.frame_idx >= 30).sum() == 5
