import numpy as np
import pandas as pd

from offball.tracking import PlayerTracker, filter_short_tracks, stitch_tracklets


def _boxes(k: int) -> np.ndarray:
    return np.array([[100 + 4 * k, 100, 130 + 4 * k, 180], [400 - 3 * k, 220, 430 - 3 * k, 300]], np.float32)


def test_bytetrack_keeps_ids_through_motion_and_short_occlusion():
    tr = PlayerTracker(frame_rate=10)
    seen: list[set[int]] = []
    for k in range(40):
        boxes = _boxes(k)
        scores = np.array([0.9, 0.9], np.float32)
        if 15 <= k < 17:  # second player missed for two frames
            boxes, scores = boxes[:1], scores[:1]
        _, _, ids = tr.update(boxes, scores)
        seen.append(set(ids.tolist()))
    all_ids = set().union(*seen)
    assert len(all_ids) == 2, f"IDs should be stable across the occlusion, got {all_ids}"


def test_tracker_handles_empty_frames():
    tr = PlayerTracker(frame_rate=10)
    for _ in range(3):
        xyxy, conf, ids = tr.update(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        assert len(xyxy) == len(conf) == len(ids) == 0


def _track(tid, t0, t1, x0, y0, vx=0.0, team=0, dt=0.2):
    ts = np.arange(t0, t1 + 1e-9, dt)
    return pd.DataFrame(dict(frame_idx=(ts / dt).astype(int), t=ts, track_id=tid, team=team, ax=x0 + vx * (ts - t0), ay=y0))


def test_stitch_merges_plausible_continuation():
    df = pd.concat([_track(1, 0, 5, 20, 30, vx=2), _track(2, 5.6, 10, 31.5, 30, vx=2)])
    out, mapping = stitch_tracklets(df, max_gap_s=2.0)
    assert out["track_id"].nunique() == 1
    assert mapping[2] == mapping[1]


def test_stitch_respects_team_distance_gap_and_overlap():
    base = _track(1, 0, 5, 20, 30)
    far = pd.concat([base, _track(2, 5.6, 10, 80, 30)])
    assert stitch_tracklets(far)[0]["track_id"].nunique() == 2
    other_team = pd.concat([base, _track(2, 5.6, 10, 20.5, 30, team=1)])
    assert stitch_tracklets(other_team)[0]["track_id"].nunique() == 2
    late = pd.concat([base, _track(2, 9.0, 12, 20.5, 30)])
    assert stitch_tracklets(late, max_gap_s=2.0)[0]["track_id"].nunique() == 2
    overlap = pd.concat([base, _track(2, 3.0, 8, 20.5, 30)])
    assert stitch_tracklets(overlap)[0]["track_id"].nunique() == 2


def test_stitch_empty_and_chain():
    assert stitch_tracklets(pd.DataFrame(columns=["track_id"]))[1] == {}
    df = pd.concat([_track(1, 0, 3, 10, 10), _track(2, 3.4, 6, 10.2, 10), _track(3, 6.4, 9, 10.3, 10)])
    assert stitch_tracklets(df)[0]["track_id"].nunique() == 1


def test_filter_short_tracks():
    df = pd.concat([_track(1, 0, 5, 10, 10), _track(2, 0, 0.4, 50, 50)])
    out = filter_short_tracks(df, min_seconds=1.0)
    assert set(out.track_id) == {1}
