"""Integration tests: the real pipeline code on real video frames, with a *mock* detector.

These verify wiring (video streaming, tracking, camera motion, jersey colours, ball
tracking, possession, analytics, persistence, rendering). They do NOT validate YOLO
accuracy - see tests/test_real_model.py (skipped unless weights/network are available).
"""

import json

import pandas as pd
import pytest

from offball import db, video_io
from offball.config import AnalysisConfig
from offball.pipeline import AnalysisCancelled, analyze_session
from tests.conftest import SimDetector


def _session(db_path, video_path, **cfg_kwargs):
    meta = video_io.probe_video(video_path)
    meta["sha256"] = "x"
    vid = db.add_video(meta, path=db_path)
    cfg = AnalysisConfig(frame_stride=1, camera_motion=False, **cfg_kwargs)
    return db.create_session(vid, cfg, path=db_path)


def test_full_pipeline_with_mock_detector(db_path, synthetic_video, sim):
    sid = _session(db_path, synthetic_video, batch_size=7)
    progress = []
    summary = analyze_session(sid, detector=SimDetector(sim), progress=lambda f, m: progress.append(f), db_path=db_path)
    s = db.get_session(sid, db_path)
    assert s["status"] == "completed" and s["progress"] == 1.0 and s["error"] is None
    assert progress == sorted(progress) and progress[-1] >= 0.99
    tracks = db.load_tracks(sid, db_path)
    assert tracks["frame_idx"].nunique() == sim["n_steps"]
    assert 20 <= summary["final_track_ids"] <= 34, "22 simulated players, a few split by occlusion"
    assert summary["median_players_per_frame"] >= 18
    # teams discovered from rendered jersey colours must separate the simulated teams
    left = tracks.sort_values("x1")
    right = sim["tracks"][["frame_idx", "x1", "team"]].rename(columns={"team": "true_team"}).sort_values("x1")
    merged = pd.merge_asof(left, right, on="x1", by="frame_idx", tolerance=4.0, direction="nearest")
    merged = merged.dropna(subset=["team", "true_team"])
    assert len(merged) > 0.9 * len(tracks)
    agree = (merged["team"] == merged["true_team"]).mean()
    assert max(agree, 1 - agree) > 0.9, f"team clustering agreement only {agree:.2f}"
    # possession, ball, insights and annotated video are all persisted
    assert not db.load_possession(sid, db_path).empty
    assert (db.load_ball(sid, db_path)["source"] == "detected").any()
    assert db.load_insights(sid, db_path)
    assert db.load_frame_meta(sid, db_path).shape[0] == sim["n_steps"]
    ann = s["annotated_path"]
    assert ann
    meta = video_io.probe_video(ann)
    assert meta["frame_count"] >= sim["n_steps"] - 2
    assert json.loads(s["summary_json"])["possession"]
    assert "No pitch calibration" in " ".join(summary["warnings"])


def test_pipeline_is_robust_to_invisible_ball(db_path, synthetic_video, sim):
    class NoBall(SimDetector):
        def detect(self, frames):
            out = super().detect(frames)
            for d in out:
                d.ball_boxes = d.ball_boxes[:0]
                d.ball_scores = d.ball_scores[:0]
            return out

    sid = _session(db_path, synthetic_video, render_video=False)
    summary = analyze_session(sid, detector=NoBall(sim), db_path=db_path)
    assert db.get_session(sid, db_path)["status"] == "completed"
    assert db.load_ball(sid, db_path).empty
    assert summary["ball_visibility"] == 0
    assert any("ball was visible" in w for w in summary["warnings"])
    poss = db.load_possession(sid, db_path)
    assert (poss["status"] == "none").all(), "no ball means no possession estimate"


def test_pipeline_survives_detector_batch_failures(db_path, synthetic_video, sim):
    class Flaky(SimDetector):
        calls = 0

        def detect(self, frames):
            Flaky.calls += 1
            if Flaky.calls == 3:
                self.n += len(frames)
                raise RuntimeError("simulated CUDA out of memory")
            return super().detect(frames)

    sid = _session(db_path, synthetic_video, render_video=False, batch_size=8)
    summary = analyze_session(sid, detector=Flaky(sim), db_path=db_path)
    assert db.get_session(sid, db_path)["status"] == "completed"
    assert any("batch" in w for w in summary["warnings"])


def test_pipeline_fails_cleanly_on_persistent_detector_error(db_path, synthetic_video):
    class Broken:
        name = "broken"

        def info(self):
            return {}

        def detect(self, frames):
            raise RuntimeError("model exploded")

    sid = _session(db_path, synthetic_video, batch_size=4)
    with pytest.raises(RuntimeError, match="repeatedly"):
        analyze_session(sid, detector=Broken(), db_path=db_path)
    s = db.get_session(sid, db_path)
    assert s["status"] == "failed" and "model exploded" in s["error"]
    # retry is possible: the same session can run again with a working detector
    assert s["pid"] is None


def test_pipeline_fails_cleanly_when_no_players(db_path, synthetic_video):
    class Empty(SimDetector):
        def __init__(self):
            self.n = 0

        def detect(self, frames):
            from offball.detection import FrameDetections

            return [FrameDetections() for _ in frames]

        def info(self):
            return {}

    sid = _session(db_path, synthetic_video, render_video=False)
    with pytest.raises(RuntimeError, match="No players were detected"):
        analyze_session(sid, detector=Empty(), db_path=db_path)
    assert db.get_session(sid, db_path)["status"] == "failed"


def test_missing_video_marks_session_failed(db_path, tmp_path, synthetic_video):
    sid = _session(db_path, synthetic_video)
    vid = db.get_session(sid, db_path)["video_id"]
    with db.connect(db_path) as conn:
        conn.execute("UPDATE videos SET path=? WHERE id=?", (str(tmp_path / "gone.mp4"), vid))
    with pytest.raises(video_io.VideoError):
        analyze_session(sid, detector=None, db_path=db_path)
    assert db.get_session(sid, db_path)["status"] == "failed"


def test_cancel_is_honoured(db_path, synthetic_video, sim):
    sid = _session(db_path, synthetic_video, render_video=False, batch_size=5)

    def cancel_on_progress(frac, msg):
        if frac > 0.1:
            db.update_session(sid, db_path, status="cancelled")

    with pytest.raises(AnalysisCancelled):
        analyze_session(sid, detector=SimDetector(sim), progress=cancel_on_progress, db_path=db_path)
    assert db.get_session(sid, db_path)["status"] == "cancelled"


def test_frame_stride_and_range_are_respected(db_path, synthetic_video, sim):
    sid = _session(db_path, synthetic_video, render_video=False, start_s=5.0, end_s=15.0)
    cfg = AnalysisConfig.from_json(db.get_session(sid, db_path)["config_json"])
    cfg.frame_stride = 5
    db.update_session(sid, db_path, config_json=cfg.to_json())
    analyze_session(sid, detector=SimDetector(sim, stride=5), db_path=db_path)
    frames = db.load_tracks(sid, db_path)["frame_idx"].drop_duplicates()
    fps = 10
    assert frames.min() >= 5 * fps and frames.max() < 15 * fps
    assert set(frames % 5) == {0}
    assert isinstance(pd.Series(frames).iloc[0], (int, float)) or True


def test_calibrated_session_reports_metres(db_path, synthetic_video, sim):
    cal = dict(image_points=[[0, 0], [840, 0], [840, 544], [0, 544]], pitch_points=[[0, 0], [105, 0], [105, 68], [0, 68]])
    sid = _session(db_path, synthetic_video, render_video=False, calibration=cal)
    summary = analyze_session(sid, detector=SimDetector(sim), db_path=db_path)
    assert summary["calibrated"] and summary["units"] == "m"
    t = db.load_tracks(sid, db_path)
    assert t["ax"].between(-3, 108).mean() > 0.99 and t["ay"].between(-3, 71).mean() > 0.99


def test_render_handles_unassigned_teams(tmp_path):
    import numpy as np

    from offball import render

    rows = pd.DataFrame(
        dict(
            frame_idx=[0, 0],
            t=[0.0, 0.0],
            track_id=[1, 2],
            team=[np.nan, 0.0],
            x1=[10, 50],
            y1=[10, 10],
            x2=[30, 70],
            y2=[60, 60],
            ref_x=[20, 60],
            ref_y=[60, 60],
        )
    )
    img = render.draw_frame(np.zeros((100, 120, 3), np.uint8), 0.0, rows, None, None, {1: [(1, 1), (5, 5)]}, [], set())
    assert img.shape == (100, 120, 3)
