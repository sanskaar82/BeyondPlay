import json

import pandas as pd
import pytest

from offball import db
from offball.config import AnalysisConfig


def _video(db_path):
    return db.add_video(
        dict(
            path="x.mp4", original_name="x.mp4", sha256="abc", size_bytes=1, fps=25, frame_count=100, width=640, height=360, duration_s=4.0
        ),
        path=db_path,
    )


def test_video_and_session_crud(db_path):
    vid = _video(db_path)
    assert db.get_video(vid, db_path)["original_name"] == "x.mp4"
    assert db.find_video_by_hash("abc", db_path)["id"] == vid
    cfg = AnalysisConfig(frame_stride=3, attack_direction=-1)
    sid = db.create_session(vid, cfg, path=db_path)
    s = db.get_session(sid, db_path)
    assert s["status"] == "queued"
    assert AnalysisConfig.from_json(s["config_json"]).frame_stride == 3
    db.update_session(sid, db_path, status="running", progress=0.4, message="halfway")
    assert db.get_session(sid, db_path)["progress"] == pytest.approx(0.4)
    assert db.list_sessions(db_path)[0]["original_name"] == "x.mp4"
    with pytest.raises(ValueError):
        db.update_session(sid, db_path, bogus=1)


def test_tracking_data_roundtrip(db_path):
    sid = db.create_session(_video(db_path), AnalysisConfig(), path=db_path)
    tracks = pd.DataFrame(
        dict(
            frame_idx=[0, 0, 1],
            t=[0, 0, 0.1],
            track_id=[1, 2, 1],
            team=[0, 1, None],
            x1=[1, 2, 3.0],
            y1=[1, 2, 3.0],
            x2=[2, 3, 4.0],
            y2=[3, 4, 5.0],
            conf=[0.9, 0.8, 0.7],
            ref_x=[1.5, 2.5, 3.5],
            ref_y=[3, 4, 5.0],
            ax=[1, 2, 3.0],
            ay=[1, 2, 3.0],
        )
    )
    db.save_tracks(sid, tracks, db_path)
    got = db.load_tracks(sid, db_path)
    assert len(got) == 3 and set(got.track_id) == {1, 2}
    assert pd.isna(got.loc[got.frame_idx == 1, "team"]).all()
    ball = pd.DataFrame(
        dict(frame_idx=[0], t=[0.0], px=[5.0], py=[6.0], ref_x=[5.0], ref_y=[6.0], ax=[1.0], ay=[1.0], conf=[0.5], source=["detected"])
    )
    db.save_ball(sid, ball, db_path)
    assert db.load_ball(sid, db_path).source.iloc[0] == "detected"
    poss = pd.DataFrame(dict(frame_idx=[0], t=[0.0], track_id=[1], team=[0], confidence=[0.7], status=["confirmed"]))
    db.save_possession(sid, poss, db_path)
    assert db.load_possession(sid, db_path).status.iloc[0] == "confirmed"


def test_events_insights_reports_and_cascade(db_path, tmp_path):
    vid = _video(db_path)
    sid = db.create_session(vid, AnalysisConfig(), path=db_path)
    db.save_events(sid, [dict(t=1.0, frame_idx=10, kind="possession_change", team=1, detail=dict(a=1))], db_path)
    assert db.load_events(sid, db_path)[0]["detail"] == {"a": 1}
    db.save_insights(
        sid,
        [
            dict(
                kind="run_unused",
                category="opportunity",
                players=[7],
                t_start=2.0,
                t_end=3.0,
                observation="obs",
                evidence=dict(m=1),
                confidence=0.6,
                why="because",
                label="Potential opportunity",
            )
        ],
        db_path,
    )
    ins = db.load_insights(sid, db_path)[0]
    assert ins["players"] == [7] and ins["evidence"] == {"m": 1} and ins["confidence"] == 0.6
    rp = tmp_path / "r.html"
    rp.write_text("x")
    db.add_report(sid, rp, "html", db_path)
    assert db.list_reports(sid, db_path)[0]["fmt"] == "html"
    db.clear_session_data(sid, db_path)
    assert db.load_insights(sid, db_path) == []
    db.delete_video(vid, db_path)  # cascades to sessions and reports
    assert db.get_session(sid, db_path) is None
    assert db.list_reports(sid, db_path) == []


def test_empty_bulk_saves_are_noops(db_path):
    sid = db.create_session(_video(db_path), AnalysisConfig(), path=db_path)
    db.save_tracks(sid, pd.DataFrame(columns=db.TRACK_COLS), db_path)
    db.save_insights(sid, [], db_path)
    assert db.load_tracks(sid, db_path).empty


def test_config_json_ignores_unknown_keys():
    cfg = AnalysisConfig.from_json(json.dumps({"frame_stride": 4, "removed_option": 1}))
    assert cfg.frame_stride == 4
