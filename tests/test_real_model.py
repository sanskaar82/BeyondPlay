"""Opt-in tests that run the REAL YOLO model (needs weights; downloads ~6 MB on first use).

    set OFFBALL_REAL_MODEL=1
    pytest tests/test_real_model.py

They prove the integration with Ultralytics works end to end. They do not measure football
accuracy - run the app on real footage and inspect the annotated video for that.
"""

import os
import urllib.request

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("OFFBALL_REAL_MODEL") != "1", reason="set OFFBALL_REAL_MODEL=1 to run real-model tests")

BUS_URL = "https://ultralytics.com/images/bus.jpg"  # public Ultralytics sample image (people + a bus)


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    p = tmp_path_factory.mktemp("img") / "bus.jpg"
    urllib.request.urlretrieve(BUS_URL, p)
    return cv2.imread(str(p))


def test_yolo_detects_people_in_real_image(image):
    from offball.detection import YoloDetector

    det = YoloDetector("yolo11n.pt", device="cpu", imgsz=640)
    out = det.detect([image, image])
    assert len(out) == 2
    assert out[0].person_boxes.shape[0] >= 3, "the sample image contains at least four people"
    assert (out[0].person_scores >= 0.3).all()
    b = out[0].person_boxes
    assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()


def test_pose_model_returns_keypoints(image):
    from offball.detection import PoseEstimator

    boxes, kps = PoseEstimator("yolo11n-pose.pt", device="cpu", imgsz=640).estimate([image])[0]
    assert len(boxes) >= 3 and kps.shape[1:] == (17, 3)


def test_pipeline_runs_real_model_on_real_pixels(tmp_path, image):
    """Real detector + real video decoding + tracker + camera motion; no mocks."""
    from offball import db, video_io
    from offball.config import AnalysisConfig
    from offball.pipeline import analyze_session

    p = tmp_path / "bus.mp4"
    with video_io.H264Writer(p, (image.shape[1], image.shape[0]), 10) as w:
        for k in range(24):
            w.write(np.roll(image, k, axis=1))  # a slowly panning "camera"
    meta = video_io.probe_video(p)
    meta["sha256"] = "bus"
    dbp = tmp_path / "t.sqlite3"
    db.init_db(dbp)
    vid = db.add_video(meta, path=dbp)
    sid = db.create_session(
        vid, AnalysisConfig(frame_stride=1, imgsz=640, device="cpu", min_track_seconds=0.5, render_video=False), path=dbp
    )
    try:
        analyze_session(sid, db_path=dbp)
    except RuntimeError as exc:  # too few players for tactical analysis is acceptable for this image
        assert "tracks survived" in str(exc) or "No players" in str(exc)
    tracks = db.load_tracks(sid, dbp)
    assert db.get_session(sid, dbp)["status"] in ("completed", "failed")
    if not tracks.empty:
        assert tracks["track_id"].nunique() >= 3
