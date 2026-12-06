import numpy as np
import pytest

from offball import detection
from offball.detection import FrameDetections, ModelLoadError, facing_from_keypoints


def test_frame_detections_scaling():
    d = FrameDetections(
        np.array([[10, 20, 30, 40]], np.float32),
        np.array([0.9], np.float32),
        np.array([[5, 5, 9, 9]], np.float32),
        np.array([0.4], np.float32),
    )
    s = d.scaled(2.0)
    assert s.person_boxes.tolist() == [[20, 40, 60, 80]]
    assert s.ball_boxes.tolist() == [[10, 10, 18, 18]]
    assert s.person_scores.tolist() == pytest.approx([0.9])


def test_mock_detector_satisfies_interface(sim_detector):
    out = sim_detector.detect([np.zeros((10, 10, 3), np.uint8)] * 2)
    assert len(out) == 2 and out[0].person_boxes.shape[1] == 4
    assert out[0].person_boxes.shape[0] >= 18  # nearly all 22 simulated players visible


def test_ensure_weights_reports_failure(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr("ultralytics.utils.downloads.attempt_download_asset", boom)
    with pytest.raises(ModelLoadError, match="offline"):
        detection.ensure_weights("does_not_exist.pt", tmp_path)


def test_ensure_weights_uses_existing_file(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"x")
    assert detection.ensure_weights("w.pt", tmp_path) == f


def test_yolo_detector_load_error_is_clear(monkeypatch):
    def fail(*a, **k):
        raise ModelLoadError("nope")

    monkeypatch.setattr(detection, "ensure_weights", fail)
    det = detection.YoloDetector("missing.pt", device="cpu")
    with pytest.raises(ModelLoadError):
        det.detect([np.zeros((32, 32, 3), np.uint8)])


def test_resolve_device_explicit():
    assert detection.resolve_device("cpu") == "cpu"
    assert detection.resolve_device("auto") in ("cpu", "cuda:0")


def test_facing_from_keypoints():
    kp = np.zeros((17, 3), np.float32)
    kp[5] = (90, 50, 0.9)
    kp[6] = (110, 50, 0.9)
    kp[0] = (108, 30, 0.9)  # nose right of the shoulder midpoint
    assert facing_from_keypoints(kp) > 0.5
    kp[0] = (92, 30, 0.9)
    assert facing_from_keypoints(kp) < -0.5
    kp[0, 2] = 0.1
    assert np.isnan(facing_from_keypoints(kp))
