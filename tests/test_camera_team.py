import cv2
import numpy as np
import pytest

from offball.camera import (
    CameraMotionEstimator,
    CoordinateSystem,
    apply_matrix,
    foot_points,
    pitch_template_points,
)
from offball.team import TeamClassifier, jersey_feature


def test_uncalibrated_system_is_view_units_not_metres():
    cs = CoordinateSystem.uncalibrated(1000, 500)
    assert not cs.calibrated and cs.unit_label == "view units"
    assert cs.length == 100 and cs.width == 50
    assert cs.to_plane(np.array([[500.0, 250.0]])).tolist() == [[50.0, 25.0]]


def test_calibration_maps_landmarks_to_metres():
    img = [[100, 50], [900, 50], [1000, 450], [20, 450]]  # perspective-distorted pitch corners
    pitch = [[0, 0], [105, 0], [105, 68], [0, 68]]
    cs = CoordinateSystem.from_calibration(img, pitch, 105, 68)
    assert cs.calibrated and cs.unit_label == "m"
    out = cs.to_plane(np.array(img, float))
    assert np.allclose(out, pitch, atol=1e-6)
    centre = cs.to_plane(np.array([[510.0, 250.0]]))[0]
    assert 40 < centre[0] < 65 and 25 < centre[1] < 45


def test_calibration_validation():
    with pytest.raises(ValueError):
        CoordinateSystem.from_calibration([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 0], [1, 1]], 105, 68)
    with pytest.raises(ValueError):  # collinear points cannot define a homography
        CoordinateSystem.from_calibration([[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 0], [2, 0], [3, 0]], 105, 68)
    assert "Centre circle centre" in pitch_template_points()


def test_foot_points_and_matrix():
    fp = foot_points(np.array([[10, 20, 30, 80.0]]))
    assert fp.tolist() == [[20.0, 80.0]]
    m = np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1.0]])
    assert apply_matrix(m, fp).tolist() == [[25.0, 77.0]]
    assert apply_matrix(m, np.zeros((0, 2))).shape == (0, 2)


def _textured(seed=0, size=(360, 640)):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size, dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_camera_motion_recovers_pan():
    base = _textured()
    est = CameraMotionEstimator(analysis_width=640)
    last = None
    for k in range(4):
        m = np.float32([[1, 0, 10 * k], [0, 1, 4 * k]])
        frame = cv2.warpAffine(base, m, (640, 360), borderMode=cv2.BORDER_REFLECT)
        last = est.update(frame, np.zeros((0, 4)), k)
    # a point seen at p in frame 3 sits at p - (30, 12) in frame 0
    assert last[0, 2] == pytest.approx(-30, abs=2.0)
    assert last[1, 2] == pytest.approx(-12, abs=2.0)


def test_static_camera_has_no_drift_and_disabled_is_identity():
    base = _textured(1)
    est = CameraMotionEstimator(analysis_width=640)
    for k in range(6):
        noisy = np.clip(base.astype(int) + np.random.default_rng(k).integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
        m = est.update(noisy, np.zeros((0, 4)), k)
    assert np.allclose(m, np.eye(3), atol=0.6)
    off = CameraMotionEstimator(enabled=False)
    assert np.array_equal(off.update(base, np.zeros((0, 4)), 0), np.eye(3))


def test_camera_motion_survives_featureless_frames():
    est = CameraMotionEstimator()
    flat = np.full((360, 640, 3), 90, np.uint8)
    est.update(flat, np.zeros((0, 4)), 0)
    m = est.update(flat, np.zeros((0, 4)), 1)
    assert np.allclose(m, np.eye(3)) and est.failures == 1


def _frame_with_players():
    frame = np.full((400, 600, 3), (50, 140, 50), np.uint8)  # grass
    boxes = {}
    for k, (colour, x) in enumerate([((30, 30, 220), 50), ((30, 30, 220), 150), ((220, 90, 20), 300), ((220, 90, 20), 400)]):
        x1, y1, x2, y2 = x, 100, x + 40, 220
        cv2.rectangle(frame, (x1, y1 + 15), (x2, y2 - 40), colour, -1)  # shirt
        boxes[k + 1] = np.array([x1, y1, x2, y2], np.float32)
    return frame, boxes


def test_team_classifier_separates_two_jersey_colours():
    frame, boxes = _frame_with_players()
    tc = TeamClassifier()
    for _ in range(10):
        for tid, b in boxes.items():
            tc.add(tid, jersey_feature(frame, b))
    assert tc.fit()
    labels = tc.assign_tracks(None)
    assert labels[1] == labels[2] and labels[3] == labels[4] and labels[1] != labels[3]


def test_team_classifier_with_too_few_samples():
    tc = TeamClassifier()
    tc.add(1, np.array([50.0, 128, 128]))
    assert not tc.fit()
    assert tc.assign_tracks(None) == {}
    assert jersey_feature(np.zeros((50, 50, 3), np.uint8), np.array([1, 1, 3, 5.0])) is None
