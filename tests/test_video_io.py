from pathlib import Path

import cv2
import numpy as np
import pytest

from offball import video_io


def test_probe_valid_video(tiny_video: Path):
    meta = video_io.probe_video(tiny_video)
    assert meta["frame_count"] == 30
    assert (meta["width"], meta["height"]) == (160, 120)
    assert meta["fps"] == pytest.approx(10, abs=0.5)
    assert meta["duration_s"] == pytest.approx(3.0, abs=0.3)


def test_probe_missing_file(tmp_path):
    with pytest.raises(video_io.VideoError, match="not found"):
        video_io.probe_video(tmp_path / "nope.mp4")


def test_probe_rejects_unsupported_extension(tmp_path):
    f = tmp_path / "clip.txt"
    f.write_text("hello")
    with pytest.raises(video_io.VideoError, match="Unsupported"):
        video_io.probe_video(f)


def test_probe_rejects_empty_and_corrupt(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(video_io.VideoError, match="empty"):
        video_io.probe_video(empty)
    corrupt = tmp_path / "bad.mp4"
    corrupt.write_bytes(b"this is definitely not a video" * 100)
    with pytest.raises(video_io.VideoError):
        video_io.probe_video(corrupt)


def test_store_upload_roundtrip_and_cleanup(tiny_video, tmp_path):
    meta = video_io.store_upload(tiny_video.read_bytes(), "my match!.mp4", tmp_path / "up")
    assert Path(meta["path"]).exists()
    assert meta["original_name"] == "my match!.mp4"
    assert len(meta["sha256"]) == 64
    with pytest.raises(video_io.VideoError):
        video_io.store_upload(b"garbage" * 50, "broken.avi", tmp_path / "up")
    leftovers = [p for p in (tmp_path / "up").iterdir() if "broken" in p.name]
    assert not leftovers, "invalid upload must be removed"
    with pytest.raises(video_io.VideoError, match="Unsupported"):
        video_io.store_upload(b"x", "movie.wmv", tmp_path / "up")


def test_iter_frames_stride_and_range(tiny_video):
    idx = [i for i, _ in video_io.iter_frames(tiny_video, stride=3)]
    assert idx == list(range(0, 30, 3))
    idx = [i for i, _ in video_io.iter_frames(tiny_video, stride=2, start_frame=10, end_frame=20)]
    assert idx == [10, 12, 14, 16, 18]
    assert len(list(video_io.iter_frames(tiny_video, max_frames=4))) == 4


def test_iter_frames_open_failure(tmp_path):
    with pytest.raises(video_io.VideoError):
        list(video_io.iter_frames(tmp_path / "missing.mp4"))


def test_h264_writer_produces_readable_video(tmp_path):
    out = tmp_path / "out.mp4"
    with video_io.H264Writer(out, (161, 121), 10) as w:  # odd size is cropped to even
        for i in range(12):
            w.write(np.full((121, 161, 3), i * 10, np.uint8))
    meta = video_io.probe_video(out)
    assert meta["frame_count"] >= 11
    assert meta["width"] % 2 == 0
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    cap.release()


def test_read_frame_random_access(tiny_video):
    f = video_io.read_frame(tiny_video, 5)
    assert f is not None and f.shape == (120, 160, 3)
    assert video_io.read_frame(tiny_video, 9999) is None
