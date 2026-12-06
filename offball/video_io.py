"""Video validation, metadata extraction, streaming frame reads and H.264 writing."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import config

log = logging.getLogger(__name__)


class VideoError(Exception):
    """Raised when a video is missing, unsupported or corrupt."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def probe_video(path: str | Path) -> dict[str, Any]:
    """Validate a video and return its metadata. Raises :class:`VideoError`."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise VideoError(f"Video file not found: {p}")
    if p.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise VideoError(f"Unsupported format '{p.suffix}'. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}")
    size = p.stat().st_size
    if size == 0:
        raise VideoError("The video file is empty.")
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoError("The video could not be opened (corrupt or unsupported codec).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, first = cap.read()
        if not ok or first is None:
            raise VideoError("The first frame could not be decoded; the file may be corrupt.")
        if width <= 0 or height <= 0:
            height, width = first.shape[:2]
        if not (1.0 <= fps <= 240.0):
            log.warning("Implausible FPS %.3f reported; assuming 25", fps)
            fps = 25.0
        if frames <= 0:
            raise VideoError("The video reports no frames.")
    finally:
        cap.release()
    return {
        "path": str(p),
        "original_name": p.name,
        "size_bytes": size,
        "fps": fps,
        "frame_count": frames,
        "width": width,
        "height": height,
        "duration_s": frames / fps,
    }


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:60] or "video"
    return stem + Path(name).suffix.lower()


def store_upload(data: bytes, original_name: str, dest_dir: Path | None = None) -> dict[str, Any]:
    """Save uploaded bytes under data/uploads, validate, and return metadata.

    The file is removed again if it fails validation.
    """
    dest_dir = dest_dir or config.UPLOAD_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    if Path(original_name).suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise VideoError(f"Unsupported format '{Path(original_name).suffix}'. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise VideoError(f"File exceeds the {config.MAX_UPLOAD_MB} MB upload limit.")
    digest = hashlib.sha256(data).hexdigest()
    target = dest_dir / f"{digest[:12]}_{_safe_name(original_name)}"
    target.write_bytes(data)
    try:
        meta = probe_video(target)
    except VideoError:
        target.unlink(missing_ok=True)
        raise
    meta.update(sha256=digest, original_name=original_name)
    return meta


def register_local_file(src: str | Path, copy: bool = False) -> dict[str, Any]:
    """Register a video that already exists on disk (avoids copying huge files)."""
    meta = probe_video(src)
    meta["sha256"] = sha256_file(Path(src))
    if copy:
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = config.UPLOAD_DIR / f"{meta['sha256'][:12]}_{_safe_name(Path(src).name)}"
        shutil.copy2(src, target)
        meta["path"] = str(target)
    return meta


def read_frame(path: str | Path, frame_idx: int) -> np.ndarray | None:
    """Random-access read of one frame (used for evidence snapshots)."""
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def iter_frames(
    path: str | Path,
    *,
    stride: int = 1,
    start_frame: int = 0,
    end_frame: int | None = None,
    max_frames: int = 0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream ``(frame_idx, frame_bgr)`` pairs, decoding only what is needed.

    Frames between strides are skipped with ``grab()`` (no colour conversion) and
    undecodable frames are skipped with a warning instead of aborting the run.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Cannot open video: {path}")
    stride = max(1, int(stride))
    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = start_frame
        yielded = 0
        failures = 0
        while True:
            if end_frame is not None and idx >= end_frame:
                break
            if (idx - start_frame) % stride == 0:
                ok, frame = cap.read()
                if not ok:
                    if cap.get(cv2.CAP_PROP_POS_FRAMES) >= cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1:
                        break
                    failures += 1
                    if failures > 30:
                        log.error("Too many unreadable frames; stopping at %d", idx)
                        break
                    idx += 1
                    continue
                failures = 0
                yield idx, frame
                yielded += 1
                if max_frames and yielded >= max_frames:
                    break
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()


class H264Writer:
    """Browser-playable (H.264/yuv420p) MP4 writer built on imageio-ffmpeg.

    OpenCV's ``mp4v`` output does not play in browsers, so we pipe frames to the
    ffmpeg binary that ships with ``imageio-ffmpeg`` (no system install needed).
    """

    def __init__(self, path: str | Path, size: tuple[int, int], fps: float):
        import imageio_ffmpeg

        w, h = size
        self.size = (w - w % 2, h - h % 2)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio_ffmpeg.write_frames(
            str(self.path),
            self.size,
            fps=max(1.0, fps),
            codec="libx264",
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            quality=None,
            output_params=["-crf", "24", "-preset", "veryfast", "-movflags", "+faststart"],
            ffmpeg_log_level="error",
        )
        self._writer.send(None)

    def write(self, frame: np.ndarray) -> None:
        w, h = self.size
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))
        self._writer.send(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        try:
            self._writer.close()
        except Exception:
            log.exception("Error closing video writer")

    def __enter__(self) -> H264Writer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
