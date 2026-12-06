"""End-to-end analysis pipeline.

detect -> track -> (camera compensation, team colours, ball track) -> stitch/filter ->
possession -> tactical engine -> persist -> annotated video.

``analyze_session`` processes real video frames. ``finalize_session`` holds the
post-detection stages and is shared with the clearly-labelled synthetic demo.
"""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, db, render, video_io
from .analytics import build_scene, run_engine
from .ball import BallTracker
from .camera import (
    CameraMotionEstimator,
    CoordinateSystem,
    affine_to_row,
    apply_matrix,
    foot_points,
)
from .config import AnalysisConfig, TacticalThresholds
from .detection import (
    Detector,
    FrameDetections,
    ModelLoadError,
    PoseEstimator,
    YoloDetector,
    facing_from_keypoints,
)
from .possession import (
    estimate_possession,
    possession_changes,
    possession_distribution,
    possession_spells,
)
from .team import TeamClassifier, jersey_feature
from .tracking import PlayerTracker, filter_short_tracks, stitch_tracklets

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


class AnalysisCancelled(Exception):
    """Raised when the user cancels a running session."""


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def build_coordinate_system(cfg: AnalysisConfig, ref_w: int, ref_h: int) -> CoordinateSystem:
    cal = cfg.calibration
    if cal and cal.get("image_points") and cal.get("pitch_points"):
        return CoordinateSystem.from_calibration(cal["image_points"], cal["pitch_points"], cfg.pitch_length_m, cfg.pitch_width_m)
    return CoordinateSystem.uncalibrated(ref_w, ref_h)


def _median_concurrent(tracks: pd.DataFrame) -> float:
    if tracks.empty:
        return 0.0
    return float(tracks.groupby("frame_idx")["track_id"].nunique().median())


def finalize_session(
    session_id: int,
    tracks: pd.DataFrame,
    ball: pd.DataFrame,
    frame_meta: pd.DataFrame,
    coord: CoordinateSystem,
    cfg: AnalysisConfig,
    *,
    video_path: str | None,
    video_meta: dict[str, Any],
    extra_summary: dict[str, Any] | None = None,
    stitched: bool = True,
    progress: ProgressFn | None = None,
    db_path: Path | None = None,
    is_synthetic: bool = False,
    frame_source: Any = None,
) -> dict[str, Any]:
    """Post-detection stages: clean tracks, possession, analytics, persistence, rendering."""
    prog = progress or (lambda f, m: None)
    summary: dict[str, Any] = dict(extra_summary or {})
    fps = float(video_meta["fps"])
    prog(0.80, "Cleaning tracks")

    # analysis-plane coordinates (needed by stitching, which matches tracklets in space)
    tracks = tracks.copy()
    tracks["ax"] = np.nan
    tracks["ay"] = np.nan
    valid = tracks["ref_x"].notna()
    if valid.any():
        plane = coord.to_plane(tracks.loc[valid, ["ref_x", "ref_y"]].to_numpy())
        tracks.loc[valid, "ax"], tracks.loc[valid, "ay"] = plane[:, 0], plane[:, 1]
    tracks = tracks[tracks["ax"].notna()]

    raw_ids = int(tracks["track_id"].nunique()) if not tracks.empty else 0
    if stitched and not tracks.empty:
        tracks, mapping = stitch_tracklets(tracks, cfg.stitch_max_gap_s)
    tracks = filter_short_tracks(tracks, cfg.min_track_seconds)
    tracks = tracks.sort_values(["frame_idx", "track_id"]).reset_index(drop=True)
    summary.update(
        raw_track_ids=raw_ids,
        final_track_ids=int(tracks["track_id"].nunique()) if not tracks.empty else 0,
        median_players_per_frame=_median_concurrent(tracks),
        frames_with_players=int(tracks["frame_idx"].nunique()) if not tracks.empty else 0,
    )
    if tracks.empty:
        raise RuntimeError(
            "No player tracks survived filtering - the video may contain no visible players, or detection thresholds are too strict."
        )

    if not ball.empty:
        bp = coord.to_plane(ball[["ref_x", "ref_y"]].to_numpy())
        ball = ball.copy()
        ball["ax"], ball["ay"] = bp[:, 0], bp[:, 1]
    else:
        ball = pd.DataFrame(columns=db.BALL_COLS)
    summary["ball_frames_detected"] = int((ball["source"] == "detected").sum()) if not ball.empty else 0
    summary["ball_frames_interpolated"] = int((ball["source"] == "interpolated").sum()) if not ball.empty else 0
    n_frames = int(frame_meta["frame_idx"].nunique()) if not frame_meta.empty else summary["frames_with_players"]
    summary["ball_visibility"] = (summary["ball_frames_detected"] + summary["ball_frames_interpolated"]) / max(n_frames, 1)

    prog(0.84, "Estimating possession")
    poss = estimate_possession(tracks, ball)
    spells = possession_spells(poss)
    events = possession_changes(spells)
    summary["possession"] = possession_distribution(poss)
    summary["possession_spells"] = len(spells)
    summary["possession_changes"] = len(events)

    prog(0.88, "Analysing off-ball movement")
    thr = TacticalThresholds()
    scene = build_scene(
        tracks, ball, poss,
        length=coord.length, width=coord.width, calibrated=coord.calibrated,
        attack_direction=cfg.attack_direction, assumed_view_width_m=cfg.assumed_view_width_m, thr=thr,
    )  # fmt: skip
    insights: list[dict[str, Any]] = []
    warnings: list[str] = list(summary.get("warnings", []))
    if scene is None:
        warnings.append("Too little tracking data for tactical analysis (need >= 2 players over a few seconds).")
    else:
        if (scene.teams < 0).all() or len(set(scene.teams[scene.teams >= 0])) < 2:
            warnings.append("Team assignment found fewer than two teams; opponent-based insights are unreliable.")
        result = run_engine(scene, thr)
        insights = result.insights
        db_stats = result.player_stats
        summary["player_stats"] = json.loads(db_stats.to_json(orient="records"))
        summary["team_stats"] = result.team_stats
        summary["episodes_detected"] = len(result.episodes)
    if summary["ball_visibility"] < 0.2:
        warnings.append(
            f"The ball was visible in only {summary['ball_visibility'] * 100:.0f}% of analysed frames; "
            "possession (and therefore off-ball) analysis is limited."
        )
    if not coord.calibrated:
        warnings.append("No pitch calibration: distances/speeds are in view units, not metres.")
    summary["warnings"] = warnings
    summary["units"] = coord.unit_label
    summary["calibrated"] = coord.calibrated
    summary["pitch"] = dict(length=coord.length, width=coord.width)
    summary["is_synthetic"] = is_synthetic

    prog(0.92, "Saving results")
    db.clear_session_data(session_id, db_path)
    db.save_frame_meta(session_id, frame_meta, db_path)
    db.save_tracks(session_id, tracks, db_path)
    db.save_ball(session_id, ball, db_path)
    db.save_possession(session_id, poss, db_path)
    db.save_events(session_id, events, db_path)
    db.save_insights(session_id, insights, db_path)
    summary["insights"] = len(insights)

    annotated: Path | None = None
    if cfg.render_video and (video_path or frame_source is not None):
        prog(0.94, "Rendering annotated video")
        out = (Path(db_path).parent if db_path else config.OUTPUT_DIR) / f"session_{session_id}" / "annotated.mp4"
        try:
            annotated = render.render_annotated_video(
                video_path or "", out, tracks, ball, poss, frame_meta, insights,
                stride=cfg.frame_stride, fps=fps, synthetic=is_synthetic, frame_source=frame_source,
                progress=lambda f: prog(0.94 + 0.05 * f, "Rendering annotated video"),
            )  # fmt: skip
        except Exception as exc:
            log.exception("Annotated video rendering failed")
            warnings.append(f"Annotated video could not be rendered: {exc}")
            summary["warnings"] = warnings
    db.update_session(
        session_id, db_path,
        annotated_path=str(annotated) if annotated else None,
        summary_json=json.dumps(summary, default=float),
    )  # fmt: skip
    return summary


def analyze_session(
    session_id: int,
    *,
    detector: Detector | None = None,
    pose: PoseEstimator | None = None,
    progress: ProgressFn | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Analyse the video of ``session_id`` and persist everything. Never leaves it 'running'."""
    sess = db.get_session(session_id, db_path)
    if sess is None:
        raise ValueError(f"Unknown session {session_id}")
    video = db.get_video(sess["video_id"], db_path)
    assert video is not None
    cfg = AnalysisConfig.from_json(sess["config_json"])
    t_wall = time.time()

    def report(frac: float, msg: str) -> None:
        db.update_session(session_id, db_path, progress=float(min(frac, 1.0)), message=msg)
        if progress:
            progress(frac, msg)
        cur = db.get_session(session_id, db_path)
        if cur and cur["status"] == "cancelled":
            raise AnalysisCancelled()

    db.update_session(
        session_id, db_path, status="running", progress=0.0, message="Starting",
        error=None, pid=os.getpid(), started_at=t_wall, finished_at=None,
    )  # fmt: skip
    db.clear_session_data(session_id, db_path)
    try:
        meta = video_io.probe_video(video["path"])
        summary = _process_video(session_id, meta, cfg, detector, pose, report, db_path)
        summary["wall_seconds"] = round(time.time() - t_wall, 1)
        db.update_session(session_id, db_path, summary_json=json.dumps(summary, default=float))
        db.update_session(
            session_id, db_path, status="completed", progress=1.0, message="Analysis complete",
            finished_at=time.time(), pid=None,
        )  # fmt: skip
        return summary
    except AnalysisCancelled:
        log.info("Session %d cancelled", session_id)
        db.update_session(session_id, db_path, message="Cancelled by user", pid=None, finished_at=time.time())
        raise
    except Exception as exc:
        log.error("Session %d failed: %s\n%s", session_id, exc, traceback.format_exc())
        db.update_session(
            session_id, db_path, status="failed", error=f"{type(exc).__name__}: {exc}",
            message="Analysis failed", pid=None, finished_at=time.time(),
        )  # fmt: skip
        raise


def _process_video(
    session_id: int,
    meta: dict[str, Any],
    cfg: AnalysisConfig,
    detector: Detector | None,
    pose: PoseEstimator | None,
    report: ProgressFn,
    db_path: Path | None,
) -> dict[str, Any]:
    fps = meta["fps"]
    stride = max(1, cfg.frame_stride)
    start_frame = int(cfg.start_s * fps)
    end_frame = int(cfg.end_s * fps) if cfg.end_s > 0 else meta["frame_count"]
    end_frame = min(end_frame, meta["frame_count"])
    if start_frame >= end_frame:
        raise ValueError("Start time is beyond the end of the video / selected range.")
    expected = max(1, (end_frame - start_frame) // stride)
    if cfg.max_frames:
        expected = min(expected, cfg.max_frames)

    report(0.01, "Loading detection model")
    if detector is None:
        detector = YoloDetector(cfg.model_name, cfg.device, cfg.imgsz, cfg.person_conf, cfg.ball_conf)
    if cfg.use_pose and pose is None:
        pose = PoseEstimator(cfg.pose_model, cfg.device, cfg.imgsz)
    if isinstance(detector, YoloDetector):
        detector._load()  # fail fast with a clear ModelLoadError
    if cfg.use_pose and pose is not None:
        try:
            pose._load()
        except ModelLoadError as exc:
            log.warning("Pose model unavailable, continuing without it: %s", exc)
            pose = None

    coord = build_coordinate_system(cfg, meta["width"], meta["height"])
    eff_fps = fps / stride
    tracker = PlayerTracker(frame_rate=eff_fps)
    cam = CameraMotionEstimator(enabled=cfg.camera_motion)
    ball_tracker = BallTracker(ref_width=float(meta["width"]))
    teams = TeamClassifier()

    track_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    frame_times: list[tuple[int, float]] = []
    failures = consecutive_failures = 0
    batch: list[tuple[int, np.ndarray]] = []
    n_done = 0
    t0 = time.time()
    jersey_sample_every = 3

    def flush(batch: list[tuple[int, np.ndarray]]) -> None:
        nonlocal failures, consecutive_failures, n_done
        if not batch:
            return
        frames = [f for _, f in batch]
        det_frames = frames
        s = 1.0
        if cfg.max_width and frames[0].shape[1] > cfg.max_width:
            s = cfg.max_width / frames[0].shape[1]
            import cv2

            det_frames = [cv2.resize(f, None, fx=s, fy=s) for f in frames]
        try:
            dets = detector.detect(det_frames)
            poses = pose.estimate(det_frames) if (pose is not None and cfg.use_pose) else None
            consecutive_failures = 0
        except Exception as exc:
            failures += 1
            consecutive_failures += 1
            log.warning("Detection failed for a batch of %d frames: %s", len(batch), exc)
            if consecutive_failures >= 3:
                raise RuntimeError(f"Detection failed repeatedly; last error: {exc}") from exc
            dets = [FrameDetections() for _ in frames]
            poses = None
        for k, ((f_idx, frame), det) in enumerate(zip(batch, dets, strict=True)):
            if s != 1.0:
                det = det.scaled(1.0 / s)
            t = f_idx / fps
            boxes, pscores = det.person_boxes, det.person_scores
            xyxy, conf, ids = tracker.update(boxes, pscores, frame)
            m_cur = cam.update(frame, boxes, f_idx)
            frame_times.append((f_idx, t))
            meta_rows.append(
                dict(frame_idx=f_idx, t=t, **dict(zip(("m0", "m1", "m2", "m3", "m4", "m5"), affine_to_row(m_cur), strict=True)))
            )
            foot = foot_points(xyxy)
            ref = apply_matrix(m_cur, foot) if len(foot) else foot
            orient = np.full(len(xyxy), np.nan)
            if poses is not None and len(xyxy):
                pb, pk = poses[k]
                if s != 1.0:
                    pb = pb / s
                    pk = pk * np.array([1 / s, 1 / s, 1])
                iou = _iou_matrix(xyxy, pb)
                for a in range(len(xyxy)):
                    if iou.shape[1] and iou[a].max() > 0.5:
                        orient[a] = facing_from_keypoints(pk[int(iou[a].argmax())])
            for a in range(len(xyxy)):
                tid = int(ids[a])
                if (f_idx // stride + a) % jersey_sample_every == 0:
                    teams.add(tid, jersey_feature(frame, xyxy[a]))
                track_rows.append(
                    dict(frame_idx=f_idx, t=t, track_id=tid, x1=xyxy[a, 0], y1=xyxy[a, 1],
                         x2=xyxy[a, 2], y2=xyxy[a, 3], conf=float(conf[a]),
                         ref_x=ref[a, 0], ref_y=ref[a, 1], orientation=orient[a])
                )  # fmt: skip
            if len(det.ball_scores):
                bc_px = np.stack(
                    [(det.ball_boxes[:, 0] + det.ball_boxes[:, 2]) / 2, (det.ball_boxes[:, 1] + det.ball_boxes[:, 3]) / 2], axis=1
                )
                bc_ref = apply_matrix(m_cur, bc_px)
                ball_tracker.update(f_idx, t, bc_px, bc_ref, det.ball_scores)
            n_done += 1
        elapsed = time.time() - t0
        rate = n_done / max(elapsed, 1e-6)
        eta = (expected - n_done) / max(rate, 1e-6)
        report(0.02 + 0.76 * min(1.0, n_done / expected), f"Detected {n_done}/{expected} frames ({rate:.1f} fps, ~{eta:.0f}s left)")

    n_read = 0
    for f_idx, frame in video_io.iter_frames(
        meta["path"], stride=stride, start_frame=start_frame, end_frame=end_frame, max_frames=cfg.max_frames
    ):
        batch.append((f_idx, frame))
        n_read += 1
        if len(batch) >= cfg.batch_size:
            flush(batch)
            batch = []
    flush(batch)
    if n_read == 0:
        raise RuntimeError("No frames could be read from the selected range of the video.")

    report(0.79, "Assigning teams")
    tracks_df = pd.DataFrame(track_rows)
    if tracks_df.empty:
        raise RuntimeError(
            "No players were detected. The footage may be too small/low-resolution, or contain no people. "
            "Try a larger model (yolo11s/m), higher inference size, or a lower person confidence."
        )
    tracks_df["team"] = np.nan
    warnings: list[str] = []
    if teams.fit():
        mapping = teams.assign_tracks(tracks_df)
        tracks_df["team"] = tracks_df["track_id"].map(mapping)
    else:
        warnings.append("Team clustering failed (too few jersey samples); all players are unassigned.")
    ball_df = ball_tracker.finalize(frame_times)
    meta_df = pd.DataFrame(meta_rows)
    if failures:
        warnings.append(f"{failures} detection batch(es) failed and were skipped.")
    if cam.failures:
        warnings.append(f"Camera-motion estimation failed on {cam.failures} frames (previous motion reused).")
    if cam.cuts:
        warnings.append(f"Possible camera cuts at frames {cam.cuts[:5]}; positions across cuts are unreliable.")
    info = detector.info() if hasattr(detector, "info") else {}
    extra = dict(
        video=dict(fps=fps, frames=meta["frame_count"], duration_s=meta["duration_s"], width=meta["width"], height=meta["height"]),
        frames_analysed=n_read, frame_stride=stride, effective_fps=eff_fps,
        analysed_seconds=float(len(frame_times) / eff_fps), model=info, warnings=warnings,
        detection_seconds=round(time.time() - t0, 1), pose_enabled=bool(pose is not None and cfg.use_pose),
    )  # fmt: skip
    db.update_session(session_id, db_path, model_info=json.dumps(info))
    return finalize_session(
        session_id, tracks_df, ball_df, meta_df, coord, cfg,
        video_path=meta["path"], video_meta=meta, extra_summary=extra, progress=report, db_path=db_path,
    )  # fmt: skip
