# BeyondPlay - Architecture

## Modules

| Module | Responsibility |
|---|---|
| `offball/config.py` | Paths (env-overridable), `AnalysisConfig` (per session, JSON-persisted), `TacticalThresholds` |
| `offball/db.py` | SQLite schema + CRUD + bulk load/save (WAL, short-lived connections; UI and worker share the file) |
| `offball/video_io.py` | Validation (`probe_video`), upload storage, streaming `iter_frames` (stride/range, `grab()` skipping), `H264Writer` |
| `offball/detection.py` | `Detector` protocol, `YoloDetector`, `PoseEstimator`, weight download, `ModelLoadError` |
| `offball/tracking.py` | ByteTrack wrapper (works with old and new Ultralytics APIs), tracklet stitching, short-track filter |
| `offball/team.py` | Torso Lab-colour features (grass suppressed), 2-cluster k-means, per-track majority vote |
| `offball/camera.py` | Camera-motion chain (LK optical flow + RANSAC similarity, dead-band), `CoordinateSystem` (view units or calibrated homography) |
| `offball/ball.py` | Ball association (velocity gating, 2-hit confirmation), gap interpolation, never extrapolates |
| `offball/possession.py` | Evidence model → confirmed/uncertain/none, spells, possession changes |
| `offball/pipeline.py` | `analyze_session` (real video) and `finalize_session` (shared with the synthetic demo) |
| `offball/analytics/` | `frames.Scene` (regular grid), `spatial`, `offball` detectors, `insights`, `stats`, `engine` |
| `offball/render.py` | Annotated video from *stored* data (trails mapped back through inverse camera matrices) |
| `offball/viz.py`, `report.py`, `loader.py` | Plotly figures, HTML/JSON report, session bundle loader |
| `offball/demo.py` | Rule-based **synthetic** match + video (flagged `is_synthetic` everywhere) |
| `app/` | Streamlit shell, styling, views; analysis launched as a detached subprocess (`python -m offball.cli analyze`) |

## Pipeline

1. **Stream & batch.** Frames are decoded lazily with the configured stride and range; `batch_size` frames go to the detector at once. Detection failures are counted and skipped (abort after 3 consecutive).
2. **Detect.** One YOLO pass with classes person+ball at the lowest of the two confidence thresholds, then split per class.
3. **Track.** ByteTrack on persons. Effective frame rate = fps / stride sets the lost-track memory in seconds.
4. **Camera/coordinates.** Each frame gets a matrix to the reference (first) frame; foot points (box bottom-centre) are mapped to the reference then to the analysis plane (homography or view units).
5. **Teams.** Jersey features collected during the run, clustered afterwards, voted per track.
6. **Ball.** Candidates gated against a constant-velocity prediction in reference pixels; two consistent hits start a track; gaps ≤ 1.5 s are interpolated and flagged.
7. **Clean-up.** Tracklet stitching (time gap, team, extrapolated-position cost, no temporal overlap, greedy) then removal of tracks shorter than `min_track_seconds`.
8. **Possession.** Per player per frame: proximity (box-height-normalised distance to the lower-body zone) × height cue × relative-speed factor × detection quality; two-sided exponential smoothing; confidence = best × (1 − 0.6·runner-up/best); confirmed needs ≥ 0.55 and ≥ 0.4 s.
9. **Scene.** Positions resampled to a regular grid (≤ 5 Hz, gaps ≤ 1 s interpolated, light smoothing, glitch speeds removed), possession bridged for ≤ 1.5 s same-team gaps.
10. **Off-ball engine.** Detectors → episodes with `quality`; insights add possession reliability (so confidence ≤ 0.9 and falls with weak possession context); repeated episodes aggregate into *pattern* insights.
11. **Persist & render.** Everything stored in SQLite; the annotated video is rendered in a second pass from stored data.

## Detectors (all thresholds in metres, scaled by `m2u` when uncalibrated)

* **Run** – off-ball, own team in confirmed possession, forward speed ≥ 3 m/s for ≥ 1.2 s, ≥ 5 m gain, and either free space (nearest opponent ≥ 7 m), crossing, or ending beyond the last line. Outcome: ball received within 2 s? lane from carrier open?
* **Passing option** – `range × lane openness × receiver space × forwardness`; sustained ≥ 1.5 s with ≥ 4 m median forward gain and one carrier → `option_used` / `option_unused`.
* **Overlap** – teammate moves from ≥ 1 m behind to ≥ 3 m ahead of the carrier within 5 s, wider than the carrier, faster by ≥ 1.5 m/s.
* **Beyond line** – attacker beyond the opponents' second-deepest player (goalkeeper assumed deepest) for ≥ 1.5 s.
* **Congestion** – two off-ball attackers within 4 m for ≥ 2.5 s.
* **Uncovered advance** – a run seen from the defence: no defender within 6 m and none goal-side in range.
* **Stretch** – defending team's depth span ≥ own P85 / 1.25 × median / 18 m while out of possession.
* **Transition** – 3 s after a confirmed possession change: do losing-team players close the ball? Do winners make ≥ 2 forward runs?
* **Few options** – a player below option score 0.15 for ≥ 75 % of ≥ 15 s near their carrier (always phrased as possibly role-related).

Stationary or backward players are never flagged by themselves; only the patterns above produce insights.

## Data model

`videos` → `sessions` (config, status, progress, summary JSON, annotated path) → `frame_meta`, `tracks`, `ball`, `possession`, `events`, `insights`, `reports` (all `ON DELETE CASCADE`). Large media is never stored in the database.

## Reliability

Missing/corrupt/unsupported videos are rejected with messages; model load failures raise `ModelLoadError` and mark the session failed with the error text; the ball being invisible yields `none` possession without errors; the worker process is supervised (dead worker ⇒ session marked *Interrupted*, retry available); cancel kills the worker tree.
