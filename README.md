# BeyondPlay

### AI-Powered Football Tactical Intelligence

A computer vision-based football analytics application that analyses player tracking and off-ball movements to uncover tactical patterns.

> **Status:** working prototype / portfolio project. It uses general-purpose COCO-pretrained YOLO models, has **not** been benchmarked against labelled football data, and its output should be read as geometric observations that a human reviews, not as professional-grade tactical analysis.

## Overview

BeyondPlay turns ordinary football video into spatial data (players, ball, possession) and runs an evidence-based engine over it. It reports what players do **without** the ball: forward runs into space, passing options that go unused, overlaps, runs beyond the defensive line, crowding, defensive coverage and transition behaviour. Results are presented in a Streamlit dashboard, an annotated video and a downloadable match report.

Every insight carries players, a timestamp, the observation, supporting evidence, a confidence score (capped at 0.9) and a short tactical explanation. If the footage does not support an observation, nothing is reported; a run with zero insights is a valid result.

## Problem statement

Football analysis is dominated by on-ball statistics, yet much of the game is decided by movement away from the ball. Manual off-ball analysis is slow, and tracking data is expensive. BeyondPlay explores how far open-source detection, tracking and geometry can go on ordinary video, while being explicit about uncertainty (for example, possession is `confirmed`, `uncertain` or `none`, never silently guessed).

## Key features

- **Video intake:** upload or register a local file, validation with clear errors, frame stride, downscaling, time range, batching.
- **Player and ball detection and tracking:** YOLO11 + ByteTrack, tracklet stitching, jersey-colour team assignment, ball gating and flagged interpolation.
- **Confidence-based possession:** evidence model with confirmed / uncertain / none states; only confirmed possession feeds off-ball analysis.
- **Off-ball analysis:** runs into space, overlaps, passing-option availability, runs beyond the last line, congestion, uncovered advances, defensive stretch, transitions.
- **Insight engine:** episode-level and aggregated pattern-level insights with evidence and confidence.
- **Dashboard:** Upload & Run, Dashboard, Video Analysis, Player Analysis, Tactical Heatmaps, Off-Ball Insights, Match Report.
- **Outputs:** annotated H.264 video, self-contained HTML report, JSON export, SQLite storage.
- **Reliability:** analysis runs in a separate worker process with progress, cancel and retry; per-batch error handling.
- **Honest measurement:** distances are in *view units*, never metres, unless the user supplies a pitch calibration (4+ landmarks).
- **Synthetic demo:** a rule-based simulated match for trying the UI without footage, labelled SYNTHETIC everywhere.

## How it works

```
video ─► frame streaming (stride, range, optional downscale, batches)
      ─► YOLO11 person + ball detection ─► ByteTrack ─► camera-motion compensation
      ─► jersey-colour team clustering ─► ball tracker (gating + interpolation)
      ─► tracklet stitching / short-track filtering ─► possession estimator
      ─► regular-time scene ─► off-ball detectors ─► insights (episodes + patterns) + player stats
      ─► SQLite ─► annotated video, Streamlit dashboard, HTML/JSON report
```

Detector thresholds are defined in metres and scaled into view units when uncalibrated. Details of each stage: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology stack

| Concern | Choice |
|---|---|
| Detection | Ultralytics YOLO11 (COCO person, sports ball), auto-downloaded |
| Tracking | ByteTrack (Ultralytics implementation) + own tracklet stitching |
| Pose (optional, experimental) | YOLO11-pose, coarse left/right facing cue |
| Video | OpenCV, imageio-ffmpeg (bundled ffmpeg, no system install needed) |
| Analytics | NumPy, SciPy, pandas |
| UI and charts | Streamlit, Plotly |
| Storage | SQLite |
| Quality | pytest, ruff, mypy |

## Project architecture

```
offball/     core package (internal name kept for stability): config, db, video_io, detection, tracking,
             team, camera, ball, possession, pipeline, render, report, demo, cli, viz, loader,
             analytics/ (frames, spatial, offball, insights, stats, engine)
app/         Streamlit UI: streamlit_app.py, style.py, common.py, views/
tests/       pytest suite
docs/        ARCHITECTURE.md, MODELS.md, SAMPLE_FOOTAGE.md
data/        uploads, SQLite DB, outputs (git-ignored)
models/      cached weights (git-ignored)
```

Documentation: [Architecture](docs/ARCHITECTURE.md) · [Models and licences](docs/MODELS.md) · [Finding footage](docs/SAMPLE_FOOTAGE.md)

## Installation

Requires Python 3.10–3.13. No GPU needed. Tested on Windows 11 with Python 3.13; the code is cross-platform but only Windows was exercised.

```powershell
git clone https://github.com/<your-username>/BeyondPlay.git
cd BeyondPlay
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # add -r requirements-dev.txt for tests and lint
python -m offball.cli models yolo11n.pt  # optional: pre-download weights (otherwise automatic on first run)
```

On Linux/macOS activate with `source .venv/bin/activate`. For an NVIDIA GPU, install a CUDA build of PyTorch first (see <https://pytorch.org/get-started/locally/>); the default Windows wheel is CPU-only.

## Running the application

```powershell
streamlit run app/streamlit_app.py       # or run_app.bat on Windows
```

Open <http://localhost:8501>. Analyses run in a separate worker process, so refreshing the page does not interrupt them.

Command-line equivalents:

```powershell
python -m offball.cli run path\to\match.mp4 --stride 2 --device auto   # register and analyse
python -m offball.cli demo                                              # create the SYNTHETIC demo session
python -m offball.cli report --session 1                                # HTML + JSON report
```

**Best input:** a wide, elevated "tactical" camera at 1080p or better, 25–30 fps, 30–120 s of continuous play. On CPU use stride 2–4. See [docs/SAMPLE_FOOTAGE.md](docs/SAMPLE_FOOTAGE.md). Only use footage you own or are licensed to use.

## Testing

```powershell
pip install -r requirements-dev.txt
pytest                                                        # no model download required
$env:OFFBALL_REAL_MODEL="1"; pytest tests/test_real_model.py  # opt-in: real YOLO on real pixels
ruff check . ; ruff format --check . ; mypy offball
```

Unit and integration tests use **mock detections** (a replay of simulator ground truth). They verify wiring, tracking data handling, possession logic, analytics, persistence, reporting and the Streamlit pages (via `streamlit.testing`). **A passing mocked test says nothing about real-world model accuracy.** The opt-in tests exercise the real YOLO integration (weights download, person detection, pose, full pipeline on real pixels). Football accuracy has not been measured.

## Current limitations

- COCO-pretrained YOLO is weak on the football; expect low ball visibility on wide shots and mostly *uncertain* possession. Fine-tuning on football data would be the largest improvement.
- On one short real clip (a close-up celebration, CC0) the pipeline ran end to end, tracked players and separated kits, and correctly produced no tactical insights. No real wide-angle match footage has been evaluated.
- Without calibration all distances and speeds are in view units; calibration is entered manually and assumes a mostly fixed camera.
- Team assignment from jersey colour can mislabel goalkeepers, referees and similar kits.
- One camera view: off-screen players are invisible; camera compensation is similarity-only (no perspective).
- Track IDs fragment, so tracked-player counts can exceed 22.
- No offside judgement, set-piece detection or event data; passes are inferred from possession changes.
- Insights describe geometry, not coach intent.
- CPU speed is about 6 frames/s with `yolo11n` at `imgsz` 960 on the development machine.

## Screenshots

Screenshots have not been captured yet. Placeholders:

| Dashboard | Video Analysis |
|---|---|
| _screenshot placeholder_ `docs/images/dashboard.png` | _screenshot placeholder_ `docs/images/video-analysis.png` |

| Tactical Heatmaps | Off-Ball Insights |
|---|---|
| _screenshot placeholder_ `docs/images/heatmaps.png` | _screenshot placeholder_ `docs/images/insights.png` |

Screenshots of the synthetic demo must be labelled as synthetic.

## Licence

BeyondPlay is released under the **GNU AGPL-3.0** ([LICENSE](LICENSE)) because it depends on Ultralytics (AGPL-3.0). Third-party components and model weights keep their own licences; see [NOTICE.md](NOTICE.md) and [docs/MODELS.md](docs/MODELS.md). Model weights are not included in this repository.
