# Licensing and third-party notices

## This project

BeyondPlay's own source code is released under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)).

This choice is deliberate: the application imports and uses [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO11 and its ByteTrack implementation), which is itself licensed AGPL-3.0. A combined work that links to Ultralytics must be offered under AGPL-3.0-compatible terms if it is distributed or run as a network service. The AGPL licence applies to **this repository's code only**; it does not relicense any third-party component, and the authors of those components retain their own copyrights and licence terms.

If you need to use this code in a closed-source product you must either replace the Ultralytics dependency (implement the `Detector` protocol in `offball/detection.py` with a permissively licensed detector) or obtain an enterprise licence from Ultralytics. This is not legal advice.

## Third-party components (not modified, not redistributed in this repository)

| Component | Role | Licence (as reported by the installed package) |
|---|---|---|
| Ultralytics (YOLO11, BYTETracker) | detection, tracking, pose | AGPL-3.0 |
| YOLO11 pretrained weights (`yolo11n.pt`, ...) | person / ball detection | AGPL-3.0 (Ultralytics). **Not included in this repository**; downloaded on first use into `models/` |
| PyTorch | inference runtime | BSD-style / Apache-2.0 mix |
| OpenCV (`opencv-python`) | video I/O, optical flow | Apache-2.0 |
| Streamlit | dashboard | Apache-2.0 |
| Plotly | charts | MIT |
| pandas, NumPy, SciPy | data and maths | BSD-3-Clause |
| imageio-ffmpeg | bundled ffmpeg binary for H.264 output | BSD-2-Clause (the bundled ffmpeg binary has its own GPL/LGPL terms) |
| psutil | worker process supervision | BSD-3-Clause |

Check each package's own licence file for authoritative terms.

## Data

No football footage, datasets or model weights are included. Do not analyse or redistribute broadcast footage without the rights holder's permission. See [docs/SAMPLE_FOOTAGE.md](docs/SAMPLE_FOOTAGE.md).
