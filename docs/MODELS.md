# Models, sources, licences, limitations

| Model | Use | Source | Licence | Size |
|---|---|---|---|---|
| `yolo11n.pt` (default), `yolo11s.pt`, `yolo11m.pt` | person (COCO 0) and sports-ball (COCO 32) detection | Ultralytics GitHub release assets, downloaded automatically into `models/` on first use (or `python -m offball.cli models yolo11n.pt`) | **AGPL-3.0** (Ultralytics); enterprise licence available from Ultralytics | 5–40 MB |
| `yolo11n-pose.pt` | optional body-facing cue | same | AGPL-3.0 | ~6 MB |
| ByteTrack algorithm | multi-object tracking | implementation inside the `ultralytics` package (paper: Zhang et al., ECCV 2022) | AGPL-3.0 | – |

Weights are COCO-pretrained; **no football-specific training was done**. Weight files are git-ignored and never committed.

## Licensing consequences

Ultralytics is AGPL-3.0. Using it in a private/internal tool is fine; distributing the application or exposing it as a network service means the combined work must be offered under AGPL-3.0 (or you need an Ultralytics enterprise licence). Alternatives with permissive licences (e.g. RT-DETR implementations under Apache-2.0, or YOLOX) can be added by implementing the `Detector` protocol in `offball/detection.py`.

## Known model limitations

* **Ball:** COCO "sports ball" is trained on large, clear balls. On wide broadcast frames the ball is a few pixels, blurred and often occluded: expect recall well below player recall. Mitigations here: lower ball threshold + motion gating, interpolation (flagged), larger `imgsz`. Real fix: fine-tune on football data or add a tiled/crop-based ball pass.
* **Players:** distant, small or heavily overlapping players are missed or merged; spectators, coaches and ball boys can be detected as players.
* **Pose:** facing is a coarse left/right image-plane cue and only available for large enough players.
* **Speed:** `yolo11n` at `imgsz` 960 processed ≈ 6 frames/s on a CPU in our tests; `m` is several times slower. A CUDA build of PyTorch gives large speed-ups.

## Verification status

The integration with the real model (weights download, person detection, pose keypoints, full pipeline on real pixels) is covered by the opt-in `tests/test_real_model.py`. Football accuracy has **not** been benchmarked against labelled data; a short sample was run end-to-end on a public-domain (CC0) clip for a smoke test only.
