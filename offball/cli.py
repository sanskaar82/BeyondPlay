"""Command line entry point: ``python -m offball.cli --help``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import config, db, video_io
from .config import AnalysisConfig


def _setup_logging(verbose: bool = False) -> None:
    config.ensure_dirs()
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler(config.DATA_DIR / "offball.log", encoding="utf-8")],
    )


def _print_progress(frac: float, msg: str) -> None:
    print(f"[{frac * 100:5.1f}%] {msg}", flush=True)


def cmd_analyze(args: argparse.Namespace) -> int:
    from .pipeline import AnalysisCancelled, analyze_session

    try:
        analyze_session(args.session, progress=_print_progress)
    except AnalysisCancelled:
        print("Cancelled.")
        return 2
    except Exception as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Register a video, create a session, analyse it."""
    db.init_db()
    meta = video_io.register_local_file(args.video, copy=False)
    meta["kind"] = args.kind
    vid = db.find_video_by_hash(meta["sha256"]) or None
    vid_id = vid["id"] if vid else db.add_video(meta)
    cfg = AnalysisConfig(
        model_name=args.model, frame_stride=args.stride, imgsz=args.imgsz, max_width=args.max_width,
        device=args.device, max_frames=args.max_frames, start_s=args.start, end_s=args.end,
        use_pose=args.pose, camera_motion=not args.static_camera, video_kind=args.kind,
        attack_direction=1 if args.attack == "right" else -1,
    )  # fmt: skip
    sid = db.create_session(vid_id, cfg)
    print(f"Session {sid} created for video {vid_id}")
    return cmd_analyze(argparse.Namespace(session=sid))


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import create_demo_session

    sid = create_demo_session(duration_s=args.duration)
    print(f"Synthetic demo session created: {sid}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import generate_report

    paths = generate_report(args.session)
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from .detection import ModelLoadError, ensure_weights

    code = 0
    for name in args.names:
        try:
            print(f"{name}: {ensure_weights(name)}")
        except ModelLoadError as exc:
            print(f"{name}: FAILED - {exc}", file=sys.stderr)
            code = 1
    return code


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="offball", description="BeyondPlay - AI-Powered Football Tactical Intelligence")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyse an existing session (used by the app)")
    a.add_argument("--session", type=int, required=True)
    a.set_defaults(fn=cmd_analyze)

    r = sub.add_parser("run", help="register a video file and analyse it")
    r.add_argument("video", type=Path)
    r.add_argument("--kind", choices=["match", "training"], default="match")
    r.add_argument("--model", default="yolo11n.pt")
    r.add_argument("--stride", type=int, default=2)
    r.add_argument("--imgsz", type=int, default=960)
    r.add_argument("--max-width", type=int, default=0)
    r.add_argument("--device", default="auto")
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--end", type=float, default=0.0)
    r.add_argument("--pose", action="store_true")
    r.add_argument("--static-camera", action="store_true", help="disable camera-motion compensation")
    r.add_argument("--attack", choices=["right", "left"], default="right", help="direction Team A attacks")
    r.set_defaults(fn=cmd_run)

    d = sub.add_parser("demo", help="create the clearly-labelled SYNTHETIC demo session")
    d.add_argument("--duration", type=float, default=75.0)
    d.set_defaults(fn=cmd_demo)

    rp = sub.add_parser("report", help="generate HTML/JSON report for a completed session")
    rp.add_argument("--session", type=int, required=True)
    rp.set_defaults(fn=cmd_report)

    m = sub.add_parser("models", help="download model weights")
    m.add_argument("names", nargs="*", default=["yolo11n.pt"])
    m.set_defaults(fn=cmd_models)

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    db.init_db()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
