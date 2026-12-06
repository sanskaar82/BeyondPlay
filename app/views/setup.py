"""Upload & Run: video library, settings, calibration, analysis launch and progress."""

from __future__ import annotations

from pathlib import Path

import cv2
import streamlit as st

from app import common, style
from offball import config, db, video_io
from offball.camera import pitch_template_points
from offball.config import AnalysisConfig

MODELS = {
    "yolo11n.pt - fastest (CPU friendly)": "yolo11n.pt",
    "yolo11s.pt - balanced": "yolo11s.pt",
    "yolo11m.pt - most accurate (GPU recommended)": "yolo11m.pt",
}


def render() -> None:
    style.hero("Upload & Run", "Add a match or training recording, choose processing settings, and start the computer-vision analysis.")
    _upload_box()
    videos = db.list_videos()
    real = [v for v in videos if not v["is_synthetic"]]
    if not real:
        st.info(
            "No videos yet. Upload a recording above, or load the synthetic demo from the sidebar to explore the dashboard. "
            "See *docs/SAMPLE_FOOTAGE.md* for ways to obtain suitable footage."
        )
        _sessions_panel()
        return
    st.subheader("1. Select a video")
    labels = {
        v["id"]: f"#{v['id']} - {v['original_name']} ({v['duration_s']:.0f}s, {v['width']}x{v['height']}, {v['fps']:.0f} fps)" for v in real
    }
    vid_id = st.selectbox("Video", list(labels), format_func=labels.get, key="setup_video")
    video = db.get_video(vid_id)
    assert video is not None
    c1, c2 = st.columns([3, 2])
    with c1:
        if Path(video["path"]).exists():
            st.video(video["path"])
        else:
            st.error("The video file is missing from disk.")
    with c2:
        st.markdown(
            f"**File:** {video['original_name']}  \n**Size:** {video['size_bytes'] / 1e6:.1f} MB  \n"
            f"**Resolution:** {video['width']}x{video['height']}  \n**FPS:** {video['fps']:.2f}  \n"
            f"**Frames:** {video['frame_count']}  \n**Duration:** {video['duration_s']:.1f} s"
        )
        if st.button("Remove from library", key="rm_video"):
            db.delete_video(vid_id)
            st.rerun()

    st.subheader("2. Settings")
    cfg = _settings_form(video)

    st.subheader("3. Run")
    if not Path(video["path"]).exists():
        st.stop()
    if st.button("Start analysis", type="primary", key="start_analysis"):
        sid = db.create_session(vid_id, cfg)
        common.start_worker(sid)
        st.session_state["active_session"] = sid
        st.toast(f"Analysis session #{sid} started")
        st.rerun()
    _sessions_panel()


def _upload_box() -> None:
    with st.expander("Upload a new video", expanded=not db.list_videos()):
        tab_up, tab_path = st.tabs(["Upload file", "Use a file already on this computer"])
        with tab_up:
            kind = st.radio("Recording type", ["match", "training"], horizontal=True, key="up_kind")
            f = st.file_uploader("MP4 / AVI / MOV / MKV", type=[e.lstrip(".") for e in config.SUPPORTED_EXTENSIONS], key="uploader")
            if f is not None and st.button("Save & validate", key="save_upload"):
                try:
                    meta = video_io.store_upload(f.getvalue(), f.name)
                    meta["kind"] = kind
                    existing = db.find_video_by_hash(meta["sha256"])
                    vid = existing["id"] if existing else db.add_video(meta)
                    st.session_state["setup_video"] = vid
                    st.success(f"Saved '{f.name}' ({meta['duration_s']:.0f}s, {meta['width']}x{meta['height']}).")
                    st.rerun()
                except video_io.VideoError as exc:
                    st.error(f"Upload rejected: {exc}")
        with tab_path:
            st.caption("For very large files: the video stays where it is and is analysed in place.")
            p = st.text_input("Full path to a video file", key="local_path")
            if p and st.button("Register file", key="register_path"):
                try:
                    meta = video_io.register_local_file(p.strip().strip('"'))
                    existing = db.find_video_by_hash(meta["sha256"])
                    vid = existing["id"] if existing else db.add_video(meta)
                    st.session_state["setup_video"] = vid
                    st.rerun()
                except video_io.VideoError as exc:
                    st.error(str(exc))


def _settings_form(video: dict) -> AnalysisConfig:
    d = common.default_config()
    c1, c2, c3 = st.columns(3)
    kind = c1.selectbox("Recording type", ["match", "training"], index=0 if video.get("kind") != "training" else 1, key="cfg_kind")
    model_label = c2.selectbox("Detection model", list(MODELS), key="cfg_model")
    try:
        import torch

        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    device = c3.selectbox("Device", ["auto", "cpu", "cuda:0"], key="cfg_device",
                          help="GPU needs a CUDA build of PyTorch. Detected: " + ("CUDA available" if gpu else "CPU only"))  # fmt: skip
    c1, c2, c3 = st.columns(3)
    stride = c1.slider("Analyse every Nth frame", 1, 15, d.frame_stride, key="cfg_stride",
                       help=f"Effective analysis rate: {video['fps'] / max(1, d.frame_stride):.1f} fps at the default. Higher = faster, coarser.")  # fmt: skip
    max_width = c2.select_slider("Max processing width (px)", [0, 640, 960, 1280, 1920], value=0, key="cfg_width",
                                 help="0 = native. Lower values speed up inference but hurt ball detection.",
                                 format_func=lambda x: "native" if x == 0 else str(x))  # fmt: skip
    imgsz = c3.select_slider("Inference size", [640, 960, 1280, 1536], value=d.imgsz, key="cfg_imgsz",
                             help="Larger sizes find the small ball more often but are slower.")  # fmt: skip
    c1, c2, c3 = st.columns(3)
    dur = float(video["duration_s"])
    start_s = c1.number_input("Start (s)", 0.0, dur, 0.0, 1.0, key="cfg_start")
    end_s = c2.number_input("End (s, 0 = end of video)", 0.0, dur, min(dur, 60.0) if dur > 120 else 0.0, 1.0, key="cfg_end")
    max_frames = c3.number_input("Max frames (0 = no limit)", 0, 1_000_000, 0, 50, key="cfg_maxframes")
    c1, c2, c3 = st.columns(3)
    cam_motion = c1.toggle("Panning camera (compensate motion)", True, key="cfg_cam",
                           help="Disable for fixed cameras (training sessions) to avoid drift.")  # fmt: skip
    attack = c2.radio("Team A attacks towards", ["right", "left"], horizontal=True, key="cfg_attack")
    pose = c3.toggle("Pose / body orientation (experimental, slower)", False, key="cfg_pose")
    cal = _calibration_ui(video, start_s)
    return AnalysisConfig(
        model_name=MODELS[model_label], device=device, imgsz=imgsz, frame_stride=stride, max_width=max_width,
        start_s=start_s, end_s=end_s, max_frames=int(max_frames), camera_motion=cam_motion,
        attack_direction=1 if attack == "right" else -1, use_pose=pose, calibration=cal, video_kind=kind,
    )  # fmt: skip


def _calibration_ui(video: dict, start_s: float) -> dict | None:
    with st.expander("Pitch calibration (optional - enables real metres, speeds and a pitch map)"):
        st.caption(
            "Pick at least 4 recognisable pitch landmarks visible in the first analysed frame and enter their pixel "
            "positions. Without calibration, all measures stay in *view units* and are never presented as metres. "
            "Calibration assumes a mostly fixed camera, or a camera whose motion is compensated back to this frame."
        )
        use = st.checkbox("Use calibration", False, key="cal_use")
        if not use:
            return None
        frame = video_io.read_frame(video["path"], int(start_s * video["fps"]))
        if frame is None:
            st.error("Could not read the reference frame.")
            return None
        template = pitch_template_points()
        names = list(template)
        defaults = [0, 1, 2, 3]
        img_pts, pitch_pts = [], []
        cols = st.columns(4)
        for k in range(4):
            with cols[k]:
                nm = st.selectbox(f"Landmark {k + 1}", names, index=defaults[k], key=f"cal_name_{k}")
                x = st.number_input("x px", 0, video["width"], int(video["width"] * (0.1 + 0.8 * (k in (1, 2)))), key=f"cal_x_{k}")
                y = st.number_input("y px", 0, video["height"], int(video["height"] * (0.3 + 0.5 * (k in (2, 3)))), key=f"cal_y_{k}")
                img_pts.append([float(x), float(y)])
                pitch_pts.append(template[nm])
        prev = frame.copy()
        for k, (x, y) in enumerate(img_pts):
            cv2.circle(prev, (int(x), int(y)), max(6, video["width"] // 150), (0, 255, 255), -1)
            cv2.putText(
                prev, str(k + 1), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, max(0.7, video["width"] / 1400), (0, 255, 255), 2
            )
        st.image(cv2.cvtColor(prev, cv2.COLOR_BGR2RGB), caption="Reference frame with your landmarks", width="stretch")
        if len({tuple(p) for p in pitch_pts}) < 4:
            st.warning("Choose four different landmarks.")
            return None
        return dict(image_points=img_pts, pitch_points=pitch_pts)


@st.fragment(run_every=2)
def _sessions_panel() -> None:
    common.reconcile_sessions()
    sessions = db.list_sessions()
    st.subheader("Analysis sessions")
    if not sessions:
        st.caption("No sessions yet.")
        return
    for s in sessions[:12]:
        status = s["status"]
        kind = {"completed": "positive", "failed": "weakness", "running": "opportunity", "cancelled": "neutral"}.get(status, "neutral")
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**#{s['id']}** {s['original_name']} " + style.badge(status, kind) + (style.badge("SYNTHETIC", "synth") if s["is_synthetic"] else ""),
                        unsafe_allow_html=True)  # fmt: skip
            if status == "running":
                st.progress(float(s["progress"] or 0), text=s["message"] or "")
                if c2.button("Cancel", key=f"cancel_{s['id']}"):
                    common.cancel_worker(s["id"])
                    st.rerun()
            elif status == "completed":
                if c2.button("Open", key=f"open_{s['id']}"):
                    st.session_state["active_session"] = s["id"]
                    st.session_state["nav"] = "Dashboard"
                    st.rerun(scope="app")
            elif status in ("failed", "cancelled"):
                if s.get("error"):
                    st.error(s["error"])
                if c2.button("Retry", key=f"retry_{s['id']}"):
                    common.start_worker(s["id"])
                    st.rerun()
            elif status == "queued" and c2.button("Start", key=f"startq_{s['id']}"):
                common.start_worker(s["id"])
                st.rerun()
