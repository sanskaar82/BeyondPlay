"""Video Analysis: annotated playback, overlays legend, possession and event timeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app import style
from offball import render, video_io, viz
from offball.analytics.insights import fmt_t
from offball.loader import SessionBundle


def evidence_frame(b: SessionBundle, frame_idx: int, players: list[int], max_w: int = 960) -> np.ndarray | None:
    """Source frame with the same overlays as the annotated video (for insight evidence)."""
    path = b.video.get("path")
    if not path or not Path(path).exists():
        return None
    frame = video_io.read_frame(path, frame_idx)
    if frame is None:
        return None
    rows = b.tracks[b.tracks["frame_idx"] == frame_idx]
    if rows.empty:
        return None
    ball = b.ball[b.ball["frame_idx"] == frame_idx]
    poss = b.poss[b.poss["frame_idx"] == frame_idx]
    img = render.draw_frame(
        frame, float(rows["t"].iloc[0]), rows, ball.iloc[0] if not ball.empty else None,
        poss.iloc[0] if not poss.empty else None, {}, [], set(players), b.is_synthetic,
    )  # fmt: skip
    if img.shape[1] > max_w:
        img = cv2.resize(img, None, fx=max_w / img.shape[1], fy=max_w / img.shape[1])
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def render_view(b: SessionBundle) -> None:
    style.hero(
        "Video Analysis", "Annotated playback with player boxes, tracking IDs, trails, ball marker, possession and tactical event banners."
    )
    if b.is_synthetic:
        style.synthetic_banner()
    ann = b.session.get("annotated_path")
    start = int(st.session_state.pop("jump_t", 0) or 0)
    c1, c2 = st.columns([3, 1])
    with c1:
        if ann and Path(ann).exists():
            st.video(ann, start_time=start)
            with open(ann, "rb") as f:
                st.download_button("Download annotated video (MP4)", f, file_name=f"annotated_session_{b.session['id']}.mp4",
                                   mime="video/mp4", key="dl_ann")  # fmt: skip
        else:
            st.warning("No annotated video was produced for this session (rendering disabled or failed). Raw video shown instead.")
            if b.video.get("path") and Path(b.video["path"]).exists():
                st.video(b.video["path"], start_time=start)
    with c2:
        st.markdown(
            "<div class='card'><h4>Legend</h4>"
            "<div class='muted'><b style='color:#38bdf8'>Blue</b> / <b style='color:#fb7185'>red</b> boxes: Team A / Team B<br>"
            "Grey: team unassigned<br>Number: tracking ID<br>Coloured tail: last 2 s of movement<br>"
            "Yellow ring: ball (solid = detected, dashed = interpolated)<br>"
            "<b style='color:#50dc78'>Green ellipse</b>: confirmed possession<br><b style='color:#fabe28'>Dashed amber</b>: uncertain possession<br>"
            "White outline + banner: players involved in a tactical insight</div></div>", unsafe_allow_html=True)  # fmt: skip
        poss = b.poss
        if not poss.empty:
            n = len(poss)
            st.metric("Confirmed possession frames", f"{(poss['status'] == 'confirmed').mean() * 100:.0f}%")
            st.metric("Uncertain", f"{(poss['status'] == 'uncertain').mean() * 100:.0f}%")
            st.metric("No estimate", f"{(poss['status'] == 'none').mean() * 100:.0f}%", help=f"of {n} analysed frames")
    t0 = float(b.tracks["t"].min()) if not b.tracks.empty else 0.0
    dur = float(b.summary.get("video", {}).get("duration_s") or 1)
    st.plotly_chart(viz.events_timeline(b.poss, b.insights, b.events, dur), width="stretch", config=dict(displayModeBar=False))
    st.markdown("##### Jump to an event")
    eps = [i for i in b.insights if i["scope"] == "episode"]
    rows = [(e["t"], "Possession change", f"{'AB'[e['detail'].get('from_team', 0)] if e['detail'].get('from_team', -1) in (0, 1) else '?'} to "
             f"{'AB'[e['detail'].get('to_team', 0)] if e['detail'].get('to_team', -1) in (0, 1) else '?'}") for e in b.events]  # fmt: skip
    rows += [(i["t_start"], i.get("label", ""), i["observation"][:110]) for i in eps]
    rows.sort()
    if rows:
        df = pd.DataFrame([(fmt_t(t), k, d, t) for t, k, d in rows], columns=["Time", "Type", "Detail", "t"])
        choice = st.selectbox("Event", range(len(df)), format_func=lambda k: f"{df.Time[k]} - {df.Type[k]}: {df.Detail[k]}", key="va_event")
        if st.button("Play from this event", key="va_jump"):
            st.session_state["jump_t"] = max(0, df.t[choice] - t0 - 2)  # annotated video starts at the first analysed frame
            st.rerun()
        st.dataframe(df.drop(columns=["t"]), width="stretch", hide_index=True, height=240)
    else:
        st.caption("No events recorded.")
