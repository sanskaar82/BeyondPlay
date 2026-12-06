"""BeyondPlay - AI-Powered Football Tactical Intelligence (Streamlit entry point).

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="BeyondPlay | AI-Powered Football Tactical Intelligence", page_icon="⚽", layout="wide", initial_sidebar_state="expanded"
)

from app import common, style  # noqa: E402
from app.views import dashboard, heatmaps, insights, player, report_view, setup, video_analysis  # noqa: E402
from offball import config, db  # noqa: E402

PAGES = ["Upload & Run", "Dashboard", "Video Analysis", "Player Analysis", "Tactical Heatmaps", "Off-Ball Insights", "Match Report"]


def main() -> None:
    config.ensure_dirs()
    db.init_db()
    style.inject_css()
    common.reconcile_sessions()
    sessions = db.list_sessions()
    done = [s for s in sessions if s["status"] == "completed"]

    with st.sidebar:
        st.markdown(
            "<div class='brand'><div class='logo'>⚽</div><div><b>BeyondPlay</b><span>Football tactical intelligence</span></div></div>",
            unsafe_allow_html=True,
        )
        if "nav" not in st.session_state:
            st.session_state["nav"] = "Upload & Run" if not done else "Dashboard"
        nav = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
        st.divider()
        if done:
            ids = [s["id"] for s in done]
            if st.session_state.get("active_session") not in ids:
                st.session_state["active_session"] = ids[0]
            st.selectbox(
                "Analysis session",
                ids,
                key="active_session",
                format_func=lambda i: common.session_label(next(s for s in done if s["id"] == i)),
            )
        else:
            st.caption("No completed analyses yet.")
        with st.expander("Synthetic demo"):
            st.caption(
                "Creates a clearly-labelled **synthetic** session to explore the visualisations without footage. "
                "Object detection is skipped; it is never real match analysis."
            )
            if st.button("Load synthetic demo", key="load_demo"):
                from offball.demo import create_demo_session

                with st.spinner("Simulating and analysing synthetic match..."):
                    sid = create_demo_session()
                st.session_state["active_session"] = sid
                st.session_state["nav"] = "Dashboard"
                st.rerun()
        if done and st.button("Delete this session", key="del_session"):
            db.delete_session(st.session_state["active_session"])
            st.session_state.pop("active_session", None)
            st.rerun()

    if nav == "Upload & Run":
        setup.render()
        return
    sid = st.session_state.get("active_session")
    if not sid:
        style.hero(nav, "No completed analysis available yet.")
        st.info("Upload a video and run an analysis first, or load the synthetic demo from the sidebar.")
        return
    bundle = common.get_bundle(sid)
    if bundle is None:
        st.error("Session not found.")
        return
    {
        "Dashboard": dashboard.render,
        "Video Analysis": video_analysis.render_view,
        "Player Analysis": player.render,
        "Tactical Heatmaps": heatmaps.render,
        "Off-Ball Insights": insights.render,
        "Match Report": report_view.render,
    }[nav](bundle)


main()
