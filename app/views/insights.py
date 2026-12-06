"""Off-Ball Insights: filterable, evidence-backed tactical observations."""

from __future__ import annotations

import streamlit as st

from app import style
from app.views.video_analysis import evidence_frame
from offball import viz
from offball.analytics.insights import fmt_t
from offball.analytics.stats import player_name, team_name
from offball.loader import SessionBundle


def render(b: SessionBundle) -> None:
    style.hero(
        "Off-Ball Insights",
        "Automatically generated observations. Each carries a timestamp, supporting evidence, a confidence score and why it may matter.",
    )
    if b.is_synthetic:
        style.synthetic_banner()
    if not b.insights:
        st.info(
            "No insight reached the confidence threshold for this session. The engine only reports what the footage supports; "
            "see the Dashboard for data-quality warnings (e.g. low ball visibility)."
        )
        return
    st.caption(
        "Wording is deliberately cautious: these are *potential* opportunities and observations derived from geometry - "
        "they cannot know a coach's instructions or what is outside the camera view."
    )
    c1, c2, c3, c4 = st.columns(4)
    cats = c1.multiselect(
        "Category",
        ["opportunity", "weakness", "positive", "observation"],
        default=["opportunity", "weakness", "positive", "observation"],
        key="ins_cat",
    )
    scope = c2.selectbox(
        "Level", ["all", "pattern", "episode"], key="ins_scope", help="Patterns aggregate repeated episodes of the same behaviour."
    )
    all_players = sorted({int(p) for i in b.insights for p in i["players"]})
    pl = c3.multiselect("Player", all_players, format_func=lambda p: f"Player {p}", key="ins_pl")
    minc = c4.slider("Min confidence", 0.0, 0.95, 0.35, 0.05, key="ins_conf")
    items = [i for i in b.insights if i["category"] in cats and (scope == "all" or i["scope"] == scope)
             and i["confidence"] >= minc and (not pl or set(pl) & set(i["players"]))]  # fmt: skip
    st.markdown(f"**{len(items)}** insight(s)")
    order = st.radio("Sort by", ["confidence", "time"], horizontal=True, key="ins_sort")
    items.sort(key=(lambda i: -i["confidence"]) if order == "confidence" else (lambda i: i["t_start"]))
    for n, i in enumerate(items[:60]):
        who = ", ".join(player_name(int(p)) for p in i["players"]) or team_name(i.get("team", -1))
        head = f"{fmt_t(i['t_start'])} - {i.get('label', i['category'])}: {who} (confidence {i['confidence']:.2f})"
        with st.expander(head, expanded=n < 2):
            st.markdown(
                style.badge(i.get("label") or i["category"], i["category"])
                + style.badge(i["scope"])
                + style.badge(i["kind"].replace("_", " ")),
                unsafe_allow_html=True,
            )
            st.markdown(f"**Observation.** {i['observation']}")
            st.markdown(f"**Why it may matter.** {i.get('why', '')}")
            st.markdown(
                f"<div class='muted'>Confidence {i['confidence']:.2f} - possession-context reliability "
                f"{i['evidence'].get('possession_confidence', 'n/a')}</div>{style.confidence_bar(i['confidence'])}",
                unsafe_allow_html=True,
            )
            e1, e2 = st.columns(2)
            snap = i["evidence"].get("snapshot") or {}
            if b.engine is not None:
                e1.plotly_chart(
                    viz.evidence_figure(b.engine.scene, i, b.tracks, b.ball),
                    width="stretch",
                    config=dict(displayModeBar=False),
                    key=f"evfig_{i['id']}",
                )
            img = evidence_frame(b, int(snap.get("frame_idx", i.get("frame_idx") or 0)), [int(p) for p in i["players"]])
            if img is not None:
                e2.image(
                    img, caption=f"Source frame at {fmt_t(float(snap.get('t', i['t_start'])))} (involved players outlined)", width="stretch"
                )
            if i["scope"] == "pattern" and i["evidence"].get("timestamps"):
                st.caption("Episode timestamps (s): " + ", ".join(f"{t:.1f}" for t in i["evidence"]["timestamps"]))
            with st.popover("Raw evidence"):
                st.json(i["evidence"].get("metrics", i["evidence"]))
            t0 = float(b.tracks["t"].min()) if not b.tracks.empty else 0.0
            if st.button("Show in annotated video", key=f"jump_{i['id']}"):
                st.session_state["jump_t"] = max(0, i["t_start"] - t0 - 2)
                st.session_state["nav"] = "Video Analysis"
                st.rerun()
