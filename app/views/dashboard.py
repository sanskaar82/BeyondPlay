"""Dashboard: headline numbers, possession, important observations, status."""

from __future__ import annotations

import streamlit as st

from app import style
from offball import viz
from offball.analytics.insights import fmt_t
from offball.analytics.stats import player_name, team_name
from offball.loader import SessionBundle


def insight_card(i: dict, show_conf: bool = True) -> None:
    who = ", ".join(player_name(int(p)) for p in i["players"]) or team_name(i.get("team", -1))
    st.markdown(
        f"<div class='card'>{style.badge(i.get('label') or i['category'], i['category'])}"
        f"{style.badge(i['scope'])}{style.badge(f'{fmt_t(i['t_start'])} - {fmt_t(i['t_end'])}')}"
        f"<h4 style='margin-top:8px'>{who}</h4><div>{i['observation']}</div>"
        + (f"<div class='muted' style='margin-top:6px'>confidence {i['confidence']:.2f}</div>{style.confidence_bar(i['confidence'])}" if show_conf else "")
        + "</div>", unsafe_allow_html=True,
    )  # fmt: skip


def render(b: SessionBundle) -> None:
    s = b.summary
    style.hero("Dashboard", f"{b.video.get('original_name', '')} - overview of the computer-vision and tactical analysis.")
    if b.is_synthetic:
        style.synthetic_banner()
    vid = s.get("video", {})
    kpis = [
        (s.get("final_track_ids", "-"), "Tracked players", f"median {s.get('median_players_per_frame', 0):.0f} visible per frame; {s.get('raw_track_ids', '-')} raw tracker IDs"),
        (f"{vid.get('duration_s', 0):.0f} s", "Video duration", f"{s.get('analysed_seconds', 0):.0f} s analysed"),
        (s.get("frames_analysed", "-"), "Frames analysed", f"every {s.get('frame_stride', '-')} frame(s)"),
        (f"{s.get('ball_visibility', 0) * 100:.0f}%", "Ball visibility", f"{s.get('ball_frames_detected', 0)} detected, {s.get('ball_frames_interpolated', 0)} interpolated"),
        (len(b.insights), "Tactical insights", f"{s.get('possession_changes', 0)} possession changes"),
        (b.session["status"].title(), "Analysis status", f"{b.session.get('message', '')}"),
    ]  # fmt: skip
    style.kpi_row(kpis)
    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("##### Estimated possession distribution")
        dist = s.get("possession", {})
        if dist:
            st.plotly_chart(viz.possession_bar(dist), width="stretch", config=dict(displayModeBar=False))
            conf = dist.get("team_a_confirmed", 0) + dist.get("team_b_confirmed", 0)
            st.caption(
                f"Possession is an estimate. Only {conf * 100:.0f}% of analysed time is *confirmed*; lighter bars are uncertain "
                "assignments and are not counted as confirmed."
            )
        else:
            st.info("No possession estimate (ball never reliably detected).")
    with c2:
        st.markdown("##### Analysis status & data quality")
        st.markdown(
            f"**Units:** {b.unit}  \n**Model:** {s.get('model', {}).get('weights', s.get('model', {}).get('detector', 'n/a'))}"
            f" on {s.get('model', {}).get('device', 'n/a')}  \n**Processing time:** {s.get('wall_seconds', 0):.0f} s"
        )
        for w in s.get("warnings", []):
            style.warning_box(w)
    st.markdown("##### Important tactical observations")
    if not b.insights:
        st.info("No observation reached the confidence threshold. Nothing is invented when the footage does not support a conclusion.")
    for i in b.insights[:5]:
        insight_card(i)
    st.markdown("##### Timeline")
    dur = float(vid.get("duration_s") or (b.poss["t"].max() if not b.poss.empty else 1.0))
    st.plotly_chart(viz.events_timeline(b.poss, b.insights, b.events, dur), width="stretch", config=dict(displayModeBar=False))
