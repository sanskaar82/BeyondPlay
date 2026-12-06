"""Player Analysis: trajectory, positioning, movement statistics and off-ball activity."""

from __future__ import annotations

import numpy as np
import streamlit as st

from app import style
from app.views.dashboard import insight_card
from offball import viz
from offball.analytics.stats import player_name, region_shares, team_name
from offball.config import TacticalThresholds
from offball.loader import SessionBundle


def render(b: SessionBundle) -> None:
    style.hero("Player Analysis", "Select a tracked player to inspect their movement, positioning and off-ball behaviour.")
    if b.is_synthetic:
        style.synthetic_banner()
    eng = b.engine
    if eng is None or eng.player_stats.empty:
        st.info("Not enough tracking data for player-level analysis.")
        return
    sc, stats = eng.scene, eng.player_stats
    unit = sc.unit_label
    labels = {int(r.track_id): f"{player_name(int(r.track_id), int(r.team))} - tracked {r.seen_s:.0f}s ({r.coverage * 100:.0f}% coverage)"
              for r in stats.sort_values("seen_s", ascending=False).itertuples(index=False)}  # fmt: skip
    tid = st.selectbox("Player", list(labels), format_func=labels.get, key="player_sel")
    row = stats[stats["track_id"] == tid].iloc[0]
    j = sc.index_of(tid)
    cal = sc.calibrated
    style.kpi_row([
        (f"{row.distance:.0f} {unit}", "Distance travelled", "calibrated metres" if cal else "view units - NOT metres"),
        (f"{row.avg_speed:.1f} {unit}/s", "Average speed", f"top (95th pct) {row.top_speed:.1f}" + ("" if cal else " - relative")),
        (f"{row.seen_s:.0f} s", "Tracked time", f"{row.coverage * 100:.0f}% of {row.last_t - row.first_t:.0f}s span"),
        (f"{row.time_carrying_s:.1f} s", "Confirmed on the ball", f"{row.in_possession_s:.0f}s in / {row.out_of_possession_s:.0f}s out of possession"),
        (row.runs, "Forward runs", f"{row.overlaps} overlaps, {row.unused_options} unused options"),
    ])  # fmt: skip
    if row.coverage < 0.6:
        style.warning_box(
            "This track has gaps (coverage below 60%): it may be fragmented or partly occluded, so statistics are less reliable."
        )
    st.write("")
    t1, t2, t3, t4 = st.tabs(["Movement", "Positioning", "Off-ball activity", "Observations"])
    with t1:
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.trajectory_figure(b.tracks, tid, sc, unit), width="stretch", config=dict(displayModeBar=False))
        c2.plotly_chart(viz.heatmap_figure(viz.player_points(sc, tid), sc, f"Movement density - Player {tid}"), width="stretch",
                        config=dict(displayModeBar=False))  # fmt: skip
        spd = np.linalg.norm(sc.vel[:, j], axis=1)
        import plotly.graph_objects as go

        f = go.Figure(go.Scatter(x=sc.times, y=spd, mode="lines", line=dict(color="#38bdf8"), connectgaps=False))
        f.update_yaxes(title=f"speed ({unit}/s)" + ("" if cal else " - relative"))
        f.update_xaxes(title="time (s)")
        st.plotly_chart(viz._layout(f, "Speed over time (smoothed)", 260), width="stretch", config=dict(displayModeBar=False))
    with t2:
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.region_figure(region_shares(sc, j), "Time by pitch region (own attacking axis)" if cal else "Time by region of the camera view"),
                        width="stretch", config=dict(displayModeBar=False))  # fmt: skip
        mean_in, mean_out = row.mean_depth_in_poss, row.mean_depth_out_poss
        c2.markdown(
            f"<div class='card'><h4>Positioning profile</h4><div class='muted'>"
            f"Average depth when own team has the ball: <b>{mean_in:.0f}</b> {unit}<br>"
            f"Average depth when out of possession: <b>{mean_out:.0f}</b> {unit}<br>"
            f"Space owned (nearest-player area share): <b>{row.space_owned * 100:.1f}%</b> of the visible plane<br>"
            f"Average distance to the ball: <b>{row.mean_ball_distance:.0f}</b> {unit}<br>"
            f"Depth = distance along the player's own attacking axis. A larger value in possession than out of possession means the "
            f"player pushes up with the team.</div></div>", unsafe_allow_html=True)  # fmt: skip
        pitch = viz.pitch_figure(sc.length, sc.width, sc.calibrated, "Average position vs teammates", 380)
        for team in (0, 1):
            mem = sc.team_members(team)
            mean = np.nanmean(sc.pos[:, mem], axis=0)
            names = [str(sc.ids[m]) for m in mem]
            sel = [sc.ids[m] == tid for m in mem]
            pitch.add_trace(viz.go.Scatter(x=mean[:, 0], y=mean[:, 1], mode="markers+text", text=names, textfont=dict(size=9, color="#0b1220"),
                                           marker=dict(size=[24 if s else 15 for s in sel], color=viz.TEAM_COL[team],
                                                       line=dict(width=[3 if s else 1 for s in sel], color=["#fff" if s else "#0b1220" for s in sel])),
                                           name=team_name(team)))  # fmt: skip
        st.plotly_chart(pitch, width="stretch", config=dict(displayModeBar=False))
    with t3:
        thr = TacticalThresholds()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Passing-option availability", "n/a" if np.isnan(row.option_share) else f"{row.option_share * 100:.0f}%",
                  help="Share of the team's confirmed-possession time in which this player was a viable passing option.")  # fmt: skip
        c2.metric("Time beyond opp. last line", f"{row.beyond_line_s:.0f} s")
        c3.metric("Time crowding a teammate", f"{row.congestion_s:.0f} s")
        c4.metric("Unused open options", int(row.unused_options))
        if row.option_steps >= 5:
            st.plotly_chart(viz.option_timeline_figure(sc, eng.option_scores, tid, thr.option_min_score), width="stretch",
                            config=dict(displayModeBar=False))  # fmt: skip
        else:
            st.caption("Too little confirmed possession context to compute option availability for this player.")
        mine = [
            e
            for e in eng.episodes
            if tid in e["players"][:1] and e["kind"] in ("run", "overlap", "beyond_line", "option_unused", "option_used")
        ]
        if mine:
            import pandas as pd

            df = pd.DataFrame([dict(time=f"{e['t_start']:.1f}s", type=e["kind"], quality=round(e["quality"], 2), **{k: v for k, v in e["metrics"].items() if not isinstance(v, (list, dict))})
                               for e in sorted(mine, key=lambda e: e["t_start"])])  # fmt: skip
            st.dataframe(df, width="stretch", hide_index=True)
    with t4:
        mine_ins = [i for i in b.insights if tid in i["players"]]
        weak = [i for i in mine_ins if i["category"] in ("weakness", "opportunity")]
        st.markdown("##### Potential positioning weaknesses / missed opportunities")
        if not weak:
            st.caption(
                "None detected with sufficient confidence. This does not prove the player positioned well - only that the evidence did not support a conclusion."
            )
        for i in weak:
            insight_card(i)
        st.markdown("##### Other observations")
        for i in [i for i in mine_ins if i not in weak]:
            insight_card(i)
        if not mine_ins:
            st.caption("No insights involve this player.")
