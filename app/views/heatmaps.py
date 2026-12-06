"""Tactical Heatmaps: positioning, density, attacking patterns, defensive shape, congestion."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app import style
from offball import viz
from offball.analytics.spatial import defensive_line_depth, voronoi_control
from offball.analytics.stats import team_name
from offball.loader import SessionBundle

CFG = dict(displayModeBar=False)


def render(b: SessionBundle) -> None:
    style.hero("Tactical Heatmaps", "Where players were, how they moved when attacking, how they defended, and where space was crowded.")
    if b.is_synthetic:
        style.synthetic_banner()
    if b.engine is None:
        st.info("Not enough tracking data for heatmaps.")
        return
    eng, sc = b.engine, b.engine.scene
    if not sc.calibrated:
        st.caption(
            "Uncalibrated session: maps show the camera view of the reference frame in view units. With a panning camera the "
            "map follows the compensated reference frame, so areas outside the first frame appear beyond the box."
        )
    tabs = st.tabs(["Player positioning", "Movement density", "Attacking patterns", "Defensive positioning", "Spatial congestion"])
    with tabs[0]:
        team = st.radio("Team", [0, 1], format_func=team_name, horizontal=True, key="hm_team")
        mem = sc.team_members(team)
        mean = np.nanmean(sc.pos[:, mem], axis=0)
        fig = viz.pitch_figure(sc.length, sc.width, sc.calibrated, f"Average positions - {team_name(team)}")
        for k, m in enumerate(mem):
            pts = sc.pos[:, m][np.isfinite(sc.pos[:, m]).all(axis=1)]
            if len(pts) < 3:
                continue
            fig.add_trace(go.Scatter(x=pts[::3, 0], y=pts[::3, 1], mode="markers", marker=dict(size=3, color=viz.TEAM_COL[team], opacity=0.15),
                                     showlegend=False, hoverinfo="skip"))  # fmt: skip
            fig.add_trace(go.Scatter(x=[mean[k, 0]], y=[mean[k, 1]], mode="markers+text", text=[str(sc.ids[m])], textfont=dict(size=9, color="#0b1220"),
                                     marker=dict(size=19, color=viz.TEAM_COL[team], line=dict(width=1, color="#0b1220")), showlegend=False,
                                     hovertemplate=f"Player {sc.ids[m]}<br>avg x=%{{x:.1f}} y=%{{y:.1f}}<extra></extra>"))  # fmt: skip
        st.plotly_chart(fig, width="stretch", config=CFG)
        st.caption("Large dots: average position of each tracked player; faint dots: sampled positions.")
    with tabs[1]:
        c1, c2 = st.columns(2)
        for team, col in ((0, c1), (1, c2)):
            if (sc.teams == team).any():
                col.plotly_chart(viz.heatmap_figure(viz.team_points(sc, team), sc, f"Movement density - {team_name(team)}", "Blues" if team == 0 else "Reds"),
                                 width="stretch", config=CFG)  # fmt: skip
    with tabs[2]:
        team = st.radio("Attacking team", [0, 1], format_func=team_name, horizontal=True, key="hm_att")
        st.plotly_chart(viz.run_vectors_figure(sc, eng.episodes, team), width="stretch", config=CFG)
        mask = sc.state_team == team
        pts = viz.team_points(sc, team, mask)
        if mask.any():
            st.plotly_chart(viz.heatmap_figure(pts, sc, f"Where {team_name(team)} players were while their team had confirmed possession", "YlGn"),
                            width="stretch", config=CFG)  # fmt: skip
        else:
            st.caption("No confirmed possession for this team.")
    with tabs[3]:
        team = st.radio("Defending team", [0, 1], format_func=team_name, horizontal=True, key="hm_def")
        mask = sc.state_team == 1 - team
        if mask.any():
            st.plotly_chart(viz.heatmap_figure(viz.team_points(sc, team, mask), sc, f"{team_name(team)} positioning while the opponent has the ball", "PuBu"),
                            width="stretch", config=CFG)  # fmt: skip
            idx = np.where(mask)[0]
            line = np.array([defensive_line_depth(sc, i, team) for i in idx])
            f = go.Figure(go.Scatter(x=sc.times[idx], y=line / 1.0, mode="markers", marker=dict(size=4, color=viz.TEAM_COL[team])))
            f.update_yaxes(title=f"last-line depth ({sc.unit_label})", range=[0, sc.length])
            f.update_xaxes(title="time (s)")
            st.plotly_chart(viz._layout(f, f"{team_name(team)} last defensive line while defending (depth in the attackers' frame)", 260),
                            width="stretch", config=CFG)  # fmt: skip
        else:
            st.caption("The opposing team never had confirmed possession, so defensive phases cannot be isolated.")
    with tabs[4]:
        radius = 5.0 * sc.m2u
        pts = viz.crowding_points(sc, radius)
        st.plotly_chart(viz.heatmap_figure(pts, sc, "Spatial congestion - midpoints of players within ~5 m-equivalent of each other", "Magma"),
                        width="stretch", config=CFG)  # fmt: skip
        st.markdown("##### Space control snapshot (nearest-player areas)")
        t = st.slider("Time (s)", float(sc.times[0]), float(sc.times[-1]), float(sc.times[len(sc.times) // 2]), float(sc.dt), key="hm_vor")
        i = int(np.argmin(np.abs(sc.times - t)))
        area, share = voronoi_control(sc.pos[i], sc.teams, sc.length, sc.width, cell=1.5 if sc.calibrated else 1.0)
        xs = np.arange(0.75, sc.length, 1.5)
        ys = np.arange(0.75, sc.width, 1.5)
        gx, gy = np.meshgrid(xs, ys)
        ok = np.where(np.isfinite(sc.pos[i]).all(axis=1))[0]
        if len(ok) >= 2:
            from scipy.spatial import cKDTree

            _, nn = cKDTree(sc.pos[i][ok]).query(np.stack([gx.ravel(), gy.ravel()], 1))
            owner = np.where(sc.teams[ok][nn] == 0, 0.0, 1.0).reshape(gx.shape)
            fig = viz.pitch_figure(
                sc.length,
                sc.width,
                sc.calibrated,
                f"Space control at {t:.1f}s - Team A {share.get(0, 0) * 100:.0f}% / Team B {share.get(1, 0) * 100:.0f}%",
            )
            fig.add_trace(
                go.Heatmap(
                    x=xs,
                    y=ys,
                    z=owner,
                    colorscale=[[0, "rgba(56,189,248,0.45)"], [1, "rgba(251,113,133,0.45)"]],
                    showscale=False,
                    hoverinfo="skip",
                )
            )
            for team in (0, 1):
                m = [k for k in range(len(sc.ids)) if sc.teams[k] == team and np.isfinite(sc.pos[i, k]).all()]
                fig.add_trace(go.Scatter(x=sc.pos[i, m, 0], y=sc.pos[i, m, 1], mode="markers+text", text=[str(sc.ids[k]) for k in m],
                                         textfont=dict(size=9, color="#0b1220"), marker=dict(size=17, color=viz.TEAM_COL[team], line=dict(width=1, color="#0b1220")),
                                         name=team_name(team)))  # fmt: skip
            st.plotly_chart(fig, width="stretch", config=CFG)
            st.caption(
                "Nearest-player (Voronoi) control ignores velocity and reaction time; it is a simple approximation of pitch control."
            )
