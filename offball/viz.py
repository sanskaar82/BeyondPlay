"""Plotly figures used by the dashboard and the match report."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .analytics.frames import Scene
from .analytics.offball import Episode

TEAM_COL = {0: "#38bdf8", 1: "#fb7185", -1: "#94a3b8"}
TEAM_NAME = {0: "Team A", 1: "Team B", -1: "Unassigned"}
BALL_COL = "#fbbf24"
PITCH_BG = "#0f2a1d"
LINE_COL = "rgba(226,232,240,0.55)"
FONT = dict(family="Inter, Segoe UI, sans-serif", color="#e2e8f0")


def _layout(fig: go.Figure, title: str | None = None, height: int = 460) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=15)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=FONT,
        margin=dict(l=10, r=10, t=44 if title else 10, b=10), height=height,
        legend=dict(orientation="h", y=-0.04, x=0), hoverlabel=dict(bgcolor="#0b1220"),
    )  # fmt: skip
    return fig


def pitch_figure(length: float, width: float, calibrated: bool, title: str | None = None, height: int = 460) -> go.Figure:
    """Empty pitch. Uncalibrated plots show the camera-view rectangle instead of pitch markings."""
    fig = go.Figure()
    shapes: list[dict[str, Any]] = [
        dict(type="rect", x0=0, y0=0, x1=length, y1=width, line=dict(color=LINE_COL, width=2), fillcolor=PITCH_BG, layer="below")
    ]
    if calibrated:
        line = dict(color=LINE_COL, width=1.5)
        shapes += [
            dict(type="line", x0=length / 2, y0=0, x1=length / 2, y1=width, line=line),
            dict(type="circle", x0=length / 2 - 9.15, y0=width / 2 - 9.15, x1=length / 2 + 9.15, y1=width / 2 + 9.15, line=line),
            dict(type="rect", x0=0, y0=width / 2 - 20.16, x1=16.5, y1=width / 2 + 20.16, line=line),
            dict(type="rect", x0=length - 16.5, y0=width / 2 - 20.16, x1=length, y1=width / 2 + 20.16, line=line),
            dict(type="rect", x0=0, y0=width / 2 - 9.16, x1=5.5, y1=width / 2 + 9.16, line=line),
            dict(type="rect", x0=length - 5.5, y0=width / 2 - 9.16, x1=length, y1=width / 2 + 9.16, line=line),
        ]
    pad = 2
    fig.update_xaxes(range=[-pad, length + pad], visible=False, constrain="domain")
    fig.update_yaxes(range=[width + pad, -pad], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(shapes=shapes)
    if not calibrated:
        fig.add_annotation(
            x=length / 2, y=width + 1.5, text="Camera view of the reference frame (view units, not metres)",
            showarrow=False, font=dict(size=10, color="#94a3b8"), yanchor="top",
        )  # fmt: skip
    return _layout(fig, title, height)


def _pf(scene: Scene, title: str | None = None, height: int = 460) -> go.Figure:
    return pitch_figure(scene.length, scene.width, scene.calibrated, title, height)


def snapshot_figure(
    tracks: pd.DataFrame, ball: pd.DataFrame, frame_idx: int, length: float, width: float, calibrated: bool,
    highlight: list[int] | None = None, carrier: int | None = None, title: str | None = None,
) -> go.Figure:  # fmt: skip
    """Positions of all players (and the ball) at one analysed frame."""
    highlight = highlight or []
    fig = pitch_figure(length, width, calibrated, title, height=380)
    g = tracks[tracks["frame_idx"] == frame_idx]
    for team in (0, 1, -1):
        gt = g[g["team"].fillna(-1) == team]
        if gt.empty:
            continue
        hl = gt["track_id"].isin(highlight)
        fig.add_trace(go.Scatter(
            x=gt["ax"], y=gt["ay"], mode="markers+text", text=gt["track_id"].astype(str), textposition="middle center",
            textfont=dict(size=9, color="#0b1220"), name=TEAM_NAME[team],
            marker=dict(size=np.where(hl, 24, 17), color=TEAM_COL[team], line=dict(width=np.where(hl, 3, 1), color=np.where(hl, "#ffffff", "#0b1220"))),
            hovertemplate="Player %{text}<extra>" + TEAM_NAME[team] + "</extra>",
        ))  # fmt: skip
    b = ball[ball["frame_idx"] == frame_idx] if not ball.empty else ball
    if not b.empty and pd.notna(b["ax"].iloc[0]):
        fig.add_trace(go.Scatter(x=b["ax"], y=b["ay"], mode="markers", name="Ball",
                                 marker=dict(size=10, color=BALL_COL, symbol="circle", line=dict(width=1, color="#0b1220"))))  # fmt: skip
    return fig


def evidence_figure(scene: Scene, insight: dict[str, Any], tracks: pd.DataFrame, ball: pd.DataFrame) -> go.Figure:
    """Pitch snapshot for an insight: players, ball and lines between the involved players."""
    snap = insight.get("evidence", {}).get("snapshot") or {}
    fi = int(snap.get("frame_idx", insight.get("frame_idx") or 0))
    players = [int(p) for p in insight.get("players", [])]
    fig = snapshot_figure(tracks, ball, fi, scene.length, scene.width, scene.calibrated, players, None,
                          f"Evidence at {int(insight['t_start'] // 60):02d}:{insight['t_start'] % 60:04.1f}")  # fmt: skip
    g = tracks[tracks["frame_idx"] == fi].set_index("track_id")
    ev = insight.get("evidence", {}).get("metrics", {})
    link: list[tuple[int, int]] = []
    if ev.get("carrier") is not None and insight["kind"].startswith(("run", "option", "overlap")):
        who = ev.get("receiver") or (players[0] if players else None)
        if who is not None:
            link.append((int(ev["carrier"]), int(who)))
    elif (
        insight["kind"] == "uncovered_advance"
        and len(players) > 1
        or insight["kind"] in ("congestion_pattern", "congestion")
        and len(players) == 2
    ):
        link.append((players[0], players[1]))
    for a, b in link:
        if a in g.index and b in g.index:
            fig.add_trace(go.Scatter(
                x=[g.loc[a, "ax"], g.loc[b, "ax"]], y=[g.loc[a, "ay"], g.loc[b, "ay"]], mode="lines",
                line=dict(color="#fbbf24", width=2, dash="dot"), name="Relationship", hoverinfo="skip",
            ))  # fmt: skip
    return fig


def trajectory_figure(tracks: pd.DataFrame, track_id: int, scene: Scene, unit: str) -> go.Figure:
    g = tracks[tracks["track_id"] == track_id].sort_values("t")
    fig = _pf(scene, f"Movement trajectory - Player {track_id}")
    if g.empty:
        return fig
    fig.add_trace(go.Scatter(
        x=g["ax"], y=g["ay"], mode="lines+markers",
        marker=dict(size=5, color=g["t"], colorscale="Viridis", showscale=True,
                    colorbar=dict(title="time (s)", len=0.6, thickness=10)),
        line=dict(color="rgba(148,163,184,0.45)", width=1.5),
        customdata=g["t"], hovertemplate="t=%{customdata:.1f}s<br>x=%{x:.1f} y=%{y:.1f} " + unit + "<extra></extra>", name="Path",
    ))  # fmt: skip
    fig.add_trace(go.Scatter(x=[g["ax"].iloc[0]], y=[g["ay"].iloc[0]], mode="markers", name="Start",
                             marker=dict(size=13, color="#34d399", symbol="triangle-up", line=dict(width=1, color="#0b1220"))))  # fmt: skip
    fig.add_trace(go.Scatter(x=[g["ax"].iloc[-1]], y=[g["ay"].iloc[-1]], mode="markers", name="End",
                             marker=dict(size=13, color="#f87171", symbol="square", line=dict(width=1, color="#0b1220"))))  # fmt: skip
    return fig


def density_grid(
    points: np.ndarray, length: float, width: float, cell: float = 2.5, sigma: float = 3.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-smoothed 2-D histogram of ``points`` (N, 2) on the plane."""
    xs = np.arange(cell / 2, length, cell)
    ys = np.arange(cell / 2, width, cell)
    pts = points[np.isfinite(points).all(axis=1)] if len(points) else points
    h, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=[np.append(ys - cell / 2, ys[-1] + cell / 2), np.append(xs - cell / 2, xs[-1] + cell / 2)]) if len(pts) else (np.zeros((len(ys), len(xs))), None, None)  # fmt: skip
    from scipy.ndimage import gaussian_filter

    return xs, ys, gaussian_filter(h.astype(float), sigma / cell)


def heatmap_figure(points: np.ndarray, scene: Scene, title: str, colorscale: str = "YlOrRd", cell: float = 2.5) -> go.Figure:
    xs, ys, z = density_grid(points, scene.length, scene.width, cell)
    fig = _pf(scene, title)
    if z.max() > 0:
        z = z / z.max()
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=np.where(z < 0.03, np.nan, z), colorscale=colorscale, opacity=0.8,
                                 zsmooth="best", showscale=True, colorbar=dict(title="relative<br>density", len=0.6, thickness=10),
                                 hovertemplate="density %{z:.2f}<extra></extra>"))  # fmt: skip
    return fig


def team_points(scene: Scene, team: int, step_mask: np.ndarray | None = None) -> np.ndarray:
    mem = scene.team_members(team)
    p = scene.pos[:, mem] if step_mask is None else scene.pos[step_mask][:, mem]
    return p.reshape(-1, 2)


def player_points(scene: Scene, track_id: int) -> np.ndarray:
    return scene.pos[:, scene.index_of(track_id)]


def run_vectors_figure(scene: Scene, episodes: list[Episode], team: int | None = None) -> go.Figure:
    """Attacking movement patterns: arrows for every detected forward run."""
    fig = _pf(scene, "Attacking movement patterns - forward runs" + (f" ({TEAM_NAME[team]})" if team is not None else ""))
    for r in episodes:
        if r["kind"] != "run" or (team is not None and r["team"] != team):
            continue
        j = r["player_idx"][0]
        a, b = scene.pos[r["i0"], j], scene.pos[r["i1"], j]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        col = TEAM_COL[r["team"]]
        m = r["metrics"]
        fig.add_trace(go.Scatter(
            x=[a[0], b[0]], y=[a[1], b[1]], mode="lines+markers",
            marker=dict(size=[4, 9], symbol=["circle", "arrow"], angleref="previous", color=col),
            line=dict(color=col, width=2 if m["ball_received_within_2s"] else 1.2, dash="solid" if m["ball_received_within_2s"] else "dot"),
            hovertemplate=f"Player {r['players'][0]} run at {r['t_start']:.1f}s<br>{m['distance_forward']} fwd; ball received: {m['ball_received_within_2s']}<extra></extra>",
            showlegend=False,
        ))  # fmt: skip
    fig.add_annotation(x=0, y=-1.5, xanchor="left", yanchor="bottom", showarrow=False,
                       text="solid = ball played to runner within 2 s, dotted = not", font=dict(size=10, color="#94a3b8"))  # fmt: skip
    return fig


def crowding_points(scene: Scene, radius: float, step: int = 2) -> np.ndarray:
    """Midpoints of every pair of players closer than ``radius`` (plane units), sampled over time."""
    out = []
    for i in range(0, scene.n_t, step):
        p = scene.pos[i]
        ok = np.where(np.isfinite(p).all(axis=1))[0]
        if len(ok) < 2:
            continue
        q = p[ok]
        d = np.linalg.norm(q[:, None] - q[None], axis=2)
        a, b = np.where(np.triu(d < radius, 1))
        if len(a):
            out.append((q[a] + q[b]) / 2)
    return np.vstack(out) if out else np.zeros((0, 2))


def option_timeline_figure(scene: Scene, opt: np.ndarray, track_id: int, thr: float) -> go.Figure:
    j = scene.index_of(track_id)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=scene.times, y=opt[:, j], mode="lines", name="Passing-option score",
                             line=dict(color="#34d399", width=2), connectgaps=False))  # fmt: skip
    fig.add_hline(y=thr, line=dict(color="#fbbf24", dash="dot"), annotation_text="viable option", annotation_position="top left")
    fig.update_yaxes(range=[0, 1], title="option score")
    fig.update_xaxes(title="time (s)")
    return _layout(fig, "Off-ball passing-option availability (only while own team has a confirmed carrier)", 280)


def region_figure(grid: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=grid.to_numpy() * 100, x=list(grid.columns), y=list(grid.index), colorscale="Teal",
                               text=np.round(grid.to_numpy() * 100, 0).astype(int).astype(str), texttemplate="%{text}%",
                               showscale=False, hovertemplate="%{y} / %{x}: %{z:.1f}%<extra></extra>"))  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, 260)


def possession_bar(dist: dict[str, float]) -> go.Figure:
    labels = ["Team A confirmed", "Team A uncertain", "Team B confirmed", "Team B uncertain", "No estimate"]
    keys = ["team_a_confirmed", "team_a_uncertain", "team_b_confirmed", "team_b_uncertain", "no_estimate"]
    cols = [TEAM_COL[0], "rgba(56,189,248,0.4)", TEAM_COL[1], "rgba(251,113,133,0.4)", "#475569"]
    fig = go.Figure()
    for lab, k, c in zip(labels, keys, cols, strict=True):
        v = dist.get(k, 0.0) * 100
        fig.add_trace(go.Bar(x=[v], y=["Possession"], orientation="h", name=lab, marker_color=c,
                             text=f"{v:.0f}%" if v >= 4 else "", textposition="inside", hovertemplate=f"{lab}: {v:.1f}%<extra></extra>"))  # fmt: skip
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(visible=False)
    return _layout(fig, None, 150)


def events_timeline(poss: pd.DataFrame, insights: list[dict[str, Any]], events: list[dict[str, Any]], duration: float) -> go.Figure:
    """Possession lanes plus insight and possession-change markers over time."""
    fig = go.Figure()
    if not poss.empty:
        for team, y in ((0, 2), (1, 1)):
            g = poss[(poss["team"] == team) & poss["status"].isin(["confirmed", "uncertain"])]
            for status, col in (("confirmed", TEAM_COL[team]), ("uncertain", "rgba(148,163,184,0.5)")):
                gs = g[g["status"] == status]
                fig.add_trace(go.Scatter(x=gs["t"], y=np.full(len(gs), y), mode="markers", name=f"{TEAM_NAME[team]} {status}",
                                         marker=dict(symbol="square", size=6, color=col),
                                         hovertemplate="%{x:.1f}s<extra>" + f"{TEAM_NAME[team]} {status}" + "</extra>"))  # fmt: skip
    colour = {"opportunity": "#fbbf24", "weakness": "#f87171", "positive": "#34d399", "observation": "#a5b4fc"}
    for cat, col in colour.items():
        items = [i for i in insights if i.get("category") == cat and i.get("scope") == "episode"]
        if items:
            fig.add_trace(go.Scatter(
                x=[i["t_start"] for i in items], y=np.full(len(items), 0.0), mode="markers", name=cat.title(),
                marker=dict(symbol="diamond", size=11, color=col, line=dict(width=1, color="#0b1220")),
                text=[i["observation"][:110] + "..." for i in items],
                customdata=[i.get("id", -1) for i in items],
                hovertemplate="%{x:.1f}s<br>%{text}<extra></extra>",
            ))  # fmt: skip
    chg = [e for e in events if e["kind"] == "possession_change"]
    if chg:
        fig.add_trace(go.Scatter(x=[e["t"] for e in chg], y=np.full(len(chg), 3.0), mode="markers", name="Possession change",
                                 marker=dict(symbol="x", size=10, color="#e2e8f0"),
                                 hovertemplate="%{x:.1f}s possession change<extra></extra>"))  # fmt: skip
    fig.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=["Insights", "Team B", "Team A", "Changes"], range=[-0.6, 3.6])
    fig.update_xaxes(title="time (s)", range=[0, duration])
    return _layout(fig, "Timeline of important events", 300)
