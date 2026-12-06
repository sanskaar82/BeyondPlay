"""Self-contained HTML (and JSON) match report."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from . import config, db, viz
from .analytics.insights import fmt_t
from .analytics.stats import player_name, team_name
from .loader import SessionBundle

STANDARD_LIMITATIONS = [
    "Detection uses a COCO-pretrained YOLO model; small, blurred or occluded players and especially the ball are missed regularly.",
    "Possession is an estimate from ball-player proximity, ball motion and temporal consistency; it is never ground truth. "
    "Only 'confirmed' possession feeds the off-ball analysis.",
    "Team assignment is unsupervised jersey-colour clustering; goalkeepers, referees and similar kits can be mis-assigned. "
    "The deepest tracked player of a team is assumed to be the goalkeeper when defensive lines are computed.",
    "Positions come from player foot points in a single camera view. Without pitch calibration all distances/speeds are in "
    "view units, not metres; with a panning camera, motion is compensated only approximately (translation/zoom).",
    "Players outside the camera view cannot be analysed, so off-screen runs, passing options and defenders are invisible to the engine.",
    "Insights describe geometry, not intent. They are labelled potential opportunities/observations: a stationary or deeper "
    "player may be following a tactical instruction. Offside cannot be judged.",
    "Track IDs can switch or fragment; tracklet stitching repairs only short, spatially consistent gaps.",
]


def _fig_html(fig: go.Figure) -> str:
    fig.update_layout(paper_bgcolor="#111a2e", plot_bgcolor="#111a2e")
    return fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displaylogo=False))


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


CSS = """
body{background:#0b1220;color:#e2e8f0;font-family:Inter,Segoe UI,Arial,sans-serif;margin:0;line-height:1.5}
main{max-width:1080px;margin:0 auto;padding:32px 24px}
h1{font-size:30px;margin:0 0 4px} h2{margin-top:40px;border-bottom:1px solid #243049;padding-bottom:6px;font-size:20px}
.sub{color:#94a3b8}.card{background:#111a2e;border:1px solid #243049;border-radius:10px;padding:14px 16px;margin:10px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi b{display:block;font-size:24px}.kpi span{color:#94a3b8;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid #243049;padding:6px 8px;text-align:left;vertical-align:top}
th{color:#94a3b8;font-weight:600}.banner{background:#7c2d12;border:1px solid #fb923c;padding:10px 14px;border-radius:8px;margin:12px 0}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;font-size:11px;background:#1e293b;color:#cbd5e1;margin-right:6px}
.opportunity{color:#fbbf24}.weakness{color:#f87171}.positive{color:#34d399}.observation{color:#a5b4fc}
.ins{border-left:3px solid #334155;padding-left:12px;margin:14px 0}
@media print{body{background:#fff;color:#000}.card{border-color:#ccc;background:#fff}}
"""


def build_report_html(b: SessionBundle, *, embed_plotly: bool = True) -> str:
    s = b.summary
    unit = b.unit
    title = f"BeyondPlay match report - {b.video.get('original_name', 'session')}"
    parts: list[str] = []
    if b.is_synthetic:
        parts.append(
            '<div class="banner"><b>SYNTHETIC DEMONSTRATION DATA.</b> This report was generated from a rule-based '
            "simulation to demonstrate the application. It is not an analysis of a real match.</div>"
        )
    vid = s.get("video", {})
    dist = s.get("possession", {})
    parts.append(
        f"<h1>{html.escape(title)}</h1><div class='sub'>Generated {time.strftime('%Y-%m-%d %H:%M')} - session #{b.session['id']}"
        f" - detector: {html.escape(str(s.get('model', {}).get('weights', s.get('model', {}).get('detector', 'n/a'))))}</div>"
    )
    parts.append("<h2>1. Match overview</h2><div class='kpis'>")
    kp = [
        ("Video duration", f"{vid.get('duration_s', 0):.0f} s"), ("Analysed", f"{s.get('analysed_seconds', 0):.0f} s"),
        ("Frames analysed", s.get("frames_analysed", "n/a")), ("Tracked players (final IDs)", s.get("final_track_ids", "n/a")),
        ("Players per frame (median)", f"{s.get('median_players_per_frame', 0):.0f}"), ("Ball visibility", f"{s.get('ball_visibility', 0) * 100:.0f}%"),
        ("Possession changes", s.get("possession_changes", 0)), ("Insights", len(b.insights)),
    ]  # fmt: skip
    parts += [f"<div class='card kpi'><b>{v}</b><span>{html.escape(k)}</span></div>" for k, v in kp]
    parts.append("</div>")
    parts.append(
        f"<p class='sub'>Coordinates: {'calibrated pitch metres' if s.get('calibrated') else 'view units (uncalibrated - not metres)'}. "
        f"Raw tracker IDs: {s.get('raw_track_ids', 'n/a')} merged into {s.get('final_track_ids', 'n/a')} by tracklet stitching/filtering.</p>"
    )
    if dist:
        parts.append("<h2>Estimated possession</h2>" + _fig_html(viz.possession_bar(dist)))
        parts.append("<p class='sub'>'Uncertain' possession is shown separately and is not counted as confirmed.</p>")

    parts.append("<h2>2. Player movement summaries</h2>")
    if b.engine is not None and not b.engine.player_stats.empty:
        st = b.engine.player_stats
        cal = bool(s.get("calibrated"))
        rows = []
        for r in st.itertuples(index=False):
            rows.append([
                player_name(int(r.track_id), int(r.team)), f"{r.seen_s:.0f}s ({r.coverage * 100:.0f}%)",
                f"{r.distance:.0f} {unit}", f"{r.avg_speed:.1f} {unit}/s" if cal else f"{r.avg_speed:.1f} {unit}/s (relative)",
                f"{r.time_carrying_s:.1f}s", f"{r.runs}", f"{r.beyond_line_s:.0f}s",
                "n/a" if np.isnan(r.option_share) else f"{r.option_share * 100:.0f}%",
            ])  # fmt: skip
        parts.append(
            _table(
                [
                    "Player",
                    "Tracked time (coverage)",
                    "Distance",
                    "Avg speed",
                    "With ball",
                    "Forward runs",
                    "Beyond opp. line",
                    "Option availability",
                ],
                rows,
            )
        )
        if not cal:
            parts.append(
                "<p class='sub'>Uncalibrated: distances and speeds are relative view units; do not read them as metres or km/h.</p>"
            )
    else:
        parts.append("<p>No player statistics available.</p>")

    parts.append("<h2>3. Off-ball movement observations</h2>")
    shown = [i for i in b.insights if i.get("scope") == "pattern"][:12] + [i for i in b.insights if i.get("scope") == "episode"][:18]
    if not shown:
        parts.append(
            "<p>No insight reached the confidence threshold. This is a legitimate outcome: nothing is invented when the "
            "video does not support a conclusion.</p>"
        )
    for i in shown:
        who = ", ".join(player_name(int(p)) for p in i["players"]) or team_name(i.get("team", -1))
        parts.append(
            f"<div class='ins'><span class='tag {i['category']}'>{html.escape(i.get('label') or i['category'])}</span>"
            f"<span class='tag'>{i['scope']}</span><span class='tag'>confidence {i['confidence']:.2f}</span>"
            f"<span class='tag'>{fmt_t(i['t_start'])}-{fmt_t(i['t_end'])}</span><div><b>{html.escape(who)}</b></div>"
            f"<div>{html.escape(i['observation'])}</div><div class='sub'>Why it may matter: {html.escape(i.get('why') or '')}</div></div>"
        )

    parts.append("<h2>4. Tactical visualisations</h2>")
    if b.engine is not None:
        sc = b.engine.scene
        for team in (0, 1):
            if (sc.teams == team).any():
                parts.append(
                    _fig_html(
                        viz.heatmap_figure(
                            viz.team_points(sc, team), sc, f"Movement density - {team_name(team)}", "Blues" if team == 0 else "Reds"
                        )
                    )
                )
        parts.append(_fig_html(viz.run_vectors_figure(sc, b.engine.episodes)))
        pts = viz.crowding_points(sc, 5.0 * sc.m2u)
        parts.append(
            _fig_html(viz.heatmap_figure(pts, sc, "Spatial congestion (midpoints of players closer than ~5 m-equivalent)", "Magma"))
        )
    parts.append(
        _fig_html(
            viz.events_timeline(
                b.poss, [i for i in b.insights], b.events, float(vid.get("duration_s", 0) or b.poss["t"].max() if not b.poss.empty else 1)
            )
        )
    )

    parts.append("<h2>5. Important timestamps</h2>")
    ts_rows = [
        [
            fmt_t(e["t"]),
            "Possession change",
            f"{team_name(e['detail'].get('from_team', -1))} to {team_name(e['detail'].get('to_team', -1))}",
        ]
        for e in b.events[:25]
    ]
    ts_rows += [[fmt_t(i["t_start"]), i.get("label", ""), i["observation"][:140]] for i in b.insights if i.get("scope") == "episode"][:25]
    ts_rows.sort(key=lambda r: r[0])
    parts.append(_table(["Time", "Type", "Detail"], ts_rows) if ts_rows else "<p>No events recorded.</p>")

    parts.append("<h2>6. Analysis limitations</h2><ul>")
    for w in s.get("warnings", []):
        parts.append(f"<li><b>This run:</b> {html.escape(str(w))}</li>")
    parts += [f"<li>{html.escape(x)}</li>" for x in STANDARD_LIMITATIONS]
    parts.append("</ul>")
    if embed_plotly:
        from plotly.offline import get_plotlyjs

        script = f"<script>{get_plotlyjs()}</script>"
    else:
        script = "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style>{script}</head><body><main>{''.join(parts)}</main></body></html>"


def generate_report(session_id: int, db_path: Path | None = None) -> dict[str, Path]:
    """Write HTML + JSON reports under data/outputs and register them in the database."""
    from .loader import load_bundle

    b = load_bundle(session_id, db_path)
    if b is None:
        raise ValueError(f"Unknown session {session_id}")
    if b.session["status"] != "completed":
        raise ValueError("The session has not completed; no report can be generated.")
    out_dir = (Path(db_path).parent if db_path else config.OUTPUT_DIR) / f"session_{session_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    html_path = out_dir / f"report_{stamp}.html"
    html_path.write_text(build_report_html(b), encoding="utf-8")
    payload = dict(
        session_id=session_id, synthetic=b.is_synthetic, video=b.video.get("original_name"), summary=b.summary,
        insights=b.insights, events=b.events,
    )  # fmt: skip
    json_path = out_dir / f"report_{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    db.add_report(session_id, html_path, "html", db_path)
    db.add_report(session_id, json_path, "json", db_path)
    return {"html": html_path, "json": json_path}
