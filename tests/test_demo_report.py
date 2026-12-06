import json
from pathlib import Path

import pytest

from offball import db, demo, report, viz
from offball.loader import load_bundle


@pytest.fixture(scope="module")
def demo_env(tmp_path_factory):
    p = tmp_path_factory.mktemp("demo") / "demo.sqlite3"
    sid = demo.create_demo_session(db_path=p, duration_s=45.0)
    return p, sid


def test_simulator_is_deterministic_and_plausible():
    a = demo.simulate_match(seed=3, duration_s=10)
    b = demo.simulate_match(seed=3, duration_s=10)
    assert a["tracks"].equals(b["tracks"])
    t = a["tracks"]
    assert t["ref_x"].between(0, 840).all() and t["ref_y"].between(0, 544).all()
    assert a["tracks"].groupby("frame_idx").size().median() >= 18


def test_demo_session_is_flagged_synthetic_everywhere(demo_env):
    p, sid = demo_env
    s = db.get_session(sid, p)
    assert s["is_synthetic"] == 1 and s["status"] == "completed"
    assert db.get_video(s["video_id"], p)["is_synthetic"] == 1
    summary = json.loads(s["summary_json"])
    assert summary["is_synthetic"] and "SYNTHETIC" in summary["synthetic_notice"]
    assert summary["model"] == {"detector": "none (synthetic)"}
    assert Path(s["annotated_path"]).exists()


def test_demo_produces_real_analytics_outputs(demo_env):
    p, sid = demo_env
    b = load_bundle(sid, p)
    assert b.engine is not None and b.insights
    assert (b.poss["status"] == "confirmed").any()
    kinds = {i["kind"] for i in b.insights}
    assert len(kinds) >= 2, kinds


def test_report_generation_html_json(demo_env):
    p, sid = demo_env
    paths = report.generate_report(sid, p)
    html = paths["html"].read_text(encoding="utf-8")
    for section in (
        "Match overview",
        "Player movement summaries",
        "Off-ball movement observations",
        "Tactical visualisations",
        "Important timestamps",
        "Analysis limitations",
    ):
        assert section in html
    assert "SYNTHETIC DEMONSTRATION DATA" in html
    assert "Offside cannot be judged" in html or "Offside" in html
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["synthetic"] is True and data["insights"]
    assert len(db.list_reports(sid, p)) == 2


def test_report_refuses_incomplete_session(db_path):
    vid = db.add_video(dict(path="x.mp4", original_name="x", fps=25, frame_count=10, width=1, height=1, duration_s=1), path=db_path)
    from offball.config import AnalysisConfig

    sid = db.create_session(vid, AnalysisConfig(), path=db_path)
    with pytest.raises(ValueError, match="not completed"):
        report.generate_report(sid, db_path)
    with pytest.raises(ValueError):
        report.generate_report(9999, db_path)


def test_figures_render(demo_env):
    p, sid = demo_env
    b = load_bundle(sid, p)
    sc = b.engine.scene
    figs = [
        viz.heatmap_figure(viz.team_points(sc, 0), sc, "t"),
        viz.run_vectors_figure(sc, b.engine.episodes),
        viz.trajectory_figure(b.tracks, sc.ids[0], sc, sc.unit_label),
        viz.events_timeline(b.poss, b.insights, b.events, 45),
        viz.possession_bar(b.summary["possession"]),
        viz.evidence_figure(sc, b.insights[0], b.tracks, b.ball),
        viz.option_timeline_figure(sc, b.engine.option_scores, sc.ids[0], 0.55),
    ]
    for f in figs:
        assert len(f.to_json()) > 100
