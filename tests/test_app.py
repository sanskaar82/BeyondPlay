"""Streamlit application tests (headless, via streamlit.testing.AppTest)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from offball import db
from offball.demo import create_demo_session

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
PAGES = ["Upload & Run", "Dashboard", "Video Analysis", "Player Analysis", "Tactical Heatmaps", "Off-Ball Insights", "Match Report"]


@pytest.fixture(scope="module")
def demo_session():
    db.init_db()
    return create_demo_session(duration_s=40.0)


def _run(page: str, sid: int | None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["nav"] = page
    if sid:
        at.session_state["active_session"] = sid
    at.run()
    return at


def test_app_launches_empty_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_for_demo_session(page, demo_session):
    at = _run(page, demo_session)
    assert not at.exception, f"{page}: {[e.value for e in at.exception]}"


def test_dashboard_shows_synthetic_banner(demo_session):
    at = _run("Dashboard", demo_session)
    html = " ".join(m.value for m in at.markdown)
    assert "SYNTHETIC DEMONSTRATION DATA" in html
    assert "Tracked players" in html and "Analysis status" in html


def test_player_page_selection(demo_session):
    ids = sorted(db.load_tracks(demo_session)["track_id"].unique().tolist())
    for tid in (ids[0], ids[-1]):  # two different players through widget state
        at = AppTest.from_file(APP, default_timeout=90)
        at.session_state["nav"] = "Player Analysis"
        at.session_state["active_session"] = demo_session
        at.session_state["player_sel"] = int(tid)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        text = " ".join(m.value for m in at.markdown)
        assert "Distance travelled" in text and "Tracked time" in text


def test_match_report_generation_via_ui(demo_session):
    at = _run("Match Report", demo_session)
    at.button(key="gen_report").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Report generated" in s.value for s in at.success)


def test_setup_page_never_offers_synthetic_video_for_real_analysis(demo_session):
    at = _run("Upload & Run", None)
    assert not at.exception, [e.value for e in at.exception]
    assert not [w for w in at.selectbox if w.key == "setup_video"]
    assert any("No videos yet" in i.value for i in at.info)
