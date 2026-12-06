"""Match Report: generate, preview and download."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from app import style
from offball import db, report
from offball.loader import SessionBundle


def render(b: SessionBundle) -> None:
    style.hero(
        "Match Report",
        "A self-contained report: overview, player summaries, off-ball observations, visualisations, key timestamps and limitations.",
    )
    if b.is_synthetic:
        style.synthetic_banner()
    sid = b.session["id"]
    if st.button("Generate new report", type="primary", key="gen_report"):
        with st.spinner("Building report..."):
            paths = report.generate_report(sid)
        st.session_state["last_report"] = {k: str(v) for k, v in paths.items()}
        st.success("Report generated.")
    existing = db.list_reports(sid)
    latest = st.session_state.get("last_report")
    if latest is None and existing:
        by_fmt = {r["fmt"]: r["path"] for r in existing}
        latest = {k: by_fmt[k] for k in ("html", "json") if k in by_fmt}
    if not latest:
        st.info("No report yet - generate one above.")
        return
    c1, c2 = st.columns(2)
    for col, fmt, mime in ((c1, "html", "text/html"), (c2, "json", "application/json")):
        p = Path(latest.get(fmt, ""))
        if p.exists():
            col.download_button(f"Download {fmt.upper()} report", p.read_bytes(), file_name=p.name, mime=mime, key=f"dl_{fmt}")
    p = Path(latest.get("html", ""))
    if p.exists():
        st.markdown("##### Preview")
        components.html(p.read_text(encoding="utf-8"), height=900, scrolling=True)
        st.caption("Tip: open the HTML in a browser and use *Print > Save as PDF* for a PDF copy.")
