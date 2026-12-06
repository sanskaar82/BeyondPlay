"""Shared helpers for the Streamlit views: process control, cached loading, sidebar state."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from offball import config, db  # noqa: E402
from offball.config import AnalysisConfig  # noqa: E402
from offball.loader import SessionBundle, load_bundle  # noqa: E402


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(int(pid)) and psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def reconcile_sessions() -> None:
    """Mark sessions whose worker process disappeared as failed so they can be retried."""
    for s in db.list_sessions():
        if s["status"] == "running" and not pid_alive(s.get("pid")):
            started = s.get("started_at") or 0
            if time.time() - started > 5:  # grace period for process start-up
                db.update_session(
                    s["id"], status="failed", error="Worker process ended unexpectedly (interrupted).", message="Interrupted", pid=None
                )


def start_worker(session_id: int) -> int:
    """Run the analysis in a detached subprocess so UI reruns/navigation never interrupt it."""
    out_dir = config.OUTPUT_DIR / f"session_{session_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "run.log", "ab")  # noqa: SIM115 - handed to the child process
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, "-m", "offball.cli", "analyze", "--session", str(session_id)],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags,
    )  # fmt: skip
    db.update_session(session_id, status="running", pid=proc.pid, message="Starting worker", progress=0.0,
                      started_at=time.time(), error=None)  # fmt: skip
    return proc.pid


def cancel_worker(session_id: int) -> None:
    s = db.get_session(session_id)
    if not s:
        return
    db.update_session(session_id, status="cancelled", message="Cancelled by user")
    if s.get("pid") and pid_alive(s["pid"]):
        try:
            import psutil

            p = psutil.Process(int(s["pid"]))
            for c in p.children(recursive=True):
                c.kill()
            p.kill()
        except Exception:
            pass
    db.update_session(session_id, pid=None)


@st.cache_resource(show_spinner="Loading analysis...", max_entries=6)
def _cached_bundle(session_id: int, finished_at: float | None, status: str) -> SessionBundle | None:
    return load_bundle(session_id)


def get_bundle(session_id: int) -> SessionBundle | None:
    s = db.get_session(session_id)
    if s is None:
        return None
    return _cached_bundle(session_id, s.get("finished_at"), s["status"])


def session_label(s: dict[str, Any]) -> str:
    tag = " [SYNTHETIC]" if s.get("is_synthetic") else ""
    return f"#{s['id']} - {s['original_name']}{tag} - {s['status']}"


def default_config() -> AnalysisConfig:
    return AnalysisConfig()
