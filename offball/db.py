"""SQLite persistence layer.

Only metadata and extracted analysis data are stored; video files stay on disk.
Every public function opens a short-lived connection so the Streamlit UI and the
background analysis subprocess can safely share one database file (WAL mode).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from . import config

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    original_name TEXT NOT NULL,
    sha256 TEXT,
    size_bytes INTEGER,
    fps REAL, frame_count INTEGER, width INTEGER, height INTEGER, duration_s REAL,
    kind TEXT DEFAULT 'match',
    is_synthetic INTEGER DEFAULT 0,
    uploaded_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    started_at REAL, finished_at REAL,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL DEFAULT 0,
    message TEXT DEFAULT '',
    error TEXT,
    pid INTEGER,
    config_json TEXT NOT NULL,
    summary_json TEXT,
    model_info TEXT,
    annotated_path TEXT,
    is_synthetic INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS frame_meta (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL, t REAL NOT NULL,
    m0 REAL, m1 REAL, m2 REAL, m3 REAL, m4 REAL, m5 REAL,
    PRIMARY KEY (session_id, frame_idx)
);
CREATE TABLE IF NOT EXISTS tracks (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL, t REAL NOT NULL, track_id INTEGER NOT NULL,
    team INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL, conf REAL,
    ref_x REAL, ref_y REAL, ax REAL, ay REAL,
    orientation REAL
);
CREATE INDEX IF NOT EXISTS ix_tracks_s_t ON tracks(session_id, track_id);
CREATE INDEX IF NOT EXISTS ix_tracks_s_f ON tracks(session_id, frame_idx);
CREATE TABLE IF NOT EXISTS ball (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL, t REAL NOT NULL,
    px REAL, py REAL, ref_x REAL, ref_y REAL, ax REAL, ay REAL,
    conf REAL, source TEXT
);
CREATE INDEX IF NOT EXISTS ix_ball_s_f ON ball(session_id, frame_idx);
CREATE TABLE IF NOT EXISTS possession (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL, t REAL NOT NULL,
    track_id INTEGER, team INTEGER, confidence REAL, status TEXT
);
CREATE INDEX IF NOT EXISTS ix_poss_s_f ON possession(session_id, frame_idx);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL, frame_idx INTEGER, kind TEXT NOT NULL,
    team INTEGER, track_id INTEGER, detail_json TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_s ON events(session_id, t);
CREATE TABLE IF NOT EXISTS insights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, category TEXT, scope TEXT DEFAULT 'episode',
    players_json TEXT, team INTEGER,
    t_start REAL, t_end REAL, frame_idx INTEGER,
    observation TEXT NOT NULL, evidence_json TEXT,
    confidence REAL, why TEXT, label TEXT
);
CREATE INDEX IF NOT EXISTS ix_insights_s ON insights(session_id, t_start);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_at REAL NOT NULL, path TEXT NOT NULL, fmt TEXT NOT NULL
);
"""


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a connection with foreign keys and WAL enabled; commit on success."""
    db_path = Path(path) if path else config.DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------- videos
def add_video(meta: dict[str, Any], *, path: Path | None = None, is_synthetic: bool = False) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO videos (path, original_name, sha256, size_bytes, fps, frame_count,"
            " width, height, duration_s, kind, is_synthetic, uploaded_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                meta["path"],
                meta["original_name"],
                meta.get("sha256"),
                meta.get("size_bytes"),
                meta.get("fps"),
                meta.get("frame_count"),
                meta.get("width"),
                meta.get("height"),
                meta.get("duration_s"),
                meta.get("kind", "match"),
                int(is_synthetic),
                time.time(),
            ),
        )
        return int(cur.lastrowid or 0)


def get_video(video_id: int, path: Path | None = None) -> dict[str, Any] | None:
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
        return dict(row) if row else None


def find_video_by_hash(sha256: str, path: Path | None = None) -> dict[str, Any] | None:
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM videos WHERE sha256=? ORDER BY id DESC LIMIT 1", (sha256,)).fetchone()
        return dict(row) if row else None


def list_videos(path: Path | None = None) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM videos ORDER BY id DESC").fetchall()]


def delete_video(video_id: int, path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.execute("DELETE FROM videos WHERE id=?", (video_id,))


# ------------------------------------------------------------------- sessions
def create_session(
    video_id: int,
    cfg: config.AnalysisConfig,
    *,
    path: Path | None = None,
    is_synthetic: bool = False,
) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO sessions (video_id, created_at, status, config_json, is_synthetic) VALUES (?,?,?,?,?)",
            (video_id, time.time(), "queued", cfg.to_json(), int(is_synthetic)),
        )
        return int(cur.lastrowid or 0)


def get_session(session_id: int, path: Path | None = None) -> dict[str, Any] | None:
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None


def list_sessions(path: Path | None = None) -> list[dict[str, Any]]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT s.*, v.original_name, v.duration_s AS video_duration_s, v.fps AS video_fps"
            " FROM sessions s JOIN videos v ON v.id = s.video_id ORDER BY s.id DESC"
        ).fetchall()
        return [dict(r) for r in rows]


_SESSION_FIELDS = {
    "status",
    "progress",
    "message",
    "error",
    "pid",
    "started_at",
    "finished_at",
    "summary_json",
    "model_info",
    "annotated_path",
    "config_json",
}


def update_session(session_id: int, path: Path | None = None, **fields: Any) -> None:
    bad = set(fields) - _SESSION_FIELDS
    if bad:
        raise ValueError(f"Unknown session fields: {sorted(bad)}")
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect(path) as conn:
        conn.execute(f"UPDATE sessions SET {sets} WHERE id=?", (*fields.values(), session_id))


def clear_session_data(session_id: int, path: Path | None = None) -> None:
    """Remove derived data so an analysis can be re-run (retry)."""
    with connect(path) as conn:
        for table in ("frame_meta", "tracks", "ball", "possession", "events", "insights"):
            conn.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))


def delete_session(session_id: int, path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))


# ------------------------------------------------------------- bulk data I/O
def _insert_df(table: str, session_id: int, df: pd.DataFrame, cols: list[str], path: Path | None) -> None:
    if df is None or df.empty:
        return
    placeholders = ",".join("?" * (len(cols) + 1))
    sql = f"INSERT INTO {table} (session_id, {', '.join(cols)}) VALUES ({placeholders})"
    data = df[cols].astype(object).where(df[cols].notna(), None)
    rows = [(session_id, *r) for r in data.itertuples(index=False, name=None)]
    with connect(path) as conn:
        conn.executemany(sql, rows)


TRACK_COLS = [
    "frame_idx", "t", "track_id", "team", "x1", "y1", "x2", "y2", "conf",
    "ref_x", "ref_y", "ax", "ay", "orientation",
]  # fmt: skip
BALL_COLS = ["frame_idx", "t", "px", "py", "ref_x", "ref_y", "ax", "ay", "conf", "source"]
POSS_COLS = ["frame_idx", "t", "track_id", "team", "confidence", "status"]
META_COLS = ["frame_idx", "t", "m0", "m1", "m2", "m3", "m4", "m5"]


def save_tracks(session_id: int, df: pd.DataFrame, path: Path | None = None) -> None:
    df = df.copy()
    if "orientation" not in df:
        df["orientation"] = None
    _insert_df("tracks", session_id, df, TRACK_COLS, path)


def save_ball(session_id: int, df: pd.DataFrame, path: Path | None = None) -> None:
    _insert_df("ball", session_id, df, BALL_COLS, path)


def save_possession(session_id: int, df: pd.DataFrame, path: Path | None = None) -> None:
    _insert_df("possession", session_id, df, POSS_COLS, path)


def save_frame_meta(session_id: int, df: pd.DataFrame, path: Path | None = None) -> None:
    _insert_df("frame_meta", session_id, df, META_COLS, path)


def _read(table: str, session_id: int, path: Path | None, order: str) -> pd.DataFrame:
    with connect(path) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM {table} WHERE session_id=? ORDER BY {order}",
            conn,
            params=(session_id,),
        ).drop(columns=["session_id"])


def load_tracks(session_id: int, path: Path | None = None) -> pd.DataFrame:
    return _read("tracks", session_id, path, "frame_idx, track_id")


def load_ball(session_id: int, path: Path | None = None) -> pd.DataFrame:
    return _read("ball", session_id, path, "frame_idx")


def load_possession(session_id: int, path: Path | None = None) -> pd.DataFrame:
    return _read("possession", session_id, path, "frame_idx")


def load_frame_meta(session_id: int, path: Path | None = None) -> pd.DataFrame:
    return _read("frame_meta", session_id, path, "frame_idx")


def save_events(session_id: int, events: Iterable[dict[str, Any]], path: Path | None = None) -> None:
    rows = [
        (
            session_id,
            e["t"],
            e.get("frame_idx"),
            e["kind"],
            e.get("team"),
            e.get("track_id"),
            json.dumps(e.get("detail", {})),
        )
        for e in events
    ]
    if not rows:
        return
    with connect(path) as conn:
        conn.executemany(
            "INSERT INTO events (session_id, t, frame_idx, kind, team, track_id, detail_json) VALUES (?,?,?,?,?,?,?)",
            rows,
        )


def load_events(session_id: int, path: Path | None = None) -> list[dict[str, Any]]:
    with connect(path) as conn:
        rows = conn.execute("SELECT * FROM events WHERE session_id=? ORDER BY t", (session_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["detail"] = json.loads(d.pop("detail_json") or "{}")
        out.append(d)
    return out


def save_insights(session_id: int, insights: Iterable[dict[str, Any]], path: Path | None = None) -> None:
    rows = [
        (
            session_id,
            i["kind"],
            i.get("category"),
            i.get("scope", "episode"),
            json.dumps(i.get("players", [])),
            i.get("team"),
            i.get("t_start"),
            i.get("t_end"),
            i.get("frame_idx"),
            i["observation"],
            json.dumps(i.get("evidence", {})),
            i.get("confidence"),
            i.get("why"),
            i.get("label"),
        )
        for i in insights
    ]
    if not rows:
        return
    with connect(path) as conn:
        conn.executemany(
            "INSERT INTO insights (session_id, kind, category, scope, players_json, team,"
            " t_start, t_end, frame_idx, observation, evidence_json, confidence, why, label)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )


def load_insights(session_id: int, path: Path | None = None) -> list[dict[str, Any]]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM insights WHERE session_id=? ORDER BY confidence DESC, t_start",
            (session_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["players"] = json.loads(d.pop("players_json") or "[]")
        d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
        out.append(d)
    return out


def add_report(session_id: int, report_path: Path, fmt: str, path: Path | None = None) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO reports (session_id, created_at, path, fmt) VALUES (?,?,?,?)",
            (session_id, time.time(), str(report_path), fmt),
        )
        return int(cur.lastrowid or 0)


def list_reports(session_id: int, path: Path | None = None) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM reports WHERE session_id=? ORDER BY id DESC", (session_id,)).fetchall()]
