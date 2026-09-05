"""Dead simple prediction log.

SQLite is enough here - one row per prediction so we can look at what the API
was fed and what it answered. TODO: rotate or archive the table, it will grow
forever as is.
"""

import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model TEXT,
    features TEXT NOT NULL,
    label INTEGER NOT NULL,
    probability REAL,
    latency_ms REAL
)
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # the API is single-process but uvicorn hands requests to a threadpool
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def log_prediction(
    conn, features: dict, result: dict, model: str | None, latency_ms: float
) -> None:
    try:
        conn.execute(
            "INSERT INTO predictions (ts, model, features, label, probability, latency_ms)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(UTC).isoformat(timespec="seconds"),
                model,
                json.dumps(features),
                result["label"],
                result["probability"],
                round(latency_ms, 2),
            ),
        )
        conn.commit()
    except sqlite3.Error:
        # a broken monitoring table should never take the API down with it
        log.exception("could not log prediction")


def recent(conn, limit: int = 20) -> list[dict]:
    cur = conn.execute(
        "SELECT ts, model, label, probability, latency_ms FROM predictions"
        " ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def count(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
