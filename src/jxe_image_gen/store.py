"""SQLite WAL job ledger and content-addressed image cache.

All SQL lives here with parameterized `?` placeholders (zero string interpolation).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "jxe-images"
DEFAULT_DB_PATH = DEFAULT_CACHE_DIR / "jobs.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    key          TEXT PRIMARY KEY,
    status       TEXT NOT NULL,
    model        TEXT NOT NULL,
    prompt       TEXT NOT NULL,
    size         TEXT NOT NULL,
    seed         INTEGER,
    refs_json    TEXT NOT NULL DEFAULT '[]',
    boxes_json   TEXT NOT NULL DEFAULT '[]',
    request_id   TEXT,
    status_url   TEXT,
    response_url TEXT,
    out_path     TEXT,
    cache_path   TEXT,
    cost_est     REAL NOT NULL DEFAULT 0.0,
    error        TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_job_key(
    *,
    model: str,
    prompt: str,
    size: str,
    aspect_ratio: str,
    seed: int | None,
    refs: list[str],
    boxes: list[dict[str, Any]],
) -> str:
    ref_digests = []
    for ref in refs:
        p = Path(ref)
        ref_digests.append(file_sha256(p) if p.is_file() else ref)
    payload = {
        "model": model,
        "prompt": prompt.strip(),
        "size": size,
        "aspect_ratio": aspect_ratio,
        "seed": seed,
        "refs": ref_digests,
        "boxes": boxes,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Job:
    key: str
    status: str
    model: str
    prompt: str
    size: str
    seed: int | None
    refs: list[str]
    boxes: list[dict[str, Any]]
    request_id: str | None
    status_url: str | None
    response_url: str | None
    out_path: str | None
    cache_path: str | None
    cost_est: float
    error: str | None
    created_at: str
    updated_at: str


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        key=row["key"],
        status=row["status"],
        model=row["model"],
        prompt=row["prompt"],
        size=row["size"],
        seed=row["seed"],
        refs=json.loads(row["refs_json"]),
        boxes=json.loads(row["boxes_json"]),
        request_id=row["request_id"],
        status_url=row["status_url"],
        response_url=row["response_url"],
        out_path=row["out_path"],
        cache_path=row["cache_path"],
        cost_est=row["cost_est"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class JobStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH, cache_dir: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.db_path.parent
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path, timeout=15)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL;")
        self.con.executescript(SCHEMA)

    def close(self) -> None:
        self.con.close()

    def cache_file_for(self, key: str, ext: str = ".png") -> Path:
        return self.cache_dir / f"{key}{ext}"

    def get(self, key: str) -> Job | None:
        row = self.con.execute("SELECT * FROM jobs WHERE key = ?", (key,)).fetchone()
        return _row_to_job(row) if row else None

    def list_jobs(self, status: str | None = None) -> list[Job]:
        if status:
            rows = self.con.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY updated_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self.con.execute("SELECT * FROM jobs ORDER BY updated_at DESC").fetchall()
        return [_row_to_job(r) for r in rows]

    def pending_jobs(self) -> list[Job]:
        rows = self.con.execute(
            "SELECT * FROM jobs WHERE status IN ('queued', 'in_progress') ORDER BY created_at ASC"
        ).fetchall()
        return [_row_to_job(r) for r in rows]

    def upsert_submitting(
        self,
        *,
        key: str,
        model: str,
        prompt: str,
        size: str,
        seed: int | None,
        refs: list[str],
        boxes: list[dict[str, Any]],
        out_path: str | None,
        cost_est: float,
    ) -> None:
        now = utc_now()
        self.con.execute(
            """
            INSERT INTO jobs (
                key, status, model, prompt, size, seed, refs_json, boxes_json,
                out_path, cost_est, error, created_at, updated_at
            ) VALUES (?, 'submitting', ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                status='submitting',
                out_path=excluded.out_path,
                error=NULL,
                updated_at=excluded.updated_at
            """,
            (
                key,
                model,
                prompt,
                size,
                seed,
                json.dumps(refs),
                json.dumps(boxes),
                out_path,
                cost_est,
                now,
                now,
            ),
        )
        self.con.commit()

    def mark_queued(
        self,
        key: str,
        *,
        request_id: str,
        status_url: str | None = None,
        response_url: str | None = None,
    ) -> None:
        self.con.execute(
            """
            UPDATE jobs
            SET status='queued', request_id=?, status_url=?, response_url=?, error=NULL, updated_at=?
            WHERE key=?
            """,
            (request_id, status_url, response_url, utc_now(), key),
        )
        self.con.commit()

    def mark_status(self, key: str, status: str, error: str | None = None) -> None:
        self.con.execute(
            "UPDATE jobs SET status=?, error=?, updated_at=? WHERE key=?",
            (status, error, utc_now(), key),
        )
        self.con.commit()

    def mark_done(self, key: str, cache_path: Path) -> None:
        self.con.execute(
            "UPDATE jobs SET status='done', cache_path=?, error=NULL, updated_at=? WHERE key=?",
            (str(cache_path), utc_now(), key),
        )
        self.con.commit()
