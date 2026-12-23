"""SQLite record of what the index was built from."""

import json
import sqlite3
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

from awc_docs_pipeline.chunking import MAX_CHARS

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    doc_id TEXT,
    reason TEXT,
    chunk_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Status(StrEnum):
    INDEXED = "indexed"
    STALE = "stale"  # the latest edit is bad, so the last good version is still indexed
    QUARANTINED = "quarantined"


class Reason(StrEnum):
    UNREADABLE = "unreadable"
    ENCRYPTED = "encrypted"
    NO_TEXT = "no_text"
    GARBLED_TEXT = "garbled_text"
    MISSING_DOC_ID = "missing_doc_id"
    DUPLICATE_DOC_ID = "duplicate_doc_id"


@dataclass(frozen=True)
class FileRecord:
    """For a stale file, doc_id and chunk_count describe the version that is still indexed."""

    path: str  # relative to the data folder, with forward slashes
    sha256: str
    status: Status
    doc_id: str | None = None
    reason: Reason | None = None
    chunk_count: int = 0

    @property
    def is_searchable(self) -> bool:
        return self.status is not Status.QUARANTINED


@dataclass(frozen=True)
class IndexSettings:
    """Settings that affect every chunk or vector. Changing one makes the whole index outdated."""

    embedding_model: str = "nomic-embed-text"
    max_chars: int = MAX_CHARS


def _to_record(row: sqlite3.Row) -> FileRecord:
    reason = Reason(row["reason"]) if row["reason"] else None
    return FileRecord(**{**row, "status": Status(row["status"]), "reason": reason})


class Manifest:
    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def files(self) -> dict[str, FileRecord]:
        rows = self._db.execute("SELECT * FROM files ORDER BY path")
        return {r["path"]: _to_record(r) for r in rows}

    def save_file(self, record: FileRecord) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO files (path, sha256, status, doc_id, reason, chunk_count) "
                "VALUES (:path, :sha256, :status, :doc_id, :reason, :chunk_count)",
                asdict(record),
            )

    def delete_file(self, path: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM files WHERE path = ?", (path,))

    def settings_match(self, settings: IndexSettings) -> bool:
        row = self._db.execute("SELECT value FROM meta WHERE key = 'index_settings'").fetchone()
        return row is not None and json.loads(row["value"]) == asdict(settings)

    def save_settings(self, settings: IndexSettings) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('index_settings', ?)",
                (json.dumps(asdict(settings)),),
            )
