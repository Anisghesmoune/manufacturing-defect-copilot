"""Journal local des analyses et des décisions humaines (SQLite, bibliothèque standard)."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Literal, Optional
import uuid

from core.schemas import FinalReport, PipelineResponse

Decision = Literal["validated", "corrected", "rejected"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    image_name TEXT,
    image_sha256 TEXT,
    ticket_text TEXT,
    response_json TEXT NOT NULL,
    decision TEXT,
    reviewer TEXT,
    comment TEXT,
    final_report_json TEXT,
    decided_at TEXT
)
"""


class UnknownAnalysis(KeyError):
    pass


class AlreadyDecided(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add(
        self,
        response: PipelineResponse,
        image_name: Optional[str],
        image_sha256: Optional[str],
        ticket_text: Optional[str],
    ) -> str:
        analysis_id = uuid.uuid4().hex[:12]
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO analyses (id, created_at, image_name, image_sha256, ticket_text, response_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (analysis_id, _now(), image_name, image_sha256, ticket_text, response.model_dump_json(by_alias=True)),
            )
        return analysis_id

    def decide(
        self,
        analysis_id: str,
        decision: Decision,
        reviewer: str,
        comment: str = "",
        corrected_report: Optional[FinalReport] = None,
    ) -> dict[str, Any]:
        """Enregistre une décision unique. La sortie d'origine du pipeline n'est jamais modifiée."""
        original = self.get(analysis_id)
        if original["decision"]:
            raise AlreadyDecided(analysis_id)
        if decision == "corrected":
            if corrected_report is None:
                raise ValueError("Une correction doit contenir le rapport corrigé.")
            final: Optional[dict[str, Any]] = corrected_report.model_dump()
        else:
            final = original["response"]["report"] if decision == "validated" else None
        with closing(self._connect()) as db, db:
            updated = db.execute(
                "UPDATE analyses SET decision = ?, reviewer = ?, comment = ?, final_report_json = ?, decided_at = ? "
                "WHERE id = ? AND decision IS NULL",
                (decision, reviewer, comment, json.dumps(final, ensure_ascii=False) if final else None, _now(), analysis_id),
            )
            if updated.rowcount == 0:
                raise AlreadyDecided(analysis_id)
        return self.get(analysis_id)

    def get(self, analysis_id: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            raise UnknownAnalysis(analysis_id)
        item = dict(row)
        item["response"] = json.loads(item.pop("response_json"))
        final = item.pop("final_report_json")
        item["final_report"] = json.loads(final) if final else None
        return item

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, created_at, image_name, ticket_text, decision, reviewer, decided_at, "
                "json_extract(response_json, '$.report.detected_defect') AS detected_defect "
                "FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
