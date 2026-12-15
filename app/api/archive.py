"""Opt-in, bounded local history for validated bundled mock assessments."""

import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel

from app.report.schemas import ClinicalReport

from .errors import ApiProblem
from .schemas import RunStatus

RETENTION_SECONDS = 7 * 86400
MAX_ARCHIVED = 50


class ArchivedAssessment(BaseModel):
    saved_at: datetime
    sample_case_id: str
    run: RunStatus
    report: ClinicalReport


class Archive:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _db(self):
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.path.touch(mode=0o600, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("PRAGMA secure_delete=ON")
                db.execute("CREATE TABLE IF NOT EXISTS assessments (id TEXT PRIMARY KEY, saved REAL, payload TEXT)")
                db.execute("DELETE FROM assessments WHERE saved <= ?", (datetime.now(timezone.utc).timestamp()-RETENTION_SECONDS,))
                yield db
        except (OSError, sqlite3.Error, ValueError):
            raise ApiProblem(503, "history_unavailable", "Local assessment history is unavailable.") from None

    def list(self):
        with self._db() as db:
            rows = db.execute("SELECT payload FROM assessments ORDER BY saved DESC").fetchall()
            return [ArchivedAssessment.model_validate_json(row[0]) for row in rows]

    def get(self, run_id: UUID):
        with self._db() as db:
            row = db.execute("SELECT payload FROM assessments WHERE id = ?", (str(run_id),)).fetchone()
            if row:
                return ArchivedAssessment.model_validate_json(row[0])
        raise ApiProblem(404, "unknown_archive", "This saved assessment is unavailable.")

    def save(self, run, report, samples):
        sample = samples.get(report.case.case_id)
        if (run.execution_mode != "mock" or run.state != "completed" or report.validation_status != "passed"
                or report.reproducibility.upstream_mode != "mocked" or sample is None
                or report.case.original_text != sample.patient_case):
            raise ApiProblem(422, "archive_ineligible", "Only validated bundled synthetic mock assessments can be saved.")
        item = ArchivedAssessment(saved_at=datetime.now(timezone.utc), sample_case_id=sample.id, run=run, report=report)
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO assessments VALUES (?, ?, ?)",
                       (str(run.run_id), item.saved_at.timestamp(), item.model_dump_json()))
            db.execute("DELETE FROM assessments WHERE id IN (SELECT id FROM assessments ORDER BY saved DESC LIMIT -1 OFFSET ?)",
                       (MAX_ARCHIVED,))
        return item

    def delete(self, run_id: UUID):
        with self._db() as db:
            db.execute("DELETE FROM assessments WHERE id = ?", (str(run_id),))
