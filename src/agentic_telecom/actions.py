"""The decision log: every proposal a human approved or rejected, with who decided and why.

It lives in its own file (data/actions.db), apart from the data the agent investigates. The agent's
SQL tool opens investigation data read-only and never sees this file, so only our code writes here,
and only after a human decision. The AI proposes; a person decides; every decision is on record.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import settings

SCHEMA = """CREATE TABLE IF NOT EXISTS decisions (
  decided_at TEXT, run_id TEXT UNIQUE, question TEXT, region TEXT,
  diagnosis TEXT, action TEXT, approved INTEGER, decided_by TEXT, note TEXT,
  evidence TEXT, runbook TEXT, summary TEXT
)"""


class ActionLog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or settings.data_dir / "actions.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(SCHEMA)

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def record(self, run_id: str, question: str, verdict: dict, approved: bool, by: str, note: str = "",
               summary: str = "") -> None:
        """One row per run. A second decision for the same run is refused (UNIQUE run_id)."""
        with self._db() as db:
            db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), run_id, question, verdict.get("region"),
                verdict["diagnosis"], verdict["action"], int(approved), by, note,
                json.dumps(verdict.get("evidence", []), ensure_ascii=False), verdict.get("runbook"), summary))

    def all(self) -> list[dict]:
        db = self._db()
        db.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in db.execute("SELECT * FROM decisions ORDER BY decided_at")]
        finally:
            db.close()
