"""SQL tool: lets the agent query a database, read-only.

The agent writes the SQL itself, so this tool assumes the SQL could be anything and protects
the data on its own:

1. Read-only twice over: the file is opened read-only, and SQLite checks every step of every
   query against an allow-list (read tables, call functions). Writing, deleting, ATTACH (opening
   other files) and PRAGMA (changing settings) are refused before they run.
2. Row limit: at most MAX_ROWS rows come back, so one `SELECT *` can't flood the agent's context.
3. Time limit: a query that runs too long is stopped.
4. Errors come back as text, not exceptions, so the agent can read them and fix its query.

It also records which tables each query read. The eval uses that to check the agent looked at
the right evidence (see `must_check` in the scenarios). SQLite reports a table when the query reads
its values, so a table only joined with USING, none of whose values are used, does not count.

Swapping databases: everything else uses the `Database` interface below. Postgres later means
writing a `PostgresDatabase` with the same two methods; no agent code changes.
"""
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

MAX_ROWS = 200
TIME_LIMIT_S = 5.0

# What a query is allowed to do. Anything else (INSERT, UPDATE, DELETE, CREATE, DROP, ATTACH, PRAGMA, ...) is denied.
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False            # True when more than MAX_ROWS rows matched
    tables: set[str] = field(default_factory=set)   # tables the query read
    error: str | None = None

    def ok(self) -> bool:
        return self.error is None


class Database(Protocol):
    def schema(self) -> str: ...
    def query(self, sql: str) -> QueryResult: ...


class SQLiteDatabase:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"no database at {self.path}")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)

    def schema(self) -> str:
        """One line per table: name(columns). What the agent reads to learn the data."""
        db = self._connect()
        try:
            tables = [t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            return "\n".join(f"{t}({', '.join(c[1] for c in db.execute(f'PRAGMA table_info({t})'))})" for t in tables)
        finally:
            db.close()

    def query(self, sql: str) -> QueryResult:
        result = QueryResult()
        db = self._connect()

        def authorize(action, arg1, arg2, dbname, trigger):
            if action not in _ALLOWED:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and arg1:
                result.tables.add(arg1)
            return sqlite3.SQLITE_OK

        deadline = time.monotonic() + TIME_LIMIT_S
        db.set_authorizer(authorize)
        db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)  # non-zero return = stop the query
        try:
            cur = db.execute(sql)
            rows = cur.fetchmany(MAX_ROWS + 1)
            result.columns = [d[0] for d in cur.description or []]
            result.rows = [list(r) for r in rows[:MAX_ROWS]]
            result.truncated = len(rows) > MAX_ROWS
        except sqlite3.Error as e:
            msg = str(e)
            if "interrupted" in msg:
                msg = f"query stopped after {TIME_LIMIT_S:.0f}s; narrow it down (filter by region or day, aggregate)"
            elif "not authorized" in msg:
                msg = "not allowed: this tool is read-only (SELECT queries only)"
            result.error, result.tables = msg, set()
        finally:
            db.close()
        return result
