"""SQL tool: lets the agent query a database, read-only.

The agent writes the SQL itself, so this tool assumes the SQL could be anything and protects
the data on its own:

1. Read-only twice over: the file is opened read-only, and SQLite checks every step of every
   query against an allow-list (read tables, call functions). Writing, deleting, ATTACH (opening
   other files) and PRAGMA (changing settings) are refused before they run.
2. Row limit: at most MAX_ROWS rows come back, so one `SELECT *` can't flood the agent's context.
3. Time limit: a query that runs too long is stopped.
4. Errors come back as text, not exceptions, so the agent can read them and fix its query.
5. Misleading totals are refused. `SELECT day, contacts ... GROUP BY day` without SUM is legal in
   SQLite, but returns one arbitrary hour as if it were the day (most databases refuse it). In a live
   run the agent reported "28 -> 41 contacts daily"; the real totals were 2,521 -> 3,810.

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

import sqlglot
from sqlglot import exp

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


def _is_aggregate(node: exp.Expression) -> bool:
    return isinstance(node, exp.AggFunc) or (isinstance(node, exp.Anonymous) and node.name.lower() == "total")


def _outside_aggregates(node: exp.Expression) -> list[exp.Column]:
    """Columns used directly, not inside SUM(...), AVG(...) and so on."""
    if _is_aggregate(node):
        return []
    if isinstance(node, exp.Column):
        return [node]
    return [c for child in node.iter_expressions() for c in _outside_aggregates(child)]


def mixing_checks(sql: str) -> list[tuple[str, str]]:
    """For each un-aggregated output of a grouped SELECT: (its SQL, a query that returns a row if
    some group holds several different values of it). Empty when there is nothing to check."""
    try:
        root = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return []   # can't read it: SQLite decides
    checks = []
    for select in root.find_all(exp.Select):
        aggregates = [n for p in select.expressions for n in p.walk() if _is_aggregate(n)]
        if not select.args.get("group") and not aggregates:
            continue
        if len(aggregates) == 1 and isinstance(aggregates[0], (exp.Max, exp.Min)):
            continue   # SQLite defines this one: the other columns come from the max/min row
        keys = {c.name for c in select.args["group"].find_all(exp.Column)} if select.args.get("group") else set()
        for output in select.expressions:
            value = output.unalias()
            if value.find(exp.Subquery, exp.Select, exp.Window):
                continue
            if isinstance(value, exp.Star):
                shown, mixed = ["*"], ["COUNT(*) > 1"]
            else:
                plain = [value] if not any(_is_aggregate(n) for n in value.walk()) else [
                    c for c in _outside_aggregates(value) if c.name not in keys]
                shown = [v.sql("sqlite") for v in plain if v.find(exp.Column)]
                mixed = [f"COUNT(DISTINCT {v}) > 1" for v in shown]
            for v, condition in zip(shown, mixed):
                check = select.copy()
                for part in ("order", "limit", "offset", "having", "distinct"):
                    check.set(part, None)
                if select is not root and root.args.get("with_") and not check.args.get("with_"):
                    check.set("with_", root.args["with_"].copy())
                checks.append((v, check.having(condition, dialect="sqlite").limit(1).sql("sqlite")))
    return checks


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
            mixed = self._mixed_values(db, sql)
            if mixed:
                return QueryResult(error=(
                    f"refused: {', '.join(mixed)} has several different values within one group, so the result would "
                    "show one arbitrary row, not the total. Use SUM(...) for counts, AVG(...) for rates, or add it "
                    "to GROUP BY."))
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

    @staticmethod
    def _mixed_values(db: sqlite3.Connection, sql: str) -> list[str]:
        """Outputs that really mix values in this data. A day with a single row is fine without SUM."""
        mixed = []
        for value, check in mixing_checks(sql):
            try:
                if db.execute(check).fetchone() and value not in mixed:
                    mixed.append(value)
            except sqlite3.Error:
                pass   # the check itself didn't run: give the query the benefit of the doubt
        return mixed
