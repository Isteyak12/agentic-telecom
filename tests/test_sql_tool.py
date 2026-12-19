import pytest

from agentic_telecom.domains.telecom.generator import DEMO_INCIDENTS, build
from agentic_telecom.tools import sql
from agentic_telecom.tools.sql import SQLiteDatabase


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return SQLiteDatabase(build(tmp_path_factory.mktemp("sql") / "demo.db", DEMO_INCIDENTS))


def test_select_works_and_records_tables(db):
    r = db.query("SELECT region, max(dropped_call_pct) FROM network_daily GROUP BY region ORDER BY 2 DESC")
    assert r.ok() and r.columns[0] == "region" and r.rows[0][0] == "QC"
    assert r.tables == {"network_daily"}


def test_tables_are_recorded_through_joins_and_subqueries(db):
    r = db.query("SELECT a.day, b.avg_bill FROM app_daily a JOIN billing_daily b ON a.region = b.region AND a.day = b.day "
                 "WHERE a.region IN (SELECT region FROM changes) LIMIT 1")
    assert r.ok() and r.tables == {"app_daily", "billing_daily", "changes"}


def test_join_using_without_reading_values_does_not_count_as_evidence(db):
    # SQLite only reports tables whose values the query reads; joining on USING alone reads none
    r = db.query("SELECT a.day FROM app_daily a JOIN billing_daily b USING (region, day) LIMIT 1")
    assert r.tables == {"app_daily"}


@pytest.mark.parametrize("bad", [
    "DELETE FROM changes",
    "INSERT INTO actions VALUES ('x','ON','healthy','no_action','me','')",
    "UPDATE billing_daily SET avg_bill = 0",
    "DROP TABLE changes",
    "CREATE TABLE x (a)",
    "ATTACH DATABASE 'other.db' AS other",
    "PRAGMA journal_mode = DELETE",
])
def test_anything_but_reading_is_refused(db, bad):
    r = db.query(bad)
    assert not r.ok() and ("read-only" in r.error or "readonly" in r.error)
    assert db.query("SELECT count(*) FROM changes").rows[0][0] > 0   # data untouched


def test_only_one_statement_at_a_time(db):
    r = db.query("SELECT 1; DELETE FROM changes")
    assert not r.ok()
    assert db.query("SELECT count(*) FROM changes").rows[0][0] > 0


def test_row_limit(db):
    r = db.query("SELECT * FROM contacts_hourly")        # 1,344 rows exist
    assert len(r.rows) == sql.MAX_ROWS and r.truncated


def test_bad_sql_returns_a_readable_error(db):
    r = db.query("SELECT nope FROM network_daily")
    assert not r.ok() and "no such column" in r.error


def test_runaway_query_is_stopped(db, monkeypatch):
    monkeypatch.setattr(sql, "TIME_LIMIT_S", 0.2)
    r = db.query("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n")
    assert not r.ok() and "stopped" in r.error


def test_schema_lists_tables_and_columns(db):
    s = db.schema()
    assert "ticket_samples(region, ts, channel, category, lang, text)" in s
    assert s.count("\n") == 6    # 7 tables


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        SQLiteDatabase(tmp_path / "nope.db")
