import sqlite3

import pytest

from agentic_telecom.domains.telecom.generator import DEMO_INCIDENTS, Incident, build


def _db(tmp_path, incidents, seed=7, name="t.db"):
    return sqlite3.connect(build(tmp_path / name, incidents, seed=seed))


def _one(db, sql, *args):
    return db.execute(sql, args).fetchone()[0]


def _contact_change(db, region):
    """Last 2 days vs. the 7 days before, the same comparison a dashboard makes."""
    days = [v for (v,) in db.execute("SELECT sum(contacts) FROM contacts_hourly WHERE region=? "
                                     "GROUP BY substr(ts,1,10) ORDER BY substr(ts,1,10)", (region,))]
    return (sum(days[-2:]) / 2) / (sum(days[-9:-2]) / 7) - 1


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return _db(tmp_path_factory.mktemp("demo"), DEMO_INCIDENTS)


def test_demo_world_shows_each_incident(demo):
    assert _contact_change(demo, "ON") < -0.10                    # ON: contacts DROP (support chat broken)
    assert _one(demo, "SELECT max(chat_error_pct) FROM app_daily WHERE region='ON'") > 40
    assert _one(demo, "SELECT dropped_call_pct FROM network_daily WHERE region='QC' ORDER BY day DESC") > 2.5
    assert _one(demo, "SELECT avg_bill FROM billing_daily WHERE region='BC' ORDER BY day DESC") > 80
    assert _one(demo, "SELECT ts FROM contacts_hourly WHERE region='AB' ORDER BY cat_other DESC") == "2026-11-25 07:00"


def test_red_herrings_leave_no_trace_in_kpis(demo):
    # QC got a harmless app patch: its app health stays normal
    assert _one(demo, "SELECT max(chat_error_pct) FROM app_daily WHERE region='QC'") < 2
    assert _one(demo, "SELECT count(*) FROM changes WHERE region='QC' AND change LIKE 'v5.1.1%'") == 1
    # AB and ON have no network problem
    assert _one(demo, "SELECT max(dropped_call_pct) FROM network_daily WHERE region IN ('AB','ON')") < 0.8


def test_quebec_customers_write_mostly_in_french(demo):
    fr = _one(demo, "SELECT avg(lang='fr') FROM ticket_samples WHERE region='QC'")
    assert fr > 0.4
    assert _one(demo, "SELECT count(*) FROM ticket_samples WHERE region IN ('BC','AB') AND lang='fr'") == 0


def test_quiet_world_is_normal_everywhere(tmp_path):
    db = _db(tmp_path, [])
    for region in ("ON", "QC", "BC", "AB"):
        assert abs(_contact_change(db, region)) < 0.15
    assert _one(db, "SELECT max(dropped_call_pct) FROM network_daily") < 0.8
    assert _one(db, "SELECT max(avg_bill) FROM billing_daily") < 75


def test_severity_scales_the_effect(tmp_path):
    mild = _db(tmp_path, [Incident("billing_error", "ON", days_ago=3, severity=0.5)], name="mild.db")
    bill = _one(mild, "SELECT avg_bill FROM billing_daily WHERE region='ON' ORDER BY day DESC")
    assert 75 < bill < 81   # about halfway between normal (71.5) and full strength (84.9)


def test_same_seed_same_data_different_seed_different_data(tmp_path):
    dump = lambda db: list(db.iterdump())
    a = dump(_db(tmp_path, DEMO_INCIDENTS, seed=1, name="a.db"))
    b = dump(_db(tmp_path, DEMO_INCIDENTS, seed=1, name="b.db"))
    c = dump(_db(tmp_path, DEMO_INCIDENTS, seed=2, name="c.db"))
    assert a == b and a != c


def test_bad_incident_settings_are_rejected():
    with pytest.raises(ValueError, match="unknown incident kind"):
        Incident("alien_invasion", "ON", days_ago=2)
    with pytest.raises(ValueError, match="unknown region"):
        Incident("billing_error", "NS", days_ago=2)
    with pytest.raises(ValueError, match="days_ago"):
        Incident("billing_error", "ON", days_ago=30)
