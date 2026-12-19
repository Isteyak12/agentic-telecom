import sqlite3
from datetime import date, timedelta

import pytest

from agentic_telecom.domains.telecom import PACK
from agentic_telecom.domains.telecom.real_fcc import CASES, build_db, cache_dir, category, fetch, spikes


def _rows(network_spike_day=None):
    """A fake 14-day window: steady complaints, optionally one network spike."""
    rows = []
    for i in range(14):
        day = str(date(2024, 1, 1) + timedelta(days=i))
        rows.append({"day": day, "issue": "Availability", "n": 300 if day == network_spike_day else 50})
        rows.append({"day": day, "issue": "Billing", "n": 100})
        rows.append({"day": day, "issue": "Unwanted Calls", "n": 240})
    return rows


def test_issue_names_map_to_categories():
    assert category("Availability") == category("Availability (including rural call completion)") == "network"
    assert category("Billing") == "billing"
    assert category("Unwanted Calls") == "other"


def test_spike_detection():
    assert spikes(_rows()) == set()
    assert spikes(_rows("2024-01-10")) == {("network", "2024-01-10")}


def test_build_db(tmp_path):
    db = sqlite3.connect(build_db(_rows(), tmp_path / "fcc.db"))
    assert db.execute("SELECT sum(n) FROM complaints_daily WHERE category='billing'").fetchone()[0] == 1400


def test_cases_use_the_pack_vocabulary_and_have_a_source():
    assert {c.diagnosis for c in CASES} == {"network_degradation", "billing_error", "healthy"}
    assert all(c.diagnosis in PACK.diagnoses and c.source for c in CASES)
    assert all((c.event_day is None) == (c.diagnosis == "healthy") for c in CASES)
    assert all(c.start < c.event_day < c.today for c in CASES if c.event_day)


@pytest.mark.skipif(not cache_dir().exists(), reason="run `python -m agentic_telecom.domains.telecom.real_fcc` first")
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_real_case_is_readable_from_the_data(case):
    found = spikes(fetch(case))          # reads the saved copy, no internet needed
    if case.diagnosis == "healthy":
        assert found == set()
    else:
        cat = "network" if case.diagnosis == "network_degradation" else "billing"
        assert (cat, str(case.event_day)) in found
        assert {c for c, _ in found} == {cat}
