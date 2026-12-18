import sqlite3
from collections import Counter

import pytest

from agentic_telecom.domains.telecom import PACK
from agentic_telecom.domains.telecom.generator import SCHEMA, Incident
from agentic_telecom.domains.telecom.scenarios import BY_ID, MUST_CHECK, SCENARIOS, Scenario


def _visible_problems(db, region) -> set[str]:
    """Plain KPI checks: which problems the data shows for a region (last day vs. the first 3 days).
    This is a sanity check that each scenario is solvable, not the agent and not the dashboard rule."""
    def first3_vs_last(table, col):
        vals = [v for (v,) in db.execute(f"SELECT {col} FROM {table} WHERE region=? ORDER BY day", (region,))]
        return vals[-1] - sum(vals[:3]) / 3

    found = set()
    if first3_vs_last("network_daily", "dropped_call_pct") > 0.25:
        found.add("network_degradation")
    if db.execute("SELECT chat_error_pct FROM app_daily WHERE region=? ORDER BY day DESC", (region,)).fetchone()[0] > 5:
        found.add("app_regression")
    if first3_vs_last("billing_daily", "avg_bill") > 3:
        found.add("billing_error")
    return found


def test_enough_scenarios_with_a_good_mix():
    assert len(SCENARIOS) >= 20
    assert len(BY_ID) == len(SCENARIOS), "scenario ids must be unique"
    per_diagnosis = Counter(s.diagnosis for s in SCENARIOS)
    assert set(per_diagnosis) == set(PACK.diagnoses)
    assert min(per_diagnosis.values()) >= 4
    assert {s.region for s in SCENARIOS} == set(PACK.entities)


@pytest.mark.parametrize("s", SCENARIOS, ids=lambda s: s.id)
def test_scenario_is_solvable_from_the_data(s, tmp_path):
    db = sqlite3.connect(s.build_world(tmp_path))
    expected = set() if s.diagnosis == "healthy" else {s.diagnosis}
    assert _visible_problems(db, s.region) == expected


def test_v1_demo_answers_are_unchanged():
    assert [(BY_ID[i].diagnosis, BY_ID[i].action) for i in ("demo-on", "demo-qc", "demo-bc", "demo-ab")] == [
        ("app_regression", "rollback_release"), ("network_degradation", "dispatch_network"),
        ("billing_error", "fix_billing"), ("healthy", "no_action")]


def test_questions_do_not_give_away_the_answer():
    for s in SCENARIOS:
        for word in list(PACK.diagnoses) + list(PACK.actions):
            assert word not in s.question, f"{s.id} mentions {word!r}"


def test_must_check_names_real_tables():
    for tables in MUST_CHECK.values():
        for t in tables:
            assert f"CREATE TABLE {t} " in SCHEMA
    assert set(MUST_CHECK) == set(PACK.diagnoses)


def test_ambiguous_scenario_is_rejected():
    with pytest.raises(ValueError, match="ambiguous"):
        Scenario("bad", "ON", "?", (Incident("billing_error", "ON", 2), Incident("app_regression", "ON", 3)))
