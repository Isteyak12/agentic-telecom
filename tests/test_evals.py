"""Eval runner tests: scoring, the baseline, resuming, and the report. No Cohere calls."""
import json

import pytest

from agentic_telecom import evals
from agentic_telecom.agent import Task, task_for
from agentic_telecom.domains.telecom.scenarios import BY_ID


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    """Keep test results and generated worlds out of the real evals/ and data/ folders."""
    from dataclasses import replace
    from agentic_telecom import agent
    monkeypatch.setattr(evals, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(agent, "settings", replace(agent.settings, data_dir=tmp_path / "data"))


def test_every_case_is_listed_once():
    ids = evals.case_ids()
    assert len(ids) == len(set(ids)) == 30
    assert "demo-qc" in ids and "fcc:vz-2024-09" in ids


def test_score_needs_diagnosis_action_and_evidence():
    good = {"verdict": {"diagnosis": "network_degradation", "action": "dispatch_network"}, "tables_read": ["network_daily"]}
    assert evals.score(good, "network_degradation", ("network_daily",))["passed"]
    lucky = {**good, "tables_read": ["changes"]}            # right answer without looking at the network KPIs
    s = evals.score(lucky, "network_degradation", ("network_daily",))
    assert s["diagnosis_ok"] and not s["passed"] and s["missing"] == ["network_daily"]
    assert not evals.score({"verdict": None}, "healthy", ())["passed"]


def test_dashboard_rule_gets_the_v1_demo_mostly_wrong(tmp_path):
    # v1's README: the rule gets 1 of 4 demo cases right (only BC's jump... is wrongly blamed on the app)
    got = {}
    for case in ("demo-on", "demo-qc", "demo-bc", "demo-ab"):
        s = BY_ID[case]
        got[case] = evals.baseline(s.build_world(tmp_path), s.region) == s.diagnosis
    assert sum(got.values()) == 1


class FakeAgent:
    def __init__(self, answers):
        self.answers, self.calls = answers, 0

    def run(self, task):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"verdict": {"diagnosis": answer, "action": evals.PACK.action_for[answer]},
                "tables_read": ["network_daily", "app_daily", "billing_daily", "changes"],
                "tool_calls": 5, "steps": 5, "events": []}


def test_run_saves_each_case_and_resumes(tmp_path):
    ids = ["demo-qc", "demo-ab", "quiet-on"]
    agent = FakeAgent(["network_degradation", RuntimeError("rate limited"), "healthy"])
    done = evals.run("fake", ids, lambda: agent, task_for, log=lambda *_: None)
    assert set(done) == {"demo-qc", "quiet-on"}                  # the error is not counted as done
    assert all(r["passed"] for r in done.values())
    again = FakeAgent(["healthy"])
    done = evals.run("fake", ids, lambda: again, task_for, log=lambda *_: None)
    assert again.calls == 1 and set(done) == set(ids)            # only the failed case ran again


def test_report_shows_scores_and_failures(tmp_path):
    evals.RESULTS.mkdir(parents=True)
    rows = [{"case": "demo-qc", "right": "network_degradation", "passed": True, "diagnosis_ok": True, "evidence_ok": True,
             "missing": [], "diagnosis": "network_degradation", "baseline": "app_regression", "tool_calls": 9, "seconds": 30,
             "group": "v1 demo"},
            {"case": "demo-ab", "right": "healthy", "passed": False, "diagnosis_ok": False, "evidence_ok": True,
             "missing": [], "diagnosis": "app_regression", "baseline": "healthy", "tool_calls": 7, "seconds": 20,
             "group": "v1 demo"}]
    (evals.RESULTS / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (evals.RESULTS / "n.jsonl").write_text(json.dumps(rows[0]), encoding="utf-8")   # a second model ran only one case
    md = evals.report()
    assert "| passed (all three) | 1/2 (50%) | 1/1 (100%) | 1/2 (50%) |" in md   # the rule is scored on all 2 cases
    assert "| demo-ab | healthy | ❌ wrong diagnosis: app_regression |  | ✅ healthy |" in md   # model n didn't run it
    assert "| v1 demo | 1/2 (50%) |" in md
