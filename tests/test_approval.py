"""Human-approval step: the run pauses at the proposal and only a person's decision moves it on."""
import pytest

from agentic_telecom.actions import ActionLog
from agentic_telecom.agent import Agent
from agentic_telecom.domains.telecom import PACK
from test_agent import VERDICT, FakeIndex, Script, call, task, text, turn  # noqa: F401  (task is a fixture)


def proposing_agent(tmp_path, *after):
    """An agent whose fake model proposes a verdict, then plays `after` (e.g. the summary)."""
    script = Script(turn(call("submit_verdict", **VERDICT)), *after)
    return Agent(PACK, FakeIndex(), script, ActionLog(tmp_path / "actions.db")), script


def test_run_pauses_at_the_proposal_and_logs_nothing(task, tmp_path):
    agent, _ = proposing_agent(tmp_path)
    out = agent.start(task)
    assert out["status"] == "awaiting_approval" and out["verdict"]["diagnosis"] == "network_degradation"
    assert agent.log.all() == []          # no decision, no record


def test_approval_writes_summary_and_log(task, tmp_path):
    agent, script = proposing_agent(tmp_path, text("What happened: dropped calls rose in QC..."))
    run = agent.start(task)["run_id"]
    done = agent.decide(run, approved=True, by="Priya", note="crew on site by 14:00")
    assert done["status"] == "approved" and done["summary"].startswith("What happened")
    summary_prompt = script.seen[-1][-1]["content"]
    assert "approved by Priya" in summary_prompt and "crew on site" in summary_prompt
    [row] = agent.log.all()
    assert (row["approved"], row["decided_by"], row["action"]) == (1, "Priya", "dispatch_network")
    assert row["summary"].startswith("What happened") and "3.4%" in row["evidence"]


def test_rejection_is_logged_without_a_summary(task, tmp_path):
    agent, script = proposing_agent(tmp_path)          # no summary turn scripted: a call would fail
    run = agent.start(task)["run_id"]
    done = agent.decide(run, approved=False, by="Sam", note="crew already dispatched by NOC")
    assert done["status"] == "rejected" and done["summary"] == ""
    [row] = agent.log.all()
    assert (row["approved"], row["note"]) == (0, "crew already dispatched by NOC")
    assert len(script.seen) == 1                        # the model was not called again


def test_a_run_can_only_be_decided_once(task, tmp_path):
    agent, _ = proposing_agent(tmp_path)
    run = agent.start(task)["run_id"]
    agent.decide(run, approved=False, by="Sam")
    with pytest.raises(ValueError, match="not waiting"):
        agent.decide(run, approved=True, by="Sam")
    assert len(agent.log.all()) == 1


def test_decision_needs_a_name_and_a_known_run(task, tmp_path):
    agent, _ = proposing_agent(tmp_path)
    run = agent.start(task)["run_id"]
    with pytest.raises(ValueError, match="name"):
        agent.decide(run, approved=True, by="  ")
    with pytest.raises(KeyError):
        agent.decide("nope", approved=True, by="Sam")
    assert agent.status(run)["status"] == "awaiting_approval"   # still waiting, nothing logged
    assert agent.log.all() == []


def test_no_verdict_means_nothing_to_approve(task, tmp_path):
    agent = Agent(PACK, FakeIndex(), Script(text("no idea"), text("still no idea")), ActionLog(tmp_path / "a.db"))
    out = agent.start(task)
    assert out["status"] == "no_verdict"
    with pytest.raises(ValueError, match="not waiting"):
        agent.decide(out["run_id"], approved=True, by="Sam")


def test_events_are_reported_as_they_happen(task, tmp_path):
    seen = []
    agent = Agent(PACK, FakeIndex(), Script(turn(call("query_data", sql="SELECT 1"), plan="look first"),
                                            turn(call("submit_verdict", **VERDICT))), ActionLog(tmp_path / "a.db"))
    out = agent.start(task, on_event=seen.append)
    assert [e["type"] for e in seen] == [e["type"] for e in out["events"]]   # same events, delivered live
    assert seen[0] == {"type": "plan", "text": "look first"}


def test_two_runs_wait_independently(task, tmp_path):
    script = Script(turn(call("submit_verdict", **VERDICT)), turn(call("submit_verdict", **VERDICT)))
    agent = Agent(PACK, FakeIndex(), script, ActionLog(tmp_path / "a.db"))
    a, b = agent.start(task)["run_id"], agent.start(task)["run_id"]
    agent.decide(b, approved=False, by="Sam")
    assert (agent.status(a)["status"], agent.status(b)["status"]) == ("awaiting_approval", "rejected")


class FakeMemory:
    enabled = True

    def __init__(self, works=True):
        self.works, self.saved, self.asked = works, [], []

    def save(self, *incident):
        self.saved.append(incident)
        return self.works

    def find(self, query, skip=""):
        self.asked.append((query, skip))
        return [{"text": "Incident old1 on 2026-03-02: ...", "distance": 0.3}] if self.works else None


@pytest.mark.parametrize("approved", [True, False])
def test_every_decision_is_remembered_without_the_persons_name(task, tmp_path, approved):
    memory = FakeMemory()
    agent = Agent(PACK, FakeIndex(), Script(turn(call("submit_verdict", **VERDICT)), text("What happened...")),
                  ActionLog(tmp_path / "a.db"), memory)
    run = agent.start(task)["run_id"]
    assert memory.saved == []                           # nothing is saved before a person decides
    done = agent.decide(run, approved, by="Priya", note="crew on site")
    [saved] = memory.saved
    assert saved == (run, task.today, task.question, done["verdict"], approved, "crew on site")
    assert "Priya" not in str(saved)
    assert done["events"][-1] == {"type": "recorded", "approved": approved, "remembered": True}


def test_memory_failure_does_not_lose_the_decision(task, tmp_path):
    agent = Agent(PACK, FakeIndex(), Script(turn(call("submit_verdict", **VERDICT))),
                  ActionLog(tmp_path / "a.db"), FakeMemory(works=False))
    done = agent.decide(agent.start(task)["run_id"], approved=False, by="Sam")
    assert done["status"] == "rejected" and len(agent.log.all()) == 1
    assert done["events"][-1]["remembered"] is False


def test_memory_is_off_by_default(task, tmp_path):      # the eval builds its agents this way
    agent, _ = proposing_agent(tmp_path)
    done = agent.decide(agent.start(task)["run_id"], approved=False, by="Sam")
    assert agent.memory is None and "remembered" not in done["events"][-1]
