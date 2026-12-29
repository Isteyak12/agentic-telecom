"""Agent tests with a scripted fake model: they check the loop, the tools and the guards, not the LLM's judgement."""
import json
from types import SimpleNamespace as NS

import pytest

from agentic_telecom import agent as agent_mod
from agentic_telecom.agent import Agent, Task, system_prompt
from agentic_telecom.domains.telecom import PACK
from agentic_telecom.domains.telecom.generator import DEMO_INCIDENTS, build
from agentic_telecom.tools.search import Hit, Passage
from agentic_telecom.tools.sql import SQLiteDatabase


class FakeIndex:
    def search(self, query, candidates=10, top_n=3):
        return [Hit(Passage("RB-02", "Network Degradation", "Action", "Dispatch the network operations team."), 0.9)]


def call(name, **args):
    return NS(id=f"c-{name}", function=NS(name=name, arguments=json.dumps(args)))


def turn(*calls, plan="checking"):
    return NS(tool_calls=list(calls), tool_plan=plan, content=None)


def text(t):
    return NS(tool_calls=None, tool_plan=None, content=[NS(text=t)])


class Script:
    """Plays back pre-written model turns and records what the model was shown."""
    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def __call__(self, messages, tools, force=False):
        self.seen.append(list(messages))
        self.offered = getattr(self, "offered", []) + [([t["function"]["name"] for t in tools], force)]
        return self.turns.pop(0)


VERDICT = dict(diagnosis="network_degradation", action="dispatch_network", runbook="RB-02 Action",
               evidence=["dropped calls 3.4% vs 0.55% normal"], region="QC")


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    db = SQLiteDatabase(build(tmp_path_factory.mktemp("agent") / "demo.db", DEMO_INCIDENTS))
    return Task("Contacts in Quebec keep climbing. Roll back the patch?", db, "2026-11-26", PACK.schema_doc)


def test_full_investigation(task):
    script = Script(
        turn(call("query_data", sql="SELECT day, dropped_call_pct FROM network_daily WHERE region='QC'"),
             call("search_runbooks", query="network degradation action")),   # two tools in one turn
        turn(call("submit_verdict", **VERDICT)),
    )
    out = Agent(PACK, FakeIndex(), script).run(task)
    assert out["verdict"]["diagnosis"] == "network_degradation"
    assert out["tables_read"] == ["network_daily"]
    assert out["tool_calls"] == 3 and out["steps"] == 2
    # the model saw the real query result on its second turn
    tool_msgs = [m for m in script.seen[1] if m["role"] == "tool"]
    first_row = tool_msgs[0]["content"][0]["document"]["data"]["rows"][0]
    assert set(first_row) == {"day", "dropped_call_pct"}    # values arrive labelled with their column
    assert [e["type"] for e in out["events"]][-1] == "verdict"


def test_empty_result_is_flagged_and_not_counted_as_evidence(task):
    # the first live run filtered on region='Quebec' instead of 'QC', got nothing, and answered "healthy"
    script = Script(turn(call("query_data", sql="SELECT * FROM network_daily WHERE region='Quebec'")),
                    turn(call("submit_verdict", **VERDICT)))
    out = Agent(PACK, FakeIndex(), script).run(task)
    first_result = next(e for e in out["events"] if e["type"] == "tool_result")["result"]
    assert "0 rows" in first_result["note"]
    assert out["tables_read"] == []


def test_policy_guard_rejects_mismatched_action(task):
    wrong = {**VERDICT, "action": "rollback_release"}   # network problem, but "roll back the app"
    script = Script(turn(call("submit_verdict", **wrong)), turn(call("submit_verdict", **VERDICT)))
    out = Agent(PACK, FakeIndex(), script).run(task)
    first_result = next(e for e in out["events"] if e["type"] == "tool_result")["result"]
    assert "requires dispatch_network" in first_result["error"]
    assert out["verdict"]["action"] == "dispatch_network"


def test_write_attempt_is_refused_and_agent_continues(task):
    script = Script(turn(call("query_data", sql="DELETE FROM changes")), turn(call("submit_verdict", **VERDICT)))
    out = Agent(PACK, FakeIndex(), script).run(task)
    first_result = next(e for e in out["events"] if e["type"] == "tool_result")["result"]
    assert "read-only" in first_result["error"] and out["verdict"]


def test_plain_text_answer_gets_one_reminder(task):
    out = Agent(PACK, FakeIndex(), Script(text("It's the network."), turn(call("submit_verdict", **VERDICT)))).run(task)
    assert out["verdict"] and out["steps"] == 2
    out = Agent(PACK, FakeIndex(), Script(text("network"), text("still network"))).run(task)
    assert out["verdict"] is None and out["steps"] == 2   # reminded once, then stops


def test_bad_tool_and_bad_arguments_are_reported(task):
    broken = NS(id="x", function=NS(name="query_data", arguments="{not json"))
    out = Agent(PACK, FakeIndex(), Script(turn(call("make_coffee"), broken), turn(call("submit_verdict", **VERDICT)))).run(task)
    errors = [e["result"]["error"] for e in out["events"] if e["type"] == "tool_result" and "error" in e["result"]]
    assert "unknown tool" in errors[0] and "bad arguments" in errors[1]


def test_step_limit_stops_a_looping_agent(task, monkeypatch):
    monkeypatch.setattr(agent_mod, "MAX_STEPS", 3)
    loop = Script(*[turn(call("query_data", sql="SELECT 1"))] * 5)   # even ignores the forced last turn
    out = Agent(PACK, FakeIndex(), loop).run(task)
    assert out["verdict"] is None and out["steps"] == 3 and out["events"][-1]["type"] == "gave_up"


def test_last_turn_offers_only_submit_verdict_and_forces_it(task, monkeypatch):
    # busy-on in the first eval ignored the budget warning and ran out of turns with no answer
    monkeypatch.setattr(agent_mod, "MAX_STEPS", 4)
    script = Script(*[turn(call("query_data", sql="SELECT 1"))] * 3, turn(call("submit_verdict", **VERDICT)))
    out = Agent(PACK, FakeIndex(), script).run(task)
    assert out["verdict"] and out["steps"] == 4
    assert script.offered[-1] == (["submit_verdict"], True)          # last turn: one tool, must be called
    assert all(force is False and len(names) == 3 for names, force in script.offered[:-1])
    assert "last turn" in script.seen[-1][-1]["content"]


def test_budget_warning_before_the_limit(task, monkeypatch):
    # the first live run on real FCC data kept searching and ran out of turns without an answer
    monkeypatch.setattr(agent_mod, "MAX_STEPS", 5)
    script = Script(*[turn(call("query_data", sql="SELECT 1"))] * 2, turn(call("submit_verdict", **VERDICT)))
    out = Agent(PACK, FakeIndex(), script).run(task)
    assert out["verdict"] and out["steps"] == 3
    warning = next(e for e in out["events"] if e["type"] == "budget_warning")
    assert "3 turns left" in warning["text"]
    assert "3 turns left" in script.seen[2][-1]["content"]    # the model saw it on its third turn
    assert script.seen[2][-1]["role"] == "user"


def test_prompt_is_built_from_the_pack_and_the_database(task):
    p = system_prompt(PACK, task)
    assert "Today is Thursday 2026-11-26" in p
    assert "latest full day is Wednesday 2026-11-25" in p   # busy-on got lost looking for data from "today"
    assert all(d in p for d in PACK.diagnoses) and all(a in p for a in PACK.actions)
    assert "network_daily(region, day, dropped_call_pct" in p   # real schema from the database
    assert "'QC' = Quebec" in p                                 # codes, so it doesn't filter on 'Quebec'


# ---- incident memory: a hint, never evidence ----

def with_memory(script, works=True):
    from test_approval import FakeMemory
    memory = FakeMemory(works)
    return Agent(PACK, FakeIndex(), script, memory=memory), memory


LOOK_BACK = call("search_past_incidents", query="dropped calls in Quebec")
LOOK_NOW = call("query_data", sql="SELECT day, dropped_call_pct FROM network_daily WHERE region='QC'")


def results(out, name):
    return [e["result"] for e in out["events"] if e["type"] == "tool_result" and e["name"] == name]


def test_agent_can_look_up_past_incidents(task):
    script = Script(turn(LOOK_BACK), turn(LOOK_NOW), turn(call("submit_verdict", **VERDICT)))
    agent, memory = with_memory(script)
    out = agent.run(task)
    assert out["status"] == "awaiting_approval"
    assert "old1" in results(out, "search_past_incidents")[0]["past_incidents"][0]["text"]
    assert memory.asked == [("dropped calls in Quebec", f"on {task.today}: {task.question}")]   # skips its own re-runs
    assert out["tables_read"] == ["network_daily"]       # a past incident does not count as data checked


def test_verdict_from_memory_alone_is_refused(task):
    script = Script(turn(LOOK_BACK), turn(call("submit_verdict", **VERDICT)),
                    turn(LOOK_NOW), turn(call("submit_verdict", **VERDICT)))
    out = with_memory(script)[0].run(task)
    first, second = results(out, "submit_verdict")
    assert "not evidence" in first["error"] and second["status"] == "queued for human approval"


def test_unreachable_memory_does_not_stop_the_investigation(task):
    script = Script(turn(LOOK_BACK), turn(LOOK_NOW), turn(call("submit_verdict", **VERDICT)))
    out = with_memory(script, works=False)[0].run(task)
    assert out["status"] == "awaiting_approval"
    assert "could not be reached" in results(out, "search_past_incidents")[0]["note"]


def test_without_memory_the_tool_and_prompt_are_unchanged(task):   # so eval scores stay comparable
    script = Script(turn(call("submit_verdict", **VERDICT)))
    Agent(PACK, FakeIndex(), script).run(task)
    assert script.offered[0][0] == ["query_data", "search_runbooks", "submit_verdict"]
    assert script.seen[0][0]["content"] == system_prompt(PACK, task)
