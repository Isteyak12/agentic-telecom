"""Web backend tests: replay and live runs, live progress, decisions. No Cohere calls."""
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from agentic_telecom import web
from agentic_telecom.actions import ActionLog
from agentic_telecom.agent import Agent
from agentic_telecom.domains.telecom import PACK
from test_agent import VERDICT, FakeIndex, Script, call, task, text, turn  # noqa: F401  (task is a fixture)

CASES = [{"id": "demo-qc", "question": "Quebec contacts climbing. Roll back?", "region": "QC", "group": "v1 demo"},
         {"id": "quiet-on", "question": "All OK in Ontario?", "region": "ON", "group": "quiet control"}]
RECORDING = {"demo-qc": {"case": "demo-qc", "verdict": VERDICT, "events": [
    {"type": "tool_call", "name": "query_data", "args": {"sql": "SELECT 1"}},
    {"type": "tool_result", "name": "query_data", "result": {"rows": [{"x": 1}]}},
    {"type": "verdict", **VERDICT}]}}


@pytest.fixture
def client(tmp_path, task, monkeypatch):
    monkeypatch.setattr(web, "REPLAY_DELAY_S", 0)
    script = Script(turn(call("submit_verdict", **VERDICT)), text("What happened: network fault in QC."))
    log = ActionLog(tmp_path / "actions.db")
    service = web.Service(CASES, lambda case_id: (task, "network_degradation", ()),
                          lambda: Agent(PACK, FakeIndex(), script, log), RECORDING, log, live=True)
    return TestClient(web.create_app(service)), service


def wait(c, run_id, until=("awaiting_approval", "no_verdict", "error")):
    for _ in range(100):
        run = c.get(f"/api/runs/{run_id}").json()
        if run["status"] in until:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run stuck: {run}")


def test_page_and_case_list(client):
    c, _ = client
    assert c.get("/").status_code == 200 and "<html" in c.get("/").text.lower()
    for path in ("/favicon.ico", "/static/favicon-32.png", "/static/apple-touch-icon.png"):
        r = c.get(path)
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    cases = c.get("/api/cases").json()
    assert [(x["id"], x["recorded"]) for x in cases] == [("demo-qc", True), ("quiet-on", False)]


def test_replay_run_then_approve(client):
    c, service = client
    run = c.post("/api/runs", json={"case_id": "demo-qc", "mode": "replay"}).json()
    done = wait(c, run["id"])
    assert done["status"] == "awaiting_approval" and done["verdict"]["action"] == "dispatch_network"
    decided = c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "demo-operator"}).json()
    assert decided["status"] == "approved"
    assert c.get("/api/decisions").json()[0]["decided_by"] == "demo-operator"


def test_live_run_streams_events_and_writes_summary(client):
    c, _ = client
    run = c.post("/api/runs", json={"case_id": "quiet-on", "mode": "live"}).json()
    wait(c, run["id"])
    lines = c.get(f"/api/runs/{run['id']}/events").text.strip().split("\n\n")
    events = [json.loads(chunk[6:]) for chunk in lines if chunk.startswith("data: ")]
    assert [e["type"] for e in events] == ["plan", "tool_call", "tool_result", "verdict"]
    assert lines[-1].startswith("event: status")                        # stream ends with the final status
    done = c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "Sam", "note": "ok"}).json()
    assert done["status"] == "approved" and done["summary"].startswith("What happened")


def test_page_is_told_whether_the_incident_was_remembered(client):
    from test_approval import FakeMemory
    c, service = client
    replay = c.post("/api/runs", json={"case_id": "demo-qc", "mode": "replay"}).json()
    live = c.post("/api/runs", json={"case_id": "quiet-on", "mode": "live"}).json()
    service.agent().memory = memory = FakeMemory()
    result = {}
    for run in (replay, live):
        wait(c, run["id"])
        result[run["mode"]] = c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "Sam"}).json()
    assert result["replay"]["remembered"] is None       # a replay is not a new incident
    assert result["live"]["remembered"] is True and len(memory.saved) == 1


@pytest.mark.parametrize("public", ["0", "1"])
def test_public_site_never_gets_a_memory(monkeypatch, public):
    from dataclasses import replace
    monkeypatch.setenv("AGENTIC_TELECOM_PUBLIC", public)
    monkeypatch.setattr("agentic_telecom.memory.settings", replace(web.settings, backboard_api_key="test-key"))
    monkeypatch.setattr("agentic_telecom.tools.search.cohere_index", lambda pack: FakeIndex())
    monkeypatch.setattr("agentic_telecom.agent.cohere_chat", lambda *a: None)
    assert (web.default_service().make_agent().memory is None) == (public == "1")


def test_bad_requests_get_clear_errors(client, tmp_path, task):
    c, service = client
    assert c.post("/api/runs", json={"case_id": "nope"}).status_code == 404
    assert c.post("/api/runs", json={"case_id": "quiet-on", "mode": "replay"}).status_code == 400   # no recording
    assert c.post("/api/runs", json={"case_id": "demo-qc", "mode": "turbo"}).status_code == 400
    assert c.get("/api/runs/nope").status_code == 404
    run = c.post("/api/runs", json={"case_id": "demo-qc"}).json()          # replay is the default
    wait(c, run["id"])
    assert c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": " "}).status_code == 400
    c.post(f"/api/runs/{run['id']}/decision", json={"approved": False, "by": "Sam"})
    assert c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "Sam"}).status_code == 409


def test_dashboard_shows_each_demo_incident_against_runbook_limits(client):
    c, _ = client
    d = c.get("/api/cases/demo-qc/dashboard").json()          # the fixture's world is the v1 demo
    assert d["kind"] == "telecom" and len(d["days"]) == 14
    r = {x["id"]: x for x in d["regions"]}
    over = lambda region, m: r[region]["metrics"][m]["values"][-1] > r[region]["metrics"][m]["limit"]
    assert over("QC", "dropped_call_pct") and over("ON", "chat_error_pct") and over("BC", "avg_bill")
    assert not over("AB", "dropped_call_pct") and not over("AB", "avg_bill")
    assert [x for x in r if r[x]["alert"]] == ["BC", "QC"]   # the rule fires on jumps only (ON's drop is missed)
    assert any(ch["change"] == "v5.2 canary" for ch in r["ON"]["changes"])
    assert c.get("/api/cases/nope/dashboard").status_code == 404


def test_dashboard_agrees_with_the_eval_baseline(client, task):
    from agentic_telecom.evals import baseline
    c, _ = client
    for region in c.get("/api/cases/demo-qc/dashboard").json()["regions"]:
        assert region["alert"] == (baseline(task.db.path, region["id"]) == "app_regression")


def test_live_mode_can_be_off(client):
    c, service = client
    service.live = False
    r = c.post("/api/runs", json={"case_id": "quiet-on", "mode": "live"})
    assert r.status_code == 400 and "replay" in r.json()["detail"]


def test_public_demo_does_not_save_visitors_decisions(client):
    c, service = client
    service.public = True
    assert c.get("/api/info").json()["public"] is True
    run = c.post("/api/runs", json={"case_id": "demo-qc", "mode": "replay"}).json()
    wait(c, run["id"])
    done = c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "stranger", "note": "hi"}).json()
    assert done["status"] == "approved"                     # the visitor still sees their decision
    assert service.log.all() == [] and c.get("/api/decisions").json() == []


def test_decision_text_is_length_limited(client):
    c, _ = client
    run = c.post("/api/runs", json={"case_id": "demo-qc"}).json()
    wait(c, run["id"])
    assert c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "x" * 61}).status_code == 422
    assert c.post(f"/api/runs/{run['id']}/decision", json={"approved": True, "by": "Sam", "note": "x" * 201}).status_code == 422


def test_runs_per_visitor_are_rate_limited(client, monkeypatch):
    c, service = client
    monkeypatch.setattr(web, "RUNS_PER_MINUTE", 3)
    for _ in range(3):
        assert service.start("demo-qc", "replay", visitor="1.2.3.4")
    with pytest.raises(web.HTTPException) as e:
        service.start("demo-qc", "replay", visitor="1.2.3.4")
    assert e.value.status_code == 429
    assert service.start("demo-qc", "replay", visitor="5.6.7.8")    # someone else is not blocked
    service._starts["1.2.3.4"][0] -= 61                                # a minute later: allowed again
    assert service.start("demo-qc", "replay", visitor="1.2.3.4")


def test_rate_limit_uses_the_real_visitor_behind_cloudfront(client, monkeypatch):
    c, service = client
    monkeypatch.setattr(web, "RUNS_PER_MINUTE", 1)
    start = lambda xff: c.post("/api/runs", json={"case_id": "demo-qc"}, headers={"X-Forwarded-For": xff}).status_code
    service.public = True
    assert start("1.1.1.1") == 200 and start("2.2.2.2") == 200     # two visitors, same proxy
    assert start("9.9.9.9, 1.1.1.1") == 429                         # a faked first entry does not help
    service.public = False                                          # no proxy: the header is ignored
    assert start("3.3.3.3") == 200 and start("4.4.4.4") == 429


def test_too_many_runs_in_progress_are_refused(client, monkeypatch):
    c, service = client
    monkeypatch.setattr(web, "MAX_ACTIVE", 2)
    service.replay_pool.submit = lambda *a: None          # runs never finish
    service.start("demo-qc", "replay", visitor="a")
    service.start("demo-qc", "replay", visitor="b")
    with pytest.raises(web.HTTPException) as e:
        service.start("demo-qc", "replay", visitor="c")
    assert e.value.status_code == 429 and "busy" in e.value.detail


def test_many_people_can_watch_replays_at_once(client, monkeypatch):
    c, service = client
    everyone = threading.Barrier(web.MAX_ACTIVE, timeout=5)      # opens only if all replays run together
    monkeypatch.setattr(service, "_work", lambda run: (everyone.wait(), setattr(run, "status", "awaiting_approval")))
    runs = [service.start("demo-qc", "replay", visitor=str(i)) for i in range(web.MAX_ACTIVE)]
    for run in runs:
        wait(c, run.id)


def test_old_finished_runs_are_forgotten(client, monkeypatch):
    c, service = client
    monkeypatch.setattr(web, "MAX_KEPT", 3)
    monkeypatch.setattr(web, "RUNS_PER_MINUTE", 100)
    service.replay_pool.submit = lambda *a: None
    runs = [service.start("demo-qc", "replay", visitor="a") for _ in range(3)]
    runs[0].status = runs[1].status = "awaiting_approval"            # finished
    newest = service.start("demo-qc", "replay", visitor="a")
    assert list(service.runs) == [runs[1].id, runs[2].id, newest.id]   # oldest finished one dropped
    assert runs[2].id in service.runs                                  # a running one is never dropped


def test_a_crash_shows_as_an_error_not_a_hang(client):
    c, service = client
    service.make_agent = lambda: (_ for _ in ()).throw(RuntimeError("Cohere is down"))
    run = c.post("/api/runs", json={"case_id": "quiet-on", "mode": "live"}).json()
    done = wait(c, run["id"])
    assert done["status"] == "error" and "Cohere is down" in done["error"]
