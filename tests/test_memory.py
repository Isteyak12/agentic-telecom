"""Incident memory, tested against a fake Backboard (no network, no key). One live test at the end."""
import json
import uuid

import httpx
import pytest

from agentic_telecom.config import settings
from agentic_telecom.memory import MAX_DISTANCE, IncidentMemory, incident_text

VERDICT = {"region": "QC", "diagnosis": "bad_release", "action": "rollback_release",
           "evidence": ["dropped calls doubled after release 4.2"]}


class FakeBackboard:
    """Answers in the same shape as the real API (copied from a real run)."""
    def __init__(self, scores=(), assistants=()):
        self.scores, self.assistants = scores, list(assistants)
        self.saved, self.keys = [], set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.keys.add(request.headers["X-API-Key"])
        path = request.url.path.removeprefix("/api")
        body = json.loads(request.content) if request.content else {}
        if path == "/assistants" and request.method == "GET":
            return httpx.Response(200, json=self.assistants)
        if path == "/assistants":
            self.assistants.append({"name": body["name"], "assistant_id": f"a{len(self.assistants) + 1}"})
            return httpx.Response(200, json=self.assistants[-1])
        if path.endswith("/memories/search"):
            hits = [{"id": str(i), "content": f"incident {i}", "score": s} for i, s in enumerate(self.scores)]
            return httpx.Response(200, json={"memories": hits[:body["limit"]], "total_count": len(hits)})
        if path.endswith("/memories"):
            self.saved.append((path, body["content"]))
            return httpx.Response(201, json={"success": True, "memory_id": "m1"})
        return httpx.Response(404)


def memory(handler) -> IncidentMemory:
    return IncidentMemory("test-key", transport=httpx.MockTransport(handler))


def test_text_carries_what_search_does_not_return():
    text = incident_text("run-7", "2026-11-26", "Why are calls dropping?", VERDICT, approved=False, note="wrong region")
    for part in ("run-7", "2026-11-26", "Why are calls dropping?", "QC", "bad_release", "rollback_release", "REJECTED",
                 "wrong region", "dropped calls doubled"):
        assert part in text
    assert "APPROVED" in incident_text("run-8", "2026-11-26", "q", VERDICT, approved=True)


def test_save_creates_the_notebook_once():
    fake = FakeBackboard()
    m = memory(fake)
    assert m.save("r1", "2026-11-26", "q1", VERDICT, True) and m.save("r2", "2026-11-26", "q2", VERDICT, True)
    assert len(fake.assistants) == 1 and len(fake.saved) == 2
    assert fake.keys == {"test-key"}


def test_an_existing_notebook_is_reused():
    fake = FakeBackboard(assistants=[{"name": "something else", "assistant_id": "x"},
                                     {"name": "agentic-telecom-incidents", "assistant_id": "ours"}])
    assert memory(fake).save("r1", "2026-11-26", "q", VERDICT, True)
    assert fake.saved[0][0] == "/assistants/ours/memories" and len(fake.assistants) == 2


def test_find_puts_closest_first_and_drops_weak_matches():
    found = memory(FakeBackboard(scores=(0.41, 0.2, MAX_DISTANCE + 0.1))).find("q")
    assert [m["distance"] for m in found] == [0.2, 0.41]
    assert memory(FakeBackboard()).find("q") == []   # checked, nothing there


def test_find_can_skip_earlier_runs_of_the_same_incident():
    m = memory(FakeBackboard(scores=(0.1, 0.2, 0.3, 0.4, 0.45)))   # texts are "incident 0", "incident 1", ...
    assert [f["text"] for f in m.find("q", skip="incident 0")] == ["incident 1", "incident 2", "incident 3"]


def broken_json(request):
    return httpx.Response(200, text="<html>maintenance</html>")


def no_connection(request):
    raise httpx.ConnectError("down", request=request)


@pytest.mark.parametrize("handler", [
    broken_json, no_connection, lambda r: httpx.Response(401), lambda r: httpx.Response(500),
    lambda r: httpx.Response(200, json={"unexpected": "shape"})])
def test_backboard_trouble_never_stops_the_agent(handler):
    m = memory(handler)
    assert m.save("r1", "2026-11-26", "q", VERDICT, True) is False
    assert m.find("q") is None   # None, not []: "could not check" is not "nothing similar"


def test_without_a_key_nothing_is_called(monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr("agentic_telecom.memory.settings", replace(settings, backboard_api_key=None))
    fake = FakeBackboard()
    m = IncidentMemory(transport=httpx.MockTransport(fake))
    assert not m.enabled and m.save("r1", "2026-11-26", "q", VERDICT, True) is False and m.find("q") is None
    assert not fake.keys


def test_a_badly_shaped_verdict_is_not_a_crash():
    assert memory(FakeBackboard()).save("r1", "2026-11-26", "q", {"evidence": [1]}, True) is False


@pytest.mark.live
@pytest.mark.skipif(not settings.backboard_api_key, reason="needs BACKBOARD_API_KEY")
def test_live_save_and_find():
    m = IncidentMemory(notebook=f"test-{uuid.uuid4().hex[:8]}")   # own notebook, deleted afterwards
    try:
        assert m.save("t1", "2026-11-26", "Why are calls dropping in Quebec since the tower software update?", VERDICT, True)
        assert m.save("t2", "2026-11-26", "Why is data slow in Ontario?",
                      {"region": "ON", "diagnosis": "fibre_cut", "action": "reroute_traffic"}, True)
        found = m.find("calls keep dropping in Quebec after an upgrade")
        assert found and "Incident t1" in found[0]["text"]
        print([(f["distance"], f["text"][:12]) for f in found])
        print("unrelated:", m.find("How do I bake sourdough bread?"))
    finally:
        if m._notebook_id:
            m._call("DELETE", f"/assistants/{m._notebook_id}")
