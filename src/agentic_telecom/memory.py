"""Incident memory: finished incidents are saved to Backboard.io, so a later one can be compared with them.

Backboard is only the notebook here. Cohere still does all the thinking. We use two of its calls:
    save(...)  stores one decided incident as a short text
    find(...)  returns the past incidents closest in meaning to a question

Memory is a bonus, never a requirement: with no key, or when Backboard is down, save() returns False
and find() returns None, and the investigation carries on without it.

What leaves this computer: the question, its date, the diagnosis, the action, the evidence, the decision and its
note. The name of the person who decided stays in the local decision log (actions.py).
"""
import logging
import threading

import httpx

from .config import settings

URL = "https://app.backboard.io/api"
NOTEBOOK = "agentic-telecom-incidents"   # Backboard keeps memories inside a named "assistant"; this is ours
TIMEOUT_S = 10.0
MAX_DISTANCE = 0.5   # search scores are distances: lower = closer. Matches further than this are dropped
SEARCH_LIMIT = 20    # ask for extra, because some matches are dropped afterwards

log = logging.getLogger(__name__)


def headline(day: str, question: str) -> str:
    """What makes two runs the same incident: the same question on the same day."""
    return f"on {day}: {question}"


def incident_text(run_id: str, day: str, question: str, verdict: dict, approved: bool, note: str = "") -> str:
    """One incident as text. Search returns only the text, so the id, the date and the
    decision must be in it."""
    lines = [f"Incident {run_id} {headline(day, question)}",
             f"Region: {verdict.get('region') or 'not given'}",
             f"Diagnosis: {verdict['diagnosis']}",
             f"Proposed action: {verdict['action']}",
             f"Human decision: {'APPROVED' if approved else 'REJECTED'}"]
    if note:
        lines.append(f"Reviewer's note: {note}")
    if verdict.get("evidence"):
        lines.append("Evidence: " + "; ".join(str(e) for e in verdict["evidence"]))
    return "\n".join(lines)


class IncidentMemory:
    def __init__(self, api_key: str | None = None, notebook: str = NOTEBOOK, transport=None):
        """transport: tests pass a fake one, so they never touch the network."""
        self.api_key = api_key or settings.backboard_api_key
        self.notebook = notebook
        self._transport = transport
        self._http: httpx.Client | None = None
        self._notebook_id: str | None = None
        self._lock = threading.Lock()   # two runs at once must not create two notebooks

    @property
    def enabled(self) -> bool:
        return self.api_key is not None

    def save(self, run_id: str, day: str, question: str, verdict: dict, approved: bool, note: str = "") -> bool:
        """Store one decided incident. True if Backboard has it."""
        return self._try("save", lambda: self._call("POST", self._memories(), {
            "content": incident_text(run_id, day, question, verdict, approved, note)})) is not None

    def find(self, query: str, limit: int = 3, skip: str = "") -> list[dict] | None:
        """Similar past incidents, closest first: [{"text", "distance"}].
        skip: leave out incidents containing this text (the agent skips earlier runs of its own question).
        [] means nothing similar is on record; None means memory could not be checked."""
        found = self._try("find", lambda: [
            {"text": m["content"], "distance": round(m["score"], 3)}
            for m in self._call("POST", f"{self._memories()}/search", {"query": query, "limit": SEARCH_LIMIT})["memories"]])
        if found is None:
            return None
        close = [m for m in found if m["distance"] <= MAX_DISTANCE and not (skip and skip in m["text"])]
        return sorted(close, key=lambda m: m["distance"])[:limit]

    # ---- talking to Backboard ----

    def _try(self, what: str, work):
        """Run work(); any Backboard problem becomes None plus a log line, never a crash."""
        if not self.enabled:
            return None
        try:
            return work()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:   # network, bad status, unexpected answer
            log.warning("incident memory: %s failed (%s)", what, type(e).__name__)
            return None

    def _call(self, method: str, path: str, body: dict | None = None):
        if self._http is None:
            self._http = httpx.Client(base_url=URL, headers={"X-API-Key": self.api_key}, timeout=TIMEOUT_S,
                                      transport=self._transport)
        answer = self._http.request(method, path, json=body)
        answer.raise_for_status()
        return answer.json()

    def _memories(self) -> str:
        """The address of our notebook's memories. Finds the notebook by name, or creates it the first time."""
        with self._lock:
            if self._notebook_id is None:
                ours = [a for a in self._call("GET", "/assistants") if a["name"] == self.notebook]
                notebook = ours[0] if ours else self._call("POST", "/assistants", {
                    "name": self.notebook, "system_prompt": "Stores past network incidents."})
                self._notebook_id = notebook["assistant_id"]
            return f"/assistants/{self._notebook_id}/memories"
