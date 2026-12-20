"""Runbook search tests. All use free fakes except the ones marked `live` (run with: pytest -m live)."""
import hashlib
import math
import re
import shutil

import pytest

from agentic_telecom.config import settings
from agentic_telecom.domains.telecom import PACK
from agentic_telecom.tools.search import RunbookIndex, cohere_index, load_passages


def _words(text):
    return re.findall(r"[a-z]+", text.lower())


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words end up close. Free and deterministic."""
    model = "fake-embed"

    def embed(self, texts, kind):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in _words(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
            n = math.sqrt(sum(x * x for x in v)) or 1
            out.append([x / n for x in v])
        return out


class FakeReranker:
    """Scores by how many question words appear in the passage."""
    def rerank(self, query, documents, top_n):
        q = set(_words(query))
        scores = [(i, len(q & set(_words(d))) / len(q)) for i, d in enumerate(documents)]
        return sorted(scores, key=lambda s: -s[1])[:top_n]


@pytest.fixture
def index(tmp_path):
    idx = RunbookIndex(load_passages(PACK.runbook_dir), FakeEmbedder(), FakeReranker(), tmp_path / "index")
    yield idx
    idx.close()


def test_runbooks_split_into_sections():
    passages = load_passages(PACK.runbook_dir)
    assert len(passages) == 14
    assert {p.runbook for p in passages} == {"RB-01", "RB-02", "RB-03", "RB-04", "RB-05"}
    assert all(p.text and p.section for p in passages)


def test_bad_runbook_heading_is_rejected(tmp_path):
    (tmp_path / "x.md").write_text("# No id here\n## Signs\ntext", encoding="utf-8")
    with pytest.raises(ValueError, match="RB-xx"):
        load_passages(tmp_path)


def test_search_finds_the_network_runbook(index):
    hits = index.search("dropped call rate above normal and backhaul NOC alarm", top_n=2)
    assert len(hits) == 2 and hits[0].passage.runbook == "RB-02"


def test_index_is_saved_and_reused(tmp_path):
    folder = tmp_path / "index"
    first = RunbookIndex(load_passages(PACK.runbook_dir), FakeEmbedder(), FakeReranker(), folder)
    first.search("refund")
    first.close()
    again = RunbookIndex(load_passages(PACK.runbook_dir), FakeEmbedder(), FakeReranker(), folder)
    again.search("refund")
    assert (first.embed_calls, again.embed_calls) == (1, 0)   # second run paid nothing
    again.close()


def test_index_rebuilds_when_runbooks_change(tmp_path):
    books = tmp_path / "runbooks"
    shutil.copytree(PACK.runbook_dir, books)
    idx = RunbookIndex(load_passages(books), FakeEmbedder(), FakeReranker(), tmp_path / "index")
    idx.search("refund")
    idx.close()
    (books / "extra.md").write_text("# Roaming (RB-06)\n## Action\nWaive roaming fees after outages.", encoding="utf-8")
    idx = RunbookIndex(load_passages(books), FakeEmbedder(), FakeReranker(), tmp_path / "index")
    assert idx.search("waive roaming fees", top_n=1)[0].passage.runbook == "RB-06"
    assert idx.embed_calls == 1
    idx.close()


def test_rate_limit_is_retried_not_fatal(monkeypatch):
    from cohere.errors import TooManyRequestsError
    from agentic_telecom import llm   # retry lives in llm.py, shared by search and the agent
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)   # don't actually wait in tests
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TooManyRequestsError(body={"message": "limited to 10 API calls / minute"})
        return "ok"

    assert llm.with_retry(flaky) == "ok" and len(calls) == 3

    def always_limited():
        raise TooManyRequestsError(body={})
    with pytest.raises(TooManyRequestsError):
        llm.with_retry(always_limited)


def test_dropped_connection_is_retried_but_bad_request_is_not(monkeypatch):
    import httpx
    from cohere.errors import BadRequestError
    from agentic_telecom import llm
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadError("An existing connection was forcibly closed by the remote host")
        return "ok"
    assert llm.with_retry(flaky) == "ok" and len(calls) == 2

    def bad():
        calls.append(1)
        raise BadRequestError(body={"message": "invalid request"})
    calls.clear()
    with pytest.raises(BadRequestError):
        llm.with_retry(bad)
    assert len(calls) == 1      # a bad request fails the same way every time: no point retrying


# ---- live tests: real Cohere calls (fractions of a cent). Run with: pytest -m live ----
QUESTIONS = [
    ("Calls keep dropping in Montreal and a backhaul alarm is open. What do we do?", "RB-02"),
    ("Mes appels coupent sans arrêt à Montréal, il y a une alarme sur le lien. Que faire?", "RB-02"),
    ("Customers were moved to a pricier plan without notice. How do we fix it?", "RB-03"),
    ("On m'a changé de forfait sans m'avertir et ma facture a augmenté.", "RB-03"),
    ("The new app version broke the support chat. Should we keep rolling it out?", "RB-01"),
    ("A contact-volume alert fired but it was over within an hour. Is it real?", "RB-04"),
    ("How much should we credit customers after an incident?", "RB-05"),
]


@pytest.mark.live
@pytest.mark.skipif(not settings.live, reason="needs COHERE_API_KEY")
@pytest.mark.parametrize("question, runbook", QUESTIONS, ids=[f"{rb}-{i}" for i, (_, rb) in enumerate(QUESTIONS)])
def test_live_search_finds_the_right_runbook(question, runbook):
    idx = cohere_index(PACK)
    try:
        assert idx.search(question, top_n=1)[0].passage.runbook == runbook
    finally:
        idx.close()
