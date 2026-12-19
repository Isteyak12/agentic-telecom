"""Runbook search: find the runbook passages that answer a question.

Three steps:
  1. Embed:  each runbook section becomes a vector (a "meaning fingerprint") with Cohere Embed.
  2. Qdrant: stores the vectors and returns the closest ones to the question's vector.
  3. Rerank: Cohere Rerank reads those candidates next to the question and puts the best on top.

Embedding is the only step that costs anything, so the index is saved under data/index/ and only
rebuilt when the runbooks or the embed model change.

Qdrant runs in local mode (a folder on disk, no server). Moving to a Qdrant server later
(Docker) only changes how the client is created.

The embedder and reranker are passed in, so tests use free fakes and never call Cohere.
"""
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from ..config import settings

COLLECTION = "runbooks"


@dataclass(frozen=True)
class Passage:
    runbook: str      # e.g. "RB-02"
    title: str        # e.g. "Network Degradation"
    section: str      # e.g. "Signs"
    text: str

    @property
    def full_text(self) -> str:
        """What gets embedded: the heading gives each section its context."""
        return f"{self.title} ({self.runbook}) - {self.section}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Embedder(Protocol):
    model: str
    def embed(self, texts: list[str], kind: str) -> list[list[float]]: ...   # kind: "document" or "query"


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]: ...


RETRIES = 4
WAIT_S = 7.0   # trial keys allow 10 calls/minute, so one call frees up about every 6 seconds


def with_retry(call, *args, **kwargs):
    """Call Cohere; if it says 'too many requests' (HTTP 429), wait and try again instead of failing."""
    from cohere.errors import TooManyRequestsError
    for attempt in range(RETRIES + 1):
        try:
            return call(*args, **kwargs)
        except TooManyRequestsError:
            if attempt == RETRIES:
                raise
            time.sleep(WAIT_S * (attempt + 1))   # wait a little longer each time


class CohereEmbedder:
    def __init__(self, client, model: str | None = None):
        self.client, self.model = client, model or settings.embed_model

    def embed(self, texts, kind):
        input_type = "search_document" if kind == "document" else "search_query"
        out = []
        for i in range(0, len(texts), 96):    # the API takes up to 96 texts per call
            resp = with_retry(self.client.embed, model=self.model, texts=texts[i:i + 96],
                              input_type=input_type, embedding_types=["float"])
            out += resp.embeddings.float_
        return out


class CohereReranker:
    def __init__(self, client, model: str | None = None):
        self.client, self.model = client, model or settings.rerank_model

    def rerank(self, query, documents, top_n):
        resp = with_retry(self.client.rerank, model=self.model, query=query, documents=documents, top_n=top_n)
        return [(r.index, r.relevance_score) for r in resp.results]


def load_passages(runbook_dir: Path) -> list[Passage]:
    """Split each runbook at its '## ' headings. Title line format: '# Name (RB-xx)'."""
    passages = []
    for path in sorted(Path(runbook_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        head = re.match(r"#\s+(.+?)\s+\((RB-\d+)\)", text)
        if not head:
            raise ValueError(f"{path.name}: first line must look like '# Name (RB-xx)'")
        title, rb = head.groups()
        for block in re.split(r"^## ", text, flags=re.M)[1:]:
            section, _, body = block.partition("\n")
            passages.append(Passage(rb, title, section.strip(), body.strip()))
    return passages


class RunbookIndex:
    def __init__(self, passages: list[Passage], embedder: Embedder, reranker: Reranker, folder: Path):
        self.passages, self.embedder, self.reranker = passages, embedder, reranker
        self.folder = Path(folder)
        self.embed_calls = 0   # how many times we paid for embedding documents (tests check the cache)
        self._client = None

    def _fingerprint(self) -> str:
        data = json.dumps([self.embedder.model] + [p.full_text for p in self.passages])
        return hashlib.sha256(data.encode()).hexdigest()

    def _open(self) -> QdrantClient:
        if self._client is None:
            self.folder.mkdir(parents=True, exist_ok=True)
            meta = self.folder / "meta.json"
            self._client = QdrantClient(path=str(self.folder / "qdrant"))
            fresh = meta.exists() and json.loads(meta.read_text())["fingerprint"] == self._fingerprint()
            if not (fresh and self._client.collection_exists(COLLECTION)):
                self._rebuild()
                meta.write_text(json.dumps({"fingerprint": self._fingerprint(), "model": self.embedder.model}))
        return self._client

    def _rebuild(self):
        vectors = self.embedder.embed([p.full_text for p in self.passages], kind="document")
        self.embed_calls += 1
        if self._client.collection_exists(COLLECTION):
            self._client.delete_collection(COLLECTION)
        self._client.create_collection(COLLECTION, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
        self._client.upsert(COLLECTION, points=[PointStruct(id=i, vector=v, payload={"i": i})
                                                for i, v in enumerate(vectors)])

    def search(self, question: str, candidates: int = 10, top_n: int = 3) -> list[Hit]:
        """Closest `candidates` passages by vector, then the best `top_n` by Rerank."""
        client = self._open()
        qvec = self.embedder.embed([question], kind="query")[0]
        found = client.query_points(COLLECTION, query=qvec, limit=candidates).points
        pool = [self.passages[p.payload["i"]] for p in found]
        ranked = self.reranker.rerank(question, [p.full_text for p in pool], top_n=min(top_n, len(pool)))
        return [Hit(pool[i], score) for i, score in ranked]

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None


def cohere_index(pack) -> RunbookIndex:
    """The real index for a domain pack, using Cohere and saved under data/index/<domain>/."""
    import cohere
    client = cohere.ClientV2(api_key=settings.cohere_api_key)
    return RunbookIndex(load_passages(pack.runbook_dir), CohereEmbedder(client), CohereReranker(client),
                        settings.data_dir / "index" / pack.name)
