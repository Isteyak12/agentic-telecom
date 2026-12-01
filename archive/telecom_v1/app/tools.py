"""The agent's tools: read-only SQL over support data, and runbook search (Cohere Embed -> Rerank)."""
import json
import math
import os
import re
import sqlite3
from pathlib import Path

from .data import DB_PATH, build

ROOT = Path(__file__).resolve().parent.parent
RUNBOOK_DIR = ROOT / "runbooks"
INDEX_PATH = ROOT / "data" / "runbook_index.json"
EMBED_MODEL = "embed-v4.0"
RERANK_MODEL = "rerank-v3.5"
MAX_ROWS = 60

DIAGNOSES = ["app_regression", "network_degradation", "billing_error", "healthy"]
ACTIONS = ["rollback_release", "dispatch_network", "fix_billing", "no_action"]


# ---------- SQL ----------

def run_sql(query: str) -> dict:
    """Run a single read-only SELECT. The connection itself is read-only, the regex is just a fast fail."""
    if not re.match(r"^\s*(select|with)\b", query, re.I) or ";" in query.strip().rstrip(";"):
        return {"error": "Only a single SELECT (or WITH ... SELECT) statement is allowed."}
    if not DB_PATH.exists():
        build()
    db = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        cur = db.execute(query)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as e:
        return {"error": str(e)}
    finally:
        db.close()
    out = {"columns": cols, "rows": rows[:MAX_ROWS]}
    if len(rows) > MAX_ROWS:
        out["truncated"] = f"showing first {MAX_ROWS} rows; aggregate with GROUP BY instead"
    return out


# ---------- Runbook retrieval ----------

def _chunks() -> list[dict]:
    """One chunk per '## ' section, prefixed with the runbook title so it stands alone."""
    out = []
    for f in sorted(RUNBOOK_DIR.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        for sec in re.split(r"\n(?=## )", text)[1:]:
            head, _, body = sec.partition("\n")
            out.append({"source": f"{title} > {head.lstrip('# ').strip()}", "text": body.strip()})
    return out


def _cohere():
    key = os.getenv("COHERE_API_KEY")
    if not key:
        return None
    import cohere
    return cohere.ClientV2(api_key=key)


def _index(co) -> list[dict]:
    chunks = _chunks()
    if INDEX_PATH.exists():
        cached = json.loads(INDEX_PATH.read_text())
        if [c["text"] for c in cached] == [c["text"] for c in chunks]:
            return cached
    res = co.embed(model=EMBED_MODEL, input_type="search_document", embedding_types=["float"],
                   texts=[f"{c['source']}\n{c['text']}" for c in chunks])
    for c, v in zip(chunks, res.embeddings.float_):
        c["vec"] = v
    INDEX_PATH.write_text(json.dumps(chunks))
    return chunks


def _cos(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def search_runbooks(query: str, top_n: int = 3) -> dict:
    """Two-stage retrieval: Embed recall (top 8) -> Rerank precision (top_n). Lexical fallback without a key."""
    co = _cohere()
    if co is None:
        words = set(re.findall(r"\w+", query.lower()))
        scored = sorted(_chunks(), key=lambda c: -len(words & set(re.findall(r"\w+", (c["source"] + c["text"]).lower()))))
        return {"retriever": "lexical-fallback", "results": [{"source": c["source"], "text": c["text"]} for c in scored[:top_n]]}

    idx = _index(co)
    qv = co.embed(model=EMBED_MODEL, input_type="search_query", embedding_types=["float"], texts=[query]).embeddings.float_[0]
    recall = sorted(idx, key=lambda c: -_cos(qv, c["vec"]))[:8]
    rr = co.rerank(model=RERANK_MODEL, query=query, top_n=top_n,
                   documents=[f"{c['source']}\n{c['text']}" for c in recall])
    return {"retriever": f"{EMBED_MODEL} -> {RERANK_MODEL}", "results": [
        {"source": recall[r.index]["source"], "text": recall[r.index]["text"], "score": round(r.relevance_score, 3)}
        for r in rr.results
    ]}


# ---------- Tool specs for Cohere chat ----------

SCHEMA_DOC = """contacts_hourly(region, ts, app_version, contacts, via_chat, via_phone, cat_network, cat_billing, cat_app, cat_other)
network_daily(region, day, dropped_call_pct, data_success_pct, sites_alarming)
app_daily(region, day, app_version, crash_free_pct, chat_error_pct, one_star_reviews)  -- chat_error_pct: in-app support chats that fail to start
billing_daily(region, day, invoices, avg_bill, credit_requests)
changes(region, ts, system, change, notes)  -- change log: app releases, network work, billing changes, IT incidents
ticket_samples(region, ts, channel, category, text)  -- verbatim customer messages
Regions are 'ON', 'QC', 'BC', 'AB'. ts is 'YYYY-MM-DD HH:MM', day is 'YYYY-MM-DD'."""

TOOLS = [
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run one read-only SQLite SELECT over support, network, app and billing data. Prefer aggregates (GROUP BY day or before/after a timestamp); "
                       f"at most {MAX_ROWS} rows are returned.\nTables:\n{SCHEMA_DOC}",
        "parameters": {"type": "object", "required": ["query"],
                       "properties": {"query": {"type": "string", "description": "A single SELECT statement"}}},
    }},
    {"type": "function", "function": {
        "name": "search_runbooks",
        "description": "Search the support operations runbooks for thresholds, policies and required actions.",
        "parameters": {"type": "object", "required": ["query"],
                       "properties": {"query": {"type": "string", "description": "What you need to know"}}},
    }},
    {"type": "function", "function": {
        "name": "submit_verdict",
        "description": "Submit the final diagnosis for human approval. Call exactly once, at the end.",
        "parameters": {"type": "object", "required": ["region", "diagnosis", "action", "evidence", "runbook"], "properties": {
            "region": {"type": "string", "enum": ["ON", "QC", "BC", "AB"]},
            "diagnosis": {"type": "string", "enum": DIAGNOSES},
            "action": {"type": "string", "enum": ACTIONS},
            "evidence": {"type": "array", "items": {"type": "string"},
                         "description": "2-4 short bullets, each citing a specific number you queried"},
            "runbook": {"type": "string", "description": "Runbook section that prescribes the action, e.g. 'RB-02 > Action'"},
        }},
    }},
]

EXECUTORS = {"run_sql": run_sql, "search_runbooks": search_runbooks}
