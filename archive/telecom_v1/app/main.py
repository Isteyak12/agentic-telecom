import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

load_dotenv()

from . import agent  # noqa: E402  (needs env loaded first)
from .cases import CASES, daily_contacts, dashboard_rule  # noqa: E402
from .data import DB_PATH, build  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="DriftScout")
if not DB_PATH.exists():
    build()


class RunReq(BaseModel):
    question: str
    mode: str = "auto"


class ApproveReq(BaseModel):
    region: str
    diagnosis: str
    action: str
    summary: str = ""
    approved_by: str = "on-call"


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/overview")
def overview():
    eval_path = ROOT / "eval_results.json"
    return {
        "live": bool(os.getenv("COHERE_API_KEY")),
        "model": agent.MODEL,
        "regions": [{"region": c["region"], "daily": daily_contacts(c["region"]), "dashboard": dashboard_rule(c["region"])} for c in CASES],
        "examples": [{"region": c["region"], "question": c["question"], "replay": agent.has_replay(c["question"])} for c in CASES],
        "eval": json.loads(eval_path.read_text()) if eval_path.exists() else None,
    }


@app.post("/api/run")
def run(req: RunReq):
    def stream():
        for ev in agent.run(req.question, req.mode):
            yield f"data: {json.dumps(ev, default=str)}\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/approve")
def approve(req: ApproveReq):
    """The human-in-the-loop step: only an approval writes an action, and it is logged."""
    db = sqlite3.connect(DB_PATH)
    db.execute("INSERT INTO actions VALUES (?,?,?,?,?,?)",
               (datetime.now().isoformat(timespec="seconds"), req.region, req.diagnosis, req.action, req.approved_by, req.summary))
    db.commit()
    rows = db.execute("SELECT * FROM actions ORDER BY ts DESC LIMIT 10").fetchall()
    db.close()
    return {"ok": True, "log": rows}
