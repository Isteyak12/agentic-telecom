"""Web app: a FastAPI backend and one page (static/index.html).

    GET  /                          the page
    GET  /api/info                  live mode available? which model?
    GET  /api/cases                 the incidents you can investigate
    GET  /api/cases/{id}/dashboard  the ops dashboard for that incident's data (no AI)
    POST /api/runs                  start a run {case_id, mode: "replay" | "live"}
    GET  /api/runs/{id}             where a run is
    GET  /api/runs/{id}/events      live progress (Server-Sent Events)
    POST /api/runs/{id}/decision    approve or reject {approved, by, note}
    GET  /api/decisions             the decision log

Runs go to background workers (thread pools), so the page never waits on a 30-second request.
At most WORKERS live runs call Cohere at once (the trial key allows 10 calls/minute). Replays have
their own pool: they call nothing, so up to MAX_ACTIVE people can watch one at the same time.

Two modes:
  replay  plays back a recorded eval run (evals/results/). Free, no key, always works: the default.
  live    runs the agent on Cohere for real. Only when a key is set and ALLOW_LIVE is on.

Public mode (AGENTIC_TELECOM_PUBLIC=1, for the hosted demo): anyone can press Approve, so a
visitor's decision is shown back to that visitor only and never written to the shared decision log.
Limits apply everywhere: runs per visitor per minute, runs in progress, runs kept in memory.

Start it:  python -m agentic_telecom.web    then open http://localhost:8000
"""
import asyncio
import json
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .actions import ActionLog
from .config import ROOT, settings

WORKERS = 2
REPLAY_DELAY_S = 0.6     # pause between replayed steps, so people can follow along
RUNS_PER_MINUTE = 30     # per visitor (by IP address; people on one Wi-Fi often share an address)
MAX_ACTIVE = 10          # runs still going at once, across all visitors
MAX_KEPT = 100           # runs kept in memory; the oldest finished ones are dropped first
STATIC = Path(__file__).parent / "static"


@dataclass
class Run:
    id: str
    case_id: str
    mode: str
    question: str
    events: list = field(default_factory=list)
    status: str = "running"          # running | awaiting_approval | approved | rejected | no_verdict | error
    verdict: dict | None = None
    summary: str = ""
    error: str = ""
    remembered: bool | None = None   # saved to incident memory? None = memory is off (or a replay)
    started: float = field(default_factory=time.time)

    def view(self) -> dict:
        return {"id": self.id, "case_id": self.case_id, "mode": self.mode, "question": self.question,
                "status": self.status, "verdict": self.verdict, "summary": self.summary, "error": self.error,
                "remembered": self.remembered,
                "events": len(self.events), "seconds": round(time.time() - self.started, 1)}


def load_recordings(model: str) -> dict[str, dict]:
    """Recorded eval runs for one model: case id -> saved row (with every event)."""
    path = ROOT / "evals" / "results" / f"{model}.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["case"]: r for r in rows if not r.get("error")}


class Service:
    """Everything the endpoints do, without HTTP, so it is easy to test."""

    def __init__(self, cases: list[dict], task_for, make_agent, recordings: dict, log: ActionLog, live: bool,
                 public: bool = False):
        self.cases = {c["id"]: c for c in cases}
        self.task_for, self.make_agent, self.recordings, self.log = task_for, make_agent, recordings, log
        self.live, self.public = live, public
        self.runs: dict[str, Run] = {}        # oldest first (dicts keep insertion order)
        self._starts: dict[str, deque] = defaultdict(deque)   # visitor -> times of their recent runs
        self._limit_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="live")
        self.replay_pool = ThreadPoolExecutor(max_workers=MAX_ACTIVE, thread_name_prefix="replay")
        self._agent, self._agent_lock = None, threading.Lock()
        self._dashboards: dict[str, dict] = {}

    def agent(self):
        with self._agent_lock:   # created once, on the first live run
            if self._agent is None:
                self._agent = self.make_agent()
            return self._agent

    def start(self, case_id: str, mode: str, visitor: str = "local") -> Run:
        case = self.cases.get(case_id)
        if case is None:
            raise HTTPException(404, f"unknown case {case_id!r}")
        if mode == "live" and not self.live:
            raise HTTPException(400, "live mode is off here (no API key, or disabled); use replay")
        if mode == "replay" and case_id not in self.recordings:
            raise HTTPException(400, f"no recording for {case_id}; use live")
        if mode not in ("live", "replay"):
            raise HTTPException(400, "mode must be 'live' or 'replay'")
        with self._limit_lock:
            self._check_limits(visitor)
            run = Run(uuid.uuid4().hex[:12], case_id, mode, case["question"])
            self.runs[run.id] = run
            self._forget_old_runs()
        (self.pool if mode == "live" else self.replay_pool).submit(self._work, run)
        return run

    def _check_limits(self, visitor: str):
        now, recent = time.time(), self._starts[visitor]
        while recent and now - recent[0] > 60:
            recent.popleft()
        if len(recent) >= RUNS_PER_MINUTE:
            raise HTTPException(429, f"at most {RUNS_PER_MINUTE} runs a minute; try again shortly")
        if sum(r.status == "running" for r in self.runs.values()) >= MAX_ACTIVE:
            raise HTTPException(429, "busy: many runs in progress; try again in a minute")
        recent.append(now)
        for v in [v for v, times in self._starts.items() if not times or now - times[-1] > 60]:   # keep the table small
            del self._starts[v]

    def _forget_old_runs(self):
        for run_id in [r.id for r in self.runs.values() if r.status != "running"][:max(0, len(self.runs) - MAX_KEPT)]:
            del self.runs[run_id]

    def _work(self, run: Run):
        try:
            if run.mode == "replay":
                rec = self.recordings[run.case_id]
                for event in rec["events"]:
                    time.sleep(REPLAY_DELAY_S if event["type"] in ("tool_call", "plan") else 0.05)
                    run.events.append(event)
                run.verdict = rec.get("verdict")
                run.status = "awaiting_approval" if run.verdict else "no_verdict"
            else:
                task, _, _ = self.task_for(run.case_id)
                out = self.agent().start(task, run.id, on_event=run.events.append)
                run.verdict, run.status = out["verdict"], out["status"]
        except Exception as e:   # shown on the page instead of a silent hang
            run.status, run.error = "error", f"{type(e).__name__}: {str(e)[:300]}"
            run.events.append({"type": "error", "text": run.error})

    def decide(self, run_id: str, approved: bool, by: str, note: str) -> Run:
        run = self.get(run_id)
        if run.status != "awaiting_approval":
            raise HTTPException(409, f"run is {run.status}, not waiting for a decision")
        if not by.strip():
            raise HTTPException(400, "say who is deciding")
        if run.mode == "live":
            out = self.agent().decide(run_id, approved, by, note)
            run.summary, run.status = out["summary"], out["status"]
            run.events += [e for e in out["events"] if e["type"] in ("decision", "summary", "recorded")]
            run.remembered = next((e.get("remembered") for e in out["events"] if e["type"] == "recorded"), None)
        else:   # replay: logged like a real decision (not on the public demo); no summary without a live model
            if not self.public:
                self.log.record(run_id, run.question, run.verdict, approved, by.strip(), note.strip(),
                                "(replay: summaries are written in live mode)" if approved else "")
            run.status = "approved" if approved else "rejected"
            run.events.append({"type": "decision", "approved": approved, "by": by.strip(), "note": note.strip()})
        return run

    def dashboard(self, case_id: str) -> dict:
        """What an ops dashboard shows for this incident's data: daily series per region, the
        dashboard rule's status, runbook thresholds and the change log. No AI involved."""
        if case_id not in self.cases:
            raise HTTPException(404, f"unknown case {case_id!r}")
        if case_id not in self._dashboards:
            task, _, _ = self.task_for(case_id)
            self._dashboards[case_id] = build_dashboard(task.db.path)
        return self._dashboards[case_id]

    def get(self, run_id: str) -> Run:
        if run_id not in self.runs:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return self.runs[run_id]


# Runbook thresholds (RB-04 "Normal ranges", RB-03 "Signs"), drawn as reference lines.
THRESHOLDS = {"dropped_call_pct": 0.8, "chat_error_pct": 2.0}
BILL_LIMIT = 1.05   # average bill more than 5% above the 7-day average = billing incident sign
RULE_JUMP = 0.25    # the dashboard rule: last 2 days vs. the 7 before


def _rule(values: list[float]) -> dict:
    """The dashboard rule on a daily series: change of the last 2 days vs. the 7 before.
    Same rule as the eval baseline (evals.baseline): only a jump raises an alert."""
    recent, base = sum(values[-2:]) / 2, sum(values[-9:-2]) / 7
    change = recent / base - 1
    return {"change": round(change, 3), "alert": change > RULE_JUMP}


def build_dashboard(db_path: Path) -> dict:
    import sqlite3
    db = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        tables = {t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "complaints_daily" in tables:   # real FCC data: one national series per category
            rows = db.execute("SELECT day, category, sum(n) FROM complaints_daily GROUP BY day, category ORDER BY day").fetchall()
            days = sorted({d for d, _, _ in rows})
            by = {(d, c): n for d, c, n in rows}
            cats = {c: [by.get((d, c), 0) for d in days] for c in ("network", "billing", "other")}
            total = [sum(cats[c][i] for c in cats) for i in range(len(days))]
            return {"kind": "fcc", "days": days, "regions": [{
                "id": "US", "name": "United States (FCC complaints)", "last": total[-1], **_rule(total),
                "reasons": cats, "metrics": {}, "changes": []}]}

        days = [d for (d,) in db.execute("SELECT DISTINCT day FROM network_daily ORDER BY day")]
        regions = []
        for (region,) in db.execute("SELECT DISTINCT region FROM network_daily ORDER BY region"):
            daily = db.execute("SELECT substr(ts,1,10) d, sum(contacts), sum(cat_network), sum(cat_billing), sum(cat_app), "
                               "sum(cat_other) FROM contacts_hourly WHERE region=? GROUP BY d ORDER BY d", (region,)).fetchall()
            contacts = [r[1] for r in daily]
            reasons = {name: [r[i] for r in daily] for i, name in enumerate(("network", "billing", "app", "other"), start=2)}
            kpi = lambda sql: [v for (v,) in db.execute(sql, (region,))]
            bill = kpi("SELECT avg_bill FROM billing_daily WHERE region=? ORDER BY day")
            changes = [{"day": ts[:10], "ts": ts, "system": s, "change": c, "notes": n} for ts, s, c, n in db.execute(
                "SELECT ts, system, change, notes FROM changes WHERE region=? AND ts >= ? ORDER BY ts", (region, days[0]))]
            regions.append({
                "id": region, "last": contacts[-1], **_rule(contacts), "reasons": reasons, "changes": changes,
                "metrics": {
                    "dropped_call_pct": {"values": kpi("SELECT dropped_call_pct FROM network_daily WHERE region=? ORDER BY day"),
                                         "limit": THRESHOLDS["dropped_call_pct"], "limit_label": "RB-04 limit 0.8%"},
                    "chat_error_pct": {"values": kpi("SELECT chat_error_pct FROM app_daily WHERE region=? ORDER BY day"),
                                       "limit": THRESHOLDS["chat_error_pct"], "limit_label": "RB-04 limit 2%"},
                    "avg_bill": {"values": bill, "limit": round(sum(bill[:7]) / 7 * BILL_LIMIT, 2),
                                 "limit_label": "RB-03: +5% over baseline"},
                }})
        return {"kind": "telecom", "days": days, "regions": regions}
    finally:
        db.close()


class StartRun(BaseModel):
    case_id: str
    mode: str = "replay"


class Decision(BaseModel):
    approved: bool
    by: str = Field(max_length=60)
    note: str = Field("", max_length=200)


def visitor_address(request: Request, behind_proxy: bool) -> str:
    """Who is asking, for the rate limit. On the hosted demo requests come through CloudFront, which
    adds the visitor's address as the LAST entry of X-Forwarded-For; earlier entries are whatever the
    visitor sent, so they are ignored. Someone calling the server directly can fake the header:
    MAX_ACTIVE still limits them."""
    if behind_proxy:
        last = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        if last:
            return last[:64]
    return request.client.host if request.client else "unknown"


def create_app(service: Service) -> FastAPI:
    app = FastAPI(title="Agentic Telecom", description="On-call AI analyst with human approval, built on Cohere.")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)   # browsers ask for this path on their own
    def favicon():
        return FileResponse(STATIC / "favicon-32.png", media_type="image/png")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/info")
    def info():
        return {"live": service.live, "public": service.public, "model": settings.chat_model, "workers": WORKERS}

    @app.get("/api/cases")
    def cases():
        return [{**c, "recorded": c["id"] in service.recordings} for c in service.cases.values()]

    @app.get("/api/cases/{case_id}/dashboard")
    def dashboard(case_id: str):
        return service.dashboard(case_id)

    @app.post("/api/runs")
    def start(body: StartRun, request: Request):
        return service.start(body.case_id, body.mode, visitor_address(request, service.public)).view()

    @app.get("/api/runs/{run_id}")
    def status(run_id: str):
        return service.get(run_id).view()

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str):
        run = service.get(run_id)

        async def stream():
            sent = 0
            while True:
                while sent < len(run.events):   # new events since last time
                    yield f"data: {json.dumps(run.events[sent], default=str, ensure_ascii=False)}\n\n"
                    sent += 1
                if run.status != "running" and sent == len(run.events):
                    yield f"event: status\ndata: {json.dumps(run.view())}\n\n"
                    return
                await asyncio.sleep(0.25)
        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/api/runs/{run_id}/decision")
    def decide(run_id: str, body: Decision):
        return service.decide(run_id, body.approved, body.by, body.note).view()

    @app.get("/api/decisions")
    def decisions():
        if service.public:   # visitors' decisions are not stored; the page shows each visitor their own
            return []
        return list(reversed(service.log.all()))[:50]

    return app


def default_service() -> Service:
    from .agent import Agent, cohere_chat, task_for
    from .domains.telecom import PACK
    from .domains.telecom.real_fcc import CASES as REAL
    from .domains.telecom.scenarios import SCENARIOS
    from .evals import group

    cases = [{"id": s.id, "question": s.question, "region": s.region, "group": group(s.id)} for s in SCENARIOS]
    cases += [{"id": f"fcc:{c.id}", "question": c.question, "region": None, "group": group(f"fcc:{c.id}")} for c in REAL]

    def make_agent():
        from .memory import IncidentMemory
        from .tools.search import cohere_index
        memory = None if public else IncidentMemory()   # strangers must not write what the agent later reads
        return Agent(PACK, LockedIndex(cohere_index(PACK)), cohere_chat(), memory=memory)

    allow_live = os.getenv("AGENTIC_TELECOM_ALLOW_LIVE", "1") == "1"
    public = os.getenv("AGENTIC_TELECOM_PUBLIC", "0") == "1"
    return Service(cases, task_for, make_agent, load_recordings(settings.chat_model), ActionLog(),
                   live=settings.live and allow_live, public=public)


class LockedIndex:
    """Qdrant's local mode is a single-process file store: let one search through at a time."""
    def __init__(self, index):
        self.index, self.lock = index, threading.Lock()

    def search(self, *args, **kwargs):
        with self.lock:
            return self.index.search(*args, **kwargs)


if __name__ == "__main__":
    import uvicorn
    # HOST stays 127.0.0.1 (this computer only) unless set; the Docker image sets 0.0.0.0 so the
    # container's port can be published, and compose then publishes it to 127.0.0.1 only.
    uvicorn.run(create_app(default_service()), host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
