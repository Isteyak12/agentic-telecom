"""The on-call agent: a Cohere tool-use loop that streams events, records them, and can replay them."""
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterator

from .tools import EXECUTORS, TOOLS

MODEL = os.getenv("COHERE_MODEL", "command-a-03-2025")
MAX_STEPS = 12
TRACE_DIR = Path(__file__).resolve().parent.parent / "traces"

SYSTEM = """You are DriftScout, the on-call support operations analyst at a mobile carrier with four regions (ON, QC, BC, AB).
When support contact volume moves, you find out why and propose one action. The date is 2026-11-26.

A change in contact volume alone never tells you what happened. Before deciding, gather evidence:
1. Contacts per day for the region (last 7-10 days), when it changed, and which reason (cat_*) and channel moved.
2. Health of each system that could cause it: network_daily, app_daily, billing_daily.
3. What changed: the changes log for that region.
4. What customers actually said: ticket_samples for that region since the change.
5. The runbook that covers what you found (search_runbooks), for thresholds and the required action.

Diagnoses:
- app_regression: an app release broke something customers rely on (app health worse; contacts can fall if support itself is broken) -> rollback_release
- network_degradation: network KPIs worsened, network contacts up -> dispatch_network
- billing_error: a billing change produced wrong or unexpected charges, billing contacts up -> fix_billing
- healthy: within normal ranges; short, explained spike -> no_action

Use aggregated SQL (GROUP BY substr(ts,1,10)). Be efficient: usually 4-7 tool calls.
Finish by calling submit_verdict exactly once. Never claim an action was executed: a human approves it."""


def _key(question: str) -> str:
    return hashlib.sha1(" ".join(question.lower().split()).encode()).hexdigest()[:12]


def has_replay(question: str) -> bool:
    return (TRACE_DIR / f"{_key(question)}.json").exists()


def run(question: str, mode: str = "auto") -> Iterator[dict]:
    """mode: 'live' (Cohere), 'replay' (recorded run), 'auto' (live, falling back to replay on any failure)."""
    if mode == "replay" or (mode == "auto" and not os.getenv("COHERE_API_KEY")):
        yield from _replay(question)
        return
    events = []
    try:
        for ev in _live(question):
            events.append(ev)
            yield ev
    except Exception as e:  # network, auth, rate limit: keep the demo alive
        if mode == "live" or not has_replay(question):
            yield {"type": "error", "text": f"{type(e).__name__}: {e}"}
            return
        yield {"type": "notice", "text": f"Live call failed ({type(e).__name__}); replaying the last recorded run."}
        yield from _replay(question)
        return
    if any(ev["type"] == "verdict" for ev in events):
        TRACE_DIR.mkdir(exist_ok=True)
        (TRACE_DIR / f"{_key(question)}.json").write_text(json.dumps({"question": question, "events": events}, indent=1))


def _replay(question: str) -> Iterator[dict]:
    path = TRACE_DIR / f"{_key(question)}.json"
    if not path.exists():
        yield {"type": "error", "text": "No COHERE_API_KEY and no recorded run for this question. Run it live once to record it."}
        return
    for ev in json.loads(path.read_text())["events"]:
        time.sleep(0.35 if ev["type"] != "done" else 0)
        yield {**ev, "source": "replay"} if ev["type"] == "done" else ev


def _live(question: str) -> Iterator[dict]:
    import cohere
    co = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    t0, calls = time.time(), 0

    for _ in range(MAX_STEPS):
        res = co.chat(model=MODEL, messages=messages, tools=TOOLS, temperature=0.1)
        msg = res.message
        if not msg.tool_calls:
            text = "".join(c.text for c in (msg.content or []) if getattr(c, "text", None))
            yield {"type": "answer", "text": text}
            break
        if msg.tool_plan:
            yield {"type": "plan", "text": msg.tool_plan}
        messages.append({"role": "assistant", "tool_plan": msg.tool_plan, "tool_calls": msg.tool_calls})

        verdict = None
        for tc in msg.tool_calls:
            calls += 1
            name, args = tc.function.name, json.loads(tc.function.arguments or "{}")
            yield {"type": "tool_call", "name": name, "args": args}
            if name == "submit_verdict":
                verdict, result = args, {"status": "queued for human approval"}
            elif name in EXECUTORS:
                result = EXECUTORS[name](**args)
                yield {"type": "tool_result", "name": name, "result": result}
            else:
                result = {"error": f"unknown tool {name}"}
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": [{"type": "document", "document": {"data": json.loads(json.dumps(result, default=str))}}]})
        if verdict:
            yield {"type": "verdict", **verdict}
            break

    yield {"type": "done", "source": "live", "model": MODEL, "tool_calls": calls, "seconds": round(time.time() - t0, 1)}
