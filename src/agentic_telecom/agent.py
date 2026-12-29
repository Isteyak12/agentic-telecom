"""The investigation agent: Cohere Command A calling our tools in a loop, run as a LangGraph graph.

    START -> think -> act -> think -> act -> ... -> approve -> (approved) summarize -> record -> END
             (LLM)    (tools)                     (PAUSE:      (LLM, no tools)      (decision log)
                                                   a human      (rejected) ---------^
                                                   decides)

- think:     the model reads everything so far and either calls tools or submits its verdict.
- act:       we run the tools it asked for and hand back the results.
- approve:   the run stops and waits for a person (LangGraph interrupt).
- summarize: after approval only, the model writes the root-cause summary for the record.
- record:    the decision (approved or rejected, by whom, why) goes into the decision log and,
             if incident memory is on, into the memory for later incidents (memory.py).

The model never touches data directly; it can only ask for these tools:
  query_data       read-only SQL (tools/sql.py)
  search_runbooks  Embed -> Qdrant -> Rerank (tools/search.py)
  submit_verdict   its final answer, checked against policy before it is accepted
  search_past_incidents   only when incident memory is on: what people decided before (memory.py)

Nothing is executed here. The verdict is only a proposal, and only a person can approve it.

Everything domain-specific (diagnoses, actions, what the tables mean) comes from the domain pack
and the task, so the same agent runs on generated telecom data and on real FCC complaints.
"""
import json
import operator
import time
import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Annotated, Callable, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .actions import ActionLog
from .config import settings
from .domains.base import DomainPack
from .llm import with_retry
from .memory import IncidentMemory, headline
from .tools.sql import Database

MAX_STEPS = 15   # model turns before we stop it; Command A Plus uses ~1 tool per turn, ~8-12 turns
WARN_AT = 3      # turns left when the agent is told to decide


@dataclass
class Task:
    question: str
    db: Database
    today: str            # "now" in the data, e.g. "2026-11-26"
    notes: str            # what the tables and columns mean


class State(TypedDict):
    messages: Annotated[list, operator.add]     # the conversation with the model (Cohere format)
    events: Annotated[list, operator.add]       # what happened, step by step (for the UI and the eval)
    tables_read: Annotated[list, operator.add]  # tables the agent's SQL actually read
    steps: int
    route: str
    nudged: bool
    verdict: dict | None
    decision: dict | None   # the human's answer: {"approved": bool, "by": str, "note": str}
    summary: str            # root-cause summary, written only after approval


def system_prompt(pack: DomainPack, task: Task) -> str:
    causes = "\n".join(f"- {d}: {desc} Required action: {pack.action_for[d]}." for d, desc in pack.diagnoses.items())
    actions = "\n".join(f"- {a}: {desc}" for a, desc in pack.actions.items())
    codes = ", ".join(f"'{k}' = {v}" for k, v in pack.entities.items())
    today = date.fromisoformat(task.today)
    last = today - timedelta(days=1)
    return f"""You are the on-call operations analyst. {pack.description}
Today is {today:%A} {today}. The data covers the days before today: the latest full day is {last:%A} {last}.
When something moves in the data, you find out why and propose exactly one action.
A human approves every action; never say an action was carried out.

How to investigate:
1. Check the data before believing any explanation, including the one in the question. People often guess wrong.
2. Always compare: look at the whole period by day, and compare the most recent days with the earliest
   days (the baseline). Say how much each metric moved and when the change started.
3. Check the health of every possible cause below that the data covers, not only the one the question suggests.
4. Never call a number normal or abnormal without checking its normal range: search the runbooks for it.
5. Look at what changed around that time and what customers said, if that data exists.
6. Search the runbooks for the required action, and cite the runbook you used.
Use aggregated SQL (GROUP BY day). Be efficient: usually 5-9 tool calls. You may call several tools at once.
Finish by calling submit_verdict exactly once.

Possible diagnoses:
{causes}

Actions:
{actions}

Data (SQLite):
{task.db.schema()}
If a table has a {pack.entity} column, its values are codes: {codes}.

What the data means:
{task.notes}"""


# Added to the prompt only when incident memory is on, so the eval's prompt stays as it was.
MEMORY_PROMPT = """

Past incidents:
You can also call search_past_incidents once, early on. A past incident is a hint about where to look, never
evidence: the cause may be different this time, and a REJECTED one shows what a person turned down. Confirm
everything in today's data. If a past incident is relevant, say in your evidence how today compares with it."""

MEMORY_TOOL = {"type": "function", "function": {
    "name": "search_past_incidents",
    "description": "Search earlier incidents that a person approved or rejected. Hints only, not evidence.",
    "parameters": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "the symptoms and the region, in plain words"}}}}}


def tool_specs(pack: DomainPack) -> list[dict]:
    def fn(name, description, properties, required):
        return {"type": "function", "function": {"name": name, "description": description, "parameters": {
            "type": "object", "properties": properties, "required": required}}}
    return [
        fn("query_data", "Run one read-only SQLite SELECT. At most 200 rows come back, so aggregate.",
           {"sql": {"type": "string", "description": "a single SELECT statement"}}, ["sql"]),
        fn("search_runbooks", "Search the operations runbooks for thresholds, policies and required actions.",
           {"query": {"type": "string", "description": "what you need to know"}}, ["query"]),
        fn("submit_verdict", "Submit your final diagnosis and proposed action for human approval. Call once, at the end.", {
            "diagnosis": {"type": "string", "enum": list(pack.diagnoses)},
            "action": {"type": "string", "enum": list(pack.actions)},
            "evidence": {"type": "array", "items": {"type": "string"},
                         "description": "2-4 short bullets, each with a specific number you queried"},
            "runbook": {"type": "string", "description": "runbook that prescribes the action, e.g. 'RB-02 Action'"},
            "region": {"type": "string", "description": f"the {pack.entity} this is about, if any"},
        }, ["diagnosis", "action", "evidence", "runbook"]),
    ]


ChatFn = Callable[..., object]   # (messages, tools, force=False) -> Cohere-style assistant message


def cohere_chat(model: str | None = None) -> ChatFn:
    from cohere.errors import BadRequestError
    from .llm import client
    co, model = client(), model or settings.chat_model

    def chat(messages, tools, force=False):
        extra = {"tools": tools} if tools else {}   # the summary call uses no tools
        if force:   # must call one of the tools offered
            try:
                return with_retry(co.chat, model=model, messages=messages, temperature=0.1,
                                  tool_choice="REQUIRED", **extra).message
            except BadRequestError:   # a model that doesn't support tool_choice: ask normally
                pass
        return with_retry(co.chat, model=model, messages=messages, temperature=0.1, **extra).message
    chat.model = model
    return chat


SUMMARY_PROMPT = """The proposed action was approved by {by}{note}. It has not been carried out yet.
Write the root-cause summary for the incident record, in plain English, under 150 words, with these headings:
What happened / Root cause / Evidence (numbers you queried) / Approved action / Follow-ups.
Use only facts from this investigation."""


class Agent:
    """Investigates, then pauses for a human decision.

        start(task)            -> runs until it has a proposal, then waits ("awaiting_approval")
        decide(run_id, ...)    -> a person approves or rejects; approved runs get a root-cause summary
        status(run_id)         -> where a run is

    The pause uses a LangGraph interrupt with a checkpointer, so a waiting run is saved and resumed
    where it stopped. (In memory for now; the app step can swap in a database-backed checkpointer.)
    """

    def __init__(self, pack: DomainPack, index, chat: ChatFn, log: ActionLog | None = None,
                 memory: IncidentMemory | None = None):
        """memory is off unless given. The eval never gives one: past answers would spoil the score."""
        self.pack, self.index, self.chat = pack, index, chat
        self.tools = tool_specs(pack)
        self._log, self._tasks = log, {}
        self.memory = memory if memory and memory.enabled else None
        if self.memory:
            self.tools = self.tools + [MEMORY_TOOL]
        self.app = self._graph().compile(checkpointer=InMemorySaver())

    @property
    def log(self) -> ActionLog:
        if self._log is None:   # created on first decision, so read-only uses (evals) never touch data/actions.db
            self._log = ActionLog()
        return self._log

    # ---- tools ----
    def _run_tool(self, task: Task, name: str, args: dict) -> tuple[dict, list[str], dict | None]:
        """Returns (result for the model, tables read, accepted verdict or None)."""
        if name == "query_data":
            r = task.db.query(args["sql"])
            if not r.ok():
                return {"error": r.error}, [], None
            out = {"rows": [dict(zip(r.columns, row)) for row in r.rows]}   # each value next to its column name
            if r.truncated:
                out["note"] = "truncated at 200 rows; aggregate instead"
            if not r.rows:   # empty is not evidence: say so, and don't count the tables as checked
                out["note"] = "0 rows matched. Check your filter values first, e.g. SELECT DISTINCT <column> FROM <table>."
                return out, [], None
            return out, sorted(r.tables), None
        if name == "search_runbooks":
            hits = self.index.search(args["query"])
            return {"results": [{"runbook": h.passage.runbook, "section": h.passage.section, "text": h.passage.text,
                                 "score": round(h.score, 2)} for h in hits]}, [], None
        if name == "search_past_incidents" and self.memory:
            # a re-run of this same incident must not simply look up its own earlier answer
            found = self.memory.find(args["query"], skip=headline(task.today, task.question))
            if found is None:
                return {"past_incidents": [], "note": "Incident memory could not be reached. Continue without it."}, [], None
            return {"past_incidents": found, "note": "Hints only: confirm in today's data." if found
                    else "Nothing similar on record."}, [], None
        if name == "submit_verdict":
            d, a = args.get("diagnosis"), args.get("action")
            if d not in self.pack.diagnoses:
                return {"error": f"unknown diagnosis {d!r}"}, [], None
            if a != self.pack.action_for[d]:   # policy guard: the action must follow from the diagnosis
                return {"error": f"rejected: policy says {d} requires {self.pack.action_for[d]}, not {a}. "
                                 "Fix the diagnosis or the action and submit again."}, [], None
            if not args.get("evidence"):
                return {"error": "rejected: give at least one piece of evidence with a number"}, [], None
            return {"status": "queued for human approval"}, [], args
        return {"error": f"unknown tool {name!r}"}, [], None

    # ---- graph nodes ----
    def _task(self, config) -> Task:
        return self._tasks[config["configurable"]["thread_id"]]

    def _think(self, state: State, config) -> dict:
        if state["steps"] >= MAX_STEPS:
            return {"route": "end", "events": [{"type": "gave_up", "text": f"no verdict after {MAX_STEPS} steps"}]}
        new, events = [], []   # messages and events this turn adds
        if state["steps"] == MAX_STEPS - WARN_AT:   # budget warning, like a manager asking for an answer
            new.append({"role": "user", "content": f"Only {WARN_AT} turns left. Decide now: call submit_verdict "
                                                   "with the evidence you already have."})
            events.append({"type": "budget_warning", "text": new[-1]["content"]})
        final_turn = state["steps"] == MAX_STEPS - 1
        if final_turn:   # last chance: only submit_verdict is offered, and it must be called
            tools = [t for t in self.tools if t["function"]["name"] == "submit_verdict"]
            new.append({"role": "user", "content": "This is your last turn. Call submit_verdict now with your best "
                                                   "diagnosis from the evidence you have."})
            events.append({"type": "final_turn", "text": new[-1]["content"]})
            msg = self.chat(state["messages"] + new, tools, force=True)
        else:
            msg = self.chat(state["messages"] + new, self.tools)
        update = {"steps": state["steps"] + 1}

        if msg.tool_calls:
            calls = [{"id": tc.id, "type": "function",
                      "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                     for tc in msg.tool_calls]
            reply = {"role": "assistant", "tool_calls": calls}
            if msg.tool_plan:   # older models write a plan first; newer ones (Command A Plus) reject the field
                reply["tool_plan"] = msg.tool_plan
                events.append({"type": "plan", "text": msg.tool_plan})
            new.append(reply)   # must stay last: the act node reads its tool calls
            update["route"] = "act"
        else:
            text = "".join(getattr(c, "text", "") or "" for c in (msg.content or []))
            events.append({"type": "answer", "text": text})
            if state["nudged"]:
                update["route"] = "end"
            else:   # it answered in plain text; remind it once to use submit_verdict
                new += [{"role": "assistant", "content": text or "(no answer)"},
                        {"role": "user", "content": "Please finish by calling submit_verdict."}]
                update["route"], update["nudged"] = "think", True
        return {**update, "messages": new, "events": events}

    def _act(self, state: State, config) -> dict:
        task = self._task(config)
        messages, events, tables, verdict = [], [], [], None
        used_memory = any(c["function"]["name"] == "search_past_incidents"
                          for m in state["messages"] for c in m.get("tool_calls", []))
        for call in state["messages"][-1]["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"])
                events.append({"type": "tool_call", "name": name, "args": args})
                result, read, accepted = self._run_tool(task, name, args)
                if accepted and used_memory and not (state["tables_read"] or tables):
                    result, accepted = {"error": "rejected: a past incident is not evidence. Query today's data "
                                                 "first, then submit again."}, None
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                result, read, accepted = {"error": f"bad arguments: {e}"}, [], None
            verdict = verdict or accepted
            tables += read
            events.append({"type": "tool_result", "name": name, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": [{"type": "document",
                                          "document": {"data": json.loads(json.dumps(result, default=str))}}]})
        update = {"messages": messages, "events": events, "tables_read": tables, "route": "approve" if verdict else "think"}
        if verdict:
            update["verdict"] = verdict
            update["events"] = events + [{"type": "verdict", **verdict}]
        return update

    def _approve(self, state: State) -> dict:
        # The run stops here and is saved. It continues only when decide() supplies a human's answer.
        decision = interrupt({"verdict": state["verdict"], "tables_read": sorted(set(state["tables_read"]))})
        return {"decision": decision, "events": [{"type": "decision", **decision}],
                "route": "summarize" if decision["approved"] else "record"}

    def _summarize(self, state: State) -> dict:
        d = state["decision"]
        ask = SUMMARY_PROMPT.format(by=d["by"], note=f' (note: "{d["note"]}")' if d.get("note") else "")
        msg = self.chat(state["messages"] + [{"role": "user", "content": ask}], [])   # no tools: just write
        text = "".join(getattr(c, "text", "") or "" for c in (msg.content or [])).strip()
        return {"summary": text, "events": [{"type": "summary", "text": text}]}

    def _record(self, state: State, config) -> dict:
        d, task = state["decision"], self._task(config)
        self.log.record(config["configurable"]["thread_id"], task.question, state["verdict"],
                        d["approved"], d["by"], d.get("note", ""), state.get("summary", ""))
        event = {"type": "recorded", "approved": d["approved"]}
        if self.memory:   # after the log: the log is the record, memory is a bonus
            event["remembered"] = self.memory.save(config["configurable"]["thread_id"], task.today, task.question,
                                                   state["verdict"], d["approved"], d.get("note", ""))
        return {"events": [event]}

    def _graph(self) -> StateGraph:
        g = StateGraph(State)
        for name in ("think", "act", "approve", "summarize", "record"):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "think")
        g.add_conditional_edges("think", lambda s: s["route"], {"act": "act", "think": "think", "end": END})
        g.add_conditional_edges("act", lambda s: s["route"], {"think": "think", "approve": "approve"})
        g.add_conditional_edges("approve", lambda s: s["route"], {"summarize": "summarize", "record": "record"})
        g.add_edge("summarize", "record")
        g.add_edge("record", END)
        return g

    # ---- public API ----
    def _config(self, run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": 4 * MAX_STEPS}

    def start(self, task: Task, run_id: str | None = None, on_event: Callable[[dict], None] | None = None) -> dict:
        """Investigate until there is a proposal (or the agent gives up). Nothing is approved here.
        on_event is called with each event as it happens (the web page shows them live)."""
        run_id = run_id or uuid.uuid4().hex[:12]
        self._tasks[run_id] = task
        first = {"messages": [{"role": "system", "content": system_prompt(self.pack, task) + (MEMORY_PROMPT if self.memory else "")},
                              {"role": "user", "content": task.question}],
                 "events": [], "tables_read": [], "steps": 0, "route": "", "nudged": False,
                 "verdict": None, "decision": None, "summary": ""}
        began = time.time()
        # stream_mode="updates": one item per finished node, so events arrive step by step
        for update in self.app.stream(first, self._config(run_id), stream_mode="updates"):
            for node, values in update.items():
                if on_event and node != "__interrupt__":
                    for event in (values or {}).get("events", []):
                        on_event(event)
        return {**self.status(run_id), "seconds": round(time.time() - began, 1)}

    def decide(self, run_id: str, approved: bool, by: str, note: str = "") -> dict:
        """A person's decision on a waiting run. Approved: summary + log. Rejected: log only."""
        if run_id not in self._tasks:
            raise KeyError(f"unknown run {run_id!r}")
        if not by.strip():
            raise ValueError("a decision needs the name of the person making it")
        if self.status(run_id)["status"] != "awaiting_approval":
            raise ValueError(f"run {run_id} is not waiting for a decision")
        self.app.invoke(Command(resume={"approved": bool(approved), "by": by.strip(), "note": note.strip()}),
                        self._config(run_id))
        return self.status(run_id)

    def status(self, run_id: str) -> dict:
        snap = self.app.get_state(self._config(run_id))
        s = snap.values
        if snap.next:
            status = "awaiting_approval"
        elif s.get("decision"):
            status = "approved" if s["decision"]["approved"] else "rejected"
        else:
            status = "no_verdict"
        return {"run_id": run_id, "status": status, "verdict": s.get("verdict"), "decision": s.get("decision"),
                "summary": s.get("summary", ""), "tables_read": sorted(set(s.get("tables_read", []))),
                "events": s.get("events", []), "steps": s.get("steps", 0),
                "tool_calls": sum(e["type"] == "tool_call" for e in s.get("events", []))}

    def run(self, task: Task) -> dict:
        """Investigate and stop at the proposal: what the eval scores. Same as start()."""
        return self.start(task)


def task_for(case_id: str) -> tuple[Task, str, tuple]:
    """A generated scenario id (e.g. 'demo-qc') or a real FCC case ('fcc:vz-2024-09').
    Returns the task, the right diagnosis, and the tables a good analyst checks."""
    from .tools.sql import SQLiteDatabase
    from .domains.telecom import PACK
    if case_id.startswith("fcc:"):
        from .domains.telecom import real_fcc
        case = real_fcc.BY_ID[case_id[4:]]
        path = real_fcc.build_db(real_fcc.fetch(case), settings.data_dir / "worlds" / f"fcc-{case.id}.db")
        return Task(case.question, SQLiteDatabase(path), str(case.today), real_fcc.NOTES), case.diagnosis, ("complaints_daily",)
    from .domains.telecom.generator import END
    from .domains.telecom.scenarios import BY_ID
    s = BY_ID[case_id]
    path = s.build_world(settings.data_dir / "worlds")
    return Task(s.question, SQLiteDatabase(path), END.strftime("%Y-%m-%d"), PACK.schema_doc), s.diagnosis, s.must_check


def _print(e: dict):
    if e["type"] == "tool_call":
        detail = " ".join(str(e["args"].get("sql") or e["args"].get("query") or "").split())
        print(f"  -> {e['name']}: {detail[:160]}")
    elif e["type"] == "tool_result" and "error" in e["result"]:
        print(f"     ! {e['result']['error']}")
    elif e["type"] == "plan":
        print(f"  plan: {e['text']}")
    elif e["type"] in ("answer", "gave_up"):
        print(f"  {e['type']}: {e['text']}")


if __name__ == "__main__":   # python -m agentic_telecom.agent demo-qc   (or fcc:vz-2024-09)
    import sys
    from .domains.telecom import PACK
    from .tools.search import cohere_index
    task, right, must = task_for(sys.argv[1])
    index = cohere_index(PACK)
    print(f"Q: {task.question}\n")
    agent = Agent(PACK, index, cohere_chat(), memory=IncidentMemory())
    out = agent.start(task)
    for e in out["events"]:
        _print(e)
    v = out["verdict"] or {}
    print(f"\nverdict:  {v.get('diagnosis')} -> {v.get('action')}   (right answer: {right})")
    for line in v.get("evidence", []):
        print(f"  - {line}")
    print(f"runbook:  {v.get('runbook')}")
    print(f"checked:  {out['tables_read']}   must check: {list(must)}   missing: {sorted(set(must) - set(out['tables_read']))}")
    print(f"{out['tool_calls']} tool calls, {out['steps']} model turns, {out['seconds']}s")
    if out["status"] == "awaiting_approval":
        answer = input("\nApprove this action? [y/N] ").strip().lower()
        who = input("Your name: ").strip() or "operator"
        note = input("Note (optional): ").strip()
        done = agent.decide(out["run_id"], answer == "y", who, note)
        print(f"\n{done['status']} by {who}; logged in {agent.log.path}")
        if done["summary"]:
            print(f"\n--- root-cause summary ---\n{done['summary']}")
    index.close()
