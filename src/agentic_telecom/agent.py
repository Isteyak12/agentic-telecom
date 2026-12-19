"""The investigation agent: Cohere Command A calling our tools in a loop, run as a LangGraph graph.

    START -> think -> act -> think -> act -> ... -> (verdict) -> END
             (LLM)    (tools)

- think: the model reads everything so far and either calls tools or submits its verdict.
- act:   we run the tools it asked for and hand back the results.

The model never touches data directly; it can only ask for these three tools:
  query_data       read-only SQL (tools/sql.py)
  search_runbooks  Embed -> Qdrant -> Rerank (tools/search.py)
  submit_verdict   its final answer, checked against policy before it is accepted

Nothing is executed here. The verdict is only a proposal; the human-approval step comes next.

Everything domain-specific (diagnoses, actions, what the tables mean) comes from the domain pack
and the task, so the same agent runs on generated telecom data and on real FCC complaints.
"""
import json
import operator
import time
from dataclasses import dataclass
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import settings
from .domains.base import DomainPack
from .llm import with_retry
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


def system_prompt(pack: DomainPack, task: Task) -> str:
    causes = "\n".join(f"- {d}: {desc} Required action: {pack.action_for[d]}." for d, desc in pack.diagnoses.items())
    actions = "\n".join(f"- {a}: {desc}" for a, desc in pack.actions.items())
    codes = ", ".join(f"'{k}' = {v}" for k, v in pack.entities.items())
    return f"""You are the on-call operations analyst. {pack.description}
Today is {task.today}. When something moves in the data, you find out why and propose exactly one action.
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


ChatFn = Callable[[list, list], object]   # (messages, tools) -> Cohere-style assistant message


def cohere_chat(model: str | None = None) -> ChatFn:
    from .llm import client
    co, model = client(), model or settings.chat_model

    def chat(messages, tools):
        return with_retry(co.chat, model=model, messages=messages, tools=tools, temperature=0.1).message
    chat.model = model
    return chat


class Agent:
    def __init__(self, pack: DomainPack, index, chat: ChatFn):
        self.pack, self.index, self.chat = pack, index, chat
        self.tools = tool_specs(pack)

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
    def _think(self, state: State, task: Task) -> dict:
        if state["steps"] >= MAX_STEPS:
            return {"route": "end", "events": [{"type": "gave_up", "text": f"no verdict after {MAX_STEPS} steps"}]}
        new, events = [], []   # messages and events this turn adds
        if state["steps"] == MAX_STEPS - WARN_AT:   # budget warning, like a manager asking for an answer
            new.append({"role": "user", "content": f"Only {WARN_AT} turns left. Decide now: call submit_verdict "
                                                   "with the evidence you already have."})
            events.append({"type": "budget_warning", "text": new[-1]["content"]})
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

    def _act(self, state: State, task: Task) -> dict:
        messages, events, tables, verdict = [], [], [], None
        for call in state["messages"][-1]["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"])
                events.append({"type": "tool_call", "name": name, "args": args})
                result, read, accepted = self._run_tool(task, name, args)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                result, read, accepted = {"error": f"bad arguments: {e}"}, [], None
            verdict = verdict or accepted
            tables += read
            events.append({"type": "tool_result", "name": name, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": [{"type": "document",
                                          "document": {"data": json.loads(json.dumps(result, default=str))}}]})
        update = {"messages": messages, "events": events, "tables_read": tables, "route": "end" if verdict else "think"}
        if verdict:
            update["verdict"] = verdict
            update["events"] = events + [{"type": "verdict", **verdict}]
        return update

    def graph(self, task: Task):
        g = StateGraph(State)
        g.add_node("think", lambda s: self._think(s, task))
        g.add_node("act", lambda s: self._act(s, task))
        g.add_edge(START, "think")
        g.add_conditional_edges("think", lambda s: s["route"], {"act": "act", "think": "think", "end": END})
        g.add_conditional_edges("act", lambda s: s["route"], {"think": "think", "end": END})
        return g.compile()

    def run(self, task: Task) -> dict:
        start = time.time()
        first = {"messages": [{"role": "system", "content": system_prompt(self.pack, task)},
                              {"role": "user", "content": task.question}],
                 "events": [], "tables_read": [], "steps": 0, "route": "", "nudged": False, "verdict": None}
        final = self.graph(task).invoke(first, {"recursion_limit": 4 * MAX_STEPS})
        return {"verdict": final["verdict"], "tables_read": sorted(set(final["tables_read"])),
                "events": final["events"], "steps": final["steps"],
                "tool_calls": sum(e["type"] == "tool_call" for e in final["events"]),
                "seconds": round(time.time() - start, 1)}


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
    out = Agent(PACK, index, cohere_chat()).run(task)
    index.close()
    for e in out["events"]:
        _print(e)
    v = out["verdict"] or {}
    print(f"\nverdict:  {v.get('diagnosis')} -> {v.get('action')}   (right answer: {right})")
    for line in v.get("evidence", []):
        print(f"  - {line}")
    print(f"runbook:  {v.get('runbook')}")
    print(f"checked:  {out['tables_read']}   must check: {list(must)}   missing: {sorted(set(must) - set(out['tables_read']))}")
    print(f"{out['tool_calls']} tool calls, {out['steps']} model turns, {out['seconds']}s")
