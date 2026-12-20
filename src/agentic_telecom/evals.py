"""Eval runner: run the agent on every scenario and real case, score it, write a report.

Each case is scored three ways:
  diagnosis  right cause?
  action     right action? (follows from the diagnosis)
  evidence   did its SQL actually read the tables a careful analyst must check?
A case passes only if all three hold. "Right answer, wrong reasons" counts as a fail.

Baseline: the contact-volume dashboard rule from v1 ("contacts jumped >25%? blame the latest app
release; otherwise fine"), the first guess people make without investigating.

Results are saved after every case (evals/results/<model>.jsonl), so a run that stops (rate limit,
monthly quota, Ctrl+C) continues where it left off. Saved runs double as recordings for the demo.

    python -m agentic_telecom.evals                       # all cases, default model
    python -m agentic_telecom.evals --model command-a-03-2025 --only demo-on,demo-qc
    python -m agentic_telecom.evals --report              # rebuild evals/REPORT.md from saved results
"""
import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from .config import ROOT, settings
from .domains.telecom import PACK
from .domains.telecom.real_fcc import CASES as REAL
from .domains.telecom.scenarios import SCENARIOS

EVAL_DIR = ROOT / "evals"
RESULTS = EVAL_DIR / "results"


def case_ids() -> list[str]:
    return [s.id for s in SCENARIOS] + [f"fcc:{c.id}" for c in REAL]


def group(case_id: str) -> str:
    if case_id.startswith("fcc:"):
        return "real data (FCC)"
    tags = {s.id: s.tags for s in SCENARIOS}[case_id]
    for tag, name in [("demo", "v1 demo"), ("quiet", "quiet control"), ("multi", "several incidents"),
                      ("mild", "mild"), ("early", "caught early"), ("seed", "different noise")]:
        if tag in tags:
            return name
    if "red_herring" in tags and case_id.startswith("rh-"):
        return "red herring only"
    return "one clear incident"


def baseline(db_path: Path, region: str | None) -> str:
    """The dashboard rule. Last 2 days vs. the 7 before: a jump over 25% gets blamed on the app,
    anything else looks fine. region=None means national FCC data."""
    db = sqlite3.connect(db_path)
    try:
        if region:
            rows = db.execute("SELECT sum(contacts) FROM contacts_hourly WHERE region=? "
                              "GROUP BY substr(ts,1,10) ORDER BY substr(ts,1,10)", (region,)).fetchall()
        else:
            rows = db.execute("SELECT sum(n) FROM complaints_daily GROUP BY day ORDER BY day").fetchall()
    finally:
        db.close()
    days = [v for (v,) in rows]
    change = (sum(days[-2:]) / 2) / (sum(days[-9:-2]) / 7) - 1
    return "app_regression" if change > 0.25 else "healthy"


def score(out: dict, right: str, must: tuple) -> dict:
    v = out.get("verdict") or {}
    missing = sorted(set(must) - set(out.get("tables_read", [])))
    diagnosis_ok = v.get("diagnosis") == right
    action_ok = v.get("action") == PACK.action_for[right]
    return {"diagnosis": v.get("diagnosis"), "action": v.get("action"), "right": right,
            "diagnosis_ok": diagnosis_ok, "action_ok": action_ok, "evidence_ok": not missing, "missing": missing,
            "passed": diagnosis_ok and action_ok and not missing}


def load(model: str) -> dict[str, dict]:
    path = RESULTS / f"{model}.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["case"]: r for r in rows if not r.get("error")}   # errored cases are retried next time


def run(model: str, ids: list[str], make_agent, task_for, log=print) -> dict[str, dict]:
    """Run the cases that have no saved result yet. make_agent() -> Agent; task_for(id) -> (task, right, must)."""
    done = load(model)
    todo = [i for i in ids if i not in done]
    log(f"{model}: {len(done)} cases already saved, {len(todo)} to run")
    RESULTS.mkdir(parents=True, exist_ok=True)
    agent = make_agent() if todo else None
    for n, case_id in enumerate(todo, 1):
        task, right, must = task_for(case_id)
        row = {"case": case_id, "model": model, "group": group(case_id),
               "baseline": baseline(task.db.path, _region(case_id))}
        started = time.time()
        try:
            out = agent.run(task)
            row |= score(out, right, must)
            row |= {"tool_calls": out["tool_calls"], "steps": out["steps"], "tables_read": out["tables_read"],
                    "verdict": out["verdict"], "events": out["events"]}
        except Exception as e:   # keep going; this case is retried on the next run
            row |= {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        row["seconds"] = round(time.time() - started, 1)
        with (RESULTS / f"{model}.jsonl").open("a", encoding="utf-8", newline="\n") as f:   # Unix line endings, like the rest of the repo
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        mark = "ERROR" if row.get("error") else ("pass" if row["passed"] else "FAIL")
        log(f"[{n}/{len(todo)}] {case_id:16} {mark:5} {row.get('diagnosis')} (right: {right}) "
            f"{row.get('tool_calls', 0)} calls {row['seconds']}s")
        if row.get("error"):
            log(f"      {row['error']}")
        else:
            done[case_id] = row
    return done


def _region(case_id: str) -> str | None:
    if case_id.startswith("fcc:"):
        return None
    return {s.id: s.region for s in SCENARIOS}[case_id]


def report(models: list[str] | None = None) -> str:
    """Markdown report from all saved results."""
    models = models or sorted(p.stem for p in RESULTS.glob("*.jsonl"))
    results = {m: load(m) for m in models}
    ids = case_ids()
    pct = lambda a, b: f"{a}/{b} ({100 * a // b}%)" if b else "-"

    lines = ["# Eval report", "",
             "Generated by `python -m agentic_telecom.evals --report`. A case **passes** only when the diagnosis, the action "
             "and the evidence are all right (the agent's SQL must have read the tables a careful analyst checks).", "",
             "## Summary", "", "| | " + " | ".join(models) + " | dashboard rule |", "|---|" + "---|" * (len(models) + 1)]
    for label, key in [("cases run", None), ("passed (all three)", "passed"), ("right diagnosis", "diagnosis_ok"),
                       ("right evidence", "evidence_ok")]:
        cells = []
        for m in models:
            rs = [results[m][i] for i in ids if i in results[m]]
            cells.append(str(len(rs)) if key is None else pct(sum(r[key] for r in rs), len(rs)))
        by_case = {}   # the rule doesn't depend on the model: one result per case, from whichever model ran it
        for m in models:
            by_case |= {i: r for i, r in results[m].items() if i not in by_case}
        base = list(by_case.values())
        base_cell = (str(len(base)) if key is None else
                     pct(sum(r["baseline"] == r["right"] for r in base), len(base)) if key in ("passed", "diagnosis_ok") else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {base_cell} |")
    for m in models:
        rs = list(results[m].values())
        if rs:
            lines.append(f"\n{m}: {sum(r['tool_calls'] for r in rs) / len(rs):.1f} tool calls and "
                         f"{sum(r['seconds'] for r in rs) / len(rs):.0f}s per case on average (trial key: 10 calls/minute).")

    lines += ["", "## By group", "", "| group | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    by_group = defaultdict(list)
    for i in ids:
        by_group[group(i)].append(i)
    for g, members in by_group.items():
        cells = []
        for m in models:
            rs = [results[m][i] for i in members if i in results[m]]
            cells.append(pct(sum(r["passed"] for r in rs), len(rs)))
        lines.append(f"| {g} | " + " | ".join(cells) + " |")

    lines += ["", "## Every case", "", "| case | right answer | " + " | ".join(models) + " | dashboard rule |",
              "|---|---|" + "---|" * (len(models) + 1)]
    for i in ids:
        rows = [results[m].get(i) for m in models]
        if not any(rows):
            continue
        right = next(r["right"] for r in rows if r)
        cells = []
        for r in rows:
            if not r:
                cells.append("")
            elif r["passed"]:
                cells.append("✅")
            else:
                why = "wrong diagnosis: " + str(r["diagnosis"]) if not r["diagnosis_ok"] else "missed " + ", ".join(r["missing"])
                cells.append(f"❌ {why}")
        base = next(r["baseline"] for r in rows if r)
        lines.append(f"| {i} | {right} | " + " | ".join(cells) + f" | {'✅' if base == right else '❌'} {base} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=settings.chat_model)
    p.add_argument("--only", help="comma-separated case ids")
    p.add_argument("--report", action="store_true", help="only rebuild the report")
    a = p.parse_args()
    if not a.report:
        from .agent import Agent, cohere_chat, task_for
        from .tools.search import cohere_index
        index = cohere_index(PACK)
        ids = a.only.split(",") if a.only else case_ids()
        try:
            run(a.model, ids, lambda: Agent(PACK, index, cohere_chat(a.model)), task_for)
        finally:
            index.close()
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / "REPORT.md").write_text(report(), encoding="utf-8", newline="\n")
    print(f"report: {EVAL_DIR / 'REPORT.md'}")
