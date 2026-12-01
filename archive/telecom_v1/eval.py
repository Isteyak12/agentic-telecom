"""Score the agent against the planted ground truth, next to the contact-volume dashboard rule.

    python eval.py            # live Cohere runs (also records replays for the demo)
    python eval.py --replay   # re-score the recorded runs, no API calls
"""
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from app import agent  # noqa: E402
from app.cases import CASES, dashboard_rule  # noqa: E402

mode = "replay" if "--replay" in sys.argv else "live"
rows, agent_ok, dash_ok, errors = [], 0, 0, 0

for c in CASES:
    verdict, done = {}, {}
    for ev in agent.run(c["question"], mode):
        if ev["type"] == "verdict":
            verdict = ev
        elif ev["type"] == "done":
            done = ev
        elif ev["type"] == "error":
            errors += 1
            print(f"  {c['region']} error: {ev['text']}")
    dash = dashboard_rule(c["region"])
    a = verdict.get("diagnosis") == c["diagnosis"] and verdict.get("action") == c["action"]
    d = dash["diagnosis"] == c["diagnosis"] and dash["action"] == c["action"]
    agent_ok, dash_ok = agent_ok + a, dash_ok + d
    rows.append({"region": c["region"], "expected": c["diagnosis"], "agent": verdict.get("diagnosis", "-"), "agent_ok": a,
                 "dashboard": dash["diagnosis"], "dashboard_ok": d,
                 "tool_calls": done.get("tool_calls"), "seconds": done.get("seconds")})

print(f"\n{'reg':5}{'expected':21}{'agent':23}{'dashboard rule':23}{'calls':>6}{'sec':>7}")
for r in rows:
    print(f"{r['region']:5}{r['expected']:21}{('✓ ' if r['agent_ok'] else '✗ ') + r['agent']:23}"
          f"{('✓ ' if r['dashboard_ok'] else '✗ ') + r['dashboard']:23}{r['tool_calls'] or '-':>6}{r['seconds'] or '-':>7}")
print(f"\nagent {agent_ok}/{len(CASES)}   dashboard rule {dash_ok}/{len(CASES)}   (diagnosis AND action must match)")

if errors:
    sys.exit("\nnot saving eval_results.json: some runs failed")
with open("eval_results.json", "w") as f:
    json.dump({"mode": mode, "model": agent.MODEL, "n": len(CASES), "agent_correct": agent_ok,
               "dashboard_correct": dash_ok, "cases": rows}, f, indent=1)
