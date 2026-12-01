# DriftScout

An on-call agent for a mobile carrier's customer support team, built on Cohere (Command A tool use, Embed v4, Rerank 3.5).

A contact-volume dashboard can't tell **a broken app release** from **a failing network link** from **a billing mistake**. All three just move the number of support contacts, and the usual first guess is "the new app broke it". DriftScout looks into it the way an on-call analyst would. It queries contact reasons, network KPIs, app health, billing stats, the change log and what customers actually wrote, finds the runbook that applies, and proposes one action. A human approves the action before anything is logged.

| Region | What the dashboard says | What actually happened | Correct action |
|---|---|---|---|
| ON | ▼ contacts down, "looks improved" | v5.2 canary broke in-app support chat (55% of chats fail), so customers can't reach support | roll back the release |
| QC | ▲ "new app broke it" (v5.1.1 patch is the obvious suspect) | backhaul link degrading, dropped calls 0.6% → 3.4% | dispatch network ops |
| BC | ▲ "new app broke it" | plan migration applied mid-cycle without notice, average bill +19% | pause change, credit customers |
| AB | one alert | one-hour spike while the customer portal was down for 25 min | none |

## Run

```bash
pip install -r requirements.txt
cp .env.example .env          # add COHERE_API_KEY
uvicorn app.main:app --reload # http://localhost:8000
python eval.py                # scores agent vs. dashboard rule, records replays
```

Every successful live run is saved to `traces/`. With no key, or if the network fails, the app replays the recorded run, so the demo still works on conference Wi-Fi. `python eval.py --replay` re-scores the recordings without calling the API.

## How it works

```
question ─► Command A (tool loop, ≤12 steps)
              ├─ run_sql          read-only SQLite (URI mode=ro + SELECT-only guard, 60-row cap)
              ├─ search_runbooks  Embed v4 recall (top 8) ─► Rerank 3.5 (top 3)
              └─ submit_verdict   enum diagnosis + action, evidence, runbook citation
         ─► SSE stream to the page ─► human Approve / Reject ─► actions table (audit log)
```

| File | Purpose |
|---|---|
| `app/data.py` | Synthetic carrier (4 regions × 14 days, hourly) with planted incidents = ground truth |
| `app/tools.py` | Tools and their Cohere specs |
| `app/agent.py` | Tool-use loop, event stream, record/replay |
| `app/cases.py` | Eval cases and the dashboard-rule baseline |
| `app/main.py` | FastAPI: overview, streaming run, approve |
| `eval.py` | Scores diagnosis and action against ground truth |
| `runbooks/` | The retrieval corpus (support operations policies) |

### Data the agent can query

| Table | What it holds |
|---|---|
| `contacts_hourly` | Support contacts per hour: chat vs. phone, and reason (network, billing, app, other) |
| `network_daily` | Dropped call rate, data session success, sites alarming |
| `app_daily` | App version, crash-free sessions, in-app chat error rate, one-star reviews |
| `billing_daily` | Invoices, average bill, credit requests |
| `changes` | Change log: app releases, network work, billing changes, IT incidents |
| `ticket_samples` | Verbatim customer messages |

## Design choices

- **The agent never acts on its own.** `submit_verdict` only queues a proposal. Only the approval endpoint writes an action, and it records who approved it.
- **The eval has a known answer.** The data is generated, so the right answer for each case is known. The agent is scored against a realistic baseline, not just checked for plausible-sounding text.
- **The data is the only domain-specific part.** Replacing `data.py` and `runbooks/` gives you the same agent for another domain.

Deploy: `Dockerfile` runs on Render, Fly or Cloud Run as-is (`COHERE_API_KEY` as a secret).
