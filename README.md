# Agentic Telecom

[![tests](https://github.com/Isteyak12/agentic-telecom/actions/workflows/tests.yml/badge.svg)](https://github.com/Isteyak12/agentic-telecom/actions/workflows/tests.yml)

An on-call AI analyst for a mobile carrier's support team, built on Cohere. When support contacts spike or drop, it investigates like an analyst would, tells a broken app release apart from a network fault or a billing mistake, and proposes one action for a human to approve.

**Built with:** Cohere Command A Plus (tool use), Embed 5 + Rerank 5 (retrieval), LangGraph (agent loop + human approval), Qdrant, SQLite, FastAPI (live progress over server-sent events), Docker Compose, Python.

**Latest eval (v2, 30 cases incl. 6 on real FCC complaint data):** Command A Plus passes **25/30 (83%)**, where a case passes only if the diagnosis, the action *and* the evidence the agent actually queried are right. The usual dashboard shortcut scores 11/30 (36%); Command A (the v1 model) 12/30 (40%). Full breakdown: [evals/REPORT.md](evals/REPORT.md).

**Live demo:** https://d3neevnvaqv0kr.cloudfront.net (replays recorded agent runs; press Investigate, then approve or reject)

## Working version (v1)

The first working version (then called DriftScout) is in [`archive/telecom_v1/`](archive/telecom_v1/). It has four planted incidents across four Canadian regions:

| Region | What a contact-volume dashboard says | What actually happened |
|---|---|---|
| ON | Contacts down, "looks improved" | New app release broke in-app support chat, so customers can't reach support |
| QC | "The new app broke it" | A network backhaul link is degrading; the app patch is a red herring |
| BC | "The new app broke it" | A billing plan migration overcharged customers without notice |
| AB | One alert | A 25-minute portal outage caused a one-hour spike; no action needed |

The agent queries contact, network, app and billing data plus a change log and customer messages, retrieves the matching runbook, and proposes one action that a human must approve. See [its README](archive/telecom_v1/README.md) to run it.

**Live eval result (2026-12-08, `command-a-03-2025`):**

| Region | Expected | Agent | Dashboard rule | Tool calls | Seconds |
|---|---|---|---|---|---|
| ON | app regression | ✓ | ✗ (healthy) | 7 | 23.9 |
| QC | network degradation | ✓ | ✗ (app regression) | 6 | 17.4 |
| BC | billing error | ✓ | ✗ (app regression) | 7 | 18.1 |
| AB | healthy | ✓ | ✓ | 8 | 18.3 |
| **Total** | | **4/4** | **1/4** | | |

A case counts as correct only if both the diagnosis and the proposed action match. Raw results: [`eval_results.json`](archive/telecom_v1/eval_results.json).

**Known limitation:** only 4 cases, and the score checks the final answer, not the evidence. In the QC run the agent reached the right answer from the change log and customer messages but never queried the dropped-call rate, the strongest signal. v2 adds 20+ scenarios and checks which evidence the agent used.

## Rebuild in progress (v2)

v2 is a clean rewrite aimed at a demo at CUSEC (January 2027): LangGraph orchestration with a human-approval step, tools exposed over MCP, Qdrant for retrieval, 20+ eval scenarios, Docker Compose, and pluggable "domain packs" so the same agent can run on other industries.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate on macOS/Linux
pip install -e ".[dev]"
cp .env.example .env          # add COHERE_API_KEY
pytest
```

## Run the app

With Docker (no Python setup needed):

```bash
docker compose up --build     # then open http://127.0.0.1:8001
```

Without Docker, after Setup: `python -m agentic_telecom.web` (opens on http://127.0.0.1:8000).

The page shows the dashboard an on-call person would see, then the agent's investigation step by step, then its proposal with Approve / Reject. **Replay** plays back a recorded eval run and needs no API key. **Live** runs the agent against Cohere and needs `COHERE_API_KEY` in `.env` (the key is passed to the container at runtime and is never baked into the image). Approvals are kept in a Docker volume, so they survive restarts.

**Hosted demo** (one small AWS Lightsail server, Ubuntu + Docker, no API key on it, so replay only; CloudFront in front adds https):

```bash
git clone https://github.com/Isteyak12/agentic-telecom.git && cd agentic-telecom
BIND=0.0.0.0 APP_PORT=80 ALLOW_LIVE=0 PUBLIC=1 docker compose up -d --build
# to update later: git pull, then the same docker compose line
```

`PUBLIC=1` means visitors can approve or reject, but their decisions are only shown back to them, never saved to the shared log. Everywhere, each visitor can start at most 30 runs a minute and at most 10 runs can be in progress at once.

## Progress

| Step | Piece | Status |
|---|---|---|
| 1. Data | Project skeleton: package layout, central settings (`config.py`), tests, git | ✅ Done (2026-11-30) |
| 0. Baseline | v1 run live against Cohere: 4/4 vs. dashboard rule 1/4 | ✅ Done (2026-12-08) |
| 1. Data | 2a. Domain pack layout: `DomainPack` contract, telecom pack, runbooks | ✅ Done (2026-12-09) |
| 1. Data | 2b. Configurable telecom data generator: incidents as settings, red herrings, French messages in Quebec | ✅ Done (2026-12-11) |
| 1. Data | 2c. 24 eval scenarios (mild, early, red herrings, quiet controls, several incidents at once, French), each with the evidence an analyst must check; a test proves every one is solvable from the data | ✅ Done (2026-12-18) |
| 1. Data | 2d. Real-data check: 6 windows of real FCC wireless complaints (AT&T and Verizon outages, a T-Mobile price-increase billing spike, 3 quiet controls), each cause publicly documented | ✅ Done (2026-12-18) |
| 2. Tools | 3a. SQL tool: read-only (SQLite allow-list), row and time limits, readable errors, records which tables were read; works on generated and real data | ✅ Done (2026-12-19) |
| 2. Tools | 3b. Runbook search: Cohere Embed 5 + Qdrant (local mode) + Rerank 5, index cached, rate-limit retry; 7/7 live questions (2 in French) find the right runbook | ✅ Done (2026-12-19) |
| 2. Tools | 3c. MCP server exposing the tools | Later (after the agent) |
| 3. Agent | 4a. Investigation loop (LangGraph, Command A Plus): policy guard on the verdict, empty results not counted as evidence, budget warning before the step limit. First live runs: Quebec demo ✅, real Verizon outage ✅ (model comparison: see 4c) | ✅ Done (2026-12-19) |
| 3. Agent | 4b. Human approval: the run pauses at the proposal (LangGraph interrupt + checkpointer); approve or reject with name and note; approved runs get a root-cause summary; every decision goes to a separate decision log the agent cannot write to | ✅ Done (2026-12-19) |
| 3. Agent | 4c. Eval runner: all 30 cases, both models, scored on diagnosis + action + evidence, vs. the dashboard rule ([report](evals/REPORT.md)); CI runs the tests on every push and weekly | ✅ Done (2026-12-20) |
| 4. App | FastAPI + web page: dashboard with charts, live agent trace, approve/reject, decision log; background worker for runs; replay mode from recorded evals | ✅ Done (2026-12-21) |
| 4. App | Docker Compose: one container, runs as a non-root user, key passed at runtime, decisions kept in a volume | ✅ Done (2026-12-21) |
| 4. App | Hosted demo on AWS: Lightsail server behind CloudFront (https), public mode with rate limits | ✅ Done (2026-12-24) |
| 5. Evals | Re-run the eval after the agent fixes (January), Langfuse tracing | — |

## Layout

```
src/agentic_telecom/   the package
  config.py            all settings, read from .env
  domains/             one folder per industry ("domain pack")
    base.py            what every pack must provide
    telecom/           diagnoses, actions, tables, runbooks/ for telecom
      generator.py     builds the data: 14 days x 4 regions, incidents as settings
      scenarios.py     eval scenarios: question + world + right answer + evidence to check
      real_fcc.py      real-data check on US FCC complaints (download once: python -m ...real_fcc)
  tools/               what the agent can call; plain Python, tested without an LLM
    sql.py             read-only SQL over any SQLite database
    search.py          runbook search: Embed -> Qdrant -> Rerank
  llm.py               Cohere client + retry on rate limits
  agent.py             the investigation agent (python -m agentic_telecom.agent demo-qc | fcc:vz-2024-09)
  actions.py           decision log: who approved or rejected what, and the root-cause summary
  evals.py             eval runner and report (python -m agentic_telecom.evals --report)
  web.py               FastAPI app: API, background worker, live events (python -m agentic_telecom.web)
  static/              the web page (index.html) and icons
evals/                 eval results per model and REPORT.md
tests/                 pytest tests
Dockerfile, compose.yaml   the container setup
archive/               earlier working version (telecom v1)
```

## License

[MIT](LICENSE)
