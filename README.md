# Agentic Telecom

[![tests](https://github.com/Isteyak12/agentic-telecom/actions/workflows/tests.yml/badge.svg)](https://github.com/Isteyak12/agentic-telecom/actions/workflows/tests.yml)

**An on-call AI analyst for a mobile carrier.** When support contacts spike or drop, it queries the data, finds the cause (a broken app release, a network fault or a billing mistake) and proposes one action. A person approves or rejects it.

**[Try the live demo](https://d3neevnvaqv0kr.cloudfront.net)**: pick an incident, press Investigate, then approve or reject. It replays recorded agent runs, so there is nothing to sign up for.

![Dashboard for the Quebec incident: contacts are up 36% and an alert blames the latest app release, but only network-related contacts are rising](docs/dashboard.png)

## The problem

A dashboard shows *that* something moved, not *why*, and the obvious explanation is often wrong. Four incidents from the demo:

| Region | The obvious explanation | What actually happened |
|---|---|---|
| Ontario | Contacts are down, so the new app is working | The new release broke in-app chat, so customers can't reach support |
| Quebec | Contacts jumped after an app patch, so roll it back | A network link was failing; dropped calls began rising the day before the patch |
| British Columbia | Contacts jumped, so blame the app | A billing migration overcharged customers |
| Alberta | Contacts spiked for an hour, so something is broken | A 25-minute portal outage that was already over; nothing to do |

## Results

30 incidents: 24 generated ones with a known cause, and 6 periods of real US FCC wireless complaints (carrier outages, a price increase and quiet months).

| | Passed |
|---|---|
| **Agent with Cohere Command A Plus** | **25/30 (83%)** |
| Agent with the older Command A | 12/30 (40%) |
| Dashboard rule: "a jump means the latest release broke something" | 11/30 |

The agent passes only if the diagnosis, the action **and** the evidence are right: it must have queried the tables a careful analyst would check. The dashboard rule is scored on its diagnosis alone. See the [full report](evals/REPORT.md) for every case, including the failures.

**Known limits**

- The score checks which tables the agent read, not every number it quotes. A live run turned up a wrong one: the agent grouped hourly data by day without adding it up, and reported 41 contacts instead of 3,810. The SQL tool now refuses such queries. These results and the demo's recordings are from before that fix, so some recorded evidence has wrong contact counts. A new eval is planned for January 2027.
- On the real FCC data it passes 4 of 6 and misses both network outages. Those complaints are its only source there, with no network or billing data to compare.

## How it works

```mermaid
flowchart LR
    Q[Question] --> T[Think<br/>Command A Plus]
    T -->|calls a tool| A[Run the tool]
    A --> T
    A -->|verdict accepted| P{{Pause: a person decides}}
    P -->|approve| S[Write root-cause summary]
    P -->|reject| L[(Decision log)]
    S --> L
    L -.->|live runs| M[(Incident memory)]
    M -.->|hints| A
```

| Tool | What it does |
|---|---|
| `query_data` | Runs SQL the agent writes, read-only |
| `search_runbooks` | Finds the right procedure: Cohere Embed 5, Qdrant, then Cohere Rerank 5 |
| `search_past_incidents` | Finds similar past incidents and what people decided (optional, on Backboard.io) |
| `submit_verdict` | Proposes a diagnosis and one action, with evidence |

**What keeps it in check**

- **It can't act.** It only proposes. The run stops until a person decides, and every decision is logged where the agent can't write.
- **It can't change data.** The SQL tool allows reading only, with row and time limits.
- **The action must match the policy.** If it doesn't follow from the diagnosis, the code rejects the verdict and the agent has to fix it.
- **Memory is a hint, not evidence.** A verdict based only on past incidents is refused. Memory is off in evals, so the agent can't look up old answers.

**Built with:** Cohere (Command A Plus, Embed 5, Rerank 5), LangGraph, Qdrant, Backboard.io, SQLite, FastAPI, Docker, Python. The demo runs on AWS (Lightsail and CloudFront).

## Run it yourself

With Docker, no API key needed:

```bash
git clone https://github.com/Isteyak12/agentic-telecom.git && cd agentic-telecom
docker compose up --build     # then open http://127.0.0.1:8001
```

**Replay** mode plays back recorded runs. **Live** mode runs the agent for real; it needs a Cohere key:

```bash
cp .env.example .env          # add COHERE_API_KEY; BACKBOARD_API_KEY is optional (incident memory)
```

With incident memory on, each decided live incident is sent to Backboard.io, including the reviewer's note but not their name.

<details>
<summary><b>Development setup</b></summary>

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate                      # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest                                      # no API key needed
python -m agentic_telecom.web               # the app, on http://127.0.0.1:8000
python -m agentic_telecom.agent demo-qc     # one live investigation in the terminal
python -m agentic_telecom.evals --report    # rebuild the eval report from saved results
```

</details>

<details>
<summary><b>Hosting a public demo</b></summary>

On a server with Docker:

```bash
BIND=0.0.0.0 APP_PORT=80 ALLOW_LIVE=0 PUBLIC=1 docker compose up -d --build
```

`ALLOW_LIVE=0` allows replays only, so no API key is needed on the server. `PUBLIC=1` shows visitors their own decisions without saving them, and expects a proxy such as CloudFront in front. Each visitor can start 30 runs a minute, and 10 runs can be in progress at once.

</details>

<details>
<summary><b>Code layout</b></summary>

```
src/agentic_telecom/
  agent.py             the investigation loop and the approval pause
  tools/sql.py         read-only SQL with safety checks
  tools/search.py      runbook search
  memory.py            incident memory (Backboard.io)
  actions.py           decision log
  evals.py             eval runner and report
  web.py, static/      the web app
  config.py, llm.py    settings; Cohere client with retries
  domains/telecom/     everything telecom-specific: causes, actions, runbooks, data, scenarios
evals/                 saved results and the report
tests/                 run on every push
archive/telecom_v1/    the first version of this project
```

Everything telecom-specific lives in one "domain pack", so another industry means writing a new pack rather than a new agent.

</details>

## What's next

- Re-run the eval with the SQL fix, and record new demo runs
- Expose the tools over MCP, so other agents can use them

## License

[MIT](LICENSE)
