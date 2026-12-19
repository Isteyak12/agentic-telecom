"""Real-data check: US FCC consumer complaints around events whose cause is publicly known.

The generated scenarios test the full investigation on data we control. This module answers
the other question: does the agent also read *real* data correctly?

Source: FCC Consumer Complaints open data (opendata.fcc.gov, dataset 3xyp-aqkj), wireless
complaints only, counted per day and issue. Each case is a 14-day window. The answer comes from
public reporting about the event, not from us. Quiet windows are the "nothing wrong" controls.

Limits, stated plainly: US not Canada, national counts only, no complaint text, no carrier name,
and no network/app/billing KPIs. So this tests one skill on real data: telling a network problem
from a billing problem from normal noise.

Real data is noisier than ours: the AT&T outage is 2.4x a normal day, while quiet weeks reach 1.6x.
On the T-Mobile billing day, network complaints also rose (1.7x) because upset customers file under
several issues. The agent has to compare sizes, not just notice that something went up.

Download once (under 100 KB in total, saved under data/real/fcc/):
    python -m agentic_telecom.domains.telecom.real_fcc
"""
import json
import sqlite3
import statistics
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from ...config import settings

API = "https://opendata.fcc.gov/resource/3xyp-aqkj.json"
WINDOW_DAYS = 14
SPIKE = 1.8   # a day counts as a spike when it is this many times the window's median day


NOTES = """complaints_daily: real complaints about US wireless service filed with the FCC, counted per day and issue.
category: 'network' (service availability: calls, data, coverage), 'billing', or 'other' (robocalls, equipment, porting...).
issue is the FCC's own issue name. There are no regions, app metrics or change log: answer for the whole country.
Weekends are normally quieter than weekdays."""


def category(issue: str) -> str:
    """Map an FCC issue name onto our complaint categories."""
    if issue.startswith("Availability"):
        return "network"     # service availability: calls, data, coverage
    if issue == "Billing":
        return "billing"
    return "other"           # robocalls, equipment, number porting, privacy, ...


@dataclass(frozen=True)
class RealCase:
    id: str
    today: date          # the day the question is asked; data covers the 14 days before it
    question: str
    diagnosis: str       # network_degradation, billing_error or healthy (the telecom pack's names)
    event_day: date | None
    source: str          # where the cause is documented

    @property
    def start(self) -> date:
        return self.today - timedelta(days=WINDOW_DAYS)


CASES = [
    RealCase("att-2024-02", date(2024, 2, 24), "Complaints to the regulator jumped this week. Is the new billing system to blame?",
             "network_degradation", date(2024, 2, 22),
             "AT&T nationwide wireless outage, 2024-02-22 (e.g. https://www.npr.org/2024/02/22/1233217719/)"),
    RealCase("vz-2024-09", date(2024, 10, 2), "We got a flood of complaints on Monday. Another robocall wave?",
             "network_degradation", date(2024, 9, 30),
             "Verizon wireless outage, 2024-09-30 (widely reported)"),
    RealCase("tmo-2024-05", date(2024, 5, 24), "Complaint volume spiked mid-week. Did a network go down?",
             "billing_error", date(2024, 5, 22),
             "T-Mobile price increase on legacy plans, customers notified 2024-05-22 (court filing: "
             "https://thekomisarscoop.com/wp-content/uploads/2024/09/gov.uscourts.njd_.551616.1.0.pdf)"),
    RealCase("quiet-2024-04", date(2024, 4, 15), "Anything unusual in complaints over the last two weeks?",
             "healthy", None, "control window, no known event"),
    RealCase("quiet-2024-11", date(2024, 11, 18), "Weekly review: do the complaint numbers need action?",
             "healthy", None, "control window, no known event"),
    RealCase("quiet-2025-06", date(2025, 6, 16), "Is anything going on in the complaint data?",
             "healthy", None, "control window, no known event"),
]
BY_ID = {c.id: c for c in CASES}


def cache_dir() -> Path:
    return settings.data_dir / "real" / "fcc"


def fetch(case: RealCase, folder: Path | None = None) -> list[dict]:
    """Daily wireless complaint counts per issue for the case window. Downloads once, then reads the saved copy."""
    path = (folder or cache_dir()) / f"{case.id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    query = urllib.parse.urlencode({
        "$select": "date_trunc_ymd(date_created) as day, issue, count(*) as n",
        "$where": f"method like 'Wireless%' and date_created >= '{case.start}' and date_created < '{case.today}'",
        "$group": "day, issue",
        "$order": "day",
        "$limit": 5000,
    })
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "agentic-telecom"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = json.load(resp)
    rows = [{"day": r["day"][:10], "issue": r["issue"], "n": int(r["n"])} for r in raw]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    return rows


def daily(rows: list[dict]) -> dict[str, dict[str, int]]:
    """category -> day -> count"""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        days = out.setdefault(category(r["issue"]), {})
        days[r["day"]] = days.get(r["day"], 0) + r["n"]
    return out


def spikes(rows: list[dict]) -> set[tuple[str, str]]:
    """(category, day) pairs that stand far above the window's normal level.
    A sanity check that each case is readable from the data, not the agent."""
    found = set()
    for cat in ("network", "billing"):
        days = daily(rows).get(cat, {})
        if len(days) < WINDOW_DAYS // 2:
            continue
        median = statistics.median(days.values())
        found |= {(cat, d) for d, n in days.items() if n > SPIKE * median}
    return found


def build_db(rows: list[dict], path: Path) -> Path:
    """Write the case window as a small SQLite database the agent's tools can query."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE complaints_daily (day TEXT, category TEXT, issue TEXT, n INTEGER)")
    db.executemany("INSERT INTO complaints_daily VALUES (?,?,?,?)",
                   [(r["day"], category(r["issue"]), r["issue"], r["n"]) for r in rows])
    db.commit()
    db.close()
    return path


if __name__ == "__main__":
    for case in CASES:
        rows = fetch(case)
        found = sorted(spikes(rows))
        print(f"{case.id:14} {case.diagnosis:20} {sum(r['n'] for r in rows):6} complaints  spikes: {found or 'none'}")
