"""Synthetic support data for a mobile carrier, with four planted incidents (the eval's ground truth).

ON  app v5.2 canary breaks in-app support chat: contacts DROP because customers can't reach us -> app_regression
QC  a backhaul link degrades: network contacts RISE; the v5.1.1 app patch is a red herring    -> network_degradation
BC  a plan migration overcharges customers: billing contacts RISE, app and network are fine    -> billing_error
AB  one-hour spike while the customer portal was down for 25 min, otherwise normal            -> healthy

A contact-volume dashboard gets most of these wrong. The agent has to look at contact categories,
network KPIs, app health, billing stats, the change log and what customers actually wrote.
"""
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "support.db"
END = datetime(2026, 11, 26, 0, 0)  # "now" for the demo
DAYS = 14
REGIONS = {"ON": 1.3, "QC": 1.0, "BC": 0.8, "AB": 0.7}  # region -> size relative to QC

MIX = {"network": 0.24, "billing": 0.30, "app": 0.18, "other": 0.28}  # normal contact reasons
CHAT_SHARE = 0.58  # share of customers who try in-app chat first; the rest phone in
HOURLY = [0.25, 0.18, 0.15, 0.14, 0.15, 0.22, 0.4, 0.7, 1.1, 1.4, 1.5, 1.5,
          1.45, 1.4, 1.4, 1.35, 1.3, 1.25, 1.2, 1.1, 0.95, 0.8, 0.6, 0.4]  # time-of-day shape
PER_DAY = 2400  # contacts per day for a region of size 1.0

SCHEMA = """
CREATE TABLE contacts_hourly (   -- every support contact (chat + phone), by reason
  region TEXT, ts TEXT, app_version TEXT,
  contacts INTEGER, via_chat INTEGER, via_phone INTEGER,
  cat_network INTEGER, cat_billing INTEGER, cat_app INTEGER, cat_other INTEGER
);
CREATE TABLE network_daily (region TEXT, day TEXT, dropped_call_pct REAL, data_success_pct REAL, sites_alarming INTEGER);
CREATE TABLE app_daily (         -- mobile app health
  region TEXT, day TEXT, app_version TEXT,
  crash_free_pct REAL,           -- share of app sessions without a crash
  chat_error_pct REAL,           -- share of in-app support chats that fail to start
  one_star_reviews INTEGER
);
CREATE TABLE billing_daily (region TEXT, day TEXT, invoices INTEGER, avg_bill REAL, credit_requests INTEGER);
CREATE TABLE changes (region TEXT, ts TEXT, system TEXT, change TEXT, notes TEXT);  -- change log
CREATE TABLE ticket_samples (region TEXT, ts TEXT, channel TEXT, category TEXT, text TEXT);  -- verbatim messages
CREATE TABLE actions (           -- human-approved actions (written by the app, never by the agent)
  ts TEXT, region TEXT, diagnosis TEXT, action TEXT, approved_by TEXT, summary TEXT
);
"""

GENERIC = [
    ("phone", "billing", "Can you explain the roaming charge from my trip to Boston?"),
    ("chat", "other", "How do I transfer my number to a new phone?"),
    ("chat", "network", "No signal in my basement, is there a booster option?"),
    ("phone", "billing", "I'd like to change my payment date to the 15th."),
    ("chat", "app", "Where do I turn on paperless billing in the app?"),
    ("chat", "other", "Any upgrade offers on the new Pixel?"),
    ("phone", "network", "Calls cut out in the highway tunnel on my commute."),
    ("chat", "billing", "I was charged twice for device protection this month."),
]
INCIDENT = {
    "ON": [("phone", "app", "Tried the in-app chat 4 times, it just spins and says 'something went wrong'. Had to call."),
           ("phone", "app", "Updated the app this morning and now the Contact Us button does nothing."),
           ("phone", "billing", "Your chat is broken so I'm calling. Why did my bill change?"),
           ("phone", "app", "Support chat closes right after I type my message. 40 minutes on hold now.")],
    "QC": [("chat", "network", "Calls keep dropping in Montreal since last week, at least 5 times a day."),
           ("phone", "network", "Mobile data is very slow downtown, pages won't load."),
           ("chat", "network", "Is there an outage in Laval? I keep losing LTE."),
           ("phone", "network", "My work call dropped three times. Not my phone, my wife has the same problem.")],
    "BC": [("phone", "billing", "My bill went from $65 to $80 and I never changed my plan."),
           ("chat", "billing", "Why was I moved to Unlimited 60? I didn't agree to this."),
           ("phone", "billing", "Charged a prorated amount for a plan I didn't ask for."),
           ("chat", "billing", "Got no notice about a price increase. I want a credit.")],
    "AB": [("phone", "other", "Couldn't log in to My Account this morning, was it down?"),
           ("chat", "other", "Portal said 'service unavailable' around 7am, seems fine now.")],
}


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def build(path: Path = DB_PATH, seed: int = 7) -> Path:
    rnd = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)

    start = END - timedelta(days=DAYS)
    v52_at = END - timedelta(days=4, hours=-9)      # ON: app v5.2 canary
    v511_at = END - timedelta(days=5, hours=-14)    # QC: harmless app patch (red herring)
    link_from = END - timedelta(days=6)             # QC: backhaul starts degrading
    mig_at = END - timedelta(days=2, hours=-6)      # BC: plan migration
    portal_at = END - timedelta(hours=17)           # AB: portal down (07:00)
    incident_at = {"ON": v52_at, "QC": link_from + timedelta(days=2), "BC": mig_at, "AB": portal_at}

    hourly, net, app, bill = [], [], [], []
    for region, size in REGIONS.items():
        for h in range(DAYS * 24):
            ts = start + timedelta(hours=h)
            version, chat_fail, fade = "v5.1", 0.004, 0.0
            mult = dict.fromkeys(MIX, 1.0)

            if region == "ON" and ts >= v52_at:
                version, chat_fail = "v5.2", 0.55
            if region == "QC":
                if ts >= v511_at:
                    version = "v5.1.1"
                if ts >= link_from:
                    fade = (ts - link_from) / timedelta(days=6)
                    mult["network"] = 1 + 2.6 * fade
            if region == "BC" and ts >= mig_at:
                mult["billing"] = 3.5
            if region == "AB" and portal_at <= ts < portal_at + timedelta(hours=1):
                mult["other"] = 10.0

            base = PER_DAY * size * HOURLY[ts.hour] / sum(HOURLY)
            want = {c: base * MIX[c] * mult[c] for c in MIX}       # customers who want to reach support
            tried_chat = sum(want.values()) * CHAT_SHARE
            reached = 1 - CHAT_SHARE * chat_fail                   # share who got through on their first try
            retry = tried_chat * chat_fail * 0.25                  # some give up on chat and phone in
            cats = {c: _noisy(rnd, want[c] * reached) for c in MIX}
            cats["app"] += _noisy(rnd, retry)
            contacts = sum(cats.values())
            p_chat = tried_chat * (1 - chat_fail) / max(1e-9, tried_chat * (1 - chat_fail) + sum(want.values()) * (1 - CHAT_SHARE) + retry)
            via_chat = min(contacts, _noisy(rnd, contacts * p_chat))
            hourly.append((region, _iso(ts), version, contacts, via_chat, contacts - via_chat,
                           cats["network"], cats["billing"], cats["app"], cats["other"]))

            if ts.hour == 23:  # daily KPIs, using end-of-day state
                day = ts.strftime("%Y-%m-%d")
                net.append((region, day, round(0.55 + 2.9 * fade + rnd.gauss(0, 0.05), 2),
                            round(99.3 - 4.2 * fade + rnd.gauss(0, 0.08), 2), rnd.randint(0, 1) + round(5 * fade)))
                broken = region == "ON" and ts >= v52_at
                app.append((region, day, version, round(99.6 - 0.05 * broken + rnd.gauss(0, 0.04), 2),
                            round(rnd.gauss(55, 2) if broken else abs(rnd.gauss(0.4, 0.1)), 1),
                            _noisy(rnd, size * (55 if broken else 7))))
                migrated = region == "BC" and ts >= mig_at
                bill.append((region, day, round(rnd.randint(2800, 3200) * size), round((84.9 if migrated else 71.5) + rnd.gauss(0, 0.8), 2),
                             _noisy(rnd, size * (150 if migrated else 18))))

    samples = []
    for region in REGIONS:
        for ch, cat, text in rnd.sample(GENERIC, 5):
            samples.append((region, _iso(start + timedelta(hours=rnd.randint(8, DAYS * 24 - 8))), ch, cat, text))
        t0 = incident_at[region]
        span = 1 if region == "AB" else int((END - t0) / timedelta(hours=1))
        for ch, cat, text in INCIDENT[region]:
            samples.append((region, _iso(t0 + timedelta(hours=rnd.randrange(span), minutes=rnd.randint(2, 58))), ch, cat, text))
    samples.sort(key=lambda s: s[1])

    db.executemany("INSERT INTO contacts_hourly VALUES (?,?,?,?,?,?,?,?,?,?)", hourly)
    db.executemany("INSERT INTO network_daily VALUES (?,?,?,?,?)", net)
    db.executemany("INSERT INTO app_daily VALUES (?,?,?,?,?,?)", app)
    db.executemany("INSERT INTO billing_daily VALUES (?,?,?,?,?)", bill)
    db.executemany("INSERT INTO ticket_samples VALUES (?,?,?,?,?)", samples)
    db.executemany("INSERT INTO changes VALUES (?,?,?,?,?)", [
        *[(r, _iso(start + timedelta(hours=10)), "app", "v5.1 release", "baseline app, all regions") for r in REGIONS],
        ("ON", _iso(v52_at), "app", "v5.2 canary", "canary in ON only: redesigned home screen, new in-app support chat SDK (SupportKit 3.0)"),
        ("QC", _iso(END - timedelta(days=11)), "network", "routine RF optimization", "cluster MTL-North; completed, KPIs normal"),
        ("QC", _iso(v511_at), "app", "v5.1.1 patch", "analytics SDK bump and crash fixes; no UI or support-flow changes"),
        ("QC", _iso(END - timedelta(days=3, hours=5)), "network", "NOC alarm",
         "microwave backhaul QC-MTL-114: bit-error rate rising; ticket NOC-8812 opened at P4 (low priority)"),
        ("BC", _iso(END - timedelta(days=9)), "billing", "invoice template update", "new logo and layout on PDF invoices; amounts unchanged"),
        ("BC", _iso(mig_at), "billing", "plan migration batch 7",
         "legacy 'Unlimited 50' customers moved to 'Unlimited 60' under price rule PR-2611; applied mid-cycle"),
        ("AB", _iso(END - timedelta(days=8)), "network", "routine maintenance", "core router firmware, 02:00-03:00 window, no customer impact"),
        ("AB", _iso(portal_at), "it", "customer portal outage", "My Account login unavailable 25 min during TLS certificate renewal; restored 07:25"),
    ])
    db.commit()
    db.close()
    return path


def _noisy(rnd: random.Random, mean: float) -> int:
    return max(0, round(rnd.gauss(mean, mean ** 0.5)))


if __name__ == "__main__":
    print(f"wrote {build()}")
