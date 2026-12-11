"""Telecom data generator: 14 days of hourly support data for 4 regions, with configurable incidents.

v1 hardcoded four incidents. Here an incident is a setting:

    Incident("network_degradation", region="QC", days_ago=6, severity=1.0)

so the eval can generate many different worlds: incidents in other regions, milder ones,
several at once, and red herrings (harmless changes that look suspicious).

Quebec customers mostly write in French, as they would in reality. The agent has to
read both languages; Cohere's models are multilingual.
"""
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

END = datetime(2026, 11, 26)   # "now" in the generated world; fixed so every run is reproducible
DAYS = 14
SIZE = {"ON": 1.3, "QC": 1.0, "BC": 0.8, "AB": 0.7}       # region -> size relative to QC
CITY = {"ON": "Toronto", "QC": "Montréal", "BC": "Vancouver", "AB": "Calgary"}
FRENCH_SHARE = {"QC": 0.75, "ON": 0.05}                    # share of messages written in French
BASE_VERSION = "v5.1"

MIX = {"network": 0.24, "billing": 0.30, "app": 0.18, "other": 0.28}  # normal reasons for contacting support
CHAT_SHARE = 0.58     # share of customers who try in-app chat first; the rest phone in
PER_DAY = 2400        # contacts per day for a region of size 1.0
HOURLY = [0.25, 0.18, 0.15, 0.14, 0.15, 0.22, 0.4, 0.7, 1.1, 1.4, 1.5, 1.5,
          1.45, 1.4, 1.4, 1.35, 1.3, 1.25, 1.2, 1.1, 0.95, 0.8, 0.6, 0.4]  # time-of-day shape

# Incident kind -> the diagnosis it should produce. None = no lasting problem (the region is healthy).
KINDS = {
    "app_regression": "app_regression",
    "network_degradation": "network_degradation",
    "billing_error": "billing_error",
    "short_outage": None,              # real, but over within an hour
    "harmless_app_patch": None,        # red herring: an app release that changes nothing visible
    "harmless_billing_change": None,   # red herring: a billing change that changes no amounts
    "routine_maintenance": None,       # red herring: planned network work with no impact
}


@dataclass(frozen=True)
class Incident:
    kind: str
    region: str
    days_ago: float        # when it started, counted back from END
    severity: float = 1.0  # 1.0 = as strong as the v1 demo; 0.5 = half as strong

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown incident kind {self.kind!r}; choose from {sorted(KINDS)}")
        if self.region not in SIZE:
            raise ValueError(f"unknown region {self.region!r}; choose from {sorted(SIZE)}")
        if not 0 < self.days_ago < DAYS:
            raise ValueError(f"days_ago must be between 0 and {DAYS}")
        if not 0 < self.severity <= 2:
            raise ValueError("severity must be above 0 and at most 2")

    @property
    def start(self) -> datetime:
        return (END - timedelta(days=self.days_ago)).replace(minute=0, second=0, microsecond=0)


# The four-region world from v1, rebuilt with settings instead of hardcoded code.
DEMO_INCIDENTS = [
    Incident("app_regression", "ON", days_ago=3.625),
    Incident("harmless_app_patch", "QC", days_ago=4.42),
    Incident("network_degradation", "QC", days_ago=6),
    Incident("routine_maintenance", "QC", days_ago=11),
    Incident("harmless_billing_change", "BC", days_ago=9),
    Incident("billing_error", "BC", days_ago=1.75),
    Incident("routine_maintenance", "AB", days_ago=8),
    Incident("short_outage", "AB", days_ago=17 / 24),
]

SCHEMA = """
CREATE TABLE contacts_hourly (   -- every support contact (chat + phone), by reason
  region TEXT, ts TEXT, app_version TEXT,
  contacts INTEGER, via_chat INTEGER, via_phone INTEGER,
  cat_network INTEGER, cat_billing INTEGER, cat_app INTEGER, cat_other INTEGER
);
CREATE TABLE network_daily (region TEXT, day TEXT, dropped_call_pct REAL, data_success_pct REAL, sites_alarming INTEGER);
CREATE TABLE app_daily (region TEXT, day TEXT, app_version TEXT, crash_free_pct REAL, chat_error_pct REAL, one_star_reviews INTEGER);
CREATE TABLE billing_daily (region TEXT, day TEXT, invoices INTEGER, avg_bill REAL, credit_requests INTEGER);
CREATE TABLE changes (region TEXT, ts TEXT, system TEXT, change TEXT, notes TEXT);
CREATE TABLE ticket_samples (region TEXT, ts TEXT, channel TEXT, category TEXT, lang TEXT, text TEXT);
CREATE TABLE actions (ts TEXT, region TEXT, diagnosis TEXT, action TEXT, approved_by TEXT, summary TEXT);
"""

# (channel, category, English, French). {city} is filled in per region.
GENERIC = [
    ("phone", "billing", "Can you explain the roaming charge from my trip to Boston?",
     "Pouvez-vous m'expliquer les frais d'itinérance de mon voyage à Boston?"),
    ("chat", "other", "How do I transfer my number to a new phone?",
     "Comment transférer mon numéro sur un nouveau téléphone?"),
    ("chat", "network", "No signal in my basement, is there a booster option?",
     "Aucun signal dans mon sous-sol, avez-vous un amplificateur?"),
    ("phone", "billing", "I'd like to change my payment date to the 15th.",
     "J'aimerais changer ma date de paiement pour le 15."),
    ("chat", "app", "Where do I turn on paperless billing in the app?",
     "Où est-ce qu'on active la facture électronique dans l'appli?"),
    ("chat", "other", "Any upgrade offers on the new Pixel?",
     "Avez-vous des offres pour passer au nouveau Pixel?"),
    ("phone", "network", "Calls cut out in the highway tunnel on my commute.",
     "Mes appels coupent dans le tunnel sur l'autoroute en allant au travail."),
    ("chat", "billing", "I was charged twice for device protection this month.",
     "J'ai été facturé deux fois pour la protection de l'appareil ce mois-ci."),
]
MESSAGES = {
    "app_regression": [
        ("phone", "app", "Tried the in-app chat 4 times, it just spins and says 'something went wrong'. Had to call.",
         "J'ai essayé le clavardage dans l'appli 4 fois, ça tourne dans le vide et ça dit « une erreur est survenue ». J'ai dû appeler."),
        ("phone", "app", "Updated the app this morning and now the Contact Us button does nothing.",
         "J'ai mis l'appli à jour ce matin et maintenant le bouton Nous joindre ne fait rien."),
        ("phone", "billing", "Your chat is broken so I'm calling. Why did my bill change?",
         "Votre clavardage ne marche pas, alors j'appelle. Pourquoi ma facture a changé?"),
        ("phone", "app", "Support chat closes right after I type my message. 40 minutes on hold now.",
         "Le clavardage du soutien se ferme dès que j'écris mon message. Ça fait 40 minutes que j'attends en ligne."),
    ],
    "network_degradation": [
        ("chat", "network", "Calls keep dropping in {city} since last week, at least 5 times a day.",
         "Mes appels coupent à {city} depuis la semaine passée, au moins 5 fois par jour."),
        ("phone", "network", "Mobile data is very slow downtown, pages won't load.",
         "Les données mobiles sont super lentes au centre-ville, les pages ne chargent pas."),
        ("chat", "network", "Is there an outage in {city}? I keep losing LTE.",
         "Y a-t-il une panne à {city}? Je perds la LTE sans arrêt."),
        ("phone", "network", "My work call dropped three times. Not my phone, my wife has the same problem.",
         "Mon appel de travail a coupé trois fois. Ce n'est pas mon téléphone, ma conjointe a le même problème."),
    ],
    "billing_error": [
        ("phone", "billing", "My bill went from $65 to $80 and I never changed my plan.",
         "Ma facture est passée de 65 $ à 80 $ et je n'ai jamais changé de forfait."),
        ("chat", "billing", "Why was I moved to Unlimited 60? I didn't agree to this.",
         "Pourquoi on m'a mis sur le forfait Illimité 60? Je n'ai jamais accepté ça."),
        ("phone", "billing", "Charged a prorated amount for a plan I didn't ask for.",
         "On m'a facturé un montant au prorata pour un forfait que je n'ai pas demandé."),
        ("chat", "billing", "Got no notice about a price increase. I want a credit.",
         "Je n'ai reçu aucun avis d'augmentation de prix. Je veux un crédit."),
    ],
    "short_outage": [
        ("phone", "other", "Couldn't log in to My Account this morning, was it down?",
         "Impossible de me connecter à Mon compte ce matin, c'était en panne?"),
        ("chat", "other", "Portal said 'service unavailable' earlier, seems fine now.",
         "Le portail affichait « service indisponible » tantôt, ça semble correct maintenant."),
    ],
}


def _state(region: str, ts: datetime, incidents: list[Incident]) -> dict:
    """What is going on in one region at one moment, given the incidents that have started by then."""
    s = {"mult": dict.fromkeys(MIX, 1.0), "chat_fail": 0.004, "net": 0.0, "billing": 0.0, "version": BASE_VERSION}
    for inc in sorted(incidents, key=lambda i: i.start):
        if inc.region != region or ts < inc.start:
            continue
        if inc.kind == "app_regression":
            s["chat_fail"], s["version"] = min(0.95, 0.55 * inc.severity), "v5.2"
        elif inc.kind == "harmless_app_patch":
            s["version"] += ".1"
        elif inc.kind == "network_degradation":
            fade = min(1.0, (ts - inc.start) / timedelta(days=6)) * inc.severity  # builds up over 6 days
            s["mult"]["network"] += 2.6 * fade
            s["net"] = max(s["net"], fade)
        elif inc.kind == "billing_error":
            s["mult"]["billing"] += 2.5 * inc.severity
            s["billing"] = max(s["billing"], inc.severity)
        elif inc.kind == "short_outage" and ts < inc.start + timedelta(hours=1):
            s["mult"]["other"] += 9 * inc.severity
    return s


def _change_row(inc: Incident, incidents: list[Incident], rnd: random.Random) -> tuple | None:
    r, at = inc.region, inc.start
    match inc.kind:
        case "app_regression":
            return (r, at, "app", "v5.2 canary", f"canary in {r} only: redesigned home screen, new in-app support chat SDK (SupportKit 3.0)")
        case "harmless_app_patch":
            version = _state(r, at, incidents)["version"]
            return (r, at, "app", f"{version} patch", "analytics SDK bump and crash fixes; no UI or support-flow changes")
        case "network_degradation":
            at += timedelta(days=2)  # the alarm fires once the fault is bad enough to notice
            if at >= END:
                return None
            n = rnd.randint(100, 999)
            return (r, at, "network", "NOC alarm", f"microwave backhaul {r}-{CITY[r][:3].upper()}-{n}: bit-error rate rising; "
                                                   f"ticket NOC-{rnd.randint(8000, 8999)} opened at P4 (low priority)")
        case "billing_error":
            return (r, at, "billing", "plan migration batch 7", "legacy 'Unlimited 50' customers moved to 'Unlimited 60' "
                                                                 "under price rule PR-2611; applied mid-cycle, no customer notice")
        case "harmless_billing_change":
            return (r, at, "billing", "invoice template update", "new logo and layout on PDF invoices; amounts unchanged")
        case "routine_maintenance":
            return (r, at.replace(hour=2), "network", "routine maintenance", "core router firmware, 02:00-03:00 window, no customer impact")
        case "short_outage":
            return (r, at, "it", "customer portal outage", "My Account login unavailable 25 min during TLS certificate renewal; restored")
    return None


def _sample(rnd: random.Random, region: str, ts: datetime, msg: tuple) -> tuple:
    channel, category, en, fr = msg
    lang = "fr" if rnd.random() < FRENCH_SHARE.get(region, 0) else "en"
    return (region, _iso(ts), channel, category, lang, (fr if lang == "fr" else en).format(city=CITY[region]))


def build(path: Path, incidents: list[Incident], seed: int = 7) -> Path:
    """Write a fresh SQLite database for this world. Same incidents + same seed = identical data."""
    rnd = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    start = END - timedelta(days=DAYS)

    hourly, net, app, bill = [], [], [], []
    for region, size in SIZE.items():
        for h in range(DAYS * 24):
            ts = start + timedelta(hours=h)
            s = _state(region, ts, incidents)
            base = PER_DAY * size * HOURLY[ts.hour] / sum(HOURLY)
            want = {c: base * MIX[c] * s["mult"][c] for c in MIX}    # customers who want to reach support
            total = sum(want.values())
            tried_chat = total * CHAT_SHARE
            reached = 1 - CHAT_SHARE * s["chat_fail"]                 # got through on their first try
            retry = tried_chat * s["chat_fail"] * 0.25                # gave up on chat and phoned instead
            cats = {c: _noisy(rnd, want[c] * reached) for c in MIX}
            cats["app"] += _noisy(rnd, retry)
            contacts = sum(cats.values())
            chat_ok = tried_chat * (1 - s["chat_fail"])
            via_chat = min(contacts, _noisy(rnd, contacts * chat_ok / max(1e-9, chat_ok + total * (1 - CHAT_SHARE) + retry)))
            hourly.append((region, _iso(ts), s["version"], contacts, via_chat, contacts - via_chat,
                           cats["network"], cats["billing"], cats["app"], cats["other"]))

            if ts.hour == 23:  # daily KPIs, using end-of-day state
                day, broken = ts.strftime("%Y-%m-%d"), s["chat_fail"] > 0.05
                net.append((region, day, round(0.55 + 2.9 * s["net"] + rnd.gauss(0, 0.05), 2),
                            round(99.3 - 4.2 * s["net"] + rnd.gauss(0, 0.08), 2), rnd.randint(0, 1) + round(5 * s["net"])))
                app.append((region, day, s["version"], round(99.6 - 0.05 * broken + rnd.gauss(0, 0.04), 2),
                            round(rnd.gauss(s["chat_fail"] * 100, 2) if broken else abs(rnd.gauss(0.4, 0.1)), 1),
                            _noisy(rnd, size * (7 + 48 * min(1.0, s["chat_fail"] / 0.55) * broken))))
                bill.append((region, day, round(rnd.randint(2800, 3200) * size), round(71.5 + 13.4 * s["billing"] + rnd.gauss(0, 0.8), 2),
                             _noisy(rnd, size * (18 + 132 * s["billing"]))))

    changes = [(r, start + timedelta(hours=10), "app", f"{BASE_VERSION} release", "baseline app, all regions") for r in SIZE]
    changes += [row for inc in incidents if (row := _change_row(inc, incidents, rnd))]
    changes = [(r, _iso(t), *rest) for r, t, *rest in sorted(changes, key=lambda c: (c[1], c[0]))]

    samples = []
    for region in SIZE:
        for msg in rnd.sample(GENERIC, 5):
            samples.append(_sample(rnd, region, start + timedelta(hours=rnd.randint(8, DAYS * 24 - 8), minutes=rnd.randint(0, 59)), msg))
    for inc in incidents:
        msgs = MESSAGES.get(inc.kind, [])[:max(1, round(4 * min(1.0, inc.severity)))]
        first = inc.start + timedelta(days=1) if inc.kind == "network_degradation" else inc.start  # people notice gradual faults late
        first = min(first, END - timedelta(hours=1))
        hours = 1 if inc.kind == "short_outage" else max(1, int((END - first) / timedelta(hours=1)))
        for msg in msgs:
            samples.append(_sample(rnd, inc.region, first + timedelta(hours=rnd.randrange(hours), minutes=rnd.randint(2, 58)), msg))
    samples.sort(key=lambda s: (s[1], s[0]))

    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO contacts_hourly VALUES (?,?,?,?,?,?,?,?,?,?)", hourly)
    db.executemany("INSERT INTO network_daily VALUES (?,?,?,?,?)", net)
    db.executemany("INSERT INTO app_daily VALUES (?,?,?,?,?,?)", app)
    db.executemany("INSERT INTO billing_daily VALUES (?,?,?,?,?)", bill)
    db.executemany("INSERT INTO changes VALUES (?,?,?,?,?)", changes)
    db.executemany("INSERT INTO ticket_samples VALUES (?,?,?,?,?,?)", samples)
    db.commit()
    db.close()
    return path


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def _noisy(rnd: random.Random, mean: float) -> int:
    return max(0, round(rnd.gauss(mean, mean ** 0.5)))
