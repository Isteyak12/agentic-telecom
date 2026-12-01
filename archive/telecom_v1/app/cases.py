"""Demo questions with ground truth, and the contact-volume dashboard rule the agent is compared against."""
import sqlite3

from .data import DB_PATH, build

CASES = [
    {"region": "ON", "diagnosis": "app_regression", "action": "rollback_release",
     "question": "Support contacts in Ontario dropped since the v5.2 app canary went out. Can we roll v5.2 out to every region?"},
    {"region": "QC", "diagnosis": "network_degradation", "action": "dispatch_network",
     "question": "Contacts in Quebec keep climbing since the v5.1.1 app patch. Should we roll the patch back?"},
    {"region": "BC", "diagnosis": "billing_error", "action": "fix_billing",
     "question": "BC support contacts jumped two days ago. Is the app broken?"},
    {"region": "AB", "diagnosis": "healthy", "action": "no_action",
     "question": "Alberta fired a contact-volume alert yesterday. Do we need to do anything?"},
]


def daily_contacts(region: str) -> list[tuple[str, int]]:
    if not DB_PATH.exists():
        build()
    db = sqlite3.connect(DB_PATH)
    rows = db.execute("SELECT substr(ts,1,10) d, sum(contacts) FROM contacts_hourly "
                      "WHERE region=? GROUP BY d ORDER BY d", (region,)).fetchall()
    db.close()
    return rows


def dashboard_rule(region: str) -> dict:
    """What a contact-volume dashboard concludes: compare the last 2 days to the 7 days before.
    A jump gets blamed on the latest app release (the usual first guess); flat or lower looks fine."""
    vols = [v for _, v in daily_contacts(region)]
    recent, base = sum(vols[-2:]) / 2, sum(vols[-9:-2]) / 7
    change = (recent - base) / base
    if change > 0.25:
        return {"diagnosis": "app_regression", "action": "rollback_release", "change": change}
    return {"diagnosis": "healthy", "action": "no_action", "change": change}
