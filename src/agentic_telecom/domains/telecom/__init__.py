"""Telecom domain pack: support operations at a Canadian mobile carrier."""
from pathlib import Path

from ..base import DomainPack

PACK = DomainPack(
    name="telecom",
    description="Support operations at a mobile carrier with four Canadian regions.",
    entity="region",
    entities={"ON": "Ontario", "QC": "Quebec", "BC": "British Columbia", "AB": "Alberta"},
    diagnoses={
        "app_regression": "An app release broke something customers rely on. Contacts can even fall if support itself broke.",
        "network_degradation": "Network quality got worse (dropped calls, failed data sessions); network contacts rise.",
        "billing_error": "A billing change produced wrong or unexpected charges; billing contacts rise.",
        "healthy": "Everything is within normal ranges; any spike was short and explained.",
    },
    actions={
        "rollback_release": "Roll the region back to the previous app version and halt the rollout.",
        "dispatch_network": "Escalate to network operations and send a field crew.",
        "fix_billing": "Pause the billing change, revert affected accounts and credit customers.",
        "no_action": "Acknowledge the alert and close it.",
    },
    action_for={
        "app_regression": "rollback_release",
        "network_degradation": "dispatch_network",
        "billing_error": "fix_billing",
        "healthy": "no_action",
    },
    schema_doc="""\
contacts_hourly(region, ts, app_version, contacts, via_chat, via_phone, cat_network, cat_billing, cat_app, cat_other)
network_daily(region, day, dropped_call_pct, data_success_pct, sites_alarming)
app_daily(region, day, app_version, crash_free_pct, chat_error_pct, one_star_reviews)
billing_daily(region, day, invoices, avg_bill, credit_requests)
changes(region, ts, system, change, notes)
ticket_samples(region, ts, channel, category, lang, text)   -- lang is 'en' or 'fr'
contacts_hourly has one row per region and hour: ts is 'YYYY-MM-DD HH:MM', so daily totals need GROUP BY substr(ts, 1, 10).
The other KPI tables have one row per region and day ('YYYY-MM-DD'). cat_* count contacts by reason.
chat_error_pct is the share of in-app support chats that fail to start. changes is the change log (app releases,
network work and alarms, billing changes, IT incidents); ticket_samples are real customer messages.""",
    runbook_dir=Path(__file__).parent / "runbooks",
)
