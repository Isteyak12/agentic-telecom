# Contact-Volume Alert Triage (RB-04)

## Before you act
Contact-volume alerts fire on any hour above 2x the usual volume for that hour of the day. Most are noise. Before taking action:
1. Compare the last 24 to 72 hours against the 7-day baseline, not a single hour.
2. Check the change log for short IT or network events at the time of the spike. A portal or login outage of under an hour produces a one-hour spike of "other" contacts that clears on its own.
3. Check network, app and billing KPIs: if all are within normal ranges, the region is healthy.

## Normal ranges
- Daily contacts: within 15% of the region's 7-day average.
- Contact reasons: network 20-28%, billing 26-34%, app 14-22%, other 24-32%.
- Chat share of contacts: 55% to 60%.
- Dropped calls at or below 0.8%; data success at or above 99.0%.
- Chat errors at or below 2%; crash-free sessions at or above 99.4%.
- Average bill and credit requests within their 7-day averages (see RB-03 for limits).

## Action for an isolated spike
No action needed. Acknowledge the alert, link the change log entry that explains it, and close it.
