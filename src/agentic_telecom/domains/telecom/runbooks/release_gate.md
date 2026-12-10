# App Release Gate (RB-01)

## Promotion criteria
A canary app release may be rolled out to more regions only if, over at least 48 hours of canary traffic:
- In-app support chat error rate (chat_error_pct) is at or below 2%.
- Crash-free sessions stay at or above 99.4%.
- One-star reviews per day are no more than 2x the region's 7-day average before the release.
A drop in support contacts on its own is NOT evidence of a better release. It can mean customers can no longer reach support. Check the chat share of contacts: normally 55% to 60%.

## Regression after a release
If app health worsens after a release (chat errors, crashes or one-star reviews above the limits) while network and billing KPIs are stable, the release caused it.
Action: roll the region back to the previous app version immediately, halt the rollout to other regions, and file a release regression ticket with the app_daily evidence.

## Patch releases
Patch versions (for example v5.1 to v5.1.1) that change only SDKs or crash handling, with no UI or support-flow changes, are not expected to change contact volume. Treat a patch as a suspect only if app health worsens right after it.
