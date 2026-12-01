# Network Degradation (RB-02)

## Signs
Network degradation usually builds over days, not minutes. Look for:
- Dropped call rate above 0.8% (normal is about 0.55%).
- Data session success below 99.0% (normal is about 99.3%).
- More than 1 site alarming per day, or an open NOC alarm on a backhaul link.
- Network-reason contacts (cat_network) rising while billing and app contacts stay flat.
Customers often blame their phone or the app first. An app release in the same week is a coincidence unless app health also worsened.

## Action
Dispatch the network operations team: raise the related NOC ticket to P2, send a field crew to the affected site or backhaul link, and post a known-issue notice for the area so agents can answer quickly.
Do not roll back app releases for a network problem. It does not help and delays the real fix.
