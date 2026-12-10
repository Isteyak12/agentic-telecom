# Billing Incidents (RB-03)

## Signs
A billing incident follows a billing change (price rule, plan migration, invoice run). Look for:
- Average bill more than 5% above the region's 7-day average.
- Credit requests more than 2x the 7-day average.
- Billing-reason contacts (cat_billing) rising while network and app contacts stay flat.
- Customers reporting charges for plans or prices they did not agree to.

## Customer notice rule
Price increases and plan changes require 30 days of written notice to the customer. A migration applied mid-cycle or without notice is a billing error even if the new price is correct.

## Action
Fix billing: pause the billing change or migration batch, revert affected accounts to their previous plan and price, apply automatic credits for the difference, and escalate to Billing Operations with the change ID.
The app and the network are not involved. Do not roll back app releases for a billing incident.
