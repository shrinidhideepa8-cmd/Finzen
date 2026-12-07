# Design notes

Short notes on the decisions behind FinGuard, mainly for myself and for anyone reviewing the code.

## Data

- 12 weeks of payments from about 2,500 accounts and 320 merchants, starting 1 June 2026.
- Genuine behaviour includes the awkward cases: families share a phone, offices and public Wi-Fi share a network, and people travel.
- Five fraud tactics. Account takeover, card testing and burst mule rings appear throughout. SIM swap and slow mule rings appear only from week 9, so they are absent from training.
- Every account, device and merchant ID has the same format whether it is fraud or not, and transaction IDs are numbered in time order after the data is generated.

## Features

`FeatureState` keeps running statistics per account, device, network and merchant. For each payment it first computes features from what it already knows, then records the payment. Training and the live API call exactly the same code.

The "how many accounts used this device" style counts only look back 7 days, which keeps old links from piling up.

There are deliberately no features built from past fraud labels: a bank only learns those later.

## Splits

| Weeks | Used for |
| --- | --- |
| 1–6 | training while choosing settings |
| 7–8 | choosing the alert line, the anomaly weight and the ring threshold |
| 9–12 | final test, run once |

The final model is retrained on weeks 1–8 with the chosen settings.

## Model

A random forest (300 trees, balanced subsamples) and an isolation forest. Their blend weight was chosen on validation and came out as 0, meaning the anomaly score did not help on the validation weeks. I kept the code path so the choice stays visible and testable.

## Alert line

For a line `t`, every payment with risk ≥ `t` is held:

```
net saving = fraud amount stopped − ₹150 × held payments − ₹100 × genuine payments held
```

The line with the best net saving on weeks 7–8 is used on weeks 9–12. The dashboard lets you change both costs and redraws the curve in the browser.

## Rings

1. Link two accounts if they used the same device (weight 3), the same network (weight 2, ignored if more than 12 accounts used it) or the same small merchant (weight 1, merchants with at most 15 customers).
2. Run Louvain community detection; keep groups of 4 or more.
3. Score = 0.35 × density + 0.25 × share of device/network links + 0.15 × share of young accounts + 0.25 × the group's 75th-percentile payment risk.
4. Choose the flag threshold on validation weeks.

A flagged group counts as a real ring when it covers at least half of the ring and at least half of its members belong to that ring.

Louvain sometimes splits a perfectly isolated ring in two, so I also tried finding connected components first. On validation weeks it did worse (1 of 2 rings against 2 of 2), so the simpler method stayed.

## Live feed

When the API starts it loads the feature state as it stood at the end of week 8, then replays weeks 9–12 one payment at a time. When it reaches the end it resets and starts again. Each browser connection first receives the recent payments, then every new one.
