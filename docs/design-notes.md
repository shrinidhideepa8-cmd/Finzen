# Design notes

How FinGuard works, and why each decision was made. The README has the results; this file has the reasoning.

## 1. Data

- 12 weeks of payments from about 2,500 accounts and 320 merchants, starting 1 June 2026. Everything is synthetic.
- Every account, device and merchant ID has the same format whether fraud is involved or not, and transaction IDs are numbered in time order after generation. (The first version leaked the answer through IDs.)
- **Fraud tactics:** account takeover, card testing and burst mule rings run all 12 weeks. SIM swap and slow mule rings start in week 9, so the model meets them for the first time in the test weeks.
- **Genuine look-alikes,** so that false alarms are possible:
  - travellers on a new network in a new city (sometimes abroad);
  - payday rent and family transfers far above usual;
  - customers who just changed phone;
  - late-night bursts of small game top-ups;
  - student hostels, where brand-new accounts share one Wi-Fi and one canteen. These look like a ring on purpose.
- **Late, imperfect labels:**
  - About 92% of fraud is eventually reported, with a median delay of about 6 days.
  - A few genuine payments are wrongly disputed.
  - `known_labels(df, t)` returns only what the bank knew at time `t`. Every training step uses it; every score is checked against the true label.

## 2. Features

`FeatureState` keeps running statistics per account, device, network and merchant. For each payment it first computes features from what it already knows, then records the payment. Training and the live API run exactly the same code, so they cannot drift apart.

Counts of "accounts on this device/network/merchant" only look back 7 days. There are no features built from past fraud labels.

## 3. Timeline

| Weeks | Used for |
| --- | --- |
| 1–6 | training while choosing settings |
| 7–8 | validation: hold line, label maturity window, ring threshold, drift false alarms |
| 9–12 | test, run once; the model is retrained at the start of each week |

## 4. Model and the label maturity window

- **Model:** a random forest (250 trees, balanced subsamples).
- **Why the newest week is held back:** most of its fraud has not been reported yet. Training on it teaches the model that fresh fraud is genuine, which badly hurt recall in experiments. So the model trains on everything except the newest `h` weeks.
- **Choosing `h`:** 0, 1 or 2 weeks, compared on validation by net saving. At least 1 is required, because the held-back week calibrates the confidence bands.
- **Weekly retraining:** each Monday in the test weeks, the model is refit with the reports that have arrived. The hold line stays the one chosen on validation.

## 5. Confidence bands (split-conformal)

The held-back week was never seen by the model, so its scores calibrate two lines, one per class:

- the line above which 90% of reported fraud scored, which marks the **fraud-like** band;
- the line below which 90% of genuine payments scored, which marks the **normal** band.

A score that falls in both bands, or in neither, is **unsure**.

The 90% promise assumes new payments resemble the calibration week. The test weeks deliberately break that assumption for the new tactics, and the measured coverage shows it. That is the reason the drift alarm exists.

An earlier attempt calibrated on the forest's out-of-bag scores. It looked valid but covered far less than promised, because payments in one fraud burst are near-copies of each other.

## 6. Drift alarm

An alarm based on "unusual payments" (an isolation forest) was tried first and dropped. New tactics are a small share of daily traffic, and ordinary daily swings hid them completely.

The alarm that stayed watches **fraud reports for payments the model allowed**:

1. Count distinct accounts with such reports over the last 7 days.
2. Learn the normal level on a calm, held-out week.
3. Raise the alarm when a count would happen by chance less than 1 time in 1,000 (Poisson test).

When it fires, a population stability index compares the missed fraud with the fraud the model was trained on, to say what changed.

It was validated the same way it runs in the test weeks:
- a model trained on weeks 1–4 is "live" from week 5;
- week 6 gives the calm level;
- weeks 7–8 are watched for false alarms.

## 7. Rings, past-only

Every 6 hours, these steps run on the previous 14 days of payments:

1. **Link accounts:**
   - same device: weight 3;
   - same network: weight up to 2, shrinking as more accounts share it, and ignored above 12 accounts;
   - same small merchant: weight 1, merchants with at most 15 customers.
2. **Find groups:** run Louvain community detection. Any group over 20 accounts is split again at a higher resolution, because Louvain tends to absorb a small crew into a large, loosely linked neighbourhood.
3. **Score each group** from 0 to 1:

   | Signal | Weight |
   | --- | --- |
   | density | 0.30 |
   | shared device/network links | 0.20 |
   | share of young accounts | 0.10 |
   | 75th-percentile payment risk | 0.20 |
   | money funnelled into a merchant that almost only this group pays | 0.20 |

   The weights are set by hand, not tuned. The flag threshold is chosen on validation weeks.
4. **Judge the results:**
   - A ring is caught at the first run where a flagged group covers at least half of it, and at least half of the group belongs to it.
   - Groups matching a ring that ended before the test weeks count as neither a catch nor a false alarm.
   - "Rescued" means fraud payments by flagged accounts made after the flag that the payment model missed.

## 8. Live API

- When the API starts, it loads the feature state as it stood at the end of week 8 and replays weeks 9–12 one payment at a time. Each week uses the model that was live then.
- Ring flags appear only once the ring had been detected. The drift alarm shows its state at the end of the previous day.
- The what-if endpoint is rate limited per visitor.
