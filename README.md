# FinGuard

FinGuard watches a stream of UPI, card and net-banking payments and decides, one payment at a time, which ones to hold for review. It also looks for groups of accounts working together, which no single payment would give away.

**Live demo:** _link added after deploy_

The demo replays four weeks of payments the model has never seen through the same code that would run in production. You can watch payments get held as they arrive, open any held payment to see why, explore the fraud rings it found, and move the alert line to see what it does to the money.

> Everything here is synthetic. No real people, cards or bank accounts.

## Why I rebuilt it

The first version of this project reported a ROC-AUC of 0.999. That number was mostly a mistake on my part:

- fraud-ring accounts had IDs starting with `AR`, their devices `DR` and their IPs `10.x`, so the ID alone gave the answer away;
- one feature was the account's own past fraud labels, which a bank does not have at payment time (fraud is confirmed days later);
- the graph features counted links across the whole dataset, so a payment could "see" payments from the future;
- the test set was a random shuffle, so every fraud campaign appeared in both training and test.

This version fixes all four and measures the model the way it would be used: train on earlier weeks, test once on later weeks.

## What it does

| | |
| --- | --- |
| **Honest testing** | Trained on weeks 1–8, tested on weeks 9–12. Weeks 9–12 contain two fraud tactics that never appear in training (SIM swap and slow mule rings), so the test shows how the model copes with something new. |
| **Live stream** | A FastAPI background task scores the test weeks one payment at a time and pushes each decision to the browser over Server-Sent Events. Features are computed with the same online code used in training, so training and serving cannot drift apart. |
| **Fraud-ring detection** | Accounts are linked when they share a device, a network or a rarely used merchant. Louvain community detection finds tight groups, and each group gets a score from how dense, how new and how risky it is. |
| **Money-based alert line** | Instead of the textbook 0.5, the threshold is picked to save the most rupees after counting analyst review (₹150 per alert) and the cost of delaying a genuine customer (₹100). |
| **Plain-English reasons** | Every held payment comes with up to three reasons, such as "₹19,344 already spent in the last hour", compared against what normal payments look like. |

## Results (weeks 9–12, measured once)

| | Shuffled test | Future weeks |
| --- | --- | --- |
| ROC-AUC | 0.9999 | **0.926** |
| PR-AUC | 0.996 | **0.834** |
| Fraud caught | 95.5% | **70.3%** |
| Held payments that were fraud | 99.0% | **100%** |

- Known tactics: 97.4% caught. New tactics: **15.1%**. SIM swap 41%, slow rings 0%. That gap is the honest headline: a supervised model cannot recognise what it has never seen.
- Alert line chosen on validation weeks: **0.40**. It saved **₹34.5 lakh** net in the test weeks, against ₹27.2 lakh at 0.5. With no model, the loss would have been ₹45.7 lakh.
- Ring detection flagged **4 of 7** real rings with **no false groups**: all 3 burst rings, but only 1 of 4 slow rings. It also caught 27 fraud payments (₹1.04 lakh) that the transaction model had missed.

### What doesn't work yet

The slow rings share a public network with many genuine customers, so Louvain merges them into large groups of 48 and 75 accounts, which score too low to flag. I chose the community method on validation data and did not tune it on the test weeks. Better options would be time-windowed graphs, or weighting links by how unusual they are. That is the next thing I would try.

## How it is built

```
synthetic payments (12 weeks)          finguard/generator.py
        │
online features, one payment at a time finguard/features.py
        │                       │
random forest + isolation forest      account graph + Louvain
finguard/model.py                     finguard/rings.py
        │                       │
alert line from costs                 ring scores
finguard/costs.py                     │
        └──────────┬────────────┘
                   │
        FastAPI + Server-Sent Events  api/main.py
                   │
          React dashboard             web/
```

```
fin-guard-ai/
├── finguard/     core library: data, features, model, rings, costs, reasons
├── pipeline/     training run that writes everything in artifacts/
├── artifacts/    trained model, test stream and report (committed so the API starts without training)
├── api/          FastAPI service: live feed, rings, report, what-if
├── web/          React + Vite dashboard
├── tests/        unit and API tests
└── docs/         design notes
```

## Run it locally

You need Python 3.13 and Node 22.

```bash
# API
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn api.main:app --reload --port 8000

# dashboard, in a second terminal
cd web
npm install
cp .env.example .env               # points the dashboard at localhost:8000
npm run dev
```

To regenerate the data and retrain from scratch (about 30 seconds):

```bash
python -m pipeline.train
```

To run the tests:

```bash
FEED_INTERVAL_SECONDS=0.01 python -m pytest -q tests
```

## API

| Endpoint | What it returns |
| --- | --- |
| `GET /api/feed` | Server-Sent Events: each scored payment plus running totals |
| `GET /api/stats` | Running totals for the live replay |
| `GET /api/report` | All test-week metrics |
| `GET /api/scores` | Risk score, label and amount for every test payment (used by the alert-line page) |
| `GET /api/rings` | Flagged groups |
| `GET /api/rings/{id}` | One group with its network layout and payments |
| `POST /api/whatif` | Score a payment you describe |

## Deploying

`render.yaml` deploys both parts to Render's free tier: a Python web service for the API and a static site for the dashboard. Each one is given the other's address automatically. The free API sleeps after 15 minutes without traffic, so the first visit can take about a minute while it wakes up; the dashboard shows a notice while it waits.

## License

MIT © 2026 Shrinidhi S K
