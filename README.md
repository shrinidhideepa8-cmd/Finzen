# FinGuard

FinGuard watches a stream of UPI, card and net-banking payments and decides, one payment at a time, which ones to hold for review. It retrains every week from the fraud reports that have arrived, warns when fraud starts slipping past it, and looks for groups of accounts working together.

**Live demo:** _link added after deploy_

The demo replays four weeks of payments the model has never seen. Each week uses the model that would have been live that week. You can:
- watch payments get held as they arrive, and see how sure the model is about each one;
- follow the drift alarm as a new kind of fraud appears;
- explore fraud rings as they looked when they were flagged;
- move the alert line and see what it does to the money.

> Everything here is synthetic. No real people, cards or bank accounts.

## The problem with most fraud demos

The first version of this project scored a ROC-AUC of 0.999. That came from mistakes, and most fraud-detection demos make the same ones:

1. **Leaky IDs.** Fraud accounts had different ID formats, so the ID alone gave the answer away.
2. **Labels known instantly.** The model learned from fraud labels at the moment of payment. A real bank hears about fraud days later, and some is never reported.
3. **Graph features from the future.** They were computed over the whole dataset, so a payment could "see" later payments.
4. **A shuffled test.** Every fraud campaign appeared in both training and test.
5. **No genuine customers who look suspicious,** so the model never had a false alarm. That isn't how real banks work.

This version fixes all five. It is then measured the way it would be used: settings are chosen on weeks 7–8, and it is tested once on weeks 9–12, which contain two fraud tactics it has never seen.

## What is new

| | What it does | Why it matters |
| --- | --- | --- |
| **Delayed, imperfect labels** | Fraud is reported a median of 6 days late, 9% is never reported, and some genuine payments are wrongly disputed. Training only uses reports that had arrived. | This is the situation real fraud teams work in, and it changes which methods work. |
| **Label maturity window** | The newest week is left out of training, because most of its fraud isn't reported yet. | On validation weeks, training on everything caught 63% of fraud. Holding one week back caught 97%. |
| **Weekly retraining** | Each Monday the model relearns from the reports that have come in. | New-tactic fraud caught: 28% on average, against 12% for a model frozen at week 9. |
| **Conformal confidence bands** | Every payment is marked fraud-like, normal or unsure, with a 90% promise calibrated on the held-back week. | The promise held for known fraud (99%) and broke for new tactics (59%). The page shows both. |
| **Drift alarm** | Watches fraud reports for payments the model let through and runs a Poisson test against a calm week. It also says which features changed. | It went off 3 days after the first new-tactic fraud and pointed at brand-new merchants and young accounts, which is how slow rings work. |
| **Past-only ring detection** | Every 6 hours it builds an account graph from the previous 14 days and finds communities (Louvain, with oversized groups split again). Groups are scored on shared devices, shared networks, how new the accounts are, payment risk, and money funnelled into a merchant only they pay. | All test rings were caught while active, in every dataset. It never uses hindsight. |
| **Money-based alert line** | The hold threshold maximises rupees saved after ₹150 per review and ₹100 per delayed genuine customer. | Accuracy isn't what a bank optimises. |
| **Five datasets** | The whole pipeline is rerun on five differently generated datasets. | Results are reported as averages and ranges, not one lucky run. |

## Results

### Averages over five datasets (weeks 9–12, measured once)

| Measure | Average | Range |
| --- | --- | --- |
| ROC-AUC (shuffled test, the misleading way) | 0.9996 | 0.999 – 1.000 |
| ROC-AUC (future weeks, the honest way) | **0.938** | 0.893 – 0.976 |
| Fraud caught | **71%** | 65 – 80% |
| Held payments that were fraud | **96%** | 95 – 97% |
| New-tactic fraud caught, frozen model | 12% | 5 – 22% |
| New-tactic fraud caught, retrained weekly | **28%** | 17 – 43% |
| Known fraud inside the "fraud-like" band (promise: 90%) | 99% | 98 – 100% |
| New-tactic fraud inside the "fraud-like" band (promise: 90%) | 59% | 42 – 65% |
| Rings caught while active | **100%** | 100% |
| False ring groups | 1.0 | 0 – 2 |
| Net saved in four weeks | **₹28.2 lakh** | ₹22.4 – 35.2 lakh |
| Extra saved by the money-based line vs 0.5 | ₹3.2 lakh | −₹0.8 – 5.6 lakh |
| Drift false-alarm days in 14 calm days | 2.6 | 0 – 9 |

### The demo dataset (the best of the five)

- **Model:** 80% of fraud caught, 96% of holds were fraud, about 0.7 genuine payments held a day. The most common false alarm is a large payday transfer (19% of them are held).
- **Retraining:** new-tactic fraud caught rose from 29% in week 9 to 79% in week 12. A model frozen at week 9 stayed between 12% and 29%.
- **Rings:** 8 of 8 caught with no false groups.
  - Burst rings were flagged 5–21 hours after their first fraud payment, by which time each burst was already over.
  - Slow rings were flagged after 1.5–5 days, while still active. That let FinGuard catch 73 later fraud payments (₹2.6 lakh) the payment model alone would have allowed.
- **Drift alarm:** on 3 days after the first new-tactic fraud. It stays on, because slow rings keep getting past the payment model.

## What still doesn't work

- **Slow rings get past the payment model.** Each payment looks normal. Ring detection catches the group, but only after a day or more.
- **Burst rings are flagged after the burst.** Ring detection runs every 6 hours and a burst lasts about 5. That helps investigators, but doesn't stop those payments.
- **The drift alarm can be noisy.** On one of the five datasets it raised 9 false alarm days in 14. Its normal level is learned from a single week, which is too little.
- **The confidence promise breaks under drift.** This is expected for conformal prediction, and it is why the drift alarm exists. It is still a limit.
- **The money-based line isn't always better than 0.5.** On one dataset it saved ₹0.8 lakh less. Validation weeks don't always look like test weeks.
- **It's all synthetic.** The data comes from a generator I wrote, so the model learns that generator's world. Real fraud is messier.

## How it is built

```
synthetic payments + late fraud reports        finguard/generator.py
        │
online features, one payment at a time         finguard/features.py
        │                           │
random forest, weekly retrain,      account graph every 6 h,
held-back week → conformal bands    Louvain + split, group score
finguard/model.py                   finguard/rings.py
        │                           │
missed-report drift alarm           money-based hold line
finguard/drift.py                   finguard/costs.py
        └─────────────┬─────────────┘
                      │
        FastAPI + Server-Sent Events                api/main.py
                      │
              React dashboard                       web/
```

```
fin-guard-ai/
├── finguard/     core library: data, features, model, rings, drift, costs, reasons
├── pipeline/     the training run that writes artifacts/ and the five-dataset summary
├── artifacts/    trained weekly models, test stream and report (committed so the API starts without training)
├── api/          FastAPI service: live feed, rings, report, learning, what-if
├── web/          React + Vite dashboard
├── tests/        Python tests (pytest) and web tests (vitest, in web/)
└── docs/         design notes: the reasoning behind each choice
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

To regenerate everything (about 4 minutes per dataset; `--quick` runs one):

```bash
python -m pipeline.train --quick
```

To run the tests:

```bash
FEED_INTERVAL_SECONDS=0.01 python -m pytest -q tests
cd web && npm test
```

## API

| Endpoint | What it returns |
| --- | --- |
| `GET /api/feed` | Server-Sent Events: each scored payment (risk, band, reasons, ring) plus running totals, the model in use and the drift state |
| `GET /api/learning` | Weekly retraining, label maturity, confidence bands, drift days, five-dataset summary |
| `GET /api/report` | All test-week metrics |
| `GET /api/scores` | Risk, label and amount for every test payment (used by the alert-line page) |
| `GET /api/rings` | Flagged groups with the time they were flagged |
| `GET /api/rings/{id}` | One group with its network and payments |
| `POST /api/whatif` | Score a payment you describe (30 a minute per visitor) |

## Deploying

`render.yaml` deploys both parts to Render's free tier: a Python web service for the API and a static site for the dashboard. Each one is given the other's address automatically. The free API sleeps after 15 minutes without traffic, so the first visit can take about a minute; the dashboard shows a notice while it wakes up.

## License

MIT © 2026 Shrinidhi S K
