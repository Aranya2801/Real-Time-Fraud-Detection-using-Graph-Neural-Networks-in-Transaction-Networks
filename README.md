# Real-time fraud detection with graph neural networks

[![tests](https://github.com/Aranya2801/Real-Time-Fraud-Detection-using-Graph-Neural-Networks-in-Transaction-Networks/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Real-Time-Fraud-Detection-using-Graph-Neural-Networks-in-Transaction-Networks/actions/workflows/tests.yml)
[![live demo](https://img.shields.io/badge/live_demo-open-c2410c)](https://aranya2801.github.io/Real-Time-Fraud-Detection-using-Graph-Neural-Networks-in-Transaction-Networks/)

Scoring payments as they happen, using the graph of who has paid whom over
the last week. The repo has a transaction-network simulator with three
injected fraud patterns, leakage-free temporal features, GCN / GraphSAGE / GAT
and a direction-aware variant, strong tabular baselines, a streaming scorer
with a latency budget, per-alert explanations and a small FastAPI service.
Everything runs on a laptop CPU.

The [live demo](https://aranya2801.github.io/Real-Time-Fraud-Detection-using-Graph-Neural-Networks-in-Transaction-Networks/)
plays back three test days of the streaming scorer (17.7k payments, 168 alerts)
and shows the local graph and occlusion explanation behind each alert. The scores
were recorded from the real model by `scripts/export_demo.py`; the page does no
scoring of its own.

The question I wanted to answer: when you give a gradient-boosted model the
same per-account aggregates a GNN sees, what does message passing still add,
and for which kinds of fraud?

Short answer from the experiments below:

* Message passing adds a lot over the same network without it (AP 0.838 to
  0.917 for GCN), and almost all of the gain is on fraud that lives in the
  structure: mule rings and merchant collusion.
* A tuned LightGBM on transaction + account features is a hard baseline
  (AP 0.921). It beats every single GNN on card testing, which is a velocity
  pattern on one card and has little graph signal.
* The two are complementary. A plain rank average of GraphSAGE and LightGBM
  is the best model (AP 0.934, 88% of fraud caught at a 0.1% false positive
  rate).
* In the streaming replay, refreshing GNN embeddings more often made the
  model worse, not better (AP 0.920 at a daily refresh, 0.891 at 15 minutes),
  mostly because the model was trained on midnight snapshots. Details in
  [Streaming](#streaming).

## Contents

* [Data](#data)
* [Results](#results)
* [Streaming](#streaming)
* [Explaining an alert](#explaining-an-alert)
* [Running it](#running-it)
* [Elliptic (real data)](#elliptic-real-data)
* [Layout](#layout)
* [Limitations and next steps](#limitations-and-next-steps)

Full write-up of the simulator, features, protocol and models: [docs/method.md](docs/method.md).

## Data

`fraudgnn/simulate.py` generates 60 days of payments between 4,000 customers
and 300 merchants: about 328k transactions, 0.82% fraud.

| Fraud pattern | Share | What it looks like |
|---|---:|---|
| Mule ring | 45% | victims send money to one of 8-19 mules; mules pass it on inside the ring to a cash-out account, which pays a crypto exchange |
| Card testing | 36% | a stolen card tries 4-14 tiny online charges in 30 minutes, then buys electronics |
| Collusion | 19% | a group of accounts keeps buying, often in round amounts, from a merchant they control |

Honest behaviour is written to overlap with each of these: landlords and
small traders who collect P2P money from many people and move it on, rent
splits, in-app purchase bursts, gift-card amounts, new accounts and new
merchants opening all the time. Half the mules are old accounts (recruited
people, not freshly opened ones), and fraudster accounts also do ordinary
shopping.

My first version was far too easy (LightGBM hit AP 0.998 on transaction
features alone, because every mule was a brand new account and mule transfers
were several times larger than anything honest). [docs/method.md](docs/method.md#2-the-simulated-network)
lists what I changed so that doing well needs the graph.

Protocol: transactions on day d are scored using the graph of days
[d-7, d) and their own online features, nothing later. Days 7-39 train,
40-47 validation, 48-59 test (71,788 transactions, 439 fraud).

## Results

Test days, mean ± std over 3 seeds. AP = average precision. Per-pattern AP
is each pattern's fraud against all legit traffic. Full table with ROC-AUC
and recall at 1% FPR: [results/benchmark.md](results/benchmark.md).

| Model | AP | Recall @0.1% FPR | AP mule ring | AP card testing | AP collusion |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.406 | 0.262 | 0.338 | 0.262 | 0.008 |
| LightGBM, transaction features only | 0.631 ± 0.005 | 0.488 ± 0.008 | 0.446 ± 0.006 | 0.763 ± 0.007 | 0.183 ± 0.013 |
| LightGBM, transaction + account features | 0.921 ± 0.001 | 0.866 ± 0.002 | 0.900 ± 0.001 | **0.851** ± 0.001 | 0.761 ± 0.008 |
| MLP (same inputs, no message passing) | 0.838 ± 0.006 | 0.689 ± 0.013 | 0.816 ± 0.011 | 0.660 ± 0.015 | 0.579 ± 0.091 |
| GCN | 0.917 ± 0.004 | 0.866 ± 0.019 | 0.918 ± 0.005 | 0.773 ± 0.026 | **0.910** ± 0.021 |
| GraphSAGE | 0.900 ± 0.012 | 0.821 ± 0.016 | 0.928 ± 0.023 | 0.597 ± 0.034 | 0.903 ± 0.061 |
| GAT | 0.911 ± 0.023 | 0.838 ± 0.042 | 0.925 ± 0.023 | 0.699 ± 0.036 | 0.748 ± 0.194 |
| Directed SAGE + JK | 0.895 ± 0.003 | 0.814 ± 0.010 | 0.932 ± 0.007 | 0.614 ± 0.008 | 0.852 ± 0.107 |
| GraphSAGE embeddings into LightGBM | 0.925 ± 0.011 | 0.875 ± 0.026 | 0.926 ± 0.006 | 0.764 ± 0.063 | 0.712 ± 0.102 |
| GraphSAGE + LightGBM, rank average | **0.934** ± 0.004 | **0.882** ± 0.006 | **0.936** ± 0.006 | 0.802 ± 0.017 | 0.893 ± 0.027 |

![AP by fraud pattern](results/per_pattern_ap.png)

What I read from this:

1. The MLP row is the important control. It has the same scorer, the same
   account features and the same transaction features as the GNNs; only
   message passing is missing. Adding it lifts collusion AP from 0.58 to
   about 0.90 and mule rings from 0.82 to about 0.92. A colluding member looks
   normal on its own. What gives it away is that the merchant it buys from
   is mostly bought from by accounts that look like it.
2. LightGBM on the same aggregates closes most of that gap on mule rings
   (0.900) but not on collusion (0.761). Trees are much better than any of my
   neural scorers on card testing, where the signal is something like "this
   card made 9 charges in the last hour" and comes from the transaction features.
3. The directed variant (separate weights for money in and money out, after
   Dir-GNN) has the best mule-ring AP of the single models and the lowest
   variance there, but it does not beat plain GraphSAGE overall. In this data
   the account features already carry in/out statistics, which probably
   takes away most of what direction would add.
4. Feeding GraphSAGE embeddings into LightGBM is unstable (collusion 0.71 ±
   0.10). The embeddings on training days come from a GNN that was trained on
   those same days' labels, so the trees learn to trust them more than they
   deserve on unseen days. A rank average of the two scores avoids that and is
   the best model overall. Out-of-fold embeddings would be the proper fix.
5. GAT has the highest variance between seeds, especially on collusion.
   With about 1,800 training frauds, attention has a lot of freedom.

![Precision-recall curves](results/pr_curves.png)

## Streaming

`StreamingScorer` keeps per-account rolling state and cached GNN embeddings.
Each payment costs one feature update plus the small scorer MLP. Embeddings
are recomputed on a timer, off the payment path, by rebuilding the 7-day graph
(about 27 ms for 4.5k accounts and ~29k links). With a 24 h timer it
reproduces the offline evaluation exactly; a test checks this.

`scripts/stream_replay.py` replays the 12 test days transaction by transaction.
I expected fresher embeddings to help, since an hourly refresh lets the graph
see today's activity. They did not:

| Trained on | Refresh every | AP | Recall @0.1% FPR | AP card testing | AP collusion | Scoring p50 / p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| daily snapshots | 24 h | 0.920 | 0.863 | 0.613 | 0.921 | 0.08 / 0.28 |
| daily snapshots | 6 h | 0.914 | 0.854 | 0.597 | 0.923 | 0.12 / 0.39 |
| daily snapshots | 1 h | 0.901 | 0.834 | 0.559 | 0.933 | 0.09 / 0.44 |
| daily snapshots | 15 min | 0.891 | 0.820 | 0.487 | 0.930 | 0.11 / 0.65 |
| 1 h snapshots | 24 h | 0.827 | 0.720 | 0.406 | 0.154 | 0.10 / 0.47 |
| 1 h snapshots | 1 h | 0.848 | 0.738 | 0.513 | 0.176 | 0.11 / 0.43 |
| 1 h snapshots | 15 min | 0.857 | 0.752 | 0.604 | 0.174 | 0.10 / 0.61 |

![Freshness vs accuracy](results/freshness.png)

The loss is almost all card testing (0.61 down to 0.49). A model trained on
midnight snapshots has never seen a card whose own burst of test charges
from an hour ago is already inside its account features. When serving shows
it one, the input is off the training distribution and the score gets worse.
Collusion gets slightly better with fresher graphs, which is what I had
expected in general.

To test that explanation I trained the same model on hourly snapshots
(`--snap-every 1`, 8 random hours per day per epoch, gradients accumulated
over 8 snapshots). That model behaves the other way round: it improves as
the refresh gets faster, and at a 15 min refresh its card-testing AP (0.604)
is back to where the daily model started. So the mismatch explanation holds up.
But the hourly model is worse overall, because it loses collusion almost
completely (0.15-0.18). Each hourly step has only ~230 transactions and one or two
frauds, and collusion purchases are spread thinly over the day, so I suspect
it is a training problem rather than something about fresh graphs, but I
haven't pinned it down. Full table, including precision and recall at the
alert threshold: [results/streaming.md](results/streaming.md).

Takeaways for a real deployment: refresh at the interval you trained with.
Don't speed up the refresh just because it is cheap (27 ms here). Scoring
latency is not the bottleneck at this scale: p99 is under 1 ms per payment
in pure Python.

## Explaining an alert

`GET /explain/{txn_id}` answers "why was this flagged" by occlusion on the
2-hop neighbourhood of the two accounts. It removes one link at a time and
re-scores, then resets one transaction feature at a time to its average. For the mean-aggregation
encoders the subgraph gives exactly the full-graph embeddings (there is a
test for this), so the numbers are real score changes and not approximations.

This is the first mule-ring payment flagged in the demo (`python scripts/demo.py`):
account 4397 sends 645.29 to 4406. The day before, 4397 had received 662.42 from
4389 and 111.62 from 4403.

```
score 0.99999999 (logit 18.0), 2-hop subgraph of 1404 accounts

top links                       logit drop if removed
  4397 -> 4215 (a grocery shop)    1.30
  4403 -> 4397                     0.81
  4389 -> 4397                     0.58
  4406 -> 4189 (a merchant)        0.56
  4406 -> 4015 (a merchant)        0.40

top transaction features        logit drop if set to average
  log_amount                       6.68
  src_age                          2.51
  new_pair                        -1.91
  hour_cos                         1.00
  src_out_amt_24h                 -0.82
```

4389, 4403, 4397 and 4406 are all in the same ring, so two of the top links
point the analyst straight at other ring members. The top link is a grocery
purchase by 4397. It is legit, but it is part of what tells the model what
kind of account 4397 is (mostly P2P money in and out, very little shopping).
Negative values mean the feature argued against fraud.

## Running it

Python 3.10+. CPU is enough. On Windows, use the same commands in PowerShell.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

pytest                                         # 22 tests, under a minute
python scripts/benchmark.py                    # all models, 3 seeds, ~30 min
python scripts/benchmark.py --seeds 0 --models lgbm,sage   # quick look
python scripts/train.py --out artifacts/sage.pt
python scripts/train.py --snap-every 1 --out artifacts/sage_1h.pt   # ~40 min
python scripts/stream_replay.py --models artifacts/sage.pt,artifacts/sage_1h.pt
python scripts/demo.py                         # API + explanation example
python scripts/export_demo.py                  # data for the browser demo in docs/
```

The first run simulates the data and caches it in `data/` (about 20 s).

Serving:

```
uvicorn fraudgnn.api:app --port 8000
```

```
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
     -d '{"src": 12, "dst": 4410, "ts": 4147300, "amount": 640, "channel": "p2p", "new_device": true}'
{"txn_id":0,"score":0.99608,"flagged":true,"latency_ms":0.661}

curl localhost:8000/explain/0
```

(Account 12 is an ordinary customer and 4410 is a mule in the simulated data.)

Environment variables: `FRAUDGNN_MODEL` (default `artifacts/sage.pt`),
`FRAUDGNN_DATA` (default `data`), `FRAUDGNN_REFRESH_SEC` (default 3600).
On start-up the service replays the history before the test period to build
its state, then expects transactions in time order (it answers 409 to
anything older than the last one). Unknown account ids are registered as new
accounts.

## Elliptic (real data)

The same model families run on the Elliptic Bitcoin dataset (Weber et al.,
2019), as node classification with the usual temporal split (train on steps
up to 34, test on 35-49). Download the three CSVs from Kaggle into a folder
and run:

```
python scripts/run_elliptic.py --dir path\to\elliptic_bitcoin_dataset
```

It writes `results/elliptic.md`. I haven't committed Elliptic numbers yet. The
loader and script are tested on synthetic CSVs of the same format, but the
dataset itself is not in this repo.

## Layout

```
fraudgnn/
  simulate.py    transaction network + fraud patterns
  features.py    online transaction features, snapshot account features
  data.py        daily snapshots, temporal split, scalers
  models.py      MLP / GCN / GraphSAGE / GAT / directed SAGE encoders + scorer
  train.py       GNN and LightGBM training
  metrics.py     AP, recall at fixed FPR, per-pattern AP
  stream.py      streaming scorer with timed embedding refresh
  explain.py     occlusion explanations
  api.py         FastAPI service
  elliptic.py    Elliptic loader
scripts/         benchmark, train, stream_replay, demo, export_demo, run_elliptic
tests/           22 tests (causality of features, online == offline, API, ...)
results/         tables and figures produced by the scripts
docs/method.md   design notes and references
docs/index.html  browser demo (GitHub Pages), reads docs/demo.json
```

## Limitations and next steps

* The data is simulated. I made it as hard as I could make it honestly, but
  the patterns are still ones I wrote, so a model can only learn what I put
  in. The Elliptic script is there to check the conclusions on real data.
* Labels are used as if they arrive instantly. In practice chargebacks come
  weeks later, and a model that uses recent labels (e.g. "this account paid a
  known mule") would need label delay modelled explicitly.
* No temporal GNN (TGN, TGAT). The snapshot approach was enough to ask the
  questions here, and the streaming result above suggests freshness alone is
  not free. A continuous-time model trained end to end on the event stream is
  the natural next experiment.
* Explanations are occlusion-based and cost one forward pass per link. That is
  fine for an analyst clicking on an alert, but not something to run on every
  transaction.

## License

Apache 2.0, see [LICENSE](LICENSE).
