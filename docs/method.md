# Method

This file describes the data, the features, the evaluation protocol and the
models in enough detail to reproduce or argue with the results.

## 1. Why a simulator

Public fraud datasets with a real transaction graph are rare. IEEE-CIS and the
Kaggle credit card set have no counterparty, PaySim has one but its fraud is a
single fixed pattern (transfer then cash-out), and Elliptic is about Bitcoin
transactions, not accounts. I wanted a graph where:

* nodes are accounts and edges are timestamped payments,
* several fraud patterns exist side by side, some of which are only visible
  through the graph and some of which are not,
* honest behaviour sometimes looks like fraud, so per-transaction rules don't
  solve the task.

`fraudgnn/simulate.py` builds that. Elliptic support is included as a check
on real data (section 6).

## 2. The simulated network

Default config: 4,000 customers, 300 merchants, 60 days, about 328k
transactions, 0.82% fraud.

Honest traffic:

| Behaviour | Details |
|---|---|
| Card purchases | Poisson per customer per day, 60% at one of 5 favourite merchants, the rest Zipf over all merchants; amount log-normal by merchant category; 5% are round gift-card amounts |
| P2P transfers | 85% within the customer's community (120 communities), 15% larger "rent / family" transfers |
| Rent splits | a customer pays 3-5 friends the same round amount within an hour |
| Micro bursts | 3-8 small online charges within 30 minutes (in-app purchases) |
| Hubs | 3% of customers (landlords, small traders, crypto investors) collect P2P money from many people and move large sums to one payee or an exchange |
| Late joiners | 15% of customers and 15% of merchants open during the period |

Fraud:

| Pattern | Share of fraud | What happens |
|---|---:|---|
| Mule ring | 45% | 8 rings of 8-19 mules plus a cash-out account. Victims (existing customers) send 1-2 transfers to random ring members, 40% of them round amounts. Each mule forwards 70-95% to another member within 1-12 h, who passes it on to the cash-out account; the cash-out account pays a crypto exchange daily. Half the mules are old real accounts (recruited), half were opened for the job. |
| Card testing | 36% | A stolen card makes 4-14 charges under 10 at online merchants within 30 minutes, then 1-2 large electronics purchases. |
| Collusion | 19% | 5 groups of 8-19 accounts buy at a merchant they control, 30% of the time in round amounts; honest customers also shop there. |

Fraudster-controlled accounts also have ordinary, legit-labelled traffic
(grocery purchases, a friend paying them back), so a node is not simply
"bad" or "good" and most of a fraudster's neighbours are honest.

Two things here took a few iterations. In the first version every mule
was a brand new account, mule transfers were several times larger than any honest P2P
payment, and no honest account looked like a hub. LightGBM reached AP 0.998 on
transaction features alone and the benchmark was useless. The hubs, the
recruited mules, the wider honest amount distribution and spreading ring
activity over more accounts (each mule gets about one victim transfer a week)
are what made the task depend on structure. Spreading the activity thinly
is also what real rings do to stay under per-account velocity limits.

## 3. Features

Transaction features (17), computed online by `OnlineEdgeFeatures`: log
amount, hour of day (sin/cos), P2P flag, new device, round amount, sender
transactions and amount in the last 1 h / 24 h, receiver transactions,
amount and distinct senders in the last 24 h, time since the sender's
previous transaction, first time this pair transacts, sender and receiver
account age.

The offline dataset is produced by running the same class over the sorted
history. So the training features are by construction what the streaming
scorer computes, and there is a test (`test_edge_features_are_causal`) that
cutting off the future doesn't change any feature.

Account features (14), per snapshot over a trailing 7-day window: in/out
counts and amounts, distinct counterparties in/out, P2P share in/out, new
device share, round-amount share of incoming money, in/out amount ratio,
night-time share, account age, merchant flag.

## 4. Protocol

* Day d's transactions are scored with the graph of days [d-7, d) (snapshot
  at midnight) and their own online features. Nothing from day d or later
  enters the graph.
* Days 7-39 train, 40-47 validation (early stopping, thresholds), 48-59 test.
  Days 0-6 only serve as history for the first snapshot.
* Every model gets the same inputs. The tabular models see
  `[x_src, x_dst, transaction features]`, which is exactly what the GNN's scorer
  sees, minus message passing. The MLP model is the cleanest ablation: same
  architecture as the GNNs, encoder replaced by an MLP.
* Metrics: average precision (AP) is the main one. Recall at 0.1% and 1% false
  positive rate show what a fixed alert budget catches. ROC-AUC is reported but
  says little at this imbalance (all models are above 0.97). AP is also
  reported per pattern (that pattern's fraud vs all legit traffic).
* 3 seeds per model, mean ± std. The data is fixed (simulator seed 7);
  seeds change model initialisation and LightGBM's row/column sampling.

## 5. Models

All neural models are an encoder plus a 2-layer MLP scorer on
`[h_src, h_dst, transaction features]`, trained with class-weighted BCE
(pos_weight 10), Adam (lr 3e-3), one step per training day, early stopping on
validation AP (patience 8). Hidden size 64, 2 message-passing layers.

* MLP: no message passing.
* GCN, GraphSAGE (mean), GAT (4 heads): PyG layers on the undirected snapshot.
* Directed SAGE + JK: separate weights for in-neighbours and out-neighbours
  (who pays me vs who I pay), following Dir-GNN (Rossi et al. 2023), with the
  raw features and every layer concatenated at the end (jumping knowledge, as
  in H2GCN, Zhu et al. 2020). Both ideas target heterophily, which is the
  situation here.
* LightGBM: up to 2000 trees, early stopping on validation AP.
* Hybrid: LightGBM on tabular features plus the GraphSAGE embeddings of sender
  and receiver.
* Ensemble: average of the LightGBM and GraphSAGE score ranks.

## 6. Elliptic

`scripts/run_elliptic.py` runs the same families on Elliptic (Weber et al.
2019): 203k Bitcoin transactions, 165 features plus the time step, 49 time steps. Train on steps
1-29, validate on 30-34, test on 35-49, which is the usual split (train ≤ 34)
with the last five training steps held out for early stopping. This task is
node classification, so the GNNs get a linear head on the node embedding
instead of the transaction scorer.

The dataset has to be downloaded from Kaggle, so its results are not part of
the committed results; see the README for how to run it.

## 7. Streaming

`StreamingScorer` splits the work in two. Per transaction it updates the
online features and runs the scorer MLP on cached account embeddings. On a
timer it rebuilds the 7-day graph and recomputes all embeddings. With a 24 h
timer at midnight it reproduces the offline predictions exactly
(`test_daily_refresh_matches_offline`); `scripts/stream_replay.py` then
measures what shorter refresh intervals buy.

`TrainConfig(snap_every=...)` (`scripts/train.py --snap-every HOURS`) trains on
snapshots taken at that interval instead of at midnight, so a model can be
trained with the same staleness it will see when served. Each epoch samples 8
snapshot times per training day and accumulates gradients over 8 snapshots
per optimiser step, because a single hour has only a couple of frauds.
Validation uses the same interval. `TemporalDataset.chunk(t0, t1)` builds those
samples; a full-day chunk is identical to the daily sample
(`test_full_day_chunk_equals_daily_sample`).

## 8. Explanations

`fraudgnn/explain.py` uses occlusion on the 2-hop neighbourhood of the two
accounts: drop one link of the sender or receiver at a time and re-score,
and reset one transaction feature at a time to its training mean. The output
is a ranked list of links and features with the logit change for each. For the
mean-aggregation encoders the 2-hop subgraph gives exactly the full-graph
embeddings (tested), so the numbers are exact and not an approximation.

## References

* Kipf, Welling. Semi-supervised classification with graph convolutional networks. ICLR 2017.
* Hamilton, Ying, Leskovec. Inductive representation learning on large graphs. NeurIPS 2017.
* Velickovic et al. Graph attention networks. ICLR 2018.
* Weber et al. Anti-money laundering in Bitcoin: experimenting with graph convolutional networks for financial forensics. KDD Workshop on Anomaly Detection in Finance, 2019. arXiv:1908.02591
* Zhu et al. Beyond homophily in graph neural networks: current limitations and effective designs (H2GCN). NeurIPS 2020.
* Liu et al. Pick and choose: a GNN-based imbalanced learning approach for fraud detection. WWW 2021.
* Rossi et al. Edge directionality improves learning on heterophilic graphs (Dir-GNN). LoG 2023. arXiv:2305.10498
* Rossi et al. Temporal graph networks for deep learning on dynamic graphs. arXiv:2006.10637, 2020.
