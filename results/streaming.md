Stream replay of test days (71788 transactions, 439 fraud), GraphSAGE. Alert threshold set at 0.5% FPR on the validation days.

| Trained on | Refresh every | AP | Recall @0.1% FPR | AP mule ring | AP card testing | AP collusion | Precision @thr | Recall @thr | Scoring p50 (ms) | Scoring p99 (ms) | Refresh (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| daily snapshots | 24 h | 0.920 | 0.863 | 0.955 | 0.613 | 0.921 | 0.538 | 0.929 | 0.08 | 0.28 | 27 |
| daily snapshots | 6 h | 0.914 | 0.854 | 0.954 | 0.597 | 0.923 | 0.534 | 0.923 | 0.12 | 0.39 | 27 |
| daily snapshots | 1 h | 0.901 | 0.834 | 0.951 | 0.559 | 0.933 | 0.526 | 0.909 | 0.09 | 0.44 | 27 |
| daily snapshots | 15 min | 0.891 | 0.820 | 0.951 | 0.487 | 0.930 | 0.530 | 0.895 | 0.11 | 0.65 | 28 |
| 1 h snapshots | 24 h | 0.827 | 0.720 | 0.876 | 0.406 | 0.154 | 0.447 | 0.893 | 0.10 | 0.47 | 30 |
| 1 h snapshots | 6 h | 0.832 | 0.722 | 0.871 | 0.430 | 0.162 | 0.443 | 0.902 | 0.08 | 0.29 | 24 |
| 1 h snapshots | 1 h | 0.848 | 0.738 | 0.876 | 0.513 | 0.176 | 0.452 | 0.920 | 0.11 | 0.43 | 28 |
| 1 h snapshots | 15 min | 0.857 | 0.752 | 0.874 | 0.604 | 0.174 | 0.455 | 0.923 | 0.10 | 0.61 | 27 |
