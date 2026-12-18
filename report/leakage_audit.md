# Leakage audit (P8)

Reviewer role: leakage-auditor (`.claude/agents/leakage-auditor.md`). Checked on 2026-12-18 against the code in
`src/` and the cleaned data in `data/clean/`.

| Check | How it was checked | Result |
|---|---|---|
| No edge links two time steps | `nodes.parquet` + `edges.parquet`: edges with different source and target step = 0 (also in `report/data_summary.txt`) | PASS |
| Each transaction appears once | duplicated `txId` = 0 | PASS |
| Time-step column is not a model input | `src/data.py` keeps `step` only for splitting | PASS |
| Splits are ordered in time | `src/config.py`: fit 1-29, validation 30-34, train 1-34, test 35-49; `run_experiment.py` selects nodes by these ranges | PASS |
| Training graph has no test nodes | GCN uses `subgraph(...)` on the training-step mask (`src/models.py`) | PASS |
| Settings chosen without test data | thresholds, epochs and hyperparameters chosen on steps 30-34, logged in `report/trials.csv` (32) and `report/ext_temporal/temporal_trials.csv` (20) | PASS |
| Online retraining uses only past labels | `src/ext_rolling.py`: model for step t is fit on labelled steps <= t - d; threshold on steps t-d-2..t-d | PASS |
| App does not retrain on test labels by default | app loads the frozen model; `app/retrain.py` refits only on labels 1-34, outcomes <= t - d and analyst decisions | PASS |
| Report numbers match result tables | F1, PR-AUC and step-group F1 in the report checked against `report/main_table.csv` and `report/ext_rolling/` | PASS |

Notes. The validation steps were easier than the test steps (RF PR-AUC 0.99 against 0.80), so validation choices
were optimistic; this is a limitation, not leakage. The RF + GCN embedding model uses embeddings of training nodes
from a GCN trained on the same labels, which can make the forest overfit them; this is reported as a limitation.
