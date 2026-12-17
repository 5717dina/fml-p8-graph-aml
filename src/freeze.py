"""Freeze the app model and write the small tables the app reads.

The frozen model is chosen by VALIDATION PR-AUC (steps 30-34) among the refit candidates;
test results play no part in the choice. The app never retrains: it only reads these files.
"""
import json
import numpy as np
import pandas as pd
import torch
import joblib
from config import *
from data import load, feature_cols
from models import GCN, gcn_scores

df, edges = load()
cand = joblib.load(MODELS / "frozen_candidates.joblib")
name = max(cand, key=lambda k: cand[k]["val_pr_auc"])
c = cand[name]
print("validation PR-AUC:", {k: round(v["val_pr_auc"], 4) for k, v in cand.items()}, "->", name)

test_nodes = np.where(np.isin(df.step, list(TEST_STEPS)))[0]          # all test-period nodes, incl. unknown
X = df[c["cols"]].values.astype(np.float32)
if name.startswith("C_"):
    xt = torch.as_tensor((X - c["mu"]) / c["sd"], dtype=torch.float32)
    g = GCN(xt.shape[1]); g.load_state_dict(torch.load(MODELS / c["gcn"]))
    _, h = gcn_scores(g, xt, torch.as_tensor(edges[["src", "dst"]].values.T.copy()), test_nodes)
    Xin = np.hstack([X[test_nodes], h[test_nodes]])
else:
    Xin = X[test_nodes]
score = c["model"].predict_proba(Xin)[:, 1]
joblib.dump({k: v for k, v in c.items()}, MODELS / "frozen_model.joblib")

nodes = pd.DataFrame({"txId": df.txId.values[test_nodes], "step": df.step.values[test_nodes],
                      "risk": score.round(5), "flagged": score >= c["threshold"]})
# the true label is kept in a separate file for evaluation only; the app's tools never read it
nodes.to_parquet(ROOT / "app" / "data" / "test_scores.parquet", index=False)
e = edges[np.isin(edges.src, test_nodes)]
pd.DataFrame({"src": df.txId.values[e.src], "dst": df.txId.values[e.dst]}).to_parquet(
    ROOT / "app" / "data" / "test_edges.parquet", index=False)
drift = pd.read_csv(REPORT / "drift_by_step.csv")
drift.to_csv(ROOT / "app" / "data" / "drift_by_step.csv", index=False)
main = pd.read_csv(REPORT / "main_table.csv")
label = {"RF_AF": ("Random forest", "AF"), "RF_LF": ("Random forest", "LF"),
         "C_AF": ("RF + GCN emb.", "AF"), "C_LF": ("RF + GCN emb.", "LF")}[name]
row = main[(main.model == label[0]) & (main.features == label[1])].iloc[0]
psi_train_max = float(drift[drift.step <= 34].psi_mean.quantile(0.95))
meta = dict(model=f"{label[0]} ({label[1]})", threshold=float(c["threshold"]),
            val_pr_auc=float(c["val_pr_auc"]), test_f1=float(row.f1), test_f1_35_42=float(row.f1_35_42),
            test_f1_43_49=float(row.f1_43_49), test_precision=float(row.precision), test_recall=float(row.recall),
            psi_warn=psi_train_max, psi_warn_rule="warn when a step's mean PSI exceeds the 95th percentile of the mean PSI of the training steps (1-34)",
            top_k=TOP_K)
(ROOT / "app" / "data" / "model_card.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
