"""Python tools the agents may call. Every number shown in the app comes from here.

The tools read only the frozen model's outputs (app/data/*). They never read true labels
and never retrain or change the threshold themselves: a retrained version exists only when the
analyst presses Retrain (app/retrain.py), and the tools then read that version's scores.
"""
import json
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "data"


@lru_cache(None)
def _frozen_scores():
    return pd.read_parquet(DATA / "test_scores.parquet")


# The model version the console is using in this run: None = the frozen model, or a retrained
# version from app/retrain.py ({"step", "threshold", "scores", ...}) that replaces the scores of its step.
_ACTIVE: ContextVar = ContextVar("active_version", default=None)


def use_version(version):
    """Set the model version the tools read for this run (None = frozen model)."""
    _ACTIVE.set(version)


def active_version():
    v = _ACTIVE.get()
    if v is None:
        return {"name": "frozen", "threshold": model_card()["threshold"]}
    return {"name": f"retrained for step {v['step']}", "threshold": v["threshold"], "step": v["step"]}


def _scores():
    s = _frozen_scores()
    v = _ACTIVE.get()
    if v is None:
        return s
    return pd.concat([s[s.step != v["step"]], v["scores"][["txId", "step", "risk", "flagged"]]], ignore_index=True)


def _threshold(step):
    v = _ACTIVE.get()
    return v["threshold"] if v is not None and v["step"] == step else model_card()["threshold"]


@lru_cache(None)
def _edges():
    e = pd.read_parquet(DATA / "test_edges.parquet")
    both = pd.concat([e, e.rename(columns={"src": "dst", "dst": "src"})])   # undirected view
    return both.groupby("src")["dst"].apply(list).to_dict()


@lru_cache(None)
def model_card():
    return json.loads((DATA / "model_card.json").read_text())


def steps():
    return sorted(_scores().step.unique().tolist())


def risk_scores(step: int, top_n: int = 50):
    """Transactions of one time step ranked by the frozen model's risk score."""
    s = _scores()
    g = s[s.step == step].sort_values("risk", ascending=False)
    top = g.head(top_n)
    return {"step": int(step), "n_transactions": int(len(g)), "n_flagged": int(g.flagged.sum()),
            "threshold": round(_threshold(step), 4), "model_version": active_version()["name"] if _ACTIVE.get() is not None and _ACTIVE.get()["step"] == step else "frozen",
            "top": [{"rank": i + 1, "txId": int(r.txId), "risk": round(float(r.risk), 4), "flagged": bool(r.flagged)}
                    for i, r in enumerate(top.itertuples())]}


def k_hop_subgraph(tx_id: int, k: int = 2):
    """Transactions within k payment links of tx_id (direction ignored), by hop."""
    adj = _edges(); seen = {tx_id: 0}; frontier = [tx_id]
    for hop in range(1, k + 1):
        nxt = []
        for n in frontier:
            for m in adj.get(n, []):
                if m not in seen:
                    seen[m] = hop; nxt.append(m)
        frontier = nxt
    edges = [(a, b) for a in seen for b in adj.get(a, []) if b in seen and a < b]
    return {"center": int(tx_id), "nodes": {int(n): h for n, h in seen.items()}, "edges": edges}


def neighbour_stats(tx_id: int):
    """How many 1- and 2-hop neighbours there are and how many the model flags.
    Uses model flags only; true labels of test-period neighbours are unknown at decision time."""
    sub = k_hop_subgraph(tx_id, 2)
    s = _scores().set_index("txId")
    me = s.loc[tx_id]
    out = {"txId": int(tx_id), "step": int(me.step), "risk": round(float(me.risk), 4), "flagged": bool(me.flagged),
           "threshold": round(_threshold(int(me.step)), 4)}
    for hop in (1, 2):
        ids = [n for n, h in sub["nodes"].items() if h == hop]
        r = s.loc[ids] if ids else s.iloc[0:0]
        out[f"hop{hop}_n"] = len(ids)
        out[f"hop{hop}_flagged"] = int(r.flagged.sum())
        out[f"hop{hop}_mean_risk"] = round(float(r.risk.mean()), 4) if len(r) else None
    return out


def feature_drift(step: int):
    """Mean PSI of the step's features against the training period, and whether to warn."""
    d = pd.read_csv(DATA / "drift_by_step.csv").set_index("step").loc[step]
    lim = model_card()["psi_warn"]
    return {"step": int(step), "psi_mean": round(float(d.psi_mean), 3), "psi_limit": round(lim, 3),
            "share_features_psi_gt_0_25": round(float(d.share_features_psi_gt_0_25), 3),
            "warn": bool(d.psi_mean > lim)}
