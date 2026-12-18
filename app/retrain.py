"""Retraining loop for the console: analyst decisions and investigation outcomes become labels.

This is the label-delay scenario of src/ext_rolling.py, built into the app:
- To score time step t, a random forest (same settings as the main model) is refit on every
  label that would already be in hand: the training labels (steps 1-34), investigation outcomes
  of steps <= t - d (they come back d steps late), and the analyst decisions made in the app.
- The threshold is re-tuned on the most recent labelled steps: a forest fit on labels up to
  t - d - 3 scores steps t - d - 2 .. t - d, and the threshold with the best illicit F1 there is
  used (the window grows back to 8 steps until it holds at least 5 illicit labels; otherwise the
  frozen threshold is kept).
- Nothing from step t or later is used, except decisions the analyst has already made.

The frozen model (app/data/test_scores.parquet) is never changed; a retrained version is kept
next to it and the analyst chooses which one the console uses.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve

DATA = Path(__file__).parent / "data"
TRAIN_END = 34
WINDOW, MAX_BACK, MIN_POS = 3, 8, 5
SEED = 42


@lru_cache(None)
def _features():
    """Labelled nodes of steps 1-34 and every node of steps 35-49, with the 165 model features."""
    return pd.read_parquet(DATA / "retrain_features.parquet")


@lru_cache(None)
def _outcomes():
    """Investigation outcomes of the test period (1 = illicit, 0 = licit). Read only here, and only
    for steps that are at least d steps old; no agent tool reads this file."""
    return pd.read_parquet(DATA / "outcomes.parquet")


def feature_cols():
    return [c for c in _features().columns if c[0] in "LA" and c[1:].isdigit()]


def _rf():
    return RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED)


def _best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[int(np.nanargmax(f[:-1]))])


def labels_for(t: int, d: int, decisions: dict | None = None):
    """Every label in hand when step t is scored: txId -> (step, y, source)."""
    f = _features()
    tr = f[(f.step <= TRAIN_END) & (f.y >= 0)][["txId", "step", "y"]].assign(source="training")
    o = _outcomes()
    out = o[o.step <= t - d][["txId", "step", "y"]].assign(source="outcome")
    lab = pd.concat([tr, out], ignore_index=True)
    if decisions:
        steps = f.set_index("txId").step
        dec = pd.DataFrame([(int(k), int(steps.get(int(k), -1)), int(v)) for k, v in decisions.items()],
                           columns=["txId", "step", "y"])
        dec = dec[dec.step > 0].assign(source="analyst")
        lab = pd.concat([lab[~lab.txId.isin(dec.txId)], dec], ignore_index=True)   # analyst decision wins
    return lab


def retrain(t: int, d: int = 1, decisions: dict | None = None, frozen_threshold: float = 0.38,
            threshold: dict | None = None):
    """Refit for step t and return the new version: scores of step t, threshold and label counts.
    threshold: reuse an already tuned threshold ({"threshold", "threshold_rule"}) to save one fit."""
    f = _features().set_index("txId")
    cols = feature_cols()
    lab = labels_for(t, d, decisions)
    X = f.loc[lab.txId, cols].values.astype(np.float32)
    y = lab.y.values
    hi = t - d

    # threshold: out-of-sample on the most recent labelled steps
    thr, how = frozen_threshold, "kept frozen threshold (too few recent illicit labels)"
    if threshold:
        thr, how = threshold["threshold"], threshold["threshold_rule"]
    for w in ([] if threshold else range(WINDOW, MAX_BACK + 1)):
        recent = (lab.step.values > hi - w) & (lab.step.values <= hi) & (lab.step.values > TRAIN_END - 5)
        older = lab.step.values <= hi - w
        if (y[recent] == 1).sum() >= MIN_POS and older.any():
            m = _rf().fit(X[older], y[older])
            thr = _best_threshold(y[recent], m.predict_proba(X[recent])[:, 1])
            how = f"best F1 on steps {hi - w + 1}-{hi}, scored by a forest fit on steps up to {hi - w}"
            break

    model = _rf().fit(X, y)
    idx = f.index[f.step == t]
    risk = model.predict_proba(f.loc[idx, cols].values.astype(np.float32))[:, 1]
    scores = pd.DataFrame({"txId": idx.values, "step": t, "risk": risk.round(5), "flagged": risk >= thr})
    counts = lab.source.value_counts().to_dict()
    return {"step": int(t), "d": int(d), "threshold": round(float(thr), 4), "threshold_rule": how,
            "n_training": int(counts.get("training", 0)), "n_outcomes": int(counts.get("outcome", 0)),
            "n_analyst": int(counts.get("analyst", 0)), "outcomes_up_to_step": int(hi),
            "scores": scores}


def scheduled(t: int, d: int = 1):
    """The version the scheduled (every step) retraining job produced, without analyst decisions."""
    c = pd.read_parquet(DATA / "retrain_cache.parquet")
    meta = json.loads((DATA / "retrain_cache.json").read_text())[f"{d}:{t}"]
    s = c[(c.d == d) & (c.step == t)][["txId", "step", "risk"]].copy()
    s["flagged"] = s.risk >= meta["threshold"]
    return meta | {"scores": s.reset_index(drop=True)}
