"""Metrics, step-block bootstrap and top-K alert precision."""
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, precision_recall_curve)
from config import SHUTDOWN_STEP, TOP_K, N_BOOT, SEED


def best_threshold(y, s):
    """Threshold that maximises illicit-class F1 (used on validation only)."""
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f[:-1]))
    return float(t[i])


def scores(y, s, thr):
    yhat = (s >= thr).astype(int)
    return dict(precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0),
                f1=f1_score(y, yhat, zero_division=0),
                pr_auc=average_precision_score(y, s) if y.sum() else np.nan)


def f1_by_step(df, s, thr):
    out = {}
    for st, g in df.groupby("step"):
        yh = (s[g.index] >= thr).astype(int)
        out[st] = f1_score(g.y, yh, zero_division=0)
    return pd.Series(out)


def _f1_counts(df, s, thr):
    yh = (s[df.index] >= thr)
    y = df.y.values == 1
    g = pd.DataFrame({"step": df.step.values, "tp": yh & y, "fp": yh & ~y, "fn": ~yh & y})
    return g.groupby("step")[["tp", "fp", "fn"]].sum()


def block_bootstrap(df, s, thr, n=N_BOOT, seed=SEED):
    """95% CI of F1 (all test, pre-43, post-43, post-pre gap) by resampling whole steps."""
    c = _f1_counts(df, s, thr)
    steps = c.index.values
    pre, post = steps[steps < SHUTDOWN_STEP], steps[steps >= SHUTDOWN_STEP]
    rng = np.random.default_rng(seed)

    def f1(rows):
        tp, fp, fn = rows.tp.sum(), rows.fp.sum(), rows.fn.sum()
        return 2 * tp / max(2 * tp + fp + fn, 1)

    res = {"all": [], "pre": [], "post": [], "gap": []}
    for _ in range(n):
        a = c.loc[rng.choice(steps, len(steps))]
        b = c.loc[rng.choice(pre, len(pre))]
        d = c.loc[rng.choice(post, len(post))]
        res["all"].append(f1(a)); res["pre"].append(f1(b)); res["post"].append(f1(d))
        res["gap"].append(res["post"][-1] - res["pre"][-1])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}


def topk_precision(df, s, k=TOP_K):
    rows = []
    for st, g in df.groupby("step"):
        top = g.assign(s=s[g.index]).nlargest(k, "s")
        n_ill = int((g.y == 1).sum())
        rows.append(dict(step=st, topk_precision=float((top.y == 1).mean()),
                         n_illicit=n_ill, ceiling=min(n_ill, k) / k))
    return pd.DataFrame(rows)


def pre_post(df, s, thr):
    pre = df[df.step < SHUTDOWN_STEP]; post = df[df.step >= SHUTDOWN_STEP]
    return scores(pre.y.values, s[pre.index], thr)["f1"], scores(post.y.values, s[post.index], thr)["f1"]
