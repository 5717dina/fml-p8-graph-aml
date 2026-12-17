"""Extension 2: label-delay retraining scenario (operational adaptation).

Question: if investigators' labels come back d steps late, does retraining the
random forest every step recover performance after the dark-market shutdown (43)?

This is a SEPARATE scenario from the main test: it uses labels of earlier test
steps (only those that would already be available, i.e. steps <= t - d) to
predict step t. Hyper-parameters are the ones chosen in the main experiment
(RF max_features='sqrt', 300 trees, seed 42). Nothing is chosen on steps 35-49.

Variants (all scored on 35-49; rolling starts at 30 so 30-34 give a history):
  static            : fit 1-34 once (= main result)
  expanding d       : fit on all labelled steps <= t-d, d in {1,2,4}
  decay d=1         : expanding, sample weight lam**(age); lam picked on 30-34
  step-norm         : features z-scored within each step (instance-norm idea),
                      static and expanding d=1
  adaptive threshold: threshold re-picked at t on the last 3 labelled steps'
                      own out-of-sample predictions (steps t-d-2..t-d)
Output: report/ext_rolling/
"""
import json, time, sys
import numpy as np
import pandas as pd
from config import *
from data import load, feature_cols
from evaluate import best_threshold, scores, f1_by_step, block_bootstrap, topk_precision, pre_post
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

OUT = REPORT / "ext_rolling"; OUT.mkdir(parents=True, exist_ok=True)
FIRST = 30                         # rolling predictions start here (30-34 = history only)
D_LIST = [1, 2, 4]
LAMS = [1.0, 0.95, 0.9, 0.8]

df, _ = load()
step, y = df.step.values, df.y.values
N = len(df)
lab = y >= 0
te_l = np.where(np.isin(step, list(TEST_STEPS)) & lab)[0]
test_df = df.loc[te_l, ["step", "y"]]


def rf(seed=SEED):
    return RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def step_norm(X):
    Z = np.empty_like(X)
    for s in np.unique(step):
        m = step == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-6
        Z[m] = (X[m] - mu) / sd
    return Z


def rolling(X, d, lam=1.0, steps=range(FIRST, 50)):
    """Score each step t with a model trained on labelled steps <= t-d."""
    s = np.full(N, np.nan)
    for t in steps:
        m = lab & (step <= t - d)
        w = lam ** ((t - d) - step[m]).astype(float)
        mod = rf().fit(X[m], y[m], sample_weight=w)
        idx = np.where(step == t)[0]
        s[idx] = mod.predict_proba(X[idx])[:, 1]
    return s


def adaptive_thr(s, d, fixed, window=3, min_pos=5, max_back=8):
    """Per-step threshold from the most recent labelled steps' own predictions."""
    thr = {}
    for t in TEST_STEPS:
        hi = t - d
        for w in range(window, max_back + 1):
            m = lab & (step <= hi) & (step > hi - w) & (step >= FIRST) & ~np.isnan(s)
            if (y[m] == 1).sum() >= min_pos:
                thr[t] = best_threshold(y[m], s[m]); break
        else:
            thr[t] = fixed
    return thr


results, step_f1, step_tk, store = [], {}, {}, {}


def finish(name, s, thr, extra):
    """thr: float or {step: thr}. Same metrics as the main run."""
    if isinstance(thr, dict):
        t_vec = np.full(N, np.nan)
        for st, v in thr.items(): t_vec[step == st] = v
        # evaluate via a shifted score so a single cut-off of 0 applies
        s_eval = s - t_vec; cut = 0.0
    else:
        s_eval, cut = s, thr
    yt = y[te_l]
    r = dict(model=name, **scores(yt, s_eval[te_l] >= cut, 0.5))
    r["pr_auc"] = average_precision_score(yt, s[te_l])   # threshold-free, on raw scores
    pre, post = pre_post(test_df, s_eval, cut)
    ci = block_bootstrap(test_df, s_eval, cut)
    tk = topk_precision(test_df, s)
    r.update(f1_35_42=pre, f1_43_49=post, f1_drop=post - pre, f1_ci_lo=ci["all"][0], f1_ci_hi=ci["all"][1],
             f1_post_ci_lo=ci["post"][0], f1_post_ci_hi=ci["post"][1],
             top50_precision=tk.topk_precision.mean(),
             top50_43_49=tk[tk.step >= SHUTDOWN_STEP].topk_precision.mean(), **extra)
    step_f1[name] = f1_by_step(test_df, s_eval, cut); step_tk[name] = tk.set_index("step").topk_precision
    store[name] = (s_eval, cut)
    results.append(r)
    print(f"  {name:34s} F1={r['f1']:.3f} [{r['f1_ci_lo']:.3f},{r['f1_ci_hi']:.3f}] PR-AUC={r['pr_auc']:.3f} "
          f"pre43={pre:.3f} post43={post:.3f} top50 post={r['top50_43_49']:.3f}", flush=True)


t0 = time.time()
trials = []
for feats in ["AF", "LF"]:
    X = df[feature_cols(df, feats)].values.astype(np.float32)
    print(f"\n=== {feats} ===", flush=True)
    # validation threshold exactly as in the main run: fit 1-29, best F1 on 30-34
    fit_l = lab & np.isin(step, list(FIT_STEPS)); val_l = lab & np.isin(step, list(VAL_STEPS))
    thr_fixed = best_threshold(y[val_l], rf().fit(X[fit_l], y[fit_l]).predict_proba(X[val_l])[:, 1])
    tr_l = lab & (step <= 34)
    s_static = np.full(N, np.nan); s_static[te_l] = rf().fit(X[tr_l], y[tr_l]).predict_proba(X[te_l])[:, 1]
    finish(f"RF static ({feats})", s_static, thr_fixed, dict(features=feats, d=None, threshold="fixed (val)"))

    d_list = D_LIST if feats == "AF" else [1]
    for d in d_list:
        s = rolling(X, d)
        finish(f"RF expanding d={d} ({feats})", s, thr_fixed, dict(features=feats, d=d, threshold="fixed (val)"))
        finish(f"RF expanding d={d} adapt-thr ({feats})", s, adaptive_thr(s, d, thr_fixed),
               dict(features=feats, d=d, threshold="adaptive (last 3 labelled steps)"))
    if feats == "LF":
        continue

    # time-decay weights: lam picked by pooled PR-AUC on 30-34 (d=1), no test data
    best = None
    for lam in LAMS:
        sv = rolling(X, 1, lam, steps=VAL_STEPS)
        ap = average_precision_score(y[val_l], sv[val_l])
        trials.append(dict(variant="decay", lam=lam, val_pr_auc=round(ap, 4)))
        print(f"  decay lam={lam}: val PR-AUC {ap:.4f}", flush=True)
        if best is None or ap > best[0] + 1e-9: best = (ap, lam)
    lam = best[1]
    if lam != 1.0:
        s = rolling(X, 1, lam)
        finish(f"RF decay lam={lam} d=1 (AF)", s, thr_fixed, dict(features=feats, d=1, threshold="fixed (val)"))
        finish(f"RF decay lam={lam} d=1 adapt-thr (AF)", s, adaptive_thr(s, 1, thr_fixed),
               dict(features=feats, d=1, threshold="adaptive (last 3 labelled steps)"))

    # per-step normalisation
    Z = step_norm(X)
    thr_z = best_threshold(y[val_l], rf().fit(Z[fit_l], y[fit_l]).predict_proba(Z[val_l])[:, 1])
    sz = np.full(N, np.nan); sz[te_l] = rf().fit(Z[tr_l], y[tr_l]).predict_proba(Z[te_l])[:, 1]
    finish("RF step-norm static (AF)", sz, thr_z, dict(features=feats, d=None, threshold="fixed (val)"))
    s = rolling(Z, 1)
    finish("RF step-norm expanding d=1 (AF)", s, thr_z, dict(features=feats, d=1, threshold="fixed (val)"))
    finish("RF step-norm expanding d=1 adapt-thr (AF)", s, adaptive_thr(s, 1, thr_z),
           dict(features=feats, d=1, threshold="adaptive (last 3 labelled steps)"))
    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)

# ---- paired step-block bootstrap vs static (same resampled steps for both) ----
def counts(name):
    s_eval, cut = store[name]
    yh = s_eval[te_l] >= cut; yy = y[te_l] == 1
    g = pd.DataFrame({"step": step[te_l], "tp": yh & yy, "fp": yh & ~yy, "fn": ~yh & yy})
    return g.groupby("step")[["tp", "fp", "fn"]].sum()

def f1c(c): return 2 * c.tp.sum() / max(2 * c.tp.sum() + c.fp.sum() + c.fn.sum(), 1)

rng = np.random.default_rng(SEED)
post_steps = np.array([s for s in TEST_STEPS if s >= SHUTDOWN_STEP]); all_steps = np.array(list(TEST_STEPS))
draws_post = [rng.choice(post_steps, len(post_steps)) for _ in range(N_BOOT)]
draws_all = [rng.choice(all_steps, len(all_steps)) for _ in range(N_BOOT)]
tests = []
for feats in ["AF", "LF"]:
    base = counts(f"RF static ({feats})")
    for name in [r["model"] for r in results if r["features"] == feats and "static" not in r["model"]]:
        c = counts(name)
        for scope, steps_, draws in [("43-49", post_steps, draws_post), ("35-49", all_steps, draws_all)]:
            est = f1c(c.loc[steps_]) - f1c(base.loc[steps_])
            bs = np.array([f1c(c.loc[dd]) - f1c(base.loc[dd]) for dd in draws])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            tests.append(dict(comparison=f"{name} - RF static ({feats})", scope=scope, estimate=round(est, 4),
                              ci_lo=round(lo, 4), ci_hi=round(hi, 4), share_boot_le_0=round((bs <= 0).mean(), 3),
                              verdict="better" if lo > 0 else ("worse" if hi < 0 else "no significant difference")))

pd.DataFrame(results).round(4).to_csv(OUT / "rolling_table.csv", index=False)
pd.DataFrame(step_f1).round(4).to_csv(OUT / "rolling_f1_by_step.csv")
pd.DataFrame(step_tk).round(4).to_csv(OUT / "rolling_top50_by_step.csv")
pd.DataFrame(tests).to_csv(OUT / "rolling_tests.csv", index=False)
pd.DataFrame(trials).to_csv(OUT / "rolling_trials.csv", index=False)
print(pd.DataFrame(tests).to_string())
print(f"done in {time.time()-t0:.0f}s")
