"""Full P8 experiment: baselines (A), GCN (B), RF+embeddings (C), evaluation.

Protocol (proposal III):
  tuning  : fit on steps 1-29, choose hyper-parameters + threshold on 30-34
  final   : refit on 1-34 with those settings, apply the validation threshold
  test    : steps 35-49, never used for any choice
Unknown-label nodes are used only as graph links (GCN), never in loss or metrics.
"""
import json, time, sys
import numpy as np
import pandas as pd
import torch
import joblib
from config import *
from data import load, feature_cols
from models import ThresholdRule, make_lr, make_rf, train_gcn, gcn_scores
from evaluate import (best_threshold, scores, f1_by_step, block_bootstrap,
                      topk_precision, pre_post)
from sklearn.metrics import average_precision_score

QUICK = "--quick" in sys.argv
GCN_MAX_EPOCHS = 60 if QUICK else 1000
seeds = GCN_SEEDS[:1] if QUICK else GCN_SEEDS

df, edges = load()
N = len(df)
step = df.step.values
y = df.y.values
edge_index = torch.as_tensor(edges[["src", "dst"]].values.T.copy(), dtype=torch.long)

def nodes(steps, labelled=True):
    m = np.isin(step, list(steps))
    if labelled:
        m &= y >= 0
    return np.where(m)[0]

fit_l, val_l, tr_l, te_l = nodes(FIT_STEPS), nodes(VAL_STEPS), nodes(TRAIN_STEPS), nodes(TEST_STEPS)
fit_all, val_all, tr_all, te_all = (nodes(s, False) for s in (FIT_STEPS, VAL_STEPS, TRAIN_STEPS, TEST_STEPS))
test_df = df.loc[te_l, ["step", "y"]]

trials = []      # every model/setting tried (rule 4)
results = []     # final test rows
score_store = {} # full-length score vectors, for figures and the app
step_f1 = {}
topk = {}

def log_trial(model, feats, setting, val_prauc, chosen=False):
    trials.append(dict(model=model, features=feats, setting=json.dumps(setting),
                       val_pr_auc=round(float(val_prauc), 4), chosen=chosen))

def finish(name, feats, s_full, thr, extra=None):
    """Evaluate a full score vector on the test steps with the validation threshold."""
    yt, st = y[te_l], s_full[te_l]
    r = dict(model=name, features=feats, threshold=thr, **scores(yt, st, thr))
    pre, post = pre_post(test_df, s_full, thr)
    ci = block_bootstrap(test_df, s_full, thr)
    tk = topk_precision(test_df, s_full)
    r.update(f1_35_42=pre, f1_43_49=post, f1_drop=post - pre,
             f1_ci_lo=ci["all"][0], f1_ci_hi=ci["all"][1],
             drop_ci_lo=ci["gap"][0], drop_ci_hi=ci["gap"][1],
             top50_precision=tk.topk_precision.mean(), top50_ceiling=tk.ceiling.mean())
    if extra: r.update(extra)
    key = f"{name} ({feats})" + (f" s{extra['seed']}" if extra and "seed" in extra else "")
    score_store[key] = s_full; step_f1[key] = f1_by_step(test_df, s_full, thr); topk[key] = tk
    results.append(r)
    print(f"  {key:28s} F1={r['f1']:.3f} [{r['f1_ci_lo']:.3f},{r['f1_ci_hi']:.3f}] "
          f"PR-AUC={r['pr_auc']:.3f} pre43={pre:.3f} post43={post:.3f}", flush=True)
    return r

def full(vec_on_nodes, idx):
    s = np.full(N, np.nan); s[idx] = vec_on_nodes; return s

frozen = {}
t0 = time.time()
for feats in ["AF", "LF"]:
    cols = feature_cols(df, feats)
    X = df[cols].values.astype(np.float32)
    print(f"\n=== feature set {feats} ({len(cols)} cols) ===", flush=True)

    # ---- A1: threshold rule (feature chosen on 1-29, cut-off on 30-34; no refit) ----
    rule = ThresholdRule().fit(X[fit_l], y[fit_l], cols)
    sv = rule.score(X[val_l]); thr = best_threshold(y[val_l], sv)
    log_trial("Threshold rule", feats, {"feature": rule.name, "sign": rule.sign},
              average_precision_score(y[val_l], sv), True)
    finish("Threshold rule", feats, full(rule.score(X[te_l]), te_l), thr,
           {"setting": f"{rule.name} (sign {rule.sign:+d})"})

    # ---- A2: logistic regression ----
    best = None
    for C in [0.01, 0.1, 1.0]:
        m = make_lr(C).fit(X[fit_l], y[fit_l]); sv = m.predict_proba(X[val_l])[:, 1]
        ap = average_precision_score(y[val_l], sv); log_trial("Logistic", feats, {"C": C}, ap)
        if best is None or ap > best[0]: best = (ap, C, best_threshold(y[val_l], sv))
    trials[-3 + [0.01, 0.1, 1.0].index(best[1])]["chosen"] = True
    m = make_lr(best[1]).fit(X[tr_l], y[tr_l])
    finish("Logistic", feats, full(m.predict_proba(X[te_l])[:, 1], te_l), best[2], {"setting": f"C={best[1]}"})

    # ---- A3: random forest ----
    best = None; grid = ["sqrt", 50]
    for mf in grid:
        m = make_rf(mf).fit(X[fit_l], y[fit_l]); sv = m.predict_proba(X[val_l])[:, 1]
        ap = average_precision_score(y[val_l], sv); log_trial("Random forest", feats, {"max_features": mf}, ap)
        if best is None or ap > best[0]: best = (ap, mf, best_threshold(y[val_l], sv))
    trials[-len(grid) + grid.index(best[1])]["chosen"] = True
    rf_mf = best[1]
    rf = make_rf(rf_mf).fit(X[tr_l], y[tr_l])
    s_rf = full(rf.predict_proba(X[te_l])[:, 1], te_l)
    finish("Random forest", feats, s_rf, best[2], {"setting": f"max_features={rf_mf}"})
    frozen[f"RF_{feats}"] = dict(model=rf, cols=cols, threshold=best[2], val_pr_auc=best[0])

    # ---- B: GCN and C: RF + GCN embeddings, five seeds ----
    mu, sd = X[tr_all].mean(0), X[tr_all].std(0) + 1e-6       # train-period stats only
    xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
    for seed in seeds:
        # tuning run: train graph = steps 1-29, pick epoch on 30-34
        m, hist = train_gcn(xt, edge_index, fit_all, y, seed, GCN_MAX_EPOCHS, val_nodes=val_all)
        best_ep, ap = max(hist, key=lambda h: h[1])   # m already holds the best-epoch weights
        log_trial("GCN", feats, {"seed": seed, "epochs": best_ep}, ap, True)
        pv, hv = gcn_scores(m, xt, edge_index, val_all)
        pf, hf = gcn_scores(m, xt, edge_index, fit_all)
        thr_b = best_threshold(y[val_l], pv[val_l])
        # C tuning: RF on fit features + embeddings, threshold on validation
        Xf = np.hstack([X[fit_l], hf[fit_l]]); Xv = np.hstack([X[val_l], hv[val_l]])
        rc = make_rf(rf_mf, seed).fit(Xf, y[fit_l]); sv = rc.predict_proba(Xv)[:, 1]
        thr_c = best_threshold(y[val_l], sv)
        log_trial("RF + GCN emb.", feats, {"seed": seed, "max_features": rf_mf},
                  average_precision_score(y[val_l], sv), True)
        # final: refit GCN on graph of steps 1-34 for best_ep epochs
        m, _ = train_gcn(xt, edge_index, tr_all, y, seed, best_ep)
        ptr, htr = gcn_scores(m, xt, edge_index, tr_all)
        pte, hte = gcn_scores(m, xt, edge_index, te_all)
        finish("GCN", feats, full(pte[te_l], te_l), thr_b, {"seed": seed, "setting": f"epochs={best_ep}"})
        rc = make_rf(rf_mf, seed).fit(np.hstack([X[tr_l], htr[tr_l]]), y[tr_l])
        sc = full(rc.predict_proba(np.hstack([X[te_l], hte[te_l]]))[:, 1], te_l)
        finish("RF + GCN emb.", feats, sc, thr_c, {"seed": seed, "setting": f"max_features={rf_mf}"})
        if seed == seeds[0]:
            torch.save(m.state_dict(), MODELS / f"gcn_{feats}_seed{seed}.pt")
            frozen[f"C_{feats}"] = dict(model=rc, cols=cols, threshold=thr_c, gcn=f"gcn_{feats}_seed{seed}.pt",
                                        mu=mu, sd=sd, epochs=best_ep, val_pr_auc=trials[-1]["val_pr_auc"])
    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)

tag = "_quick" if QUICK else ""
res = pd.DataFrame(results)
res.to_csv(REPORT / f"results_all_runs{tag}.csv", index=False)
pd.DataFrame(trials).to_csv(REPORT / f"trials{tag}.csv", index=False)
pd.DataFrame(step_f1).to_csv(REPORT / f"f1_by_step_all_runs{tag}.csv")
pd.concat({k: v.set_index("step") for k, v in topk.items()}, axis=1).to_csv(REPORT / f"top50_by_step_all_runs{tag}.csv")
np.savez_compressed(CLEAN / f"test_scores{tag}.npz", **{k: v for k, v in score_store.items()})
joblib.dump(frozen, MODELS / f"frozen_candidates{tag}.joblib")
print(f"done in {time.time()-t0:.0f}s")
