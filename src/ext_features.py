"""Extension 3: feature engineering for the random forest.

Feature names are anonymised, so the new features come from the graph and from the
time-step structure, not from domain meaning. All are computed inside one time step
(no edges cross steps) and use node features only, never labels, except G4 which uses
out-of-fold model scores built from training labels only.

  G1 structure : in/out/total degree, 2-hop neighbourhood size, share of neighbours
                 that are unlabelled-period nodes is NOT used (would need labels)
  G2 2-hop     : mean of the 93 local features over the 2-hop ring (AF already has 1-hop)
  G3 rank      : within-step percentile rank of the 20 most important features
                 (importance from RF fitted on 1-29); added next to the raw values
  G4 neigh-score: two-stage stacking. Stage 1 RF gives every node a score; training
                 nodes get out-of-fold scores (folds = blocks of time steps). Features:
                 mean / max of neighbours' scores, count of neighbours scored >= 0.5.

Protocol = main run: tune on 1-29 / 30-34 (threshold), refit 1-34, test 35-49 once.
Also: best set in the online scenario (d=1, adaptive threshold) as in extension 2.
Output: report/ext_features/
"""
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from config import *
from data import load, feature_cols
from evaluate import best_threshold, scores, f1_by_step, block_bootstrap, topk_precision, pre_post

OUT = REPORT / "ext_features"; OUT.mkdir(parents=True, exist_ok=True)
df, edges = load()
N = len(df); step = df.step.values; y = df.y.values; lab = y >= 0
AF = feature_cols(df, "AF"); LF = feature_cols(df, "LF")
X_af = df[AF].values.astype(np.float32)
fit_l = np.where(lab & np.isin(step, list(FIT_STEPS)))[0]
val_l = np.where(lab & np.isin(step, list(VAL_STEPS)))[0]
tr_l = np.where(lab & np.isin(step, list(TRAIN_STEPS)))[0]
te_l = np.where(lab & np.isin(step, list(TEST_STEPS)))[0]
test_df = df.loc[te_l, ["step", "y"]]


def rf(seed=SEED):
    return RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


t0 = time.time()
# ---------------- graph matrices (edges never cross steps) ----------------
s, d = edges.src.values, edges.dst.values
A_dir = sp.csr_matrix((np.ones(len(s), np.float32), (s, d)), shape=(N, N))
A = ((A_dir + A_dir.T) > 0).astype(np.float32).tocsr()
A.setdiag(0); A.eliminate_zeros()
A2 = ((A @ A) > 0).astype(np.float32).tolil(); A2.setdiag(0); A2 = A2.tocsr()
ring2 = (A2 - A.multiply(A2)).tocsr(); ring2.eliminate_zeros()      # exactly 2 hops away
deg = np.asarray(A.sum(1)).ravel()
n2 = np.asarray(ring2.sum(1)).ravel()

def nb_mean(M, X):
    k = np.asarray(M.sum(1)).ravel()
    return np.asarray(M @ X) / np.maximum(k, 1)[:, None]

G1 = np.column_stack([np.asarray(A_dir.sum(1)).ravel(), np.asarray(A_dir.sum(0)).ravel(), deg, n2,
                      np.log1p(deg), (deg == 0).astype(float)]).astype(np.float32)
G1_names = ["deg_out", "deg_in", "deg", "n_2hop", "log_deg", "isolated"]
G2 = nb_mean(ring2, df[LF].values.astype(np.float32)).astype(np.float32)
G2_names = [f"h2_{c}" for c in LF]

# G3: top-20 features by importance on 1-29 only
imp = rf().fit(X_af[fit_l], y[fit_l]).feature_importances_
top = np.argsort(imp)[::-1][:20]
G3 = np.zeros((N, len(top)), np.float32)
for st in np.unique(step):
    m = step == st
    G3[m] = np.column_stack([rankdata(X_af[m, j]) / m.sum() for j in top])
G3_names = [f"rank_{AF[j]}" for j in top]
print(f"graph/rank features built {time.time()-t0:.0f}s; top features: {[AF[j] for j in top[:5]]}", flush=True)


# ---------------- G4: neighbour scores (two-stage, out-of-fold) ----------------
def neighbour_score_feats(train_steps, score_steps):
    """Stage-1 scores for every node of train_steps (out-of-fold, 5 blocks of consecutive
    steps) and of score_steps (model fitted on all train_steps). Returns 3 features per node."""
    sc = np.full(N, np.nan, np.float32)
    ts = np.array(sorted(train_steps)); blocks = np.array_split(ts, 5)
    for b in blocks:
        trn = np.where(lab & np.isin(step, ts) & ~np.isin(step, b))[0]
        m = rf().fit(X_af[trn], y[trn]); idx = np.where(np.isin(step, b))[0]
        sc[idx] = m.predict_proba(X_af[idx])[:, 1]
    trn = np.where(lab & np.isin(step, ts))[0]
    m = rf().fit(X_af[trn], y[trn]); idx = np.where(np.isin(step, list(score_steps)))[0]
    sc[idx] = m.predict_proba(X_af[idx])[:, 1]
    z = np.nan_to_num(sc)
    mean = nb_mean(A, z[:, None]).ravel()
    mx = np.zeros(N, np.float32); Acoo = A.tocoo()
    np.maximum.at(mx, Acoo.row, z[Acoo.col])
    cnt = np.asarray(A @ (z >= 0.5).astype(np.float32)).ravel()
    return np.column_stack([mean, mx, cnt]).astype(np.float32)

G4_tune = neighbour_score_feats(FIT_STEPS, VAL_STEPS)     # for fit 1-29 / val 30-34
G4_final = neighbour_score_feats(TRAIN_STEPS, TEST_STEPS)  # for fit 1-34 / test 35-49
G4_names = ["nb_score_mean", "nb_score_max", "nb_n_flagged"]
print(f"stacking features built {time.time()-t0:.0f}s", flush=True)

SETS = {"AF (baseline)": [], "AF+G1 structure": ["G1"], "AF+G2 2-hop": ["G2"], "AF+G3 rank": ["G3"],
        "AF+G4 neigh-score": ["G4"], "AF+G1+G2+G3": ["G1", "G2", "G3"], "AF+all": ["G1", "G2", "G3", "G4"]}
BLOCK = {"G1": G1, "G2": G2, "G3": G3}

def matrix(groups, final):
    parts = [X_af] + [BLOCK[g] for g in groups if g != "G4"]
    if "G4" in groups: parts.append(G4_final if final else G4_tune)
    return np.hstack(parts)

results, step_f1, store, trials = [], {}, {}, []

def finish(name, s_full, thr, extra):
    r = dict(model=name, threshold=thr, **scores(y[te_l], s_full[te_l], thr))
    pre, post = pre_post(test_df, s_full, thr); ci = block_bootstrap(test_df, s_full, thr); tk = topk_precision(test_df, s_full)
    r.update(f1_35_42=pre, f1_43_49=post, f1_ci_lo=ci["all"][0], f1_ci_hi=ci["all"][1],
             top50_precision=tk.topk_precision.mean(), **extra)
    step_f1[name] = f1_by_step(test_df, s_full, thr); store[name] = (s_full, thr); results.append(r)
    print(f"  {name:28s} F1={r['f1']:.3f} [{r['f1_ci_lo']:.3f},{r['f1_ci_hi']:.3f}] PR-AUC={r['pr_auc']:.3f} "
          f"pre43={pre:.3f} post43={post:.3f}  ({time.time()-t0:.0f}s)", flush=True)

for name, groups in SETS.items():
    Xt, Xf = matrix(groups, False), matrix(groups, True)
    sv = rf().fit(Xt[fit_l], y[fit_l]).predict_proba(Xt[val_l])[:, 1]
    ap = average_precision_score(y[val_l], sv); thr = best_threshold(y[val_l], sv)
    trials.append(dict(feature_set=name, n_features=Xt.shape[1], val_pr_auc=round(ap, 4)))
    s_full = np.full(N, np.nan); s_full[te_l] = rf().fit(Xf[tr_l], y[tr_l]).predict_proba(Xf[te_l])[:, 1]
    finish(name, s_full, thr, dict(n_features=Xt.shape[1], val_pr_auc=ap))

# ---------------- online scenario (d=1, adaptive threshold) for the non-stacking sets ----------------
def adaptive_thr(sc, d, fixed, window=3, min_pos=5, max_back=8):
    thr = {}
    for t in TEST_STEPS:
        hi = t - d
        for w in range(window, max_back + 1):
            m = lab & (step <= hi) & (step > hi - w) & (step >= 30) & ~np.isnan(sc)
            if (y[m] == 1).sum() >= min_pos: thr[t] = best_threshold(y[m], sc[m]); break
        else: thr[t] = fixed
    return thr

best_set = max([r for r in results if "G4" not in SETS[r["model"]]], key=lambda r: r["val_pr_auc"])["model"]
print(f"online run for baseline and val-best non-stacking set: {best_set}", flush=True)
for name in dict.fromkeys(["AF (baseline)", best_set]):
    X = matrix(SETS[name], True); sc = np.full(N, np.nan)
    for t in range(30, 50):
        m = lab & (step <= t - 1); idx = np.where(step == t)[0]
        sc[idx] = rf().fit(X[m], y[m]).predict_proba(X[idx])[:, 1]
    thr = adaptive_thr(sc, 1, store[name][1])
    tv = np.full(N, np.nan)
    for st, v in thr.items(): tv[step == st] = v
    finish(f"online d=1 | {name}", sc - tv, 0.0, dict(n_features=X.shape[1], val_pr_auc=np.nan))

# ---------------- paired step-block bootstrap vs baseline ----------------
def counts(name):
    s_, t_ = store[name]; yh = s_[te_l] >= t_; yy = y[te_l] == 1
    return pd.DataFrame({"step": step[te_l], "tp": yh & yy, "fp": yh & ~yy, "fn": ~yh & yy}).groupby("step").sum()
def f1c(c): return 2 * c.tp.sum() / max(2 * c.tp.sum() + c.fp.sum() + c.fn.sum(), 1)
rng = np.random.default_rng(SEED); allst = np.array(list(TEST_STEPS))
pre_st = allst[allst < SHUTDOWN_STEP]; post_st = allst[allst >= SHUTDOWN_STEP]
draws = {k: [rng.choice(v, len(v)) for _ in range(N_BOOT)] for k, v in [("35-49", allst), ("35-42", pre_st), ("43-49", post_st)]}
scope_steps = {"35-49": allst, "35-42": pre_st, "43-49": post_st}
tests = []
for name in [r["model"] for r in results if r["model"] not in ("AF (baseline)", "online d=1 | AF (baseline)")]:
    base = counts("online d=1 | AF (baseline)" if name.startswith("online") else "AF (baseline)"); c = counts(name)
    for sc_, dr in draws.items():
        est = f1c(c.loc[scope_steps[sc_]]) - f1c(base.loc[scope_steps[sc_]])
        bs = np.array([f1c(c.loc[x]) - f1c(base.loc[x]) for x in dr]); lo, hi = np.percentile(bs, [2.5, 97.5])
        tests.append(dict(comparison=f"{name} - baseline", scope=sc_, estimate=round(est, 4), ci_lo=round(lo, 4),
                          ci_hi=round(hi, 4), verdict="better" if lo > 0 else ("worse" if hi < 0 else "no significant difference")))

pd.DataFrame(results).round(4).to_csv(OUT / "features_table.csv", index=False)
pd.DataFrame(trials).to_csv(OUT / "features_trials.csv", index=False)
pd.DataFrame(step_f1).round(4).to_csv(OUT / "features_f1_by_step.csv")
pd.DataFrame(tests).to_csv(OUT / "features_tests.csv", index=False)
m_imp = rf().fit(matrix(["G1", "G2", "G3", "G4"], True)[tr_l], y[tr_l]).feature_importances_
names = AF + G1_names + G2_names + G3_names + G4_names
pd.Series(m_imp, names).sort_values(ascending=False).head(30).round(4).to_csv(OUT / "features_importance_top30.csv")
print(pd.DataFrame(tests).to_string()); print(f"done in {time.time()-t0:.0f}s")
