"""Extension 1: temporal (EvolveGCN-O) and attention (GAT) graph models.

Same protocol as the main run (proposal III):
  tuning : train on steps 1-29, pick epochs by validation PR-AUC on 30-34
  final  : refit on 1-34 for the chosen epochs, threshold from validation
  test   : 35-49 never used for any choice; seeds 42-46; step-block bootstrap
Unknown-label nodes only pass messages; they never enter loss or metrics.

GAT  : 2 graph-attention layers on the undirected transaction graph
       (each neighbour = one token; attention weights learned per edge).
EvolveGCN-O (Pareja et al. 2020): one 2-layer GCN per time step whose weight
       matrices are evolved by an LSTM, W_t = LSTM(W_{t-1}). Steps are processed
       strictly in time order; at test time the weights keep evolving with no labels.
Late fusion: rank average of RF(static) and the graph model (course note: scores
       that are not calibrated probabilities should not be averaged directly).
Output: report/ext_temporal/
"""
import json, time, sys, copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_undirected, subgraph
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from config import *
from data import load, feature_cols
from evaluate import best_threshold, scores, f1_by_step, block_bootstrap, topk_precision, pre_post

torch.set_num_threads(4)
QUICK = "--quick" in sys.argv
OUT = REPORT / "ext_temporal"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = GCN_SEEDS[:1] if QUICK else GCN_SEEDS
MAX_EP = {"GAT": 30 if QUICK else 400, "EvolveGCN": 30 if QUICK else 400}
EVAL_EVERY = 10 if QUICK else 20
W_ILLICIT = 0.7      # same class weight as the main GCN

df, edges = load()
N = len(df); step = df.step.values; y = df.y.values; lab = y >= 0
EI = torch.as_tensor(edges[["src", "dst"]].values.T.copy(), dtype=torch.long)


def idx(steps, labelled=False):
    m = np.isin(step, list(steps))
    if labelled: m &= lab
    return np.where(m)[0]


# ---------------- graphs ----------------
def sub_ei(nodes):
    """Undirected edge index among `nodes`, relabelled to 0..len(nodes)-1 (nodes sorted)."""
    mask = torch.zeros(N, dtype=torch.bool); mask[torch.as_tensor(nodes)] = True
    ei, _ = subgraph(mask, EI, relabel_nodes=True, num_nodes=N)
    return to_undirected(ei)


def norm_adj(ei, n):
    loops = torch.arange(n)
    ei = torch.cat([ei, torch.stack([loops, loops])], 1)
    deg = torch.zeros(n).scatter_add_(0, ei[0], torch.ones(ei.shape[1]))
    w = deg[ei[0]].rsqrt() * deg[ei[1]].rsqrt()
    return torch.sparse_coo_tensor(ei, w, (n, n)).coalesce()


SNAP = {}
def snapshot(t, x):
    """Per-step graph for EvolveGCN: node ids, normalised adjacency, features."""
    if t not in SNAP:
        nodes = idx([t]); SNAP[t] = (nodes, norm_adj(sub_ei(nodes), len(nodes)))
    nodes, A = SNAP[t]
    return nodes, A, x[nodes]


# ---------------- models ----------------
class GAT(torch.nn.Module):
    def __init__(self, d_in, heads=4, hid=16, drop=0.3):
        super().__init__()
        self.g1 = GATConv(d_in, hid, heads=heads, dropout=drop)
        self.g2 = GATConv(hid * heads, 2, heads=1, dropout=drop)
        self.drop = drop

    def forward(self, x, ei):
        h = F.elu(self.g1(x, ei))
        h = F.dropout(h, self.drop, self.training)
        return self.g2(h, ei)


class EvolveGCN(torch.nn.Module):
    """EvolveGCN-O: W_t = LSTM(W_{t-1}); columns of W are the LSTM batch."""
    def __init__(self, d_in, hid=100):
        super().__init__()
        self.W0 = torch.nn.ParameterList([torch.nn.Parameter(torch.empty(d_in, hid)),
                                          torch.nn.Parameter(torch.empty(hid, 2))])
        for w in self.W0: torch.nn.init.xavier_uniform_(w)
        self.cells = torch.nn.ModuleList([torch.nn.LSTMCell(d_in, d_in), torch.nn.LSTMCell(hid, hid)])

    def init_state(self):
        return [(w.t(), torch.zeros_like(w.t())) for w in self.W0]   # (h=W^T, c)

    def evolve(self, state):
        return [cell(h, (h, c)) for cell, (h, c) in zip(self.cells, state)]

    def gcn(self, state, A, x):
        W1, W2 = state[0][0].t(), state[1][0].t()
        h = F.relu(torch.sparse.mm(A, x @ W1))
        return torch.sparse.mm(A, h @ W2)

    def run(self, x, steps, collect=None):
        """Roll through `steps` in order; returns {t: (nodes, logits)}."""
        st = self.init_state(); out = {}
        for t in steps:
            st = self.evolve(st)
            nodes, A, xt = snapshot(t, x)
            out[t] = (nodes, self.gcn(st, A, xt))
        return out


# ---------------- training ----------------
wt = torch.tensor([1 - W_ILLICIT, W_ILLICIT])


def train_gat(x, train_steps, seed, epochs, val_steps=None):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = idx(train_steps); ei_tr = sub_ei(tr); xt = x[tr]
    ltr = torch.as_tensor(np.where(lab[tr])[0]); ytr = torch.as_tensor(y[tr], dtype=torch.long)
    m = GAT(x.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=5e-4)
    if val_steps is not None:
        va = idx(val_steps); ei_va = sub_ei(va); xv = x[va]; lv = lab[va]
    hist, best = [], (-1, None)
    for ep in range(1, epochs + 1):
        m.train(); opt.zero_grad()
        loss = F.cross_entropy(m(xt, ei_tr)[ltr], ytr[ltr], weight=wt); loss.backward(); opt.step()
        if val_steps is not None and ep % EVAL_EVERY == 0:
            m.eval()
            with torch.no_grad(): p = torch.softmax(m(xv, ei_va), 1)[:, 1].numpy()
            ap = average_precision_score(y[va][lv], p[lv]); hist.append((ep, ap))
            if ap > best[0]: best = (ap, copy.deepcopy(m.state_dict()))
    if best[1] is not None: m.load_state_dict(best[1])
    return m, hist


def score_gat(m, x, steps):
    nodes = idx(steps); m.eval()
    with torch.no_grad(): p = torch.softmax(m(x[nodes], sub_ei(nodes)), 1)[:, 1].numpy()
    s = np.full(N, np.nan); s[nodes] = p; return s


def train_evolve(x, train_steps, seed, epochs, val_steps=None):
    torch.manual_seed(seed); np.random.seed(seed)
    m = EvolveGCN(x.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=5e-4)
    train_steps = list(train_steps)
    hist, best = [], (-1, None)
    for ep in range(1, epochs + 1):
        m.train(); opt.zero_grad()
        out = m.run(x, train_steps)
        logits = torch.cat([o for _, o in out.values()]); nodes = np.concatenate([n for n, _ in out.values()])
        l = torch.as_tensor(lab[nodes]); yy = torch.as_tensor(y[nodes], dtype=torch.long)
        loss = F.cross_entropy(logits[l], yy[l], weight=wt); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if val_steps is not None and ep % EVAL_EVERY == 0:
            s = score_evolve(m, x, train_steps + list(val_steps), val_steps)
            v = idx(val_steps, True); ap = average_precision_score(y[v], s[v]); hist.append((ep, ap))
            if ap > best[0]: best = (ap, copy.deepcopy(m.state_dict()))
    if best[1] is not None: m.load_state_dict(best[1])
    return m, hist


def score_evolve(m, x, roll_steps, score_steps):
    """Roll weights through roll_steps (no labels used) and score the nodes of score_steps."""
    m.eval(); s = np.full(N, np.nan)
    with torch.no_grad():
        out = m.run(x, list(roll_steps))
        for t in score_steps:
            nodes, lg = out[t]; s[nodes] = torch.softmax(lg, 1)[:, 1].numpy()
    return s


# ---------------- evaluation ----------------
te_l = idx(TEST_STEPS, True); val_l = idx(VAL_STEPS, True); fit_l = idx(FIT_STEPS, True); tr_l = idx(TRAIN_STEPS, True)
test_df = df.loc[te_l, ["step", "y"]]
results, trials, step_f1, store = [], [], {}, {}


def finish(name, feats, s, thr, extra):
    yt, st = y[te_l], s[te_l]
    r = dict(model=name, features=feats, threshold=thr, **scores(yt, st, thr))
    pre, post = pre_post(test_df, s, thr); ci = block_bootstrap(test_df, s, thr); tk = topk_precision(test_df, s)
    r.update(f1_35_42=pre, f1_43_49=post, f1_drop=post - pre, f1_ci_lo=ci["all"][0], f1_ci_hi=ci["all"][1],
             drop_ci_lo=ci["gap"][0], drop_ci_hi=ci["gap"][1], top50_precision=tk.topk_precision.mean(), **extra)
    key = f"{name} ({feats})" + (f" s{extra['seed']}" if "seed" in extra else "")
    step_f1[key] = f1_by_step(test_df, s, thr); store[key] = (s, thr); results.append(r)
    print(f"  {key:34s} F1={r['f1']:.3f} [{r['f1_ci_lo']:.3f},{r['f1_ci_hi']:.3f}] PR-AUC={r['pr_auc']:.3f} "
          f"pre43={pre:.3f} post43={post:.3f}", flush=True)


def pct(s, nodes):
    out = np.full(N, np.nan); out[nodes] = rankdata(s[nodes]) / len(nodes); return out


def rf():
    return RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED)


t0 = time.time()
for feats in ["AF", "LF"]:
    X = df[feature_cols(df, feats)].values.astype(np.float32)
    tr_all = idx(TRAIN_STEPS); mu, sd = X[tr_all].mean(0), X[tr_all].std(0) + 1e-6
    x = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
    SNAP.clear()
    print(f"\n=== {feats} ===", flush=True)
    # RF reference scores for late fusion (validation: fit 1-29; test: fit 1-34)
    rf_val = np.full(N, np.nan); rf_val[val_l] = rf().fit(X[fit_l], y[fit_l]).predict_proba(X[val_l])[:, 1]
    rf_te = np.full(N, np.nan); rf_te[te_l] = rf().fit(X[tr_l], y[tr_l]).predict_proba(X[te_l])[:, 1]

    for seed in SEEDS:
        for name in ["GAT", "EvolveGCN"]:
            ts = time.time()
            if name == "GAT":
                m, hist = train_gat(x, FIT_STEPS, seed, MAX_EP[name], VAL_STEPS)
                sv = score_gat(m, x, VAL_STEPS)
            else:
                m, hist = train_evolve(x, FIT_STEPS, seed, MAX_EP[name], VAL_STEPS)
                sv = score_evolve(m, x, list(FIT_STEPS) + list(VAL_STEPS), VAL_STEPS)
            ep, ap = max(hist, key=lambda h: h[1])
            thr = best_threshold(y[val_l], sv[val_l])
            trials.append(dict(model=name, features=feats, setting=json.dumps({"seed": seed, "epochs": ep}),
                               val_pr_auc=round(ap, 4), chosen=True))
            # late-fusion threshold on validation (rank average within the validation set)
            fv = (pct(rf_val, val_l) + pct(sv, val_l)) / 2
            thr_f = best_threshold(y[val_l], fv[val_l])
            # refit on 1-34 for the chosen epochs, score 35-49
            if name == "GAT":
                m, _ = train_gat(x, TRAIN_STEPS, seed, ep)
                ste = score_gat(m, x, TEST_STEPS)
            else:
                m, _ = train_evolve(x, TRAIN_STEPS, seed, ep)
                ste = score_evolve(m, x, range(1, 50), TEST_STEPS)
            finish(name, feats, ste, thr, dict(seed=seed, setting=f"epochs={ep}", val_pr_auc=ap))
            fte = (pct(rf_te, te_l) + pct(ste, te_l)) / 2
            finish(f"RF + {name} late fusion", feats, fte, thr_f, dict(seed=seed, val_pr_auc=average_precision_score(y[val_l], fv[val_l])))
            print(f"    ({time.time()-ts:.0f}s)", flush=True)
    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)

res = pd.DataFrame(results)
res.round(4).to_csv(OUT / "temporal_results_all_runs.csv", index=False)
pd.DataFrame(trials).to_csv(OUT / "temporal_trials.csv", index=False)
pd.DataFrame(step_f1).round(4).to_csv(OUT / "temporal_f1_by_step_all_runs.csv")
num = ["precision", "recall", "f1", "pr_auc", "f1_35_42", "f1_43_49", "f1_drop", "top50_precision"]
summ = res.groupby(["model", "features"])[num].mean()
summ["f1_seed_sd"] = res.groupby(["model", "features"]).f1.std()
summ.round(4).to_csv(OUT / "temporal_table.csv")
np.savez_compressed(OUT / "temporal_scores.npz", **{k: v[0][te_l] for k, v in store.items()}, te_nodes=te_l,
                    thresholds=np.array([v[1] for v in store.values()]), keys=np.array(list(store.keys())))
print(summ.round(3).to_string()); print(f"done in {time.time()-t0:.0f}s")
