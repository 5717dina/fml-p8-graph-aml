"""Extension 1 analysis: H5-H7 with the same paired step-block bootstrap as H1-H4, plus figure 7.
Needs: report/results_all_runs.csv + data/clean/test_scores.npz (main run) and
       report/ext_temporal/temporal_results_all_runs.csv + temporal_scores.npz."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from data import load

df, _ = load()
te = df[np.isin(df.step, list(TEST_STEPS)) & (df.y >= 0)]
res_main = pd.read_csv(REPORT / "results_all_runs.csv")
sc_main = dict(np.load(CLEAN / "test_scores.npz"))
E = REPORT / "ext_temporal"
res_t = pd.read_csv(E / "temporal_results_all_runs.csv")
z = np.load(E / "temporal_scores.npz", allow_pickle=True)
keys = list(z["keys"]); thr_t = dict(zip(keys, z["thresholds"]))


def counts(s, thr):
    yh = s >= thr; y = te.y.values == 1
    return pd.DataFrame({"step": te.step.values, "tp": yh & y, "fp": yh & ~y, "fn": ~yh & y}).groupby("step").sum()


def runs(model, feats):
    out = []
    if model in set(res_main.model):
        r = res_main[(res_main.model == model) & (res_main.features == feats)]
        for _, row in r.iterrows():
            k = f"{model} ({feats})" + (f" s{int(row.seed)}" if not pd.isna(row.get("seed", np.nan)) else "")
            out.append(counts(sc_main[k][te.index], row.threshold))
    else:
        for k in keys:
            if k.startswith(f"{model} ({feats})"):
                out.append(counts(z[k], thr_t[k]))
    assert out, (model, feats)
    return out


def f1(c, st):
    x = c.loc[st].sum(); return 2 * x.tp / max(2 * x.tp + x.fp + x.fn, 1)

def mean_f1(rs, st): return np.mean([f1(c, st) for c in rs])

steps = np.array(sorted(te.step.unique())); pre = steps[steps < SHUTDOWN_STEP]; post = steps[steps >= SHUTDOWN_STEP]
rng = np.random.default_rng(SEED)
samples = [(rng.choice(steps, len(steps)), rng.choice(pre, len(pre)), rng.choice(post, len(post))) for _ in range(N_BOOT)]

def boot(stat):
    p = stat(steps, pre, post); v = np.array([stat(*s) for s in samples])
    return p, np.percentile(v, 2.5), np.percentile(v, 97.5), float((v <= 0).mean())

M = ["Random forest", "GCN", "GAT", "EvolveGCN", "RF + GAT late fusion", "RF + EvolveGCN late fusion"]
R = {(m, f): runs(m, f) for m in M for f in ["AF", "LF"]}
hyp = []
def add(h, text, stat, rule):
    p, lo, hi, s0 = boot(stat)
    hyp.append(dict(hypothesis=h, statistic=text, estimate=p, ci_lo=lo, ci_hi=hi, share_boot_le_0=s0, verdict=rule(p, lo, hi)))

pos = lambda p, lo, hi: "supported" if lo > 0 else ("direction only, not significant" if p > 0 else "not supported")
for fs in ["AF", "LF"]:
    for m in ["GAT", "EvolveGCN"]:
        add("H5", f"F1[{m} {fs}] - F1[GCN {fs}]", lambda a, b, c, m=m, fs=fs: mean_f1(R[(m, fs)], a) - mean_f1(R[("GCN", fs)], a), pos)
    for m in ["GAT", "EvolveGCN"]:
        add("H6", f"F1[RF {fs}] - F1[{m} {fs}]", lambda a, b, c, m=m, fs=fs: mean_f1(R[("Random forest", fs)], a) - mean_f1(R[(m, fs)], a), pos)
    for m in ["GAT", "EvolveGCN"]:
        k = f"RF + {m} late fusion"
        add("H7", f"F1[{k} {fs}] - F1[RF {fs}]", lambda a, b, c, k=k, fs=fs: mean_f1(R[(k, fs)], a) - mean_f1(R[("Random forest", fs)], a), pos)
    for m in ["GAT", "EvolveGCN"]:
        add("H3", f"F1 43-49 minus F1 35-42 [{m} {fs}]", lambda a, b, c, m=m, fs=fs: mean_f1(R[(m, fs)], c) - mean_f1(R[(m, fs)], b),
            lambda p, lo, hi: "supported" if hi < 0 else ("direction only" if p < 0 else "not supported"))
hyp = pd.DataFrame(hyp); hyp.round(4).to_csv(E / "temporal_hypothesis_tests.csv", index=False)
print(hyp.round(3).to_string(index=False))

# combined table: main-run RF / GCN rows + extension rows (seed means)
cols = ["precision", "recall", "f1", "pr_auc", "f1_35_42", "f1_43_49", "top50_precision"]
a = res_main[res_main.model.isin(["Random forest", "GCN"])].groupby(["model", "features"])
b = res_t.groupby(["model", "features"])
tab = pd.concat([a[cols].mean().join(a.f1.std().rename("f1_seed_sd")).join(a.size().rename("n_runs")),
                 b[cols].mean().join(b.f1.std().rename("f1_seed_sd")).join(b.size().rename("n_runs"))])
tab = tab.reindex([(m, f) for f in ["AF", "LF"] for m in M])
tab.round(4).to_csv(E / "temporal_table.csv"); print(tab.round(3).to_string())

# figure 7
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
col = {"Random forest": "#2f6db5", "GCN": "#c2453b", "GAT": "#8e44ad", "EvolveGCN": "#e67e22",
       "RF + GAT late fusion": "#5dade2", "RF + EvolveGCN late fusion": "#f5b041"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
x = np.arange(len(M)); w = 0.38
for i, fs in enumerate(["AF", "LF"]):
    v = [tab.loc[(m, fs), "f1"] for m in M]; e = [0 if np.isnan(tab.loc[(m, fs), "f1_seed_sd"]) else tab.loc[(m, fs), "f1_seed_sd"] for m in M]
    ax[0].bar(x + (i - 0.5) * w, v, w, yerr=e, color=[col[m] for m in M], alpha=1 if fs == "AF" else 0.45,
              edgecolor="k", lw=0.4, label=f"{fs} ({'all features' if fs == 'AF' else 'local only'})")
ax[0].set_xticks(x); ax[0].set_xticklabels([m.replace(" late fusion", "\nlate fusion") for m in M], fontsize=7.5)
ax[0].set_ylabel("test F1 (35-49), mean over seeds"); ax[0].set_title("Illicit F1 (solid = AF, light = LF; bars = seed sd)")
f1s = pd.concat([pd.read_csv(REPORT / "f1_by_step_all_runs.csv", index_col=0),
                 pd.read_csv(E / "temporal_f1_by_step_all_runs.csv", index_col=0)], axis=1)
for m in ["Random forest", "GCN", "GAT", "EvolveGCN"]:
    cs = [c for c in f1s.columns if c.startswith(f"{m} (AF)")]
    ax[1].plot(f1s.index, f1s[cs].mean(1), marker="o", ms=3, color=col[m], label=m)
ax[1].axvline(SHUTDOWN_STEP - 0.5, color="k", ls="--", lw=0.8); ax[1].set_ylim(-0.02, 1.02)
ax[1].set_xlabel("time step"); ax[1].set_title("F1 by test step (AF, mean over seeds)"); ax[1].legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "fig7_temporal_attention.png", dpi=150)
