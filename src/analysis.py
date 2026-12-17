"""Tables, hypothesis tests (H1-H4), drift (PSI) and figures from saved results only."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from data import load, feature_cols

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"Threshold rule": "#9aa0a6", "Logistic": "#e8a33d", "Random forest": "#2f6db5",
     "GCN": "#c2453b", "RF + GCN emb.": "#2e8b57"}

df, _ = load()
res = pd.read_csv(REPORT / "results_all_runs.csv")
sc = dict(np.load(CLEAN / "test_scores.npz"))
te = df[np.isin(df.step, list(TEST_STEPS)) & (df.y >= 0)]
counts = pd.read_csv(REPORT / "data_counts_by_step.csv", index_col=0)

# ---------------- 1. data figure ----------------
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.bar(counts.index, counts.illicit, color=["#2f6db5" if s < 35 else "#c2453b" for s in counts.index])
ax.set_xlabel("time step"); ax.set_ylabel("illicit transactions")
ax2 = ax.twinx(); ax2.plot(counts.index, counts.illicit_share_of_labelled * 100, color="k", lw=1)
ax2.set_ylabel("illicit share of labelled (%)"); ax2.spines["top"].set_visible(False)
ax.axvline(42.5, ls="--", color="k", lw=0.8); ax.text(43, ax.get_ylim()[1] * 0.9, "dark-market\nshutdown", fontsize=7)
ax.set_title("Illicit transactions by time step (blue = train 1-34, red = test 35-49)")
fig.tight_layout(); fig.savefig(FIG / "fig1_illicit_by_step.png"); plt.close()

# ---------------- 2. main table (seeded models: mean +- sd over 5 seeds) ----------------
cols = ["precision", "recall", "f1", "pr_auc", "f1_35_42", "f1_43_49", "f1_drop", "top50_precision"]
g = res.groupby(["model", "features"], sort=False)
main = g[cols].mean()
sd = g["f1"].std().rename("f1_seed_sd")
ci = g[["f1_ci_lo", "f1_ci_hi", "drop_ci_lo", "drop_ci_hi"]].mean()   # averaged over seeds
main = main.join(sd).join(ci).join(g.size().rename("n_runs"))
main["top50_ceiling"] = g["top50_ceiling"].first()
main = main.reset_index()
main.round(4).to_csv(REPORT / "main_table.csv", index=False)
print(main[["model", "features", "precision", "recall", "f1", "f1_seed_sd", "pr_auc",
            "f1_35_42", "f1_43_49", "top50_precision"]].round(3).to_string(index=False))

# ---------------- 3. paired step-block bootstrap for H1-H4 ----------------
def step_counts(key, thr):
    s = sc[key][te.index]; yh = s >= thr; y = te.y.values == 1
    return pd.DataFrame({"step": te.step.values, "tp": yh & y, "fp": yh & ~y, "fn": ~yh & y}).groupby("step").sum()

def runs(model, feats):
    r = res[(res.model == model) & (res.features == feats)]
    out = []
    for _, row in r.iterrows():
        key = f"{model} ({feats})" + (f" s{int(row.seed)}" if "seed" in r and not pd.isna(row.seed) else "")
        out.append(step_counts(key, row.threshold))
    return out

def f1(c, steps):
    x = c.loc[steps].sum(); return 2 * x.tp / max(2 * x.tp + x.fp + x.fn, 1)

steps = np.array(sorted(te.step.unique())); pre = steps[steps < SHUTDOWN_STEP]; post = steps[steps >= SHUTDOWN_STEP]
rng = np.random.default_rng(SEED)
samples = [(rng.choice(steps, len(steps)), rng.choice(pre, len(pre)), rng.choice(post, len(post))) for _ in range(N_BOOT)]

def mean_f1(rs, st): return np.mean([f1(c, st) for c in rs])
def drop(rs, b, a): return mean_f1(rs, a) - mean_f1(rs, b)

def boot(stat):
    point = stat(steps, pre, post)
    v = np.array([stat(*s) for s in samples])
    return point, np.percentile(v, 2.5), np.percentile(v, 97.5), float((v <= 0).mean())

R = {k: runs(*k) for k in [("Random forest", "AF"), ("GCN", "AF"), ("Random forest", "LF"),
                           ("RF + GCN emb.", "LF"), ("RF + GCN emb.", "AF"), ("GCN", "LF"),
                           ("Logistic", "AF"), ("Logistic", "LF"), ("Threshold rule", "AF")]}
hyp = []
def add(h, text, stat, support):
    p, lo, hi, share_le0 = boot(stat)
    hyp.append(dict(hypothesis=h, statistic=text, estimate=p, ci_lo=lo, ci_hi=hi,
                    share_boot_le_0=share_le0, verdict=support(p, lo, hi)))

add("H1", "F1[RF AF] - F1[GCN AF]", lambda a, b, c: mean_f1(R[("Random forest", "AF")], a) - mean_f1(R[("GCN", "AF")], a),
    lambda p, lo, hi: "supported" if lo > 0 else ("supported (not significant)" if p >= 0 else "not supported"))
add("H2", "F1[RF+emb LF] - F1[RF LF]", lambda a, b, c: mean_f1(R[("RF + GCN emb.", "LF")], a) - mean_f1(R[("Random forest", "LF")], a),
    lambda p, lo, hi: "supported" if lo > 0 else ("direction only, not significant" if p > 0 else "not supported"))
for k in R:
    add("H3", f"F1 43-49 minus F1 35-42 [{k[0]} {k[1]}]", lambda a, b, c, k=k: drop(R[k], b, c),
        lambda p, lo, hi: "supported" if hi < 0 else ("direction only" if p < 0 else "not supported"))
for fs in ["AF", "LF"]:
    add("H4", f"drop[RF+emb {fs}] - drop[RF {fs}]",
        lambda a, b, c, fs=fs: drop(R[("RF + GCN emb.", fs)], b, c) - drop(R[("Random forest", fs)], b, c),
        lambda p, lo, hi: "supported" if lo > 0 else ("direction only, not significant" if p > 0 else "not supported"))
hyp = pd.DataFrame(hyp); hyp.round(4).to_csv(REPORT / "hypothesis_tests.csv", index=False)
print("\n", hyp.round(3).to_string(index=False))

# ---------------- 4. drift (PSI vs training period, per step) ----------------
feats = feature_cols(df, "AF")
trainX = df.loc[np.isin(df.step, list(TRAIN_STEPS)), feats]
edges_q = {c: np.unique(np.quantile(trainX[c], np.linspace(0, 1, 11))) for c in feats}

def psi(ref, cur, e):
    e = e.copy(); e[0], e[-1] = -np.inf, np.inf
    p = np.histogram(ref, e)[0] / len(ref); q = np.histogram(cur, e)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(((q - p) * np.log(q / p)).sum())

ref_ill = {c: trainX[c].values for c in feats}
drift = []
for st, gstep in df.groupby("step"):
    v = [psi(ref_ill[c], gstep[c].values, edges_q[c]) for c in feats if len(edges_q[c]) > 2]
    drift.append(dict(step=st, psi_mean=np.mean(v), psi_median=np.median(v),
                      share_features_psi_gt_0_25=np.mean(np.array(v) > 0.25)))
drift = pd.DataFrame(drift).set_index("step"); drift.round(4).to_csv(REPORT / "drift_by_step.csv")

f1s = pd.read_csv(REPORT / "f1_by_step_all_runs.csv", index_col=0)
def mean_cols(prefix): return f1s[[c for c in f1s.columns if c.startswith(prefix)]].mean(1)
lines = {"Random forest (AF)": mean_cols("Random forest (AF)"), "GCN (AF)": mean_cols("GCN (AF)"),
         "RF + GCN emb. (AF)": mean_cols("RF + GCN emb. (AF)"), "Logistic (AF)": mean_cols("Logistic (AF)"),
         "Threshold rule (AF)": mean_cols("Threshold rule (AF)")}
by_step = pd.DataFrame(lines); by_step.round(4).to_csv(REPORT / "f1_by_step.csv")
corr = {k: by_step[k].corr(drift.loc[by_step.index, "psi_mean"], method="spearman") for k in lines}
pd.Series(corr, name="spearman_F1_vs_PSI").round(3).to_csv(REPORT / "drift_f1_correlation.csv")
print("\nSpearman F1 vs PSI:", {k: round(v, 3) for k, v in corr.items()})

fig, ax = plt.subplots(figsize=(7.2, 3.6))
for k, s in lines.items():
    ax.plot(s.index, s.values, marker="o", ms=3, lw=1.4, color=C[k.split(" (")[0]], label=k)
ax.axvline(42.5, ls="--", color="k", lw=0.8)
ax.set_xlabel("test time step"); ax.set_ylabel("illicit-class F1"); ax.set_ylim(0, 1)
ax2 = ax.twinx(); ax2.fill_between(drift.index[34:], drift.psi_mean.values[34:], color="#888", alpha=0.15, step="mid")
ax2.set_ylabel("mean PSI vs train (shaded)"); ax2.spines["top"].set_visible(False)
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
ax.set_title("F1 by test step (seeded models: mean of 5 seeds) and feature drift")
fig.tight_layout(); fig.savefig(FIG / "fig2_f1_by_step_drift.png"); plt.close()

# ---------------- 5. model comparison bar chart ----------------
fig, ax = plt.subplots(figsize=(7.2, 2.9))
order = ["Threshold rule", "Logistic", "Random forest", "GCN", "RF + GCN emb."]
x = np.arange(len(order)); w = 0.38
for i, fs in enumerate(["AF", "LF"]):
    m = main.set_index(["model", "features"])
    vals = [m.loc[(o, fs), "f1"] for o in order]
    lo = [m.loc[(o, fs), "f1"] - m.loc[(o, fs), "f1_ci_lo"] for o in order]
    hi = [m.loc[(o, fs), "f1_ci_hi"] - m.loc[(o, fs), "f1"] for o in order]
    ax.bar(x + (i - 0.5) * w, vals, w, yerr=[lo, hi], capsize=2, color=[C[o] for o in order],
           alpha=1 if fs == "AF" else 0.5, edgecolor="k", lw=0.4, label=f"{fs}")
ax.set_xticks(x, order); ax.set_ylabel("illicit F1, test 35-49"); ax.set_ylim(0, 1)
ax.set_title("Test F1 with 95% step-block bootstrap CI (solid = all features AF, light = local only LF)")
fig.tight_layout(); fig.savefig(FIG / "fig3_model_comparison.png"); plt.close()

# ---------------- 6. top-50 alert precision ----------------
tk = pd.read_csv(REPORT / "top50_by_step_all_runs.csv", header=[0, 1], index_col=0)
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for k in ["Random forest (AF)", "GCN (AF) s42", "RF + GCN emb. (AF) s42", "Threshold rule (AF)"]:
    ax.plot(tk.index, tk[(k, "topk_precision")], marker="o", ms=3, lw=1.2, color=C[k.split(" (")[0]], label=k.replace(" s42", " (seed 42)"))
ax.plot(tk.index, tk[("Random forest (AF)", "ceiling")], ls=":", color="k", label="ceiling (illicit < 50)")
ax.axvline(42.5, ls="--", color="k", lw=0.8); ax.set_ylim(0, 1.05)
ax.set_xlabel("test time step"); ax.set_ylabel("precision of top-50 alerts")
ax.legend(fontsize=7, ncol=2, frameon=False); ax.set_title("Share of the 50 highest-risk alerts per step that are illicit")
fig.tight_layout(); fig.savefig(FIG / "fig4_top50_precision.png"); plt.close()

# ---------------- 7. drift figure ----------------
fig, ax = plt.subplots(figsize=(7.2, 2.6))
ax.plot(drift.index, drift.psi_mean, color="k", lw=1.2, label="mean PSI")
ax.plot(drift.index, drift.share_features_psi_gt_0_25, color="#c2453b", lw=1, label="share of features PSI > 0.25")
ax.axvspan(34.5, 49.5, color="#c2453b", alpha=0.07); ax.axvline(42.5, ls="--", color="k", lw=0.8)
ax.set_xlabel("time step"); ax.legend(fontsize=7, frameon=False)
ax.set_title("Feature drift of each step against the training period (steps 1-34)")
fig.tight_layout(); fig.savefig(FIG / "fig5_drift.png"); plt.close()
print("figures saved")
