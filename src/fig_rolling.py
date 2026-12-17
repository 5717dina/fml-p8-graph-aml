"""Figure for extension 2: per-step F1 and top-50 precision, static vs label-delay retraining."""
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import REPORT, FIG, SHUTDOWN_STEP
d = REPORT / "ext_rolling"
f1 = pd.read_csv(d / "rolling_f1_by_step.csv", index_col=0)
tk = pd.read_csv(d / "rolling_top50_by_step.csv", index_col=0)
cnt = pd.read_csv(REPORT / "data_counts_by_step.csv", index_col=0)
ceil = (cnt.illicit.clip(upper=50) / 50).loc[tk.index]
series = [("RF static (AF)", "static (1-34 once)", "#888888", "-"),
          ("RF expanding d=1 (AF)", "retrain, 1-step label delay, fixed threshold", "#1f77b4", "--"),
          ("RF expanding d=1 adapt-thr (AF)", "retrain, 1-step delay, adaptive threshold", "#1f77b4", "-"),
          ("RF expanding d=2 adapt-thr (AF)", "retrain, 2-step delay, adaptive threshold", "#ff7f0e", "-"),
          ("RF expanding d=4 adapt-thr (AF)", "retrain, 4-step delay, adaptive threshold", "#2ca02c", "-")]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharex=True)
for k, lab, c, ls in series:
    ax[0].plot(f1.index, f1[k], ls, color=c, marker="o", ms=3, label=lab)
    ax[1].plot(tk.index, tk[k], ls, color=c, marker="o", ms=3)
ax[1].plot(ceil.index, ceil, ":", color="k", label="max possible (illicit count / 50)")
for a, t in zip(ax, ["Illicit F1 by test step", "Top-50 alert precision by test step"]):
    a.axvline(SHUTDOWN_STEP - 0.5, color="red", lw=0.8); a.set_title(t); a.set_xlabel("time step"); a.set_ylim(-0.02, 1.02)
ax[0].legend(fontsize=7.5, loc="lower left"); ax[1].legend(fontsize=7.5, loc="upper right")
fig.suptitle("Label-delay retraining scenario (RF, all features). Red line = dark-market shutdown (step 43)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig6_rolling_retrain.png", dpi=150)
