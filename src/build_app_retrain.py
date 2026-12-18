"""Write the files the console's retraining loop reads (app/retrain.py), and run the scheduled job.

- app/data/retrain_features.parquet : labelled nodes of steps 1-34 (with y) and every node of 35-49
                                      (y = -1 here: test labels are not stored with the features)
- app/data/outcomes.parquet         : investigation outcomes of labelled test nodes (read only by
                                      app/retrain.py, only for steps at least d steps old)
- app/data/retrain_cache.parquet/.json : the scheduled job: for every test step t and delay d in
                                      {1, 2, 4}, the version retrained for t without analyst decisions
Run from src/: python build_app_retrain.py
"""
import json, sys, time
import numpy as np
import pandas as pd
from config import ROOT, TEST_STEPS
from data import load, feature_cols

APP = ROOT / "app"
sys.path.insert(0, str(APP))
df, _ = load()
cols = feature_cols(df, "AF")
keep = ((df.step <= 34) & (df.y >= 0)) | (df.step >= 35)
f = df.loc[keep, ["txId", "step", "y"] + cols].copy()
f[cols] = f[cols].astype(np.float32)
f.loc[f.step >= 35, "y"] = -1
f.to_parquet(APP / "data" / "retrain_features.parquet", index=False, compression="zstd")
o = df[(df.step >= 35) & (df.y >= 0)][["txId", "step", "y"]]
o.to_parquet(APP / "data" / "outcomes.parquet", index=False)
print("features", f.shape, "outcomes", o.shape, flush=True)

import retrain
card = json.loads((APP / "data" / "model_card.json").read_text())
rows, meta, t0 = [], {}, time.time()
for d in (1, 2, 4):
    for t in TEST_STEPS:
        v = retrain.retrain(t, d, None, card["threshold"])
        rows.append(v["scores"][["txId", "step", "risk"]].assign(d=d))
        meta[f"{d}:{t}"] = {k: v[k] for k in v if k != "scores"}
        print(f"d={d} t={t} thr={v['threshold']} flagged={int(v['scores'].flagged.sum())} {time.time()-t0:.0f}s", flush=True)
pd.concat(rows).to_parquet(APP / "data" / "retrain_cache.parquet", index=False)
(APP / "data" / "retrain_cache.json").write_text(json.dumps(meta, indent=1))
