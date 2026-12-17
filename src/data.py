"""Load the Elliptic raw CSVs and build a clean node table + edge list.

Raw layout (Weber et al. 2019): features csv has no header;
col 0 = txId, col 1 = time step, cols 2-94 = 93 more local features,
cols 95-166 = 72 aggregated (1-hop neighbour) features.
The time-step column is NOT used as a model input.
"""
import zipfile
import numpy as np
import pandas as pd
from config import RAW, CLEAN, REPORT


def _read(name, **kw):
    for p in (RAW / "raw" / name, RAW / name):
        if p.exists():
            return pd.read_csv(p, **kw)
        z = p.with_suffix(p.suffix + ".zip")
        if z.exists():
            with zipfile.ZipFile(z) as zf:
                inner = [n for n in zf.namelist() if n.endswith(".csv")][0]
                with zf.open(inner) as f:
                    return pd.read_csv(f, **kw)
    raise FileNotFoundError(name)


def build():
    feat = _read("elliptic_txs_features.csv", header=None)
    cls = _read("elliptic_txs_classes.csv")
    edges = _read("elliptic_txs_edgelist.csv")
    n_local = 93
    cols = (["txId", "step"] + [f"L{i}" for i in range(1, n_local + 1)]
            + [f"A{i}" for i in range(1, feat.shape[1] - 2 - n_local + 1)])
    feat.columns = cols
    cls.columns = ["txId", "class"]
    df = feat.merge(cls, on="txId", how="left")
    # label: 1 = illicit, 0 = licit, -1 = unknown
    df = df.copy()
    df["y"] = df["class"].astype(str).map({"1": 1, "2": 0}).fillna(-1).astype(int)
    df = df.drop(columns="class")
    df["node"] = np.arange(len(df))
    idx = pd.Series(df["node"].values, index=df["txId"].values)
    edges.columns = ["src_tx", "dst_tx"]
    e = pd.DataFrame({"src": idx.loc[edges.src_tx].values,
                      "dst": idx.loc[edges.dst_tx].values})
    step = df["step"].values
    cross = int((step[e.src] != step[e.dst]).sum())
    df.to_parquet(CLEAN / "nodes.parquet", index=False)
    e.to_parquet(CLEAN / "edges.parquet", index=False)

    lines = [
        f"nodes: {len(df):,}",
        f"edges: {len(e):,}",
        f"raw feature columns (incl. time step): {feat.shape[1]-1}",
        f"model features: local LF = {n_local}, all AF = {sum(c[0] in 'LA' and c[1:].isdigit() for c in df.columns)}",
        f"illicit: {(df.y==1).sum():,}  licit: {(df.y==0).sum():,}  unknown: {(df.y==-1).sum():,}",
        f"edges crossing time steps: {cross}",
        f"time steps: {df.step.min()}-{df.step.max()}",
    ]
    per = (df.assign(lbl=df.y.map({1: "illicit", 0: "licit", -1: "unknown"}))
             .groupby(["step", "lbl"]).size().unstack(fill_value=0))
    per["illicit_share_of_labelled"] = per.illicit / (per.illicit + per.licit)
    per.to_csv(REPORT / "data_counts_by_step.csv")
    (REPORT / "data_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return df, e


def load():
    return pd.read_parquet(CLEAN / "nodes.parquet"), pd.read_parquet(CLEAN / "edges.parquet")


def feature_cols(df, kind):
    L = [c for c in df.columns if c.startswith("L") and c[1:].isdigit()]
    A = [c for c in df.columns if c.startswith("A") and c[1:].isdigit()]
    return L if kind == "LF" else L + A


if __name__ == "__main__":
    build()
