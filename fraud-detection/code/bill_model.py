"""Bill-level stacking + recent-bill lag features.

1. Every electricity/gas bill becomes a training row labelled with its client's
   target. A LightGBM model learns which individual bills look fraudulent.
2. Using the same client-level 5-fold split as train_v2.py, bills of each
   validation fold are scored by a model that never saw those clients (OOF),
   test bills by the average of the 5 fold models.
3. Bill scores are aggregated per client (mean, max, last, recent mean...).
4. Also writes the raw last-12 bill consumption/status lags per client.

Output: bill_v2.parquet (client_id + features), merged by train_v2.py.
"""
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
FEAT_DIR = Path(os.environ.get("FEAT_DIR", "features"))
CONS = [f"consommation_level_{i}" for i in range(1, 5)]
N_FOLDS, CV_SEED = 5, 2026  # must match train_v2.py


def load():
    inv = pd.concat([pd.read_csv(DATA_DIR / f, low_memory=False)
                     for f in ["invoice_train.csv", "invoice_test.csv"]], ignore_index=True)
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"], errors="coerce")
    inv["counter_type"] = (inv["counter_type"].astype(str).str.upper().str.strip() == "GAZ").astype(int)
    inv["counter_statue"] = pd.to_numeric(inv["counter_statue"], errors="coerce").fillna(-1)
    inv["total"] = inv[CONS].sum(axis=1)
    inv["cpm"] = inv["total"] / inv["months_number"].clip(lower=1)
    inv["index_delta"] = inv["new_index"] - inv["old_index"]
    inv["idx_mismatch"] = inv["index_delta"] * inv["counter_coefficient"] - inv["total"]

    inv = inv.sort_values(["client_id", "counter_type", "invoice_date"], kind="stable").reset_index(drop=True)
    g = inv.groupby(["client_id", "counter_type"], sort=False)
    inv["pos"] = g.cumcount()
    inv["n"] = g["cpm"].transform("size")
    inv["pos_rev"] = inv["n"] - 1 - inv["pos"]
    inv["days_prev"] = g["invoice_date"].diff().dt.days
    inv["days_to_end"] = (inv["invoice_date"].max() - inv["invoice_date"]).dt.days
    inv["year"] = inv["invoice_date"].dt.year
    inv["cpm_client_mean"] = g["cpm"].transform("mean")
    inv["cpm_rel"] = inv["cpm"] / (inv["cpm_client_mean"] + 1)
    inv["cpm_prev"] = g["cpm"].shift(1)
    inv["cpm_next"] = g["cpm"].shift(-1)
    inv["cpm_roll3"] = pd.concat([inv["cpm"], inv["cpm_prev"], g["cpm"].shift(2)], axis=1).mean(axis=1)
    prev_c = g["counter_number"].shift(1)
    inv["swap"] = (prev_c.notna() & (prev_c != inv["counter_number"])).astype(int)
    inv["seg"] = inv.groupby(["client_id", "counter_type"], sort=False)["swap"].cumsum()
    inv["seg_rev"] = inv.groupby(["client_id", "counter_type"], sort=False)["seg"].transform("max") - inv["seg"]
    inv["jump"] = inv["old_index"] - inv.groupby(["client_id", "counter_number"], sort=False)["new_index"].shift(1)
    return inv


BILL_FEATS = ["counter_type", "tarif_type", "counter_statue", "counter_code", "reading_remarque",
              "counter_coefficient", *CONS, "total", "cpm", "months_number", "index_delta",
              "idx_mismatch", "pos", "n", "pos_rev", "days_prev", "days_to_end", "year",
              "cpm_client_mean", "cpm_rel", "cpm_prev", "cpm_next", "cpm_roll3", "swap", "seg",
              "seg_rev", "jump"]


def lag_features(inv):
    e = inv[(inv["counter_type"] == 0) & (inv["pos_rev"] < 12)]
    out = []
    for col, k in [("cpm", 12), ("counter_statue", 6), ("reading_remarque", 6), ("months_number", 4), ("days_prev", 6)]:
        p = e[e["pos_rev"] < k].pivot_table(index="client_id", columns="pos_rev", values=col, aggfunc="first")
        p.columns = [f"lag_{col}_{int(c)}" for c in p.columns]
        out.append(p)
    return pd.concat(out, axis=1)


def main():
    inv = load()
    clients_tr = pd.read_parquet(FEAT_DIR / "train_v2.parquet", columns=["client_id", "target"])
    y = clients_tr["target"].astype(int).values
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=CV_SEED).split(clients_tr, y))
    fold_of = pd.Series(-1, index=clients_tr["client_id"])
    for k, (_, va) in enumerate(folds):
        fold_of.iloc[va] = k
    inv["fold"] = inv["client_id"].map(fold_of).fillna(-1).astype(int)  # -1 = test client
    inv["target"] = inv["client_id"].map(clients_tr.set_index("client_id")["target"])

    params = dict(objective="binary", metric="auc", learning_rate=0.08, num_leaves=127,
                  min_child_samples=200, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, lambda_l2=10, verbose=-1, seed=0, n_jobs=4)
    is_test = inv["fold"] == -1
    inv["bill_score"] = np.nan
    test_score = np.zeros(is_test.sum())
    for k in range(N_FOLDS):
        tr = (inv["fold"] >= 0) & (inv["fold"] != k)
        va = inv["fold"] == k
        # inner holdout for early stopping: one other fold's clients
        es = inv["fold"] == (k + 1) % N_FOLDS
        tr_fit = tr & ~es
        m = lgb.train(params, lgb.Dataset(inv.loc[tr_fit, BILL_FEATS], inv.loc[tr_fit, "target"]),
                      num_boost_round=3000,
                      valid_sets=[lgb.Dataset(inv.loc[es, BILL_FEATS], inv.loc[es, "target"])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        inv.loc[va, "bill_score"] = m.predict(inv.loc[va, BILL_FEATS], num_iteration=m.best_iteration)
        test_score += m.predict(inv.loc[is_test, BILL_FEATS], num_iteration=m.best_iteration) / N_FOLDS
        print(f"fold {k}: bill AUC {roc_auc_score(inv.loc[va, 'target'], inv.loc[va, 'bill_score']):.4f} iters {m.best_iteration}", flush=True)
    inv.loc[is_test, "bill_score"] = test_score

    g = inv.groupby("client_id")["bill_score"]
    agg = g.agg(["mean", "max", "min", "std", "median"]).add_prefix("bill_score_")
    agg["bill_score_q90"] = g.quantile(0.9)
    agg["bill_score_logit_mean"] = np.log(inv["bill_score"] / (1 - inv["bill_score"])).groupby(inv["client_id"]).mean()
    rec = inv[inv["pos_rev"] < 5].groupby("client_id")["bill_score"]
    agg["bill_score_recent5"] = rec.mean()
    agg["bill_score_last"] = inv[inv["pos_rev"] == 0].groupby("client_id")["bill_score"].max()
    for t, p in [(0, "elec"), (1, "gaz")]:
        agg[f"bill_score_{p}_mean"] = inv[inv["counter_type"] == t].groupby("client_id")["bill_score"].mean()
    agg["bill_score_curseg"] = inv[inv["seg_rev"] == 0].groupby("client_id")["bill_score"].mean()

    tr_ids = clients_tr["client_id"]
    print("client-level AUC of bill_score_mean (OOF):",
          round(roc_auc_score(y, agg.loc[tr_ids, "bill_score_mean"].fillna(0)), 5))
    out = agg.join(lag_features(inv), how="outer")
    out.index.name = "client_id"
    out.reset_index().to_parquet(FEAT_DIR / "bill_v2.parquet")
    print("bill features", out.shape)


if __name__ == "__main__":
    main()
