"""Train one model family on the v2 features with 5-fold stratified CV.
Saves OOF and test predictions as .npy so they can be blended later.

Usage:
  FEAT_DIR=... PRED_DIR=... python train_v2.py lgb  --seeds 0 1 2 --lr 0.02
  FEAT_DIR=... PRED_DIR=... python train_v2.py cat  --seeds 0 --lr 0.05
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

FEAT_DIR = Path(os.environ.get("FEAT_DIR", "features"))
PRED_DIR = Path(os.environ.get("PRED_DIR", "preds"))
PRED_DIR.mkdir(parents=True, exist_ok=True)
N_FOLDS = 5
CV_SEED = 2026  # fixed fold split so every model's OOF is comparable
CAT_COLS = ["disrict", "client_catg", "region"]
DROP = ["client_id", "target", "client_num"]

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["lgb", "cat", "xgb"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--lr", type=float, default=0.02)
ap.add_argument("--leaves", type=int, default=63)
ap.add_argument("--tag", default="")
ap.add_argument("--region_numeric", action="store_true", help="treat region as a number, not a category")
ap.add_argument("--no_seg", action="store_true", help="skip meter-segment features")
ap.add_argument("--drop_prefix", nargs="*", default=[], help="drop features starting with these prefixes")
ap.add_argument("--min_child", type=int, default=100)
ap.add_argument("--ff", type=float, default=0.5)
ap.add_argument("--no_meter", action="store_true")
ap.add_argument("--extra", action="store_true", help="add extra_v2 features (v4)")
ap.add_argument("--bag_freq", type=int, default=1)
ap.add_argument("--bag", type=float, default=0.8)
ap.add_argument("--no_bill", action="store_true", help="skip bill-level stacked features")
args = ap.parse_args()

train = pd.read_parquet(FEAT_DIR / "train_v2.parquet")
test = pd.read_parquet(FEAT_DIR / "test_v2.parquet")
if (FEAT_DIR / "seg_v2.parquet").exists() and not args.no_seg:
    seg = pd.read_parquet(FEAT_DIR / "seg_v2.parquet")
    train = train.merge(seg, on="client_id", how="left")
    test = test.merge(seg, on="client_id", how="left")
if (FEAT_DIR / "meter_v2.parquet").exists() and not args.no_meter:
    mt = pd.read_parquet(FEAT_DIR / "meter_v2.parquet")
    train = train.merge(mt, on="client_id", how="left")
    test = test.merge(mt, on="client_id", how="left")
if (FEAT_DIR / "extra_v2.parquet").exists() and args.extra:
    ex = pd.read_parquet(FEAT_DIR / "extra_v2.parquet")
    train = train.merge(ex, on="client_id", how="left")
    test = test.merge(ex, on="client_id", how="left")
if (FEAT_DIR / "bill_v2.parquet").exists() and not args.no_bill:
    bill = pd.read_parquet(FEAT_DIR / "bill_v2.parquet")
    train = train.merge(bill, on="client_id", how="left")
    test = test.merge(bill, on="client_id", how="left")
features = [c for c in train.columns if c not in DROP
            and not any(c.startswith(p) for p in args.drop_prefix)]
cats = [c for c in CAT_COLS if not (args.region_numeric and c == "region")]
for c in cats:
    allv = pd.Categorical(pd.concat([train[c], test[c]]).astype(str)).categories
    train[c] = pd.Categorical(train[c].astype(str), categories=allv)
    test[c] = pd.Categorical(test[c].astype(str), categories=allv)
X, y, X_test = train[features], train["target"].astype(int).values, test[features]
print(f"{args.model}: {X.shape[1]} features, seeds {args.seeds}, lr {args.lr}")

skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=CV_SEED)
folds = list(skf.split(X, y))
oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
imp = pd.Series(0.0, index=features)

for seed in args.seeds:
    for k, (tr, va) in enumerate(folds):
        if args.model == "lgb":
            import lightgbm as lgb
            params = dict(objective="binary", metric="auc", learning_rate=args.lr,
                          num_leaves=args.leaves, min_child_samples=args.min_child, max_bin=255,
                          feature_fraction=args.ff, bagging_fraction=args.bag, bagging_freq=args.bag_freq,
                          lambda_l1=0.5, lambda_l2=5.0, cat_smooth=50, cat_l2=10,
                          min_data_per_group=200, verbose=-1, seed=seed, n_jobs=4)
            m = lgb.train(params, lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cats),
                          num_boost_round=20000,
                          valid_sets=[lgb.Dataset(X.iloc[va], y[va], categorical_feature=cats)],
                          callbacks=[lgb.early_stopping(300, verbose=False)])
            p_va = m.predict(X.iloc[va], num_iteration=m.best_iteration)
            p_te = m.predict(X_test, num_iteration=m.best_iteration)
            imp += pd.Series(m.feature_importance("gain"), index=features)
            it = m.best_iteration
        elif args.model == "cat":
            from catboost import CatBoostClassifier, Pool
            Xc, Xtc = X.copy(), X_test.copy()
            for c in cats:
                Xc[c] = Xc[c].astype(str)
                Xtc[c] = Xtc[c].astype(str)
            m = CatBoostClassifier(iterations=20000, learning_rate=args.lr, depth=7,
                                   l2_leaf_reg=5, eval_metric="AUC", random_seed=seed,
                                   od_type="Iter", od_wait=400, thread_count=4, verbose=0,
                                   border_count=254)
            m.fit(Pool(Xc.iloc[tr], y[tr], cat_features=cats),
                  eval_set=Pool(Xc.iloc[va], y[va], cat_features=cats), use_best_model=True)
            p_va = m.predict_proba(Xc.iloc[va])[:, 1]
            p_te = m.predict_proba(Pool(Xtc, cat_features=cats))[:, 1]
            it = m.get_best_iteration()
        else:
            import xgboost as xgb
            m = xgb.XGBClassifier(n_estimators=20000, learning_rate=args.lr, max_depth=7,
                                  subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
                                  reg_lambda=5, eval_metric="auc", early_stopping_rounds=300,
                                  enable_categorical=True, tree_method="hist", n_jobs=4,
                                  random_state=seed, max_cat_to_onehot=1)
            m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
            p_va = m.predict_proba(X.iloc[va], iteration_range=(0, m.best_iteration + 1))[:, 1]
            p_te = m.predict_proba(X_test, iteration_range=(0, m.best_iteration + 1))[:, 1]
            it = m.best_iteration
        oof[va] += p_va / len(args.seeds)
        pred += p_te / (N_FOLDS * len(args.seeds))
        print(f"  seed {seed} fold {k}: AUC {roc_auc_score(y[va], p_va):.5f} iters {it}", flush=True)

auc = roc_auc_score(y, oof)
name = f"{args.model}{args.tag}"
print(f"{name} OOF AUC {auc:.5f}")
np.save(PRED_DIR / f"{name}_oof.npy", oof)
np.save(PRED_DIR / f"{name}_test.npy", pred)
if args.model == "lgb":
    (imp / imp.sum()).sort_values(ascending=False).to_csv(PRED_DIR / f"{name}_importance.csv")
with open(PRED_DIR / "scores.txt", "a") as f:
    f.write(f"{name}\t{auc:.5f}\t{vars(args)}\n")
