"""Rank-average blend of saved OOF/test predictions. Weights are chosen on OOF
AUC with a coarse grid (kept coarse on purpose, to avoid overfitting the CV).

Usage: FEAT_DIR=... PRED_DIR=... OUT=submission.csv python blend_v2.py lgb_s3 cat xgb
"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

FEAT_DIR = Path(os.environ.get("FEAT_DIR", "features"))
PRED_DIR = Path(os.environ.get("PRED_DIR", "preds"))
names = sys.argv[1:]

y = pd.read_parquet(FEAT_DIR / "train_v2.parquet", columns=["target"])["target"].astype(int).values
ids = pd.read_parquet(FEAT_DIR / "test_v2.parquet", columns=["client_id"])["client_id"]
oof = {n: rankdata(np.load(PRED_DIR / f"{n}_oof.npy")) / len(y) for n in names}
tst = {n: rankdata(np.load(PRED_DIR / f"{n}_test.npy")) / len(ids) for n in names}
for n in names:
    print(f"{n:15s} OOF AUC {roc_auc_score(y, oof[n]):.5f}")

best = (0, None)
grid = np.arange(0, 1.01, 0.1)
for w in itertools.product(grid, repeat=len(names)):
    if abs(sum(w) - 1) > 1e-9:
        continue
    auc = roc_auc_score(y, sum(wi * oof[n] for wi, n in zip(w, names)))
    if auc > best[0]:
        best = (auc, w)
auc, w = best
print("best weights", dict(zip(names, np.round(w, 2))), f"blend OOF AUC {auc:.5f}")

pred = sum(wi * tst[n] for wi, n in zip(w, names))
out = Path(os.environ.get("OUT", f"submission_blend_cv{auc:.4f}.csv"))
pd.DataFrame({"client_id": ids, "target": pred}).to_csv(out, index=False)
print("wrote", out)
