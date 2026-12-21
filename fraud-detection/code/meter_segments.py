"""Meter-segment features. A segment is a run of consecutive electricity (and
gas) bills on the same counter_number. Meter replacements look like the
strongest fraud signal (v2 importance), so this describes every segment and the
moment of each swap. Writes seg_v2.parquet next to the other v2 features.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))
CONS = [f"consommation_level_{i}" for i in range(1, 5)]


def load():
    cols = ["client_id", "invoice_date", "counter_number", "counter_code", "counter_statue",
            "months_number", "counter_type", "reading_remarque", "old_index", "new_index", *CONS]
    inv = pd.concat([pd.read_csv(DATA_DIR / f, usecols=cols, low_memory=False)
                     for f in ["invoice_train.csv", "invoice_test.csv"]], ignore_index=True)
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"], errors="coerce")
    inv["counter_type"] = inv["counter_type"].astype(str).str.upper().str.strip()
    inv["total"] = inv[CONS].sum(axis=1)
    inv["cpm"] = inv["total"] / inv["months_number"].clip(lower=1)
    inv["zero"] = (inv["total"] == 0).astype(int)
    inv["statue_nz"] = (inv["counter_statue"].astype(str) != "0").astype(int)
    return inv


def seg_feats(inv, prefix, ref_date):
    inv = inv.sort_values(["client_id", "invoice_date"], kind="stable").reset_index(drop=True)
    g = inv.groupby("client_id", sort=False)
    prev = g["counter_number"].shift(1)
    inv["swap"] = (prev.notna() & (prev != inv["counter_number"])).astype(int)
    inv["seg"] = g["swap"].cumsum()
    inv["seg_pos"] = inv.groupby(["client_id", "seg"]).cumcount()
    inv["seg_pos_rev"] = inv.groupby(["client_id", "seg"])["seg"].transform("size") - 1 - inv["seg_pos"]

    s = inv.groupby(["client_id", "seg"]).agg(
        start=("invoice_date", "min"), end=("invoice_date", "max"), n=("cpm", "size"),
        cpm=("cpm", "mean"), cpm_med=("cpm", "median"), zero=("zero", "mean"),
        statue=("statue_nz", "mean"), code=("counter_code", "first"),
        remark=("reading_remarque", "mean"),
    ).reset_index()
    s["dur"] = (s["end"] - s["start"]).dt.days
    head3 = inv[inv["seg_pos"] < 3].groupby(["client_id", "seg"])["cpm"].mean()
    tail3 = inv[inv["seg_pos_rev"] < 3].groupby(["client_id", "seg"])["cpm"].mean()
    s = s.join(head3.rename("head3"), on=["client_id", "seg"]).join(tail3.rename("tail3"), on=["client_id", "seg"])
    s["nseg"] = s.groupby("client_id")["seg"].transform("size")
    s["rank_rev"] = s["nseg"] - 1 - s["seg"]

    out = pd.DataFrame(index=s["client_id"].unique())
    gs = s.groupby("client_id")
    out[f"{prefix}_nseg"] = gs.size()
    out[f"{prefix}_seg_dur_mean"] = gs["dur"].mean()
    out[f"{prefix}_seg_dur_min"] = gs["dur"].min()
    out[f"{prefix}_seg_cpm_max_min"] = gs["cpm"].max() / (gs["cpm"].min() + 1)
    out[f"{prefix}_seg_cpm_std"] = gs["cpm"].std()
    out[f"{prefix}_seg_codes"] = gs["code"].nunique()

    for r, name in [(0, "cur"), (1, "prev"), (2, "prev2")]:
        t = s[s["rank_rev"] == r].set_index("client_id")
        for c in ["cpm", "cpm_med", "n", "dur", "zero", "statue", "code", "head3", "tail3", "remark"]:
            out[f"{prefix}_{name}seg_{c}"] = t[c]
        out[f"{prefix}_{name}seg_start_days"] = (ref_date - t["start"]).dt.days
    first = s[s["seg"] == 0].set_index("client_id")
    out[f"{prefix}_firstseg_cpm"] = first["cpm"]
    out[f"{prefix}_firstseg_dur"] = first["dur"]

    # the most recent swap: consumption just before vs just after
    out[f"{prefix}_swap_jump"] = out[f"{prefix}_curseg_head3"] / (out[f"{prefix}_prevseg_tail3"] + 1)
    out[f"{prefix}_prev_tail_vs_mean"] = out[f"{prefix}_prevseg_tail3"] / (out[f"{prefix}_prevseg_cpm"] + 1)
    out[f"{prefix}_cur_vs_prev_med"] = out[f"{prefix}_curseg_cpm_med"] / (out[f"{prefix}_prevseg_cpm_med"] + 1)
    out[f"{prefix}_cur_vs_first"] = out[f"{prefix}_curseg_cpm"] / (out[f"{prefix}_firstseg_cpm"] + 1)
    out[f"{prefix}_code_changed"] = (out[f"{prefix}_curseg_code"] != out[f"{prefix}_prevseg_code"]).astype(float)
    out.loc[out[f"{prefix}_prevseg_code"].isna(), f"{prefix}_code_changed"] = np.nan

    # consumption in the 12 months before the last swap vs the 12 months before that
    sw = s[s["rank_rev"] == 0].set_index("client_id")["start"]
    inv["swap_date"] = inv["client_id"].map(sw)
    dd = (inv["swap_date"] - inv["invoice_date"]).dt.days
    pre1 = inv[(dd > 0) & (dd <= 365)].groupby("client_id")["cpm"].mean()
    pre2 = inv[(dd > 365) & (dd <= 730)].groupby("client_id")["cpm"].mean()
    post1 = inv[(dd <= 0) & (dd > -365)].groupby("client_id")["cpm"].mean()
    out[f"{prefix}_pre1y_cpm"] = pre1
    out[f"{prefix}_pre1_vs_pre2"] = pre1 / (pre2 + 1)
    out[f"{prefix}_post1_vs_pre1"] = post1 / (pre1 + 1)
    out.loc[out[f"{prefix}_nseg"] == 1, [f"{prefix}_pre1y_cpm", f"{prefix}_pre1_vs_pre2", f"{prefix}_post1_vs_pre1"]] = np.nan
    return out


def main():
    inv = load()
    ref = inv["invoice_date"].max()
    parts = [seg_feats(inv[inv["counter_type"] == t], p, ref) for t, p in [("ELEC", "sE"), ("GAZ", "sG")]]
    out = pd.concat(parts, axis=1)
    out.index.name = "client_id"
    out = out.reset_index()
    out.to_parquet(OUT_DIR / "seg_v2.parquet")
    print("segment features", out.shape)


if __name__ == "__main__":
    main()
