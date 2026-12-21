"""Meter-level features. Segments in meter_segments.py split bills whenever the
counter_number changes in date order, so a client with two meters billed in
parallel looks like many "swaps". Here each physical meter (client, type,
counter_number) gets its own lifetime, and replacements are meters that start
after the previous one stopped. Writes meter_v2.parquet.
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
            "months_number", "counter_type", "reading_remarque", "tarif_type", *CONS]
    inv = pd.concat([pd.read_csv(DATA_DIR / f, usecols=cols, low_memory=False)
                     for f in ["invoice_train.csv", "invoice_test.csv"]], ignore_index=True)
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"], errors="coerce")
    inv["counter_type"] = inv["counter_type"].astype(str).str.upper().str.strip()
    inv["cpm"] = inv[CONS].sum(axis=1) / inv["months_number"].clip(lower=1)
    inv["statue_nz"] = (inv["counter_statue"].astype(str) != "0").astype(int)
    return inv.sort_values(["client_id", "invoice_date"], kind="stable").reset_index(drop=True)


def meter_feats(inv, p, ref):
    key = ["client_id", "counter_number"]
    inv = inv.copy()
    inv["mpos"] = inv.groupby(key).cumcount()
    inv["mpos_rev"] = inv.groupby(key)["mpos"].transform("max") - inv["mpos"]
    m = inv.groupby(key).agg(start=("invoice_date", "min"), end=("invoice_date", "max"),
                             n=("cpm", "size"), cpm=("cpm", "mean"), cpm_med=("cpm", "median"),
                             code=("counter_code", "first"), statue=("statue_nz", "mean"),
                             tarif=("tarif_type", "first"), remark=("reading_remarque", "mean"))
    m = m.join(inv[inv["mpos"] < 3].groupby(key)["cpm"].mean().rename("head3"))
    m = m.join(inv[inv["mpos_rev"] < 3].groupby(key)["cpm"].mean().rename("tail3"))
    m = m.join(inv[inv["mpos_rev"] < 6].groupby(key)["cpm"].mean().rename("tail6"))
    m = m.reset_index().sort_values(["client_id", "start", "end"])
    m["life"] = (m["end"] - m["start"]).dt.days
    g = m.groupby("client_id", sort=False)
    m["order"] = g.cumcount()
    m["n_m"] = g["order"].transform("size")
    m["prev_end_max"] = g["end"].shift(1)
    # running max of earlier meters' end dates
    m["prev_end_max"] = m.groupby("client_id", sort=False)["prev_end_max"].cummax()
    m["gap"] = (m["start"] - m["prev_end_max"]).dt.days
    m["is_repl"] = ((m["gap"] >= -30) & m["prev_end_max"].notna()).astype(int)
    m["overlap"] = ((m["gap"] < -30) & m["prev_end_max"].notna()).astype(int)

    out = pd.DataFrame(index=m["client_id"].unique())
    gm = m.groupby("client_id")
    out[f"{p}_n_meters"] = gm.size()
    out[f"{p}_n_repl"] = gm["is_repl"].sum()
    out[f"{p}_n_overlap"] = gm["overlap"].sum()
    out[f"{p}_meter_life_mean"] = gm["life"].mean()
    out[f"{p}_meter_life_min"] = gm["life"].min()
    out[f"{p}_meter_codes"] = gm["code"].nunique()
    out[f"{p}_meter_cpm_std"] = gm["cpm"].std()

    last = m[m["order"] == m["n_m"] - 1].set_index("client_id")
    prev = m[m["order"] == m["n_m"] - 2].set_index("client_id")
    first = m[m["order"] == 0].set_index("client_id")
    for name, t in [("newest", last), ("prevm", prev)]:
        for c in ["cpm", "cpm_med", "n", "life", "code", "statue", "tarif", "remark", "head3", "tail3", "tail6"]:
            out[f"{p}_{name}_{c}"] = t[c]
        out[f"{p}_{name}_start_days"] = (ref - t["start"]).dt.days
        out[f"{p}_{name}_end_days"] = (ref - t["end"]).dt.days
    out[f"{p}_newest_gap"] = last["gap"]
    out[f"{p}_newest_is_repl"] = last["is_repl"].astype(float)
    out[f"{p}_new_vs_prev_cpm"] = last["cpm_med"] / (prev["cpm_med"] + 1)
    out[f"{p}_new_head_vs_prev_tail"] = last["head3"] / (prev["tail3"] + 1)
    out[f"{p}_prev_tail_vs_prev_mean"] = prev["tail6"] / (prev["cpm_med"] + 1)
    out[f"{p}_new_vs_first_cpm"] = last["cpm_med"] / (first["cpm_med"] + 1)
    out[f"{p}_first_life"] = first["life"]
    out[f"{p}_first_cpm"] = first["cpm_med"]
    lc, pc = last["code"].reindex(out.index), prev["code"].reindex(out.index)
    out[f"{p}_code_change"] = (lc != pc).astype(float).where(pc.notna())

    # the first replacement in history: when, and consumption around it
    rep = m[m["is_repl"] == 1].groupby("client_id")["start"].min()
    out[f"{p}_first_repl_days"] = (ref - rep).dt.days
    inv["rep_date"] = inv["client_id"].map(rep)
    dd = (inv["rep_date"] - inv["invoice_date"]).dt.days
    pre = inv[(dd > 0) & (dd <= 730)].groupby("client_id")["cpm"].median()
    early = inv[dd > 730].groupby("client_id")["cpm"].median()
    post = inv[(dd <= 0) & (dd > -730)].groupby("client_id")["cpm"].median()
    out[f"{p}_rep_pre_vs_early"] = pre / (early + 1)
    out[f"{p}_rep_post_vs_pre"] = post / (pre + 1)
    out[f"{p}_rep_post_vs_early"] = post / (early + 1)
    return out


def main():
    inv = load()
    ref = inv["invoice_date"].max()
    parts = [meter_feats(inv[inv["counter_type"] == t], p, ref) for t, p in [("ELEC", "mE"), ("GAZ", "mG")]]
    out = pd.concat(parts, axis=1)
    out.index.name = "client_id"
    out.reset_index().to_parquet(OUT_DIR / "meter_v2.parquet")
    print("meter features", out.shape)


if __name__ == "__main__":
    main()
