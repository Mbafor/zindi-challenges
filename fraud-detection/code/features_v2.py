"""v2 feature builder: v1 aggregates + meter-history, last-bill, yearly and
frequency features. Writes train/test feature tables to parquet.

Usage: DATA_DIR=... OUT_DIR=... python features_v2.py
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONS = [f"consommation_level_{i}" for i in range(1, 5)]


def read(name):
    return pd.read_csv(DATA_DIR / name, low_memory=False)


# ----------------------------------------------------------------------------
# cleaning + per-bill derived columns
# ----------------------------------------------------------------------------
def prep_invoices(inv):
    inv = inv.copy()
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"], errors="coerce")
    inv["counter_type"] = inv["counter_type"].astype(str).str.upper().str.strip()
    inv["counter_statue"] = inv["counter_statue"].astype(str)
    inv["total_cons"] = inv[CONS].sum(axis=1)
    inv["high_cons"] = inv["consommation_level_3"] + inv["consommation_level_4"]
    inv["index_delta"] = inv["new_index"] - inv["old_index"]
    inv["index_vs_cons"] = inv["index_delta"] * inv["counter_coefficient"] - inv["total_cons"]
    inv["index_backwards"] = (inv["index_delta"] < 0).astype(int)
    inv["zero_cons"] = (inv["total_cons"] == 0).astype(int)
    inv["cons_per_month"] = inv["total_cons"] / inv["months_number"].replace(0, np.nan)
    inv["statue_nonzero"] = (inv["counter_statue"] != "0").astype(int)
    inv["level1_capped"] = (inv["consommation_level_2"] > 0).astype(int)

    inv = inv.sort_values(["client_id", "counter_type", "invoice_date"]).reset_index(drop=True)
    g = inv.groupby(["client_id", "counter_number"], sort=False)
    inv["index_jump"] = inv["old_index"] - g["new_index"].shift(1)
    inv["index_jump_abs"] = inv["index_jump"].abs()
    inv["has_index_jump"] = (inv["index_jump_abs"] > 0).astype(int)
    inv["days_since_prev"] = g["invoice_date"].diff().dt.days
    inv["cons_change"] = g["total_cons"].diff()
    inv["cons_pm_ratio_prev"] = inv["cons_per_month"] / (g["cons_per_month"].shift(1) + 1)

    # position of each bill within the client's history of that meter type
    gt = inv.groupby(["client_id", "counter_type"], sort=False)
    inv["bill_rank"] = gt.cumcount()
    inv["bill_rank_rev"] = gt["invoice_date"].transform("size") - 1 - inv["bill_rank"]
    # meter swap: counter_number changes from previous bill of same type
    prev_counter = gt["counter_number"].shift(1)
    inv["meter_swap"] = ((prev_counter.notna()) & (prev_counter != inv["counter_number"])).astype(int)
    inv["meter_seq"] = gt["meter_swap"].cumsum()
    inv["year"] = inv["invoice_date"].dt.year
    return inv


NUM_AGG = {
    **{c: ["sum", "mean", "std", "max", "min"] for c in CONS},
    "total_cons": ["sum", "mean", "std", "max", "min", "median", "skew"],
    "high_cons": ["sum", "mean"],
    "cons_per_month": ["mean", "std", "max", "min", "median"],
    "zero_cons": ["mean", "sum"],
    "level1_capped": ["mean"],
    "index_delta": ["mean", "std", "min", "max"],
    "index_vs_cons": ["mean", "std", "min", "max"],
    "index_backwards": ["sum", "mean"],
    "index_jump_abs": ["mean", "max", "sum"],
    "has_index_jump": ["sum", "mean"],
    "days_since_prev": ["mean", "std", "max", "min"],
    "cons_change": ["mean", "std", "min", "max"],
    "cons_pm_ratio_prev": ["mean", "std", "max", "min"],
    "months_number": ["mean", "max", "sum", "std"],
    "reading_remarque": ["mean", "max", "min", "nunique"],
    "counter_coefficient": ["mean", "max", "nunique"],
    "statue_nonzero": ["sum", "mean"],
    "meter_swap": ["sum"],
    "tarif_type": ["nunique"],
    "counter_number": ["nunique"],
    "counter_code": ["nunique"],
    "counter_statue": ["nunique"],
    "year": ["nunique"],
}


def agg_invoices(inv, prefix, ref_date):
    inv = inv.sort_values(["client_id", "invoice_date"], kind="stable").copy()
    g = inv.groupby("client_id", sort=False)
    inv["bill_rank"] = g.cumcount()
    inv["bill_rank_rev"] = g["invoice_date"].transform("size") - 1 - inv["bill_rank"]
    g = inv.groupby("client_id")
    a = g.agg(NUM_AGG)
    a.columns = [f"{prefix}_{c}_{s}" for c, s in a.columns]
    d = g["invoice_date"].agg(["min", "max", "count"])
    a[f"{prefix}_n_bills"] = d["count"]
    a[f"{prefix}_span_days"] = (d["max"] - d["min"]).dt.days
    a[f"{prefix}_first_year"] = d["min"].dt.year
    a[f"{prefix}_last_year"] = d["max"].dt.year
    a[f"{prefix}_days_since_last_bill"] = (ref_date - d["max"]).dt.days
    a[f"{prefix}_bills_per_year"] = a[f"{prefix}_n_bills"] / (a[f"{prefix}_span_days"] / 365.25 + 1)
    a[f"{prefix}_high_share"] = a[f"{prefix}_high_cons_sum"] / (a[f"{prefix}_total_cons_sum"] + 1)
    a[f"{prefix}_cons_cv"] = a[f"{prefix}_total_cons_std"] / (a[f"{prefix}_total_cons_mean"] + 1)
    a[f"{prefix}_cpm_cv"] = a[f"{prefix}_cons_per_month_std"] / (a[f"{prefix}_cons_per_month_mean"] + 1)
    a[f"{prefix}_dup_dates"] = a[f"{prefix}_n_bills"] - g["invoice_date"].nunique()

    last_yr = inv[inv["invoice_date"] >= g["invoice_date"].transform("max") - pd.Timedelta(days=365)]
    a[f"{prefix}_last_year_cpm"] = last_yr.groupby("client_id")["cons_per_month"].mean()
    a[f"{prefix}_trend_ratio"] = a[f"{prefix}_last_year_cpm"] / (a[f"{prefix}_cons_per_month_mean"] + 1)

    # first / last 3 bills
    first3 = inv[inv["bill_rank"] < 3].groupby("client_id")["cons_per_month"].mean()
    last3 = inv[inv["bill_rank_rev"] < 3].groupby("client_id")["cons_per_month"].mean()
    a[f"{prefix}_first3_cpm"] = first3
    a[f"{prefix}_last3_cpm"] = last3
    a[f"{prefix}_last3_vs_first3"] = last3 / (first3 + 1)

    # the last bill itself
    last = inv[inv["bill_rank_rev"] == 0].set_index("client_id")
    for c in ["total_cons", "cons_per_month", "months_number", "reading_remarque", "statue_nonzero", "tarif_type", "counter_code"]:
        a[f"{prefix}_lastbill_{c}"] = last[c]
    a[f"{prefix}_lastbill_vs_mean"] = a[f"{prefix}_lastbill_cons_per_month"] / (a[f"{prefix}_cons_per_month_mean"] + 1)

    # current meter vs earlier meters (meter replaced after inspection?)
    cur_seq = g["meter_seq"].transform("max")
    cur = inv[inv["meter_seq"] == cur_seq].groupby("client_id")
    old = inv[inv["meter_seq"] < cur_seq].groupby("client_id")
    a[f"{prefix}_curmeter_bills"] = cur.size()
    a[f"{prefix}_curmeter_days"] = (ref_date - cur["invoice_date"].min()).dt.days
    a[f"{prefix}_curmeter_cpm"] = cur["cons_per_month"].mean()
    a[f"{prefix}_oldmeter_cpm"] = old["cons_per_month"].mean()
    a[f"{prefix}_cur_vs_old_cpm"] = a[f"{prefix}_curmeter_cpm"] / (a[f"{prefix}_oldmeter_cpm"] + 1)

    # yearly consumption profile: slope and dispersion of yearly mean cpm
    yr = inv.groupby(["client_id", "year"])["cons_per_month"].mean().reset_index()
    yr["t"] = yr["year"] - yr.groupby("client_id")["year"].transform("mean")
    yr["ty"] = yr["t"] * yr["cons_per_month"]
    yr["tt"] = yr["t"] ** 2
    s = yr.groupby("client_id")[["ty", "tt"]].sum()
    a[f"{prefix}_year_slope"] = s["ty"] / s["tt"].replace(0, np.nan)
    ys = yr.groupby("client_id")["cons_per_month"].agg(["std", "min", "max"])
    a[f"{prefix}_year_cpm_std"] = ys["std"]
    a[f"{prefix}_year_cpm_minmax"] = ys["min"] / (ys["max"] + 1)

    # bills per year
    cnt = inv.groupby(["client_id", "year"]).size().groupby("client_id").agg(["mean", "max", "std"])
    a[f"{prefix}_bills_per_yr_mean"] = cnt["mean"]
    a[f"{prefix}_bills_per_yr_max"] = cnt["max"]
    a[f"{prefix}_bills_per_yr_std"] = cnt["std"]
    return a


def share_pivot(inv, col, prefix, min_count=2000):
    vc = inv[col].astype(str).value_counts()
    keep = vc[vc >= min_count].index
    v = inv[col].astype(str).where(inv[col].astype(str).isin(keep), "other")
    p = pd.crosstab(inv["client_id"], v, normalize="index")
    p.columns = [f"{prefix}_{col}_share_{c}" for c in p.columns]
    return p


def build_invoice_features(inv):
    inv = prep_invoices(inv)
    ref_date = inv["invoice_date"].max()

    # how many distinct clients share the same meter number (data-entry quirk / shared meters)
    cn_clients = inv.groupby("counter_number")["client_id"].nunique()
    inv["counter_shared"] = inv["counter_number"].map(cn_clients)

    parts = [agg_invoices(inv, "all", ref_date)]
    for t, p in [("ELEC", "elec"), ("GAZ", "gaz")]:
        sub = inv[inv["counter_type"] == t]
        parts.append(agg_invoices(sub, p, ref_date))
    elec = inv[inv["counter_type"] == "ELEC"]
    for col in ["counter_statue", "reading_remarque", "tarif_type", "counter_code", "months_number"]:
        parts.append(share_pivot(elec, col, "elec"))
    feats = pd.concat(parts, axis=1)
    feats["has_gaz"] = feats["gaz_n_bills"].notna().astype(int)
    feats["counter_shared_max"] = inv.groupby("client_id")["counter_shared"].max()
    feats["elec_gaz_bill_ratio"] = feats["gaz_n_bills"] / feats["elec_n_bills"]
    feats["elec_gaz_cpm_ratio"] = feats["gaz_cons_per_month_mean"] / (feats["elec_cons_per_month_mean"] + 1)
    return feats


def build_client_features(cl):
    cl = cl.copy()
    cd = pd.to_datetime(cl["creation_date"], format="%d/%m/%Y", errors="coerce")
    cl["creation_year"] = cd.dt.year
    cl["creation_month"] = cd.dt.month
    cl["creation_days"] = (pd.Timestamp("2020-01-01") - cd).dt.days
    cl["client_num"] = cl["client_id"].str.extract(r"(\d+)$")[0].astype(float)
    return cl.drop(columns=["creation_date"])


def main():
    client_train, client_test = read("client_train.csv"), read("client_test.csv")
    inv = pd.concat([read("invoice_train.csv"), read("invoice_test.csv")], ignore_index=True)
    feats = build_invoice_features(inv)
    print("invoice features", feats.shape)

    cl = pd.concat([client_train.assign(is_train=1), client_test.assign(is_train=0)], ignore_index=True)
    cl = build_client_features(cl)
    # frequency encodings over train+test
    for c in ["region", "disrict", "client_catg"]:
        cl[f"{c}_freq"] = cl[c].map(cl[c].value_counts())
    cl["region_catg_freq"] = cl.groupby(["region", "client_catg"])["client_id"].transform("size")
    df = cl.merge(feats, left_on="client_id", right_index=True, how="left")
    df["first_bill_after_creation"] = df["all_first_year"] - df["creation_year"]
    df["client_num"] = df["client_num"]  # kept only for leak checks, dropped in training
    df.columns = [str(c).replace(" ", "_") for c in df.columns]

    df[df.is_train == 1].drop(columns="is_train").reset_index(drop=True).to_parquet(OUT_DIR / "train_v2.parquet")
    df[df.is_train == 0].drop(columns=["is_train", "target"]).reset_index(drop=True).to_parquet(OUT_DIR / "test_v2.parquet")
    print("wrote", OUT_DIR, df.shape)


if __name__ == "__main__":
    main()
