"""v4 extras, from published STEG solutions (via the research thread):
numeric counter_number/counter_code stats, raw index levels, range and
max/mean for core columns, skew/nunique, months-normalised index delta,
invoice-month/weekday stats, creation-date parts, region group, and
remarque/statue recency. Writes extra_v2.parquet.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))
CONS = [f"consommation_level_{i}" for i in range(1, 5)]


def main():
    inv = pd.concat([pd.read_csv(DATA_DIR / f, low_memory=False)
                     for f in ["invoice_train.csv", "invoice_test.csv"]], ignore_index=True)
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"], errors="coerce")
    inv["counter_type"] = inv["counter_type"].astype(str).str.upper().str.strip()
    inv["counter_statue"] = pd.to_numeric(inv["counter_statue"], errors="coerce")
    inv["total"] = inv[CONS].sum(axis=1)
    inv["delta_norm"] = (inv["new_index"] - inv["old_index"]) / inv["months_number"].clip(lower=36)
    inv["inv_month"] = inv["invoice_date"].dt.month
    inv["inv_wday"] = inv["invoice_date"].dt.dayofweek
    inv["weekend"] = (inv["inv_wday"] >= 5).astype(int)
    inv["bad_remark"] = (inv["reading_remarque"] != 6).astype(int)  # 6 is the dominant 'normal' code
    inv["statue_nz"] = (inv["counter_statue"].fillna(-1) != 0).astype(int)
    ref = inv["invoice_date"].max()
    inv = inv.sort_values(["client_id", "invoice_date"], kind="stable")

    parts = []
    for t, p in [("ELEC", "xE"), ("GAZ", "xG"), (None, "xA")]:
        d = inv if t is None else inv[inv["counter_type"] == t]
        g = d.groupby("client_id")
        a = g.agg(
            cn_mean=("counter_number", "mean"), cn_min=("counter_number", "min"),
            cn_max=("counter_number", "max"), cn_std=("counter_number", "std"),
            cc_mean=("counter_code", "mean"), cc_min=("counter_code", "min"), cc_max=("counter_code", "max"),
            old_mean=("old_index", "mean"), old_min=("old_index", "min"), old_max=("old_index", "max"),
            old_std=("old_index", "std"), new_mean=("new_index", "mean"), new_max=("new_index", "max"),
            new_std=("new_index", "std"), dn_mean=("delta_norm", "mean"), dn_max=("delta_norm", "max"),
            dn_std=("delta_norm", "std"), tot_skew=("total", "skew"), l1_skew=("consommation_level_1", "skew"),
            tot_nuniq=("total", "nunique"), l1_nuniq=("consommation_level_1", "nunique"),
            old_nuniq=("old_index", "nunique"), mon_nuniq=("months_number", "nunique"),
            tarif_nuniq=("tarif_type", "nunique"), stat_mean=("counter_statue", "mean"),
            stat_max=("counter_statue", "max"), coef_max=("counter_coefficient", "max"),
            month_mean=("inv_month", "mean"), month_std=("inv_month", "std"), month_nuniq=("inv_month", "nunique"),
            wday_mean=("inv_wday", "mean"), weekend=("weekend", "mean"), bad_remark=("bad_remark", "mean"),
        )
        for c in ["total", *CONS, "months_number", "reading_remarque"]:
            mx, mn, me = g[c].max(), g[c].min(), g[c].mean()
            a[f"{c}_range"] = mx - mn
            a[f"{c}_max_over_mean"] = mx / (me + 1)
        a["old_range"] = a["old_max"] - a["old_min"]
        last = d.groupby("client_id").tail(1).set_index("client_id")
        a["last_new_index"] = last["new_index"]
        a["last_counter_number"] = last["counter_number"]
        bad = d[d["bad_remark"] == 1].groupby("client_id")["invoice_date"].max()
        a["days_since_bad_remark"] = (ref - bad).dt.days
        nz = d[d["statue_nz"] == 1].groupby("client_id")["invoice_date"].max()
        a["days_since_statue_nz"] = (ref - nz).dt.days
        lastd = g["invoice_date"].transform("max")
        recent = d["invoice_date"] >= lastd - pd.Timedelta(days=365)
        r = d[recent].groupby("client_id")["statue_nz"].mean()
        e = d[~recent].groupby("client_id")["statue_nz"].mean()
        a["statue_recent_vs_early"] = r - e
        rb = d[recent].groupby("client_id")["bad_remark"].mean()
        eb = d[~recent].groupby("client_id")["bad_remark"].mean()
        a["remark_recent_vs_early"] = rb - eb
        a.columns = [f"{p}_{c}" for c in a.columns]
        parts.append(a)
    out = pd.concat(parts, axis=1)

    cl = pd.concat([pd.read_csv(DATA_DIR / f) for f in ["client_train.csv", "client_test.csv"]], ignore_index=True)
    cd = pd.to_datetime(cl["creation_date"], format="%d/%m/%Y", errors="coerce")
    c = pd.DataFrame({"client_id": cl["client_id"], "cr_wday": cd.dt.dayofweek, "cr_doy": cd.dt.dayofyear,
                      "cr_quarter": cd.dt.quarter,
                      "region_group": np.select([cl["region"] < 100, cl["region"] < 300], [0, 1], 2)}).set_index("client_id")
    out = out.join(c, how="outer")
    out.index.name = "client_id"
    out.reset_index().to_parquet(OUT_DIR / "extra_v2.parquet")
    print("extra features", out.shape)


if __name__ == "__main__":
    main()
