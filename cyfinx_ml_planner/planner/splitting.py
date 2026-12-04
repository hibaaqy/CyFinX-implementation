"""Grouped train/validation/test split by original case.

* All trajectories (main + variants) of one case stay in one partition.
* Cases linked through a shared customer or a shared device (device links
  observed before either case's anchor) are merged into one group so that
  related histories do not cross partitions.
* Stratification uses the offline scenario family (Ground_Truth) ONLY to
  balance partitions; it is never a model feature.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def related_case_groups(raw_dir) -> dict[str, str]:
    cases = pd.read_csv(f"{raw_dir}/Cases.csv", dtype=str)
    cd = pd.read_csv(f"{raw_dir}/Customer_Device.csv", dtype=str)
    cd["First_seen"] = pd.to_datetime(cd["First_seen"])
    cases["anchor"] = pd.to_datetime(cases["Case_created_timestamp"])

    parent = {c: c for c in cases["Case_ID"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    owner = {}
    for _, r in cases.iterrows():
        key = ("cust", r["Customer_ID"])
        if key in owner:
            union(owner[key], r["Case_ID"])
        owner[key] = r["Case_ID"]
        devs = cd[(cd["Customer_ID"] == r["Customer_ID"]) & (cd["First_seen"] <= r["anchor"])]["Device_ID"]
        for d in devs:
            key = ("dev", d)
            if key in owner:
                union(owner[key], r["Case_ID"])
            owner[key] = r["Case_ID"]
    return {c: find(c) for c in parent}


def grouped_split(case_ids, strata, groups, n_splits=7, seed=42):
    """Return dict case_id -> partition using fold 0 = test, fold 1 = val."""
    df = pd.DataFrame({"case_id": case_ids, "stratum": strata, "group": groups})
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df["stratum"], df["group"]))
    part = {c: "train" for c in df["case_id"]}
    for idx in folds[0][1]:
        part[df.loc[idx, "case_id"]] = "test"
    for idx in folds[1][1]:
        part[df.loc[idx, "case_id"]] = "validation"
    return part
