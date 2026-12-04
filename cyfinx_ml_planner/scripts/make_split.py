"""Phase 5: create and save the grouped case split manifest.

Usage:  python scripts/make_split.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from planner.splitting import grouped_split, related_case_groups  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = pd.read_csv(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
    groups = related_case_groups(RAW)
    gt["group"] = gt["Case_ID"].map(groups)
    part = grouped_split(list(gt["Case_ID"]), list(gt["Scenario_ID"]), list(gt["group"]))
    gt["partition"] = gt["Case_ID"].map(part)

    # Integrity: no group crosses partitions.
    crossing = gt.groupby("group")["partition"].nunique()
    assert (crossing == 1).all(), "Related-case group crosses partitions"

    manifest = {
        "method": "StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42); fold0=test, fold1=validation",
        "grouping": "case_id, merged when cases share a customer or a device linked before the case anchor",
        "stratification": "offline scenario family (evaluation-only; not a model feature)",
        "related_case_groups_with_more_than_one_case": int((gt.groupby('group').size() > 1).sum()),
        "counts": gt["partition"].value_counts().to_dict(),
        "fraud_counts": gt.groupby("partition")["is_fraud"].value_counts().unstack().to_dict(),
        "scenario_counts": gt.groupby(["Scenario_ID", "partition"]).size().unstack(fill_value=0).to_dict(),
        "train_case_ids": sorted(gt.loc[gt.partition == "train", "Case_ID"]),
        "validation_case_ids": sorted(gt.loc[gt.partition == "validation", "Case_ID"]),
        "test_case_ids": sorted(gt.loc[gt.partition == "test", "Case_ID"]),
    }
    with (OUT / "split_manifest.json").open("w") as fh:
        json.dump(manifest, fh, indent=2)
    gt[["Case_ID", "group", "partition"]].to_csv(OUT / "split_manifest.csv", index=False)
    print(json.dumps({k: manifest[k] for k in ("counts", "related_case_groups_with_more_than_one_case")}, indent=1))
    print(pd.DataFrame(manifest["scenario_counts"]))


if __name__ == "__main__":
    main()
