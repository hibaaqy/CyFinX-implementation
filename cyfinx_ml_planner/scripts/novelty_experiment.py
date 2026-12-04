"""Reproduce the (negative) novelty-guard experiment.

For each scenario family F: fit the novelty detector on all train+validation
cases outside F (threshold calibrated on those cases only) and check whether
F's full-evidence states are flagged as novel.  Seen-family false-positive
rate is measured on test cases with a detector fitted on training cases.
Usage:  python scripts/novelty_experiment.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from planner.novelty import NoveltyDetector  # noqa: E402
from planner.outcome_oracle import _state_with, case_blocks, load_cache  # noqa: E402

cache = load_cache(ROOT / "data" / "generated" / "evidence_cache.pkl")
gt = pd.read_csv(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
scen = dict(gt[["Case_ID", "Scenario_ID"]].values)
sp = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
groups = dict(pd.read_csv(ROOT / "data" / "splits" / "split_manifest.csv")[["Case_ID", "group"]].values)
trval = sp["train_case_ids"] + sp["validation_case_ids"]


def full_state(c):
    _, bl = case_blocks(cache[c])
    return _state_with(cache[c], [a for a in bl if not a.endswith("+followup")])


nd = NoveltyDetector().fit(cache, sp["train_case_ids"], groups)
out = {"seen_family_false_positive_rate_test": float(np.mean([nd.is_novel(full_state(c))[0]
                                                               for c in sp["test_case_ids"]])),
       "unseen_family_detection_rate": {}}
for F in sorted(gt.Scenario_ID.unique()):
    d = NoveltyDetector().fit(cache, [c for c in trval if scen[c] != F], groups)
    res = [d.is_novel(full_state(c)) for c in gt.Case_ID if scen[c] == F]
    out["unseen_family_detection_rate"][F] = {"flagged": float(np.mean([r[0] for r in res])),
                                              "median_score": float(np.median([r[1] for r in res])),
                                              "threshold": d.threshold}
out["mean_unseen_detection"] = float(np.mean([v["flagged"] for v in out["unseen_family_detection_rate"].values()]))
(ROOT / "reports" / "outcome").mkdir(parents=True, exist_ok=True)
(ROOT / "reports" / "outcome" / "novelty_experiment.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
