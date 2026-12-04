"""Leave-one-scenario-family-out (LOSO) generalisation test for the v2 planner.

Run AFTER scripts/train_outcome_planner.py (uses the selected family and its
hyper-parameters from models/outcome/model_config.json).

For each scenario family F: the planner, its training labels (oracle judges)
and an evaluator are rebuilt WITHOUT any case of F; F's 15 cases are then
investigated end-to-end.  Two decision-stage views are scored:
  full_system      - evaluator also never saw F (the real novel-pattern risk)
  planner_isolated - evaluator trained on other families + 2/3 of F (3 folds),
                     i.e. the decision stage knows F, the planner does not.

Resumable: results are saved after every family to reports/outcome/loso.json;
re-running skips families already done.  Use --restart to recompute all.
Usage:  python scripts/loso_outcome.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from planner import outcome_training as ot  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402  (kept for parity with training script)
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.ml_planner import MLPlanner  # noqa: E402
from planner.outcome_oracle import EvidenceJudge, load_cache, load_objective  # noqa: E402
from planner.outcomes import GroundTruthOutcomes  # noqa: E402

SEED = 42
OUT = ROOT / "reports" / "outcome"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "models" / "outcome" / "model_config.json").read_text())
    fam, params = cfg["selected_model"], cfg["params"][cfg["selected_model"]]
    tau = load_objective()["judge_confidence_threshold"]
    store = EvidenceStore(ROOT / "data" / "raw")
    cache = load_cache(ROOT / "data" / "generated" / "evidence_cache.pkl")
    gt = GroundTruthOutcomes(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
    gt_df = pd.read_csv(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
    scenario_of = dict(zip(gt_df.Case_ID, gt_df.Scenario_ID))
    split = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
    groups = dict(pd.read_csv(ROOT / "data" / "splits" / "split_manifest.csv")[["Case_ID", "group"]].values)
    trval = split["train_case_ids"] + split["validation_case_ids"]
    trajectories = json.loads((ROOT / "data" / "generated" / "trajectories.json").read_text())["trajectories"]

    path = OUT / "loso.json"
    loso = {} if args.restart or not path.exists() else json.loads(path.read_text())
    if loso.get("_meta", {}).get("model") not in (None, fam):
        loso = {}
    loso["_meta"] = {"model": fam, "params": params, "outcome_source_for_labels": "ground_truth_csv"}

    for scen in sorted(gt_df.Scenario_ID.unique()):
        if scen in loso:
            continue
        t0 = time.time()
        held = [c for c in gt_df.Case_ID if scenario_of[c] == scen]
        tr = [c for c in trval if scenario_of[c] != scen]
        orc = ot.cross_fitted_oracles(cache, tr, gt, groups, n_folds=3, seed=SEED)
        pool = ot.ExamplePool()
        ot.collect_oracle_states(store, cache, orc, pool)
        ot.collect_rule_states([t for t in trajectories if t["case_id"] in orc], orc, pool)
        bundle = ot.train_family(fam, params, pool.items, SEED)
        ev_full = EvidenceJudge(seed=SEED).fit_cases(cache, tr, gt)
        iso_ev = {}
        for fold in (held[i::3] for i in range(3)):
            e_k = EvidenceJudge(seed=SEED).fit_cases(cache, tr + [c for c in held if c not in fold], gt)
            for c in fold:
                iso_ev[c] = e_k
        res = {}
        for label, make in (("model", lambda p=MLPlanner(bundle): ot.planner_chooser(p)),
                            ("rule_policy_v1", lambda: ot.rule_chooser())):
            full_rows, iso_rows = [], []
            for c in held:
                r = ot.run_rollout(store, ot.initial_state(cache, c), make())
                full_rows.append(ot.judge_outcome(r, ev_full, gt(c), tau))
                iso_rows.append(ot.judge_outcome(r, iso_ev[c], gt(c), tau))
            res[label] = ot.summarize_outcomes(full_rows)
            res[label + "_planner_isolated"] = ot.summarize_outcomes(iso_rows)
        loso[scen] = {**res, "train_cases": len(tr), "seconds": round(time.time() - t0, 1)}
        path.write_text(json.dumps(loso, indent=2))
        m, mi, ri = res["model"], res["model_planner_isolated"], res["rule_policy_v1_planner_isolated"]
        print(f"{scen:40s} full: model {m['correct_resolution_rate']:.2f}/{m['wrong_conclusion_rate']:.2f} | "
              f"isolated: model {mi['correct_resolution_rate']:.2f}/{mi['wrong_conclusion_rate']:.2f} "
              f"q={mi['mean_evidence_queries']:.1f}  rule {ri['correct_resolution_rate']:.2f}/"
              f"{ri['wrong_conclusion_rate']:.2f} q={ri['mean_evidence_queries']:.1f}  ({time.time()-t0:.0f}s)",
              flush=True)

    fams = {k: v for k, v in loso.items() if not k.startswith("_")}
    md = []
    for suffix, title in (("_planner_isolated", "decision stage knows the family, planner never saw it"),
                          ("", "decision stage ALSO never saw the family (novel-pattern risk)")):
        md += ["", f"## Leave-one-scenario-family-out ({fam}) - {title}", "",
               "| Held-out family | Model correct | Model wrong | Model queries | Rule correct | Rule wrong | Rule queries |",
               "|---|---|---|---|---|---|---|"]
        for s, v in fams.items():
            m, r = v["model" + suffix], v["rule_policy_v1" + suffix]
            md.append(f"| {s} | {m['correct_resolution_rate']:.2f} | {m['wrong_conclusion_rate']:.2f} | "
                      f"{m['mean_evidence_queries']:.1f} | {r['correct_resolution_rate']:.2f} | "
                      f"{r['wrong_conclusion_rate']:.2f} | {r['mean_evidence_queries']:.1f} |")
        mean = lambda key, met: float(np.mean([v[key][met] for v in fams.values()]))  # noqa: E731
        md.append(f"| **mean** | **{mean('model' + suffix, 'correct_resolution_rate'):.2f}** | "
                  f"**{mean('model' + suffix, 'wrong_conclusion_rate'):.2f}** | "
                  f"**{mean('model' + suffix, 'mean_evidence_queries'):.1f}** | "
                  f"**{mean('rule_policy_v1' + suffix, 'correct_resolution_rate'):.2f}** | "
                  f"**{mean('rule_policy_v1' + suffix, 'wrong_conclusion_rate'):.2f}** | "
                  f"**{mean('rule_policy_v1' + suffix, 'mean_evidence_queries'):.1f}** |")
    (OUT / "loso.md").write_text("\n".join(md), encoding="utf-8")
    rep_path = OUT / "evaluation_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        rep["loso"] = fams
        rep_path.write_text(json.dumps(rep, indent=2, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
