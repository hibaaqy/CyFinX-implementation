"""Train and evaluate the OUTCOME-DRIVEN (hybrid) ML Investigation Planner.

Usage:
    python scripts/train_outcome_planner.py                     # ground-truth outcomes (offline)
    python scripts/train_outcome_planner.py --outcome-source concluded_cases \
        --concluded-cases data/concluded_cases/concluded_cases.jsonl
    python scripts/loso_outcome.py                              # LOSO test (separate, resumable)

Protocol
  * Labels for TRAINING cases come from the outcome oracle with a judge that
    never saw that case (5-fold cross-fitting).  Outcomes are never features.
  * State coverage: oracle rollouts (with no / transient / persistent tool
    failure), relabelled rule-policy states, and DAgger rollouts of the
    learned planners (2 iterations).
  * Hyper-parameters: oracle-label agreement on VALIDATION.
    Model selection: closed-loop VALIDATION investigations - lowest wrong-
    conclusion rate, then highest correct-resolution rate, then fewest
    evidence queries, then simplicity.
  * Final refit on train+validation; TEST cases evaluated once.
  * Leave-one-scenario-family-out (LOSO) generalisation test.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from planner import ml_pipeline as mp  # noqa: E402
from planner import outcome_training as ot  # noqa: E402
from planner.compliance import load_config as load_compliance, policy_mask  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.feature_extractor import extract_features  # noqa: E402
from planner.ml_planner import MLPlanner, load_bundle  # noqa: E402
from planner.outcome_oracle import (CaseOracle, EvidenceJudge, IndependentEvaluator,  # noqa: E402
                                    build_evidence_cache, load_cache, load_objective, save_cache)
from planner.outcomes import ConcludedCaseOutcomes, GroundTruthOutcomes  # noqa: E402

SEED = 42
GEN = ROOT / "data" / "generated"
OUT_MODELS = ROOT / "models" / "outcome"
OUT_REP = ROOT / "reports" / "outcome"
SIMPLICITY = {"logistic_regression": 0, "random_forest": 1, "lightgbm": 2, "xgboost": 3}
GRIDS = {
    "logistic_regression": [{"C": 1.0}, {"C": 10.0}],
    "random_forest": [{"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
                      {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3}],
    "xgboost": [{"n_estimators": 300, "max_depth": 4, "learning_rate": 0.1},
                {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05}],
    "lightgbm": [{"n_estimators": 300, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 5},
                 {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 10}],
}


def jdump(o, p):
    Path(p).write_text(json.dumps(o, indent=2, default=str), encoding="utf-8")


def agreement(bundle, examples):
    m, _ = mp.evaluate(lambda f: mp.predict_full_proba(bundle, f), examples, mask_fn=policy_mask)
    return {k: m[k] for k in ("top1_accuracy", "acceptable_action_accuracy", "top3_accuracy", "macro_f1",
                              "raw_invalid_recommendation_rate", "raw_redundant_recommendation_rate")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome-source", choices=["ground_truth", "concluded_cases"], default="ground_truth")
    ap.add_argument("--concluded-cases", default=str(ROOT / "data" / "concluded_cases" / "concluded_cases.jsonl"))
    ap.add_argument("--dagger-iters", type=int, default=2)
    ap.add_argument("--with-loso", action="store_true",
                    help="also run LOSO inline (slow); normally run scripts/loso_outcome.py separately")
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    OUT_REP.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    objective = load_objective()
    tau = objective["judge_confidence_threshold"]
    store = EvidenceStore(ROOT / "data" / "raw")
    intake = IntakeIndex(ROOT / "data" / "raw")
    cache_path = GEN / "evidence_cache.pkl"
    if cache_path.exists():
        cache = load_cache(cache_path)
    else:
        cache = build_evidence_cache(store, intake, intake.case_ids())
        save_cache(cache, cache_path)

    if args.outcome_source == "ground_truth":
        outcomes = GroundTruthOutcomes(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
    else:
        outcomes = ConcludedCaseOutcomes(args.concluded_cases)
    gt_eval = GroundTruthOutcomes(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")  # offline metrics only
    gt_df = pd.read_csv(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
    scenario_of = dict(zip(gt_df.Case_ID, gt_df.Scenario_ID))

    split = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
    groups = dict(pd.read_csv(ROOT / "data" / "splits" / "split_manifest.csv")[["Case_ID", "group"]].values)
    train_ids, val_ids, test_ids = split["train_case_ids"], split["validation_case_ids"], split["test_case_ids"]
    trajectories = json.loads((GEN / "trajectories.json").read_text())["trajectories"]
    print(f"Outcome source: {outcomes.name}; train cases with outcomes: "
          f"{sum(outcomes(c) is not None for c in train_ids)}")

    # ---------------------------------------------------------- labels (train, cross-fitted)
    t0 = time.time()
    oracles_tr = ot.cross_fitted_oracles(cache, train_ids, outcomes, groups, n_folds=5, seed=SEED)
    judge_tr = EvidenceJudge(seed=SEED).fit_cases(cache, train_ids, outcomes)
    oracles_va = ot.oracles_with_judge(cache, val_ids, judge_tr, outcomes)
    pool = ot.ExamplePool()
    paths_tr = ot.collect_oracle_states(store, cache, oracles_tr, pool)
    ot.collect_rule_states([t for t in trajectories if t["case_id"] in oracles_tr], oracles_tr, pool)
    pool_va = ot.ExamplePool()
    paths_va = ot.collect_oracle_states(store, cache, oracles_va, pool_va)
    ot.collect_rule_states([t for t in trajectories if t["case_id"] in oracles_va], oracles_va, pool_va)
    print(f"Initial pool: train {len(pool.items)} states, val {len(pool_va.items)} states ({time.time()-t0:.0f}s)")

    # ---------------------------------------------------------- grid search (val oracle agreement)
    best = {}
    tuning = []
    for name in mp.MODEL_NAMES:
        for params in GRIDS[name]:
            b = ot.train_family(name, params, pool.items, SEED)
            ag = agreement(b, pool_va.items)
            tuning.append({"model": name, "params": json.dumps(params), **ag})
            key = (ag["acceptable_action_accuracy"], ag["top1_accuracy"])
            if name not in best or key > best[name]["key"]:
                best[name] = {"key": key, "params": params}
    pd.DataFrame(tuning).to_csv(OUT_REP / "tuning_validation_oracle_agreement.csv", index=False)

    # ---------------------------------------------------------- DAgger
    dagger_log = []
    for it in range(args.dagger_iters):
        added = 0
        for name in mp.MODEL_NAMES:
            b = ot.train_family(name, best[name]["params"], pool.items, SEED)
            added += ot.collect_dagger_states(store, cache, oracles_tr, MLPlanner(b), pool, paths_tr)
        dagger_log.append({"iteration": it + 1, "new_states": added, "pool_size": len(pool.items)})
        print(f"DAgger iter {it+1}: +{added} states -> {len(pool.items)}")

    # ---------------------------------------------------------- closed-loop validation selection
    plans_va = {c: ot.failure_plans(paths_va[c]) for c in val_ids if c in paths_va}
    val_bundles, val_closed, val_agree = {}, {}, {}
    for name in mp.MODEL_NAMES:
        b = ot.train_family(name, best[name]["params"], pool.items, SEED)
        val_bundles[name] = b
        val_agree[name] = agreement(b, pool_va.items)
        planner = MLPlanner(b)
        s, _ = ot.evaluate_chooser(store, cache, list(plans_va), lambda c, p=planner: ot.planner_chooser(p),
                                   plans_va, judge_tr, gt_eval, tau)
        val_closed[name] = s
        print(f"  val {name:20s} correct={s['all']['correct_resolution_rate']:.3f} "
              f"wrong={s['all']['wrong_conclusion_rate']:.3f} steps={s['all']['mean_evidence_queries']:.2f}")
    rule_val, _ = ot.evaluate_chooser(store, cache, list(plans_va), lambda c: ot.rule_chooser(), plans_va,
                                      judge_tr, gt_eval, tau)
    ranking = sorted(mp.MODEL_NAMES, key=lambda n: (val_closed[n]["all"]["wrong_conclusion_rate"],
                                                    -val_closed[n]["all"]["correct_resolution_rate"],
                                                    round(val_closed[n]["all"]["mean_evidence_queries"], 1),
                                                    SIMPLICITY[n]))
    selected = ranking[0]
    print("Selected:", selected)

    # ---------------------------------------------------------- final refit (train + val)
    final_items = pool.items + pool_va.items
    final = {}
    for name in mp.MODEL_NAMES:
        b = ot.train_family(name, best[name]["params"], final_items, SEED)
        b.update({"model_version": f"{name}_outcome_v1", "planner_family": "outcome_driven_hybrid",
                  "label_source": f"outcome oracle ({outcomes.name}) + compliance floor; provisional, not analyst approved",
                  "selected_as_final": name == selected, "objective": objective,
                  "compliance_version": load_compliance()["version"]})
        final[name] = b
        joblib.dump(b, OUT_MODELS / f"{name}.joblib")
    joblib.dump(final[selected], OUT_MODELS / "final_model.joblib")

    # ---------------------------------------------------------- TEST (once)
    trval = train_ids + val_ids
    evaluator = EvidenceJudge(seed=SEED).fit_cases(cache, trval, gt_eval)
    independent = IndependentEvaluator(seed=SEED).fit_cases(cache, trval, gt_eval)
    joblib.dump({"judge": evaluator, "independent": independent, "note": "OFFLINE EVALUATION ONLY - never used at runtime"},
                OUT_MODELS / "offline_evaluators.joblib")
    oracles_te = ot.oracles_with_judge(cache, test_ids, evaluator, gt_eval)   # privileged upper bound
    paths_te = {}
    pool_te = ot.ExamplePool()
    paths_te = ot.collect_oracle_states(store, cache, oracles_te, pool_te)
    plans_te = {c: ot.failure_plans(paths_te[c]) for c in test_ids}

    v1 = load_bundle(ROOT / "models" / "final_model.joblib")
    mp.attach_fast_encoder(v1)
    choosers = {name: (lambda c, p=MLPlanner(b): ot.planner_chooser(p)) for name, b in final.items()}
    choosers["baseline: rule_policy_v1"] = lambda c: ot.rule_chooser()
    choosers["baseline: imitation_v1 (LR on rule labels)"] = lambda c, p=MLPlanner(v1): ot.planner_chooser(p)
    choosers["baseline: investigate_everything"] = lambda c: ot.all_evidence_chooser()
    choosers["upper bound: privileged oracle (not deployable)"] = lambda c: ot.oracle_chooser(oracles_te[c])
    test_closed, test_rows, test_indep = {}, {}, {}
    for name, mk in choosers.items():
        s, rows = ot.evaluate_chooser(store, cache, test_ids, mk, plans_te, evaluator, gt_eval, tau, scenario_of,
                                      independent=independent)
        test_closed[name], test_rows[name] = s, rows
        test_indep[name] = ot.summarize_outcomes([r["independent"] for r in rows])
        print(f"  test {name:48s} correct={s['all']['correct_resolution_rate']:.3f} "
              f"wrong={s['all']['wrong_conclusion_rate']:.3f} steps={s['all']['mean_evidence_queries']:.2f}")
    test_agree = {name: agreement(b, pool_te.items) for name, b in final.items()}

    # ---------------------------------------------------------- latency breakdown
    import time as _t
    lat = {}
    states = [e["state"] for e in pool_te.items[:200]]
    for name, b in final.items():
        planner = MLPlanner(b)
        fe, enc, tot = [], [], []
        for st in states:
            t1 = _t.perf_counter(); f = extract_features(st); t2 = _t.perf_counter()
            mp.predict_full_proba(b, [f]); t3 = _t.perf_counter()
            planner.recommend(st); t4 = _t.perf_counter()
            fe.append((t2 - t1) * 1e3); enc.append((t3 - t2) * 1e3); tot.append((t4 - t3) * 1e3)
        lat[name] = {"feature_extraction_ms": round(float(np.mean(fe)), 3),
                     "encode_and_model_ms": round(float(np.mean(enc)), 3),
                     "full_recommend_ms_mean": round(float(np.mean(tot)), 3),
                     "full_recommend_ms_p95": round(float(np.percentile(tot, 95)), 3)}

    # ---------------------------------------------------------- LOSO
    loso = {}
    if args.with_loso:
        fam = selected
        for scen in sorted(gt_df.Scenario_ID.unique()):
            held = [c for c in gt_df.Case_ID if scenario_of[c] == scen]
            tr = [c for c in trval if scenario_of[c] != scen]
            orc = ot.cross_fitted_oracles(cache, tr, outcomes, groups, n_folds=3, seed=SEED)
            lp = ot.ExamplePool()
            ot.collect_oracle_states(store, cache, orc, lp)
            ot.collect_rule_states([t for t in trajectories if t["case_id"] in orc], orc, lp)
            b = ot.train_family(fam, best[fam]["params"], lp.items, SEED)
            ev = EvidenceJudge(seed=SEED).fit_cases(cache, tr, gt_eval)
            plans = {c: [("no_failure", {})] for c in held}
            # Roll out once; score with two decision stages:
            #  (a) full_system: evaluator also never saw family F (real novel-pattern risk)
            #  (b) planner_isolated: evaluator trained on other families + 2/3 of F
            #      (decision stage knows F; planner does not) -> isolates the planner.
            folds = [held[i::3] for i in range(3)]
            iso_ev = {}
            for k, fold in enumerate(folds):
                e_k = EvidenceJudge(seed=SEED).fit_cases(cache, tr + [c for c in held if c not in fold], gt_eval)
                for c in fold:
                    iso_ev[c] = e_k
            res = {}
            for label_, mk in (("model", lambda c, p=MLPlanner(b): ot.planner_chooser(p)),
                               ("rule_policy_v1", lambda c: ot.rule_chooser())):
                full_rows, iso_rows = [], []
                for c in held:
                    r = ot.run_rollout(store, ot.initial_state(cache, c), mk(c))
                    full_rows.append(ot.judge_outcome(r, ev, gt_eval(c), tau))
                    iso_rows.append(ot.judge_outcome(r, iso_ev[c], gt_eval(c), tau))
                res[label_] = ot.summarize_outcomes(full_rows)
                res[label_ + "_planner_isolated"] = ot.summarize_outcomes(iso_rows)
            loso[scen] = {**res, "train_cases": len(tr)}
            m, r_, mi, ri = res["model"], res["rule_policy_v1"], res["model_planner_isolated"], res["rule_policy_v1_planner_isolated"]
            print(f"  LOSO {scen:40s} full: model {m['correct_resolution_rate']:.2f}/{m['wrong_conclusion_rate']:.2f} "
                  f"rule {r_['correct_resolution_rate']:.2f}/{r_['wrong_conclusion_rate']:.2f} | isolated: model "
                  f"{mi['correct_resolution_rate']:.2f}/{mi['wrong_conclusion_rate']:.2f} q={mi['mean_evidence_queries']:.1f} "
                  f"rule {ri['correct_resolution_rate']:.2f}/{ri['wrong_conclusion_rate']:.2f} q={ri['mean_evidence_queries']:.1f}", flush=True)

    # ---------------------------------------------------------- reports
    label_counts = pd.Series([e["action"] for e in final_items]).value_counts().to_dict()
    report = {
        "planner_family": "outcome_driven_hybrid",
        "outcome_source_for_training_labels": outcomes.name,
        "evaluation_note": ("Closed-loop metrics: the planner drives each held-out investigation against real "
                            "records; the conclusion at RECOMMEND_REPORT_GENERATION is produced by an offline "
                            "evidence-only judge (stand-in for the FAA decision stage) trained on train+val cases "
                            "and compared with ground truth. Cross-checked with an independent gradient-boosting "
                            "evaluator. Labels are provisional (not analyst approved)."),
        "objective": objective,
        "compliance": load_compliance(),
        "data": {"train_states": len(pool.items), "val_states": len(pool_va.items),
                 "final_training_states": len(final_items), "test_oracle_states": len(pool_te.items),
                 "label_distribution_final": label_counts,
                 "label_source_mix": pd.Series([e["variant"].split(":")[0] for e in final_items]).value_counts().to_dict()},
        "dagger": dagger_log,
        "best_params": {n: v["params"] for n, v in best.items()},
        "validation_closed_loop": {n: v["all"] for n, v in val_closed.items()},
        "validation_closed_loop_rule_policy": rule_val["all"],
        "validation_oracle_agreement": val_agree,
        "selection": {"rule": "lowest validation wrong-conclusion rate, then highest correct-resolution rate, "
                              "then fewest evidence queries (0.1 resolution), then simplicity",
                      "ranking": ranking, "selected": selected},
        "test_closed_loop": test_closed,
        "test_closed_loop_independent_evaluator": test_indep,
        "test_oracle_label_agreement": test_agree,
        "latency": lat,
        "loso": loso,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    jdump(report, OUT_REP / "evaluation_report.json")
    jdump(test_rows, OUT_REP / "test_investigations.json")
    jdump({"selected_model": selected, "params": report["best_params"], "objective": objective,
           "compliance_version": load_compliance()["version"], "outcome_source": outcomes.name, "seed": SEED},
          OUT_MODELS / "model_config.json")

    def row(name, s):
        a = s["all"]
        return (f"| {name} | {a['correct_resolution_rate']:.3f} | {a['wrong_conclusion_rate']:.3f} | "
                f"{a['report_correct_rate']:.3f} | {a['mandatory_escalation_rate']:.3f} | "
                f"{a['discretionary_escalation_rate']:.3f} | {a['mean_evidence_queries']:.2f} | "
                f"{a['compliance_violations']} |")
    hdr = ["| Planner | Correct resolution | Wrong conclusion | Correct report | Mandatory escalation | "
           "Discretionary escalation | Mean evidence queries | Compliance violations |",
           "|---|---|---|---|---|---|---|---|"]
    md = ["# Outcome-driven (hybrid) ML Planner - results", "",
          f"Training-label outcome source: **{outcomes.name}** (offline only). Labels are provisional.", "",
          "## Held-out TEST investigations (30 cases x {no failure, transient failure, persistent failure})", ""]
    md += hdr + [row(n, s) for n, s in test_closed.items()]
    md += ["", "### No-failure investigations only", ""] + hdr + [
        row(n, {"all": s["no_failure"]}) for n, s in test_closed.items()]
    md += ["", "### Cross-check with independent evaluator (gradient boosting)", "",
           "| Planner | Correct resolution | Wrong conclusion | Mean evidence queries |", "|---|---|---|---|"]
    md += [f"| {n} | {s['correct_resolution_rate']:.3f} | {s['wrong_conclusion_rate']:.3f} | "
           f"{s['mean_evidence_queries']:.2f} |" for n, s in test_indep.items()]
    md += ["", "## Validation (model selection)", ""] + hdr + [row(n, {"all": s}) for n, s in
                                                              report["validation_closed_loop"].items()]
    md += [row("rule_policy_v1", {"all": rule_val["all"]}), "", f"**Selected:** `{selected}`", "",
           "## Latency (single recommendation, fast encoder)", "",
           "| Model | Feature extraction ms | Encode+model ms | Full recommend ms (mean / p95) |", "|---|---|---|---|"]
    md += [f"| {n} | {v['feature_extraction_ms']} | {v['encode_and_model_ms']} | "
           f"{v['full_recommend_ms_mean']} / {v['full_recommend_ms_p95']} |" for n, v in lat.items()]
    md += ["", "## Agreement with oracle labels on test states (secondary metric)", "",
           "| Model | Top-1 | Acceptable | Top-3 | Macro-F1 |", "|---|---|---|---|---|"]
    md += [f"| {n} | {v['top1_accuracy']:.3f} | {v['acceptable_action_accuracy']:.3f} | {v['top3_accuracy']:.3f} | "
           f"{v['macro_f1']:.3f} |" for n, v in test_agree.items()]
    if loso:
        for view, suffix, title in (("full_system", "", "decision stage ALSO never saw the family (real novel-pattern risk)"),
                                    ("planner_isolated", "_planner_isolated",
                                     "decision stage knows the family, planner does not (isolates the planner)")):
            md += ["", f"## Leave-one-scenario-family-out - {view}: {title}", "",
                   "| Held-out family | Model correct | Model wrong | Model queries | Rule correct | Rule wrong | Rule queries |",
                   "|---|---|---|---|---|---|---|"]
            for s_, v in loso.items():
                m, r = v["model" + suffix], v["rule_policy_v1" + suffix]
                md.append(f"| {s_} | {m['correct_resolution_rate']:.2f} | {m['wrong_conclusion_rate']:.2f} | "
                          f"{m['mean_evidence_queries']:.1f} | {r['correct_resolution_rate']:.2f} | "
                          f"{r['wrong_conclusion_rate']:.2f} | {r['mean_evidence_queries']:.1f} |")
            agg = {k: float(np.mean([v[k][metric] for v in loso.values()]))
                   for k in ("model" + suffix, "rule_policy_v1" + suffix)
                   for metric in ("correct_resolution_rate",)}
            mw = float(np.mean([v["model" + suffix]["wrong_conclusion_rate"] for v in loso.values()]))
            rw = float(np.mean([v["rule_policy_v1" + suffix]["wrong_conclusion_rate"] for v in loso.values()]))
            mq = float(np.mean([v["model" + suffix]["mean_evidence_queries"] for v in loso.values()]))
            rq = float(np.mean([v["rule_policy_v1" + suffix]["mean_evidence_queries"] for v in loso.values()]))
            md.append(f"| **mean** | **{agg['model' + suffix]:.2f}** | **{mw:.2f}** | **{mq:.1f}** | "
                      f"**{agg['rule_policy_v1' + suffix]:.2f}** | **{rw:.2f}** | **{rq:.1f}** |")
    (OUT_REP / "model_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nTotal runtime {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
