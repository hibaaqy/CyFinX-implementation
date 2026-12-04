"""Phase 6: train, tune, select and evaluate the four planner models.

Usage:
    python scripts/train_models.py --labels provisional

--labels approved     use only human-approved labels (currently 0 exist)
--labels provisional  use rule-generated reference proposals (rule_policy_v1)

Protocol
  1. Hyper-parameters tuned on TRAIN, compared on VALIDATION only.
  2. Model selection frozen using validation metrics.
  3. Each family refitted on TRAIN+VALIDATION with its chosen config.
  4. TEST partition evaluated once, after selection, plus closed-loop
     rollouts on test cases.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from planner import ml_pipeline as mp  # noqa: E402
from planner.actions import ALL_ACTIONS  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.ml_planner import MLPlanner  # noqa: E402
from planner.rollout import reference_choose, rollout, summarize_rollouts  # noqa: E402
from planner.trajectory_loader import FORBIDDEN_FIELDS  # noqa: E402

SEED = 42
GEN = ROOT / "data" / "generated"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SIMPLICITY = {"logistic_regression": 0, "random_forest": 1, "lightgbm": 2, "xgboost": 3}


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def strip_cm(m):
    return {k: v for k, v in m.items() if k not in ("confusion_matrix", "per_action")}


def bundle_fn(bundle):
    return lambda feats: mp.predict_full_proba(bundle, feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["approved", "provisional"], default="approved")
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    statuses = ("human_approved", "approved") if args.labels == "approved" else ("provisional_rule_generated",)
    examples = mp.load_examples(GEN / "trajectories.json", statuses)
    if not examples:
        raise SystemExit(
            f"0 examples with review_status in {statuses}. No human-approved labels exist yet; "
            "rerun with --labels provisional to train on rule-generated reference proposals."
        )
    label_source = ("HUMAN-APPROVED labels" if args.labels == "approved" else
                    "PROVISIONAL rule-generated reference labels (rule_policy_v1) - NOT analyst approved")
    print("Label source:", label_source, "| examples:", len(examples))

    split = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
    part_of = {c: "train" for c in split["train_case_ids"]}
    part_of.update({c: "validation" for c in split["validation_case_ids"]})
    part_of.update({c: "test" for c in split["test_case_ids"]})
    train = [e for e in examples if part_of[e["case_id"]] == "train"]
    val = [e for e in examples if part_of[e["case_id"]] == "validation"]
    test = [e for e in examples if part_of[e["case_id"]] == "test"]
    gt = pd.read_csv(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")
    scenario_of = dict(zip(gt.Case_ID, gt.Scenario_ID))  # offline evaluation only

    # ------------------------------------------------------ leakage checks
    feat_names = sorted(train[0]["features"])
    tr_c, va_c, te_c = ({e["case_id"] for e in s} for s in (train, val, test))
    leak = {
        "train_val_case_overlap": sorted(tr_c & va_c),
        "train_test_case_overlap": sorted(tr_c & te_c),
        "val_test_case_overlap": sorted(va_c & te_c),
        "forbidden_feature_names_present": sorted(
            f for f in feat_names if f.lower() in FORBIDDEN_FIELDS
            or any(t in f.lower() for t in ("scenario", "is_fraud", "fraud_type", "ground_truth", "validation_notes"))),
        "ground_truth_columns_in_features": [c for c in gt.columns if c in feat_names],
        "excluded_from_model_input": sorted(mp.EXCLUDED_FROM_MODEL),
        "future_evidence_check": "passed (load_examples asserts evidence keys subset of completed actions)",
        "anchor_time_check": "passed in generate_trajectories.validate_record (no evidence window beyond case creation)",
        "preprocessing_fit_on": "training partition only (refit on train+validation only after model selection)",
    }
    assert not (leak["train_test_case_overlap"] or leak["val_test_case_overlap"] or leak["train_val_case_overlap"])
    assert not leak["forbidden_feature_names_present"]

    # Single-feature predictiveness (detects target-derived shortcuts).
    rows_tr = mp.model_feature_rows(train)
    rows_va = mp.model_feature_rows(val)
    df_tr, df_va = pd.DataFrame(rows_tr), pd.DataFrame(rows_va)
    y_tr = [e["action"] for e in train]
    y_va = [e["action"] for e in val]
    single = {}
    for col in df_tr.columns:
        a = df_tr[col]
        b = df_va[col]
        if a.dtype == object:
            cats = {v: i for i, v in enumerate(pd.unique(a.astype(str)))}
            xa = a.astype(str).map(cats).fillna(-1).to_numpy().reshape(-1, 1)
            xb = b.astype(str).map(cats).fillna(-1).to_numpy().reshape(-1, 1)
        else:
            xa = pd.to_numeric(a, errors="coerce").fillna(-999).to_numpy().reshape(-1, 1)
            xb = pd.to_numeric(b, errors="coerce").fillna(-999).to_numpy().reshape(-1, 1)
        clf = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(xa, y_tr)
        single[col] = round(float((clf.predict(xb) == np.array(y_va)).mean()), 4)
    top_single = dict(sorted(single.items(), key=lambda kv: -kv[1])[:12])
    leak["single_feature_val_accuracy_top12"] = top_single
    leak["max_single_feature_val_accuracy"] = max(single.values())

    # ------------------------------------------------------ baselines
    baselines = {
        "majority_class": mp.majority_baseline(train),
        "catalogue_order_rule (iteration2 planner)": mp.catalogue_order_baseline(),
        "intake_x_step_lookup": mp.intake_step_lookup_baseline(train),
    }
    baseline_val = {}
    for name, fn in baselines.items():
        m, _ = mp.evaluate(fn, val, scenario_of, name)
        baseline_val[name] = m

    # ------------------------------------------------------ tuning on validation
    tuning_rows, best = [], {}
    for name in mp.MODEL_NAMES:
        for params in mp.PARAM_GRIDS[name]:
            b = mp.fit_bundle(name, params, train, seed=SEED)
            m, _ = mp.evaluate(bundle_fn(b), val, scenario_of, name)
            row = {"model": name, "params": json.dumps(params), "train_seconds": round(b["train_seconds"], 3),
                   **strip_cm(m)}
            row.pop("top1_by_scenario", None)
            row.pop("top1_by_variant", None)
            tuning_rows.append(row)
            key = (m["macro_f1"], m["top1_accuracy"])
            if name not in best or key > best[name]["key"]:
                best[name] = {"key": key, "params": params, "val": m, "train_seconds": b["train_seconds"]}
            print(f"  {name:20s} {params} val top1={m['top1_accuracy']:.4f} macroF1={m['macro_f1']:.4f}")
    pd.DataFrame(tuning_rows).to_csv(REPORTS / "tuning_results_validation.csv", index=False)

    # ------------------------------------------------------ selection (validation only)
    best_f1 = max(v["val"]["macro_f1"] for v in best.values())
    contenders = [n for n, v in best.items() if v["val"]["macro_f1"] >= best_f1 - 0.01]
    contenders.sort(key=lambda n: (best[n]["val"]["raw_redundant_recommendation_rate"],
                                   SIMPLICITY[n], best[n]["val"]["single_state_latency_ms_mean"]))
    selected = contenders[0]
    selection = {
        "rule": "highest validation macro-F1; models within 0.01 of the best are tie-broken by lower raw "
                "redundant-recommendation rate, then simplicity (LR < RF < LightGBM < XGBoost), then latency",
        "validation_macro_f1_best": best_f1,
        "contenders_within_0.01": contenders,
        "selected_model": selected,
        "selected_params": best[selected]["params"],
    }
    print("Selected:", selected, best[selected]["params"])

    # ------------------------------------------------------ ablations (validation)
    ablations = {}
    for fs in ("full", "no_intake", "no_order", "evidence_only"):
        drop = mp.drop_set(fs, feat_names)
        ablations[fs] = {}
        for name in mp.MODEL_NAMES:
            b = mp.fit_bundle(name, best[name]["params"], train, drop=drop, seed=SEED)
            m, _ = mp.evaluate(bundle_fn(b), val, None, f"{name}:{fs}")
            ablations[fs][name] = {k: m[k] for k in ("top1_accuracy", "macro_f1", "top3_accuracy",
                                                    "raw_invalid_recommendation_rate")}
            ablations[fs]["n_features_dropped"] = len(drop)
    # Label-shuffle sanity check.
    shuffled = [dict(e) for e in train]
    labels = [e["action"] for e in shuffled]
    random.Random(SEED).shuffle(labels)
    for e, lab in zip(shuffled, labels):
        e["action"] = lab
    b = mp.fit_bundle("random_forest", best["random_forest"]["params"], shuffled, seed=SEED)
    m, _ = mp.evaluate(bundle_fn(b), val, None, "rf_shuffled_labels")
    leak["shuffled_label_rf_val_top1"] = m["top1_accuracy"]
    leak["shuffled_label_rf_val_macro_f1"] = m["macro_f1"]

    # ------------------------------------------------------ final refit + single test evaluation
    trainval = train + val
    test_results, final_bundles = {}, {}
    for name in mp.MODEL_NAMES:
        b = mp.fit_bundle(name, best[name]["params"], trainval, seed=SEED)
        b["model_version"] = f"{name}_v1_{args.labels}"
        b["label_source"] = label_source
        b["selected_as_final"] = name == selected
        b["validation_metrics"] = strip_cm(best[name]["val"])
        m, _ = mp.evaluate(bundle_fn(b), test, scenario_of, name)
        b["test_metrics"] = strip_cm(m)
        test_results[name] = m
        final_bundles[name] = b
        joblib.dump(b, MODELS / f"{name}.joblib")
        pd.DataFrame(m["confusion_matrix"]["matrix"], index=ALL_ACTIONS, columns=ALL_ACTIONS).to_csv(
            REPORTS / f"confusion_matrix_test_{name}.csv")
    shutil.copy(MODELS / f"{selected}.joblib", MODELS / "final_model.joblib")
    baseline_test = {}
    for name, fn in [("majority_class", mp.majority_baseline(trainval)),
                     ("catalogue_order_rule (iteration2 planner)", mp.catalogue_order_baseline()),
                     ("intake_x_step_lookup", mp.intake_step_lookup_baseline(trainval))]:
        mm, _ = mp.evaluate(fn, test, scenario_of, name)
        baseline_test[name] = mm

    # ------------------------------------------------------ closed-loop rollouts on test cases
    store = EvidenceStore(ROOT / "data" / "raw")
    intake = IntakeIndex(ROOT / "data" / "raw")
    test_cases = split["test_case_ids"]

    def run_all(choose):
        out = []
        for cid in test_cases:
            r = rollout(store, intake.load(cid), choose)
            r["case_id"] = cid
            out.append(r)
        return out

    ref = run_all(reference_choose)
    rollouts = {"reference_policy": {"summary": summarize_rollouts(ref, ref), "cases": ref}}
    for name, b in final_bundles.items():
        planner = MLPlanner(b)

        def choose(state, planner=planner):
            rec = planner.recommend(state)
            return rec["recommended_action"], rec["selection_type"]
        res = run_all(choose)
        rollouts[name] = {"summary": summarize_rollouts(res, ref), "cases": res}

    from planner.action_masking import get_action_mask
    lookup_fn = mp.intake_step_lookup_baseline(trainval)
    cat_fn = mp.catalogue_order_baseline()
    for bname, fn in (("intake_x_step_lookup", lookup_fn), ("catalogue_order_rule", cat_fn)):
        def choose(state, fn=fn):
            p = fn([mp.recompute_features_for_state(state)])[0]
            ranked = mp.masked_ranking(p, get_action_mask(state))
            return (ranked[0] if ranked else None), "baseline"
        res = run_all(choose)
        rollouts[bname] = {"summary": summarize_rollouts(res, ref), "cases": res}

    # ------------------------------------------------------ FAA ALT0000003 replay
    faa = json.loads((GEN / "faa_observed_ALT0000003.json").read_text())
    from planner.state_schema import CaseState
    final_planner = MLPlanner(final_bundles[selected])
    faa_out = []
    for row in faa:
        st = CaseState(**row["state_before_action"])
        rec = final_planner.recommend(st)
        faa_out.append({
            "decision_step": row["decision_step"] + 1,
            "observed_faa_action": row["observed_faa_action"],
            "observed_redundant_in_cyfinx": row["observed_action_redundant_in_cyfinx_executor"],
            "reference_policy_proposal": row["reference_policy_proposal"],
            "ml_planner_recommendation": rec["recommended_action"],
            "ml_top3": [r["action_id"] for r in rec["ranked_actions"][:3]],
            "selection_type": rec["selection_type"],
        })
    jdump(faa_out, REPORTS / "faa_alt0000003_replay.json")

    # ------------------------------------------------------ reports
    report = {
        "label_source": label_source,
        "evaluation_note": "All accuracy figures measure AGREEMENT WITH A GENERATED REFERENCE POLICY "
                           "(rule_policy_v1), not verified investigation correctness. No independently "
                           "reviewed benchmark exists yet.",
        "data": {"train_examples": len(train), "validation_examples": len(val), "test_examples": len(test),
                 "train_cases": len(tr_c), "validation_cases": len(va_c), "test_cases": len(te_c),
                 "feature_count_extracted": len(feat_names),
                 "feature_count_model_input_before_encoding": len(feat_names) - len(mp.EXCLUDED_FROM_MODEL)},
        "leakage_checks": leak,
        "baselines_validation": {k: strip_cm(v) for k, v in baseline_val.items()},
        "best_config_validation": {n: {"params": v["params"], **strip_cm(v["val"])} for n, v in best.items()},
        "selection": selection,
        "ablations_validation": ablations,
        "test_results": {n: {k: v for k, v in m.items() if k != "confusion_matrix"} for n, m in test_results.items()},
        "baselines_test": {k: strip_cm(v) for k, v in baseline_test.items()},
        "rollouts_test_summary": {k: v["summary"] for k, v in rollouts.items()},
        "faa_alt0000003_replay": faa_out,
        "seed": SEED,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    jdump(report, REPORTS / "evaluation_report.json")
    jdump({k: v["cases"] for k, v in rollouts.items()}, REPORTS / "rollouts_test_cases.json")
    jdump({"selected_model": selected, "params": {n: best[n]["params"] for n in best},
           "seed": SEED, "label_source": label_source, "excluded_features": sorted(mp.EXCLUDED_FROM_MODEL),
           "policy_version": "rule_policy_v1", "feature_schema_version": mp.FEATURE_SCHEMA_VERSION,
           "final_training_data": "train + validation partitions", "test_evaluated_once": True},
          MODELS / "model_config.json")
    jdump(mp.ID_TO_ACTION, MODELS / "label_mapping.json")
    jdump({"feature_schema_version": mp.FEATURE_SCHEMA_VERSION,
           "extracted_features": feat_names,
           "model_input_columns_before_encoding": final_bundles[selected]["feature_columns"],
           "excluded": sorted(mp.EXCLUDED_FROM_MODEL)}, MODELS / "feature_schema.json")

    # Markdown comparison table
    lines = ["# CyFinX ML Planner - model comparison", "",
             f"**Label source:** {label_source}", "",
             "> Accuracy = agreement with generated reference policy labels, NOT verified investigation correctness.",
             "", "## Validation (model selection)", "",
             "| Model | Params | Top-1 | Top-3 | Acceptable | Macro-F1 | Raw invalid | Raw redundant | Train s | Latency ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n in mp.MODEL_NAMES:
        v = best[n]["val"]
        lines.append(f"| {n} | `{json.dumps(best[n]['params'])}` | {v['top1_accuracy']:.3f} | {v['top3_accuracy']:.3f} | "
                     f"{v['acceptable_action_accuracy']:.3f} | {v['macro_f1']:.3f} | {v['raw_invalid_recommendation_rate']:.3f} | "
                     f"{v['raw_redundant_recommendation_rate']:.3f} | {best[n]['train_seconds']:.2f} | "
                     f"{v['single_state_latency_ms_mean']:.2f} |")
    for n, v in baseline_val.items():
        lines.append(f"| *baseline: {n}* | - | {v['top1_accuracy']:.3f} | {v['top3_accuracy']:.3f} | "
                     f"{v['acceptable_action_accuracy']:.3f} | {v['macro_f1']:.3f} | {v['raw_invalid_recommendation_rate']:.3f} | "
                     f"{v['raw_redundant_recommendation_rate']:.3f} | - | - |")
    lines += ["", f"**Selected model:** `{selected}` - {selection['rule']}", "",
              "## Test (held-out cases, evaluated once after selection; models refit on train+validation)", "",
              "| Model | Top-1 | Top-3 | Acceptable | Macro-F1 | Raw invalid | Raw redundant | Train s | Latency ms |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n in mp.MODEL_NAMES:
        v = test_results[n]
        lines.append(f"| {n}{' (final)' if n == selected else ''} | {v['top1_accuracy']:.3f} | {v['top3_accuracy']:.3f} | "
                     f"{v['acceptable_action_accuracy']:.3f} | {v['macro_f1']:.3f} | {v['raw_invalid_recommendation_rate']:.3f} | "
                     f"{v['raw_redundant_recommendation_rate']:.3f} | {final_bundles[n]['train_seconds']:.2f} | "
                     f"{v['single_state_latency_ms_mean']:.2f} |")
    for n, v in baseline_test.items():
        lines.append(f"| *baseline: {n}* | {v['top1_accuracy']:.3f} | {v['top3_accuracy']:.3f} | "
                     f"{v['acceptable_action_accuracy']:.3f} | {v['macro_f1']:.3f} | {v['raw_invalid_recommendation_rate']:.3f} | "
                     f"{v['raw_redundant_recommendation_rate']:.3f} | - | - |")
    lines += ["", "## Closed-loop rollouts on test cases", "",
              "| Planner | Mean evidence steps | Critical omission rate | Terminal agreement | Ref. evidence recall | Exact path match | Fallbacks |",
              "|---|---|---|---|---|---|---|"]
    for n, v in rollouts.items():
        s = v["summary"]
        lines.append(f"| {n} | {s['mean_evidence_steps']} | {s['critical_evidence_omission_rate']} | "
                     f"{s['terminal_action_agreement_with_reference']} | {s['reference_evidence_recall']} | "
                     f"{s['exact_path_match_with_reference']} | {s['safety_fallbacks']} |")
    lines += ["", "## Ablations (validation top-1 / macro-F1)", "",
              "| Feature set | " + " | ".join(mp.MODEL_NAMES) + " |", "|---|" + "---|" * len(mp.MODEL_NAMES)]
    for fs, d in ablations.items():
        lines.append(f"| {fs} (-{d['n_features_dropped']}) | " + " | ".join(
            f"{d[n]['top1_accuracy']:.3f} / {d[n]['macro_f1']:.3f}" for n in mp.MODEL_NAMES) + " |")
    lines += ["", "## Top-1 by scenario family (test, final model)", ""]
    for k, v in test_results[selected]["top1_by_scenario"].items():
        lines.append(f"- {k}: {v:.3f}")
    (REPORTS / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
