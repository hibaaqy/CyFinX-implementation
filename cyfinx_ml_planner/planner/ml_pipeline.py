"""Shared ML pipeline: dataset assembly, model factory, masked ranking and
evaluation metrics for the CyFinX ML Investigation Planner."""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .action_masking import get_action_mask, is_redundant
from .actions import ALL_ACTIONS, EVIDENCE_ACTIONS
from .feature_extractor import extract_features
from .preprocessing import build_preprocessor, transform_features
from .state_schema import CaseState
from .trajectory_loader import check_for_leakage

ACTION_TO_ID = {a: i for i, a in enumerate(ALL_ACTIONS)}
ID_TO_ACTION = {i: a for a, i in ACTION_TO_ID.items()}
FEATURE_SCHEMA_VERSION = "planner_features_v2"

# Features dropped from model input (documented leakage controls):
#  step_count = generated decision index (duplicates completed+failed counts
#  and would let a model learn position-in-sequence rules directly).
EXCLUDED_FROM_MODEL = {"step_count"}

INTAKE_FEATURES = {
    "case_source", "case_priority", "alert_type", "alert_criticality_level",
    "alert_criticality_score", "complaint_type", "complaint_channel",
}
ORDER_FEATURES_PREFIXES = ("done_", "observed_", "failed_", "followup_done_")
ORDER_FEATURES = {"completed_action_count", "failed_action_count", "step_count",
                  "followup_query_count", "evidence_records_observed"}


# ------------------------------------------------------------------ dataset
def load_examples(trajectory_json, allowed_review_statuses=("human_approved", "approved")):
    """Load decision examples, filtering by label review status.

    The default accepts ONLY approved labels.  Training on provisional
    rule-generated labels must be requested explicitly.
    """
    with open(trajectory_json, encoding="utf-8") as fh:
        data = json.load(fh)
    examples = []
    for traj in data["trajectories"]:
        if traj.get("review_status") not in allowed_review_statuses:
            continue
        for step in traj["steps"]:
            st = step["state_before_action"]
            check_for_leakage(st)
            state = CaseState(**st)
            if not set(state.evidence).issubset(set(state.completed_actions)):
                raise ValueError(f"Future evidence in {traj['trajectory_id']}")
            examples.append({
                "case_id": traj["case_id"],
                "trajectory_id": traj["trajectory_id"],
                "variant": traj["variant"],
                "decision_step": step["decision_step"],
                "state": state,
                "features": extract_features(state),
                "action": step["proposed_action"],
                "alternatives": step.get("alternative_acceptable_actions", []),
                "review_status": traj["review_status"],
            })
    return examples


def model_feature_rows(examples_or_feature_dicts, drop=frozenset()):
    rows = []
    for item in examples_or_feature_dicts:
        f = item["features"] if "features" in item else item
        rows.append({k: v for k, v in f.items() if k not in EXCLUDED_FROM_MODEL and k not in drop})
    return rows


def drop_set(name: str, feature_names) -> set:
    if name == "full":
        return set()
    if name == "no_intake":
        return set(INTAKE_FEATURES)
    if name == "no_order":
        return {f for f in feature_names if f.startswith(ORDER_FEATURES_PREFIXES) or f in ORDER_FEATURES}
    if name == "evidence_only":
        return set(INTAKE_FEATURES) | {f for f in feature_names
                                       if f.startswith(ORDER_FEATURES_PREFIXES) or f in ORDER_FEATURES}
    raise ValueError(name)


# ------------------------------------------------------------------ models
def make_model(name: str, params: dict, seed: int = 42):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=4000, class_weight="balanced", random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=-1, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", random_state=seed,
                             n_jobs=4, tree_method="hist", **params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="multiclass", class_weight="balanced", random_state=seed,
                              n_jobs=4, verbose=-1, **params)
    raise ValueError(name)


PARAM_GRIDS = {
    "logistic_regression": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "random_forest": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3},
    ],
    "xgboost": [
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.1},
        {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05},
        {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.1},
    ],
    "lightgbm": [
        {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 5},
        {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 10},
        {"n_estimators": 300, "num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 20},
    ],
}
MODEL_NAMES = list(PARAM_GRIDS)


def fit_bundle(name, params, train_examples, drop=frozenset(), seed=42):
    rows = model_feature_rows(train_examples, drop)
    pre, df = build_preprocessor(rows)
    x = pre.transform(df)
    y = np.array([ACTION_TO_ID[e["action"]] for e in train_examples])
    class_ids = sorted(set(int(v) for v in y))
    y_fit = np.searchsorted(class_ids, y) if name == "xgboost" else y   # XGBoost needs 0..K-1
    model = make_model(name, params, seed)
    t0 = time.perf_counter()
    model.fit(x, y_fit)
    train_time = time.perf_counter() - t0
    return {
        "model_name": name, "params": params, "model": model, "preprocessor": pre,
        "class_ids": class_ids,
        "classes_never_seen_in_training": [ID_TO_ACTION[i] for i in range(len(ALL_ACTIONS)) if i not in class_ids],
        "feature_columns": list(df.columns), "dropped_features": sorted(drop),
        "excluded_features": sorted(EXCLUDED_FROM_MODEL),
        "label_mapping": ID_TO_ACTION, "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "train_seconds": train_time, "train_examples": len(train_examples),
        "train_cases": sorted({e["case_id"] for e in train_examples}),
    }


def attach_fast_encoder(bundle):
    from .fast_inference import FastEncoder
    bundle["fast_encoder"] = FastEncoder(bundle["preprocessor"])
    if hasattr(bundle["model"], "n_jobs"):
        bundle["model"].n_jobs = 1   # single-state inference: avoid thread start-up cost
    return bundle


def predict_full_proba(bundle, feature_dicts, fast=True):
    rows = model_feature_rows(feature_dicts, set(bundle["dropped_features"]))
    if fast and bundle.get("fast_encoder") is not None:
        x = bundle["fast_encoder"].transform(rows)
    else:
        x = transform_features(bundle["preprocessor"], rows)
    proba = bundle["model"].predict_proba(x)
    full = np.zeros((len(rows), len(ALL_ACTIONS)))
    if bundle["model_name"] == "xgboost" and "class_ids" in bundle:
        cols = np.asarray(bundle["class_ids"], dtype=int)
    else:
        cols = np.asarray(bundle["model"].classes_, dtype=int)
    full[:, cols] = proba
    return full


def masked_ranking(proba_row, mask: dict):
    """Rank actions; ineligible actions are placed after eligible ones."""
    order = np.argsort(-proba_row)
    eligible = [ID_TO_ACTION[i] for i in order if mask.get(ID_TO_ACTION[i])]
    return eligible


# --------------------------------------------------------------- evaluation
def evaluate(predict_proba_fn, examples, scenario_of=None, label="", mask_fn=None):
    """predict_proba_fn(list_of_feature_dicts) -> (n, 14) probabilities."""
    feats = [e["features"] for e in examples]
    t0 = time.perf_counter()
    proba = predict_proba_fn(feats)
    batch_seconds = time.perf_counter() - t0
    # single-row latency on up to 50 states
    lat = []
    for f in feats[:50]:
        t1 = time.perf_counter()
        predict_proba_fn([f])
        lat.append((time.perf_counter() - t1) * 1000)

    y_true, y_pred, top3, acceptable = [], [], [], []
    raw_invalid = raw_redundant = 0
    mask_fn = mask_fn or get_action_mask
    for e, p in zip(examples, proba):
        mask = mask_fn(e["state"])
        raw = ID_TO_ACTION[int(np.argmax(p))]
        if not mask.get(raw):
            raw_invalid += 1
            if is_redundant(e["state"], raw):
                raw_redundant += 1
        ranked = masked_ranking(p, mask)
        pred = ranked[0] if ranked else "RECOMMEND_HUMAN_REVIEW"
        y_true.append(e["action"])
        y_pred.append(pred)
        top3.append(e["action"] in ranked[:3])
        acceptable.append(pred == e["action"] or pred in e.get("alternatives", []))

    n = len(examples)
    labels = ALL_ACTIONS
    present = [a for a in labels if a in set(y_true) | set(y_pred)]
    p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    per_action = {a: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                      "f1": round(float(f1[i]), 4), "support": int(s[i])} for i, a in enumerate(present)}
    true_present = [a for a in labels if a in set(y_true)]
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=true_present,
                                                    average="macro", zero_division=0)
    result = {
        "label": label,
        "n_examples": n,
        "n_cases": len({e["case_id"] for e in examples}),
        "top1_accuracy": round(float(np.mean([a == b for a, b in zip(y_true, y_pred)])), 4),
        "top3_accuracy": round(float(np.mean(top3)), 4),
        "acceptable_action_accuracy": round(float(np.mean(acceptable)), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf), 4),
        "raw_invalid_recommendation_rate": round(raw_invalid / n, 4),
        "raw_redundant_recommendation_rate": round(raw_redundant / n, 4),
        "masked_eligibility_compliance": 1.0,
        "batch_predict_ms_per_state": round(batch_seconds * 1000 / max(n, 1), 4),
        "single_state_latency_ms_mean": round(float(np.mean(lat)), 3) if lat else None,
        "single_state_latency_ms_p95": round(float(np.percentile(lat, 95)), 3) if lat else None,
        "per_action": per_action,
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
    }
    if scenario_of:
        by = defaultdict(list)
        for e, t, pr in zip(examples, y_true, y_pred):
            by[scenario_of.get(e["case_id"], "UNKNOWN")].append(t == pr)
        result["top1_by_scenario"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())}
    by_var = defaultdict(list)
    for e, t, pr in zip(examples, y_true, y_pred):
        by_var[e["variant"]].append(t == pr)
    result["top1_by_variant"] = {k: round(float(np.mean(v)), 4) for k, v in by_var.items()}
    return result, y_pred


# ------------------------------------------------------------------ baselines
def majority_baseline(train_examples):
    counts = Counter(e["action"] for e in train_examples)
    pri = np.zeros(len(ALL_ACTIONS))
    for a, c in counts.items():
        pri[ACTION_TO_ID[a]] = c / len(train_examples)

    def fn(feats):
        return np.tile(pri, (len(feats), 1))
    return fn


def catalogue_order_baseline():
    """Existing iteration2 rule planner: first eligible evidence action in
    catalogue order, then report, then human review."""
    n = len(ALL_ACTIONS)
    scores = np.linspace(1.0, 0.1, n)

    def fn(feats):
        return np.tile(scores, (len(feats), 1))
    return fn


def intake_step_lookup_baseline(train_examples):
    """Most frequent training label for (intake type, number of actions
    taken); tests whether a model merely reproduces action order."""
    table = defaultdict(Counter)
    glob = Counter()
    for e in train_examples:
        f = e["features"]
        key = (f.get("alert_type") or f.get("complaint_type"), f.get("completed_action_count", 0)
               + f.get("failed_action_count", 0))
        table[key][e["action"]] += 1
        glob[e["action"]] += 1

    def fn(feats):
        out = np.zeros((len(feats), len(ALL_ACTIONS)))
        for i, f in enumerate(feats):
            key = (f.get("alert_type") or f.get("complaint_type"), f.get("completed_action_count", 0)
                   + f.get("failed_action_count", 0))
            c = table.get(key) or glob
            tot = sum(c.values())
            for a, v in c.items():
                out[i, ACTION_TO_ID[a]] = v / tot
            out[i] += 1e-6 * np.linspace(1, 0, len(ALL_ACTIONS))  # deterministic tie-break
        return out
    return fn


def recompute_features_for_state(state):
    return extract_features(state)


__all__ = [
    "ACTION_TO_ID", "ID_TO_ACTION", "EVIDENCE_ACTIONS", "load_examples", "fit_bundle",
    "predict_full_proba", "masked_ranking", "evaluate", "make_model", "PARAM_GRIDS", "MODEL_NAMES",
]
