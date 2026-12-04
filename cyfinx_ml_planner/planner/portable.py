"""Pickle-free export of the final planner model (for Colab / other machines).

joblib pickles of scikit-learn objects can fail to load under a different
scikit-learn / Python version.  The portable format stores:

  encoder.json   - the fitted feature encoder's parameters (plain numbers/strings)
  model.json     - the XGBoost booster in XGBoost's own version-stable JSON format
  bundle.json    - label mapping, class ids, feature lists, versions, provenance

Loading needs only numpy + xgboost; predictions are identical to the joblib
bundle (verified by tests/test_portable_and_bridge.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from .fast_inference import FastEncoder

PORTABLE_KEYS = ("model_name", "model_version", "planner_family", "label_source", "class_ids",
                 "dropped_features", "excluded_features", "feature_schema_version", "label_mapping",
                 "params", "train_cases", "compliance_version")


def export_portable(bundle: dict, out_dir) -> Path:
    if bundle["model_name"] != "xgboost":
        raise ValueError("Portable export is implemented for the XGBoost final model.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc = bundle.get("fast_encoder") or FastEncoder(bundle["preprocessor"])
    (out / "encoder.json").write_text(json.dumps(enc.to_state()), encoding="utf-8")
    bundle["model"].get_booster().save_model(str(out / "model.json"))
    meta = {k: bundle.get(k) for k in PORTABLE_KEYS}
    meta["label_mapping"] = {str(k): v for k, v in (meta["label_mapping"] or {}).items()}
    meta["format"] = "cyfinx_portable_planner_v1"
    (out / "bundle.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return out


def load_portable(path) -> dict:
    from xgboost import XGBClassifier
    path = Path(path)
    meta = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(str(path / "model.json"))
    bundle = dict(meta)
    bundle["label_mapping"] = {int(k): v for k, v in meta["label_mapping"].items()}
    bundle["model"] = model
    bundle["fast_encoder"] = FastEncoder.from_state(json.loads((path / "encoder.json").read_text(encoding="utf-8")))
    bundle["preprocessor"] = None          # not needed: inference uses the fast encoder
    return bundle
