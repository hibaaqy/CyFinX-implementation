"""Low-latency single-state encoding.

The training preprocessor (sklearn ColumnTransformer on a pandas DataFrame)
costs ~20 ms per call, almost all pandas overhead.  ``FastEncoder`` copies
the FITTED parameters (imputer fill values, missing-indicator columns,
scaler mean/scale, one-hot categories) into numpy arrays and encodes one
feature dict in microseconds.  Equivalence with the sklearn path is tested
(tests/test_outcome_planner.py).
"""
from __future__ import annotations

import math

import numpy as np


def _num(v):
    if v is None:
        return math.nan
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


class FastEncoder:
    def __init__(self, column_transformer):
        ct = column_transformer
        (n_name, n_pipe, n_cols), (c_name, c_pipe, c_cols) = ct.transformers_[:2]
        assert n_name == "numeric" and c_name == "categorical"
        self.num_cols = list(n_cols)
        self.cat_cols = list(c_cols)
        imp = n_pipe.named_steps["imputer"]
        self.fill = np.asarray(imp.statistics_, dtype=float)
        self.ind_features = (np.asarray(imp.indicator_.features_, dtype=int)
                             if imp.indicator_ is not None else np.zeros(0, dtype=int))
        sc = n_pipe.named_steps["scaler"]
        self.mean = np.asarray(sc.mean_, dtype=float)
        self.scale = np.asarray(sc.scale_, dtype=float)
        cat_imp = c_pipe.named_steps["imputer"]
        self.cat_fill = str(cat_imp.statistics_[0]) if len(cat_imp.statistics_) else "UNKNOWN"
        enc = c_pipe.named_steps["encoder"]
        self.cat_index = []
        for cats in enc.categories_:
            self.cat_index.append({str(c): i for i, c in enumerate(cats)})
        self.cat_sizes = [len(c) for c in enc.categories_]
        self.n_out = len(self.num_cols) + len(self.ind_features) + sum(self.cat_sizes)

    # ---- portable (pickle-free) serialisation ----
    def to_state(self) -> dict:
        return {
            "num_cols": self.num_cols, "cat_cols": self.cat_cols,
            "fill": self.fill.tolist(), "ind_features": self.ind_features.tolist(),
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "cat_fill": self.cat_fill, "cat_index": self.cat_index, "cat_sizes": self.cat_sizes,
            "n_out": self.n_out,
        }

    @classmethod
    def from_state(cls, state: dict) -> "FastEncoder":
        enc = cls.__new__(cls)
        enc.num_cols, enc.cat_cols = list(state["num_cols"]), list(state["cat_cols"])
        enc.fill = np.asarray(state["fill"], dtype=float)
        enc.ind_features = np.asarray(state["ind_features"], dtype=int)
        enc.mean = np.asarray(state["mean"], dtype=float)
        enc.scale = np.asarray(state["scale"], dtype=float)
        enc.cat_fill = state["cat_fill"]
        enc.cat_index = [dict(d) for d in state["cat_index"]]
        enc.cat_sizes = list(state["cat_sizes"])
        enc.n_out = int(state["n_out"])
        return enc

    def transform_one(self, feat: dict) -> np.ndarray:
        vals = np.array([_num(feat.get(c)) for c in self.num_cols], dtype=float)
        miss = np.isnan(vals)
        vals[miss] = self.fill[miss]
        ind = miss[self.ind_features].astype(float)
        out = np.empty(self.n_out)
        k = len(vals) + len(ind)
        out[:k] = (np.concatenate([vals, ind]) - self.mean) / self.scale
        out[k:] = 0.0
        pos = k
        for col, index, size in zip(self.cat_cols, self.cat_index, self.cat_sizes):
            v = feat.get(col)
            if v is None:
                # The fitted sklearn imputer does not treat None as missing in
                # object columns, so None is its own one-hot category ("None").
                j = index.get("None", index.get(self.cat_fill))
            else:
                j = index.get(str(v))
            if j is not None:
                out[pos + j] = 1.0
            pos += size
        return out

    def transform(self, feats: list[dict]) -> np.ndarray:
        return np.vstack([self.transform_one(f) for f in feats])
