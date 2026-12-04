"""Render confusion-matrix and model-comparison figures from reports/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(exist_ok=True)
rep = json.loads((REP / "evaluation_report.json").read_text())
short = lambda s: s.replace("CHECK_", "").replace("RECOMMEND_", "R_").replace("GET_", "")  # noqa: E731

for name in rep["test_results"]:
    cm = pd.read_csv(REP / f"confusion_matrix_test_{name}.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm)), [short(c) for c in cm.columns], rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(cm)), [short(c) for c in cm.index], fontsize=8)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=7,
                        color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("Predicted (masked)")
    ax.set_ylabel("Reference label (rule_policy_v1)")
    ax.set_title(f"Test confusion matrix - {name}")
    fig.tight_layout()
    fig.savefig(FIG / f"confusion_matrix_test_{name}.png", dpi=130)
    plt.close(fig)

rows = {n: rep["test_results"][n] for n in rep["test_results"]}
rows.update({f"baseline:{k}": v for k, v in rep["baselines_test"].items()})
labels = [k.replace("baseline:", "B: ").replace(" (iteration2 planner)", "") for k in rows]
fig, ax = plt.subplots(figsize=(10, 4.5))
x = range(len(rows))
ax.bar([i - 0.2 for i in x], [v["top1_accuracy"] for v in rows.values()], width=0.4, label="Top-1")
ax.bar([i + 0.2 for i in x], [v["macro_f1"] for v in rows.values()], width=0.4, label="Macro-F1")
ax.set_xticks(list(x), labels, rotation=25, ha="right", fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_title("Held-out test: agreement with reference policy labels")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "test_model_comparison.png", dpi=130)
print("figures written to", FIG)
