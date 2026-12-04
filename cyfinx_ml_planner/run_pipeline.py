"""Run the full reproducible pipeline: trajectories -> split -> training/evaluation -> figures.

Usage:  python run_pipeline.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["scripts/generate_trajectories.py"],
    ["scripts/make_split.py"],
    ["scripts/train_models.py", "--labels", "provisional"],
    ["scripts/make_figures.py"],
    ["scripts/train_outcome_planner.py"],
    ["scripts/loso_outcome.py"],
    ["scripts/novelty_experiment.py"],
]
for step in STEPS:
    print(f"\n=== python {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / step[0]), *step[1:]], cwd=ROOT, check=True)
print("\nPipeline complete. Run tests with:  python -m pytest -q")
