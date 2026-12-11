"""Run the full analysis pipeline in order.

Usage:  python run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = [
    "s05_environment.py",
    "s01_data_corr_vif.py",
    "s02_gridsearch.py",
    "s03_optuna.py",
    "s04_shap_lime.py",
    "s09_imbalance_metrics.py",
    "s10_shap_lime_agreement.py",
    "s08_paper_figures.py",
]

if __name__ == "__main__":
    for step in STEPS:
        t0 = time.perf_counter()
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, step], cwd=SRC, check=True)
        print(f"=== {step} finished in {time.perf_counter() - t0:.1f} s ===", flush=True)
