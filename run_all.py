import subprocess
import sys
from pathlib import Path

scripts = [
    "src/01_preprocess_afad.py",
    "src/02_fault_distance_mta.py",
    "src/03_monthly_features.py",
    "src/04_prophet_style_baseline.py",
    "src/05_ml_models.py",
    "src/06_deep_learning_models.py",
    "src/07_extra_approaches.py",
    "src/08_extra_feature_tests.py",
    "src/09_grid_segment_models.py",
    "src/10_make_figures.py",
]

root = Path(__file__).resolve().parent

for script in scripts:
    path = root / script
    print(f"\n[RUN] {script}")
    result = subprocess.run([sys.executable, str(path)], cwd=root)
    if result.returncode != 0:
        raise SystemExit(f"[ERROR] {script} failed with code {result.returncode}")

print("\n[DONE] All scripts completed. Outputs are in outputs/")
