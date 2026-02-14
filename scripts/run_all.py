#!/usr/bin/env python3
"""
Run all notebooks in sequence (EDA → Model 1 → Model 2).
Production-ready execution script.
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ["eda.ipynb", "model1_classification.ipynb", "model2_lstm_timeseries.ipynb"]


def main():
    os.chdir(PROJECT_ROOT)

    for nb in NOTEBOOKS:
        nb_path = PROJECT_ROOT / "notebooks" / nb
        if not nb_path.exists():
            print(f"ERROR: Notebook not found: {nb_path}")
            sys.exit(1)

        print(f"\n{'='*60}\nExecuting: {nb}\n{'='*60}")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                str(nb_path),
            ],
            cwd=PROJECT_ROOT,
        )
        if result.returncode != 0:
            print(f"FAILED: {nb}")
            sys.exit(result.returncode)

    print("\n" + "=" * 60)
    print("All notebooks executed successfully.")
    print("Outputs saved to outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
