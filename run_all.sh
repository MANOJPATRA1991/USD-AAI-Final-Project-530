#!/bin/bash
# Run all project notebooks - Smart Building Occupancy Detection
# Usage: ./run_all.sh   OR   bash run_all.sh
# Requires: conda env 'usd-aai' with dependencies installed

set -e
cd "$(dirname "$0")"

echo "=== Smart Building Occupancy Detection - Running All Notebooks ==="
echo "Using conda environment: usd-aai"
echo ""

# Activate conda and run
eval "$(conda shell.bash hook)"
conda activate usd-aai

for nb in notebooks/eda.ipynb notebooks/model1_classification.ipynb notebooks/model2_lstm_timeseries.ipynb; do
  echo "[EXECUTE] $nb"
  python -m jupyter nbconvert --to notebook --execute --inplace "$nb"
done

echo ""
echo "=== All notebooks completed successfully. Outputs in outputs/ ==="
