@echo off
REM Run all project notebooks - Smart Building Occupancy Detection
REM Usage: run_all.bat
REM Requires: conda env 'usd-aai' with dependencies installed

cd /d "%~dp0"

call conda activate usd-aai

echo === Smart Building Occupancy Detection - Running All Notebooks ===
echo.

python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/model1_classification.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/model2_lstm_timeseries.ipynb

echo.
echo === All notebooks completed. Outputs in outputs/ ===
pause
