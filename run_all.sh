#!/usr/bin/env bash
# Rebuild every table, figure and model from the CDC BRFSS 2023 zip, in order:
#   01 load and clean -> 02 exploratory figures -> 03 tune and cross-validate -> 04 test-set evaluation
#   -> 05 interpretation
# About 25 minutes on a 10-core laptop; most of it is steps 03 and 04.
#
# Usage:  ./run_all.sh                    (uses .venv/bin/python)
#         PYTHON=python3 ./run_all.sh     (any Python 3.13 with requirements.txt installed)
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-.venv/bin/python}"
ZIP=data/raw/LLCP2023XPT.zip
URL=https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip

mkdir -p data/raw results/logs
if [ ! -f "$ZIP" ] && ! ls data/raw/*.XPT >/dev/null 2>&1; then
  echo "Downloading BRFSS 2023 from CDC (93 MB) ..."
  if ! curl -fSL --retry 3 -o "$ZIP.part" "$URL"; then
    rm -f "$ZIP.part"
    echo "Download failed. Open $URL in a browser and save the file as $ZIP, then rerun." >&2
    exit 1
  fi
  mv "$ZIP.part" "$ZIP"
fi

for step in 01_load_clean 02_eda 03_train 04_evaluate 05_interpret; do
  echo "== $step"
  start=$(date +%s)
  "$PY" -u "src/$step.py" > "results/logs/$step.log" 2>&1 || {
    echo "   FAILED - last lines of results/logs/$step.log:" >&2
    tail -20 "results/logs/$step.log" >&2
    exit 1
  }
  echo "   done in $(( $(date +%s) - start ))s (log: results/logs/$step.log)"
done
echo "All steps finished. Tables in results/, figures in figures/."
