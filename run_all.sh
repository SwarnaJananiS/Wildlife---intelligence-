#!/bin/bash
# Runs the whole pipeline in order. Usage: bash run_all.sh
set -e
cd "$(dirname "$0")"
if [ ! -f data/raw/terrain.csv ]; then python3 make_demo_data.py; fi   # practice data only if no real data
if [ -f data/blackout/raw/core_reference/terrain.csv ]; then python3 blackout/clean.py > /dev/null; fi   # official core data (cleaned)
python3 preprocess.py
python3 train_model.py
node scripts/check_eta.js
node spread_data.js
python3 train_spread_model.py
node evaluate.js
node forecast_eval.js
echo ""
echo "Done! Open viewer/index.html in your browser."
