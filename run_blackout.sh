#!/bin/bash
# THE BLACKOUT bonus mission. Usage: bash run_blackout.sh
# Needs the organisers' pack unzipped into data/blackout/raw/ (thermal_packets.csv, ..., core_reference/).
set -e
cd "$(dirname "$0")"
if [ ! -f data/blackout/raw/thermal_packets.csv ]; then
  echo "Put the Blackout dataset files in data/blackout/raw/ first."; exit 1
fi
python3 blackout/clean.py
python3 -m blackout.run
echo ""
echo "Done! Forecasts: output/blackout/forecasts_BLIND01.csv and forecasts_BLIND02.csv"
echo "Open viewer/blackout.html in your browser."
