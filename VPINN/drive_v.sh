#!/bin/bash
# usage: ./drive_v.sh <jobs_V_*.json> <nworkers> [threads-per-worker]
# Mirrors ../drive.sh. Jobs whose result file already exists are skipped, so an
# interrupted sweep is resumed by re-running the same command.
JOBS=$1; NW=${2:-3}; TH=${3:-2}
python3 -c "import json; print('\n'.join(json.load(open('$JOBS'))))" \
  | xargs -P $NW -I{} env OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH \
      python3 ablation_V.py run1 $JOBS {} --threads $TH
echo "ALL DONE $JOBS"
