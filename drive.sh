#!/bin/bash
# usage: drive.sh <jobs.json> <nworkers>
JOBS=$1; NW=${2:-2}
python3 -c "import json,sys; print('\n'.join(json.load(open('$JOBS')).keys()))" \
  | xargs -P $NW -I{} env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_one.py $JOBS {}
echo "ALL DONE $JOBS"
