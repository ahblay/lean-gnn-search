#!/bin/bash
# train.sbatch, but runs train_filtered.py (the graph without tactic declarations).
# Submit from the repo root (logs/ must exist), with its own RUN_NAME:
#   RUN_NAME=<name> sbatch --account=$ACCOUNT training/train_filtered.sbatch --epochs 10 ...
# Extra args go to train_filtered.py (the same options as train.py).
#SBATCH --job-name=lean-gnn-filtered
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# training/.env should use RUN_NAME=${RUN_NAME:-...}, so `RUN_NAME=x sbatch ...` picks the run directory
set -a; source training/.env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export PYTHONUNBUFFERED=1

mkdir -p "$RUN_DIR"
if [ -f "$RUN_DIR/DONE" ]; then echo "$RUN_DIR already finished"; exit 0; fi
echo "$(date) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} commit $(git rev-parse HEAD)" >> "$RUN_DIR/jobs.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv

python training/train_filtered.py --graph-dir "$GRAPH_DIR" --emb-dir "$EMB_DIR" --run-dir "$RUN_DIR" "$@" &
PID=$!
# Slurm sends USR1 to this shell 10 min before the time limit; pass it on so train.py checkpoints.
trap 'echo "$(date) got USR1, forwarding"; kill -USR1 $PID 2>/dev/null || true' USR1
# `wait` returns early when a trapped signal arrives, so keep waiting until python exits.
set +e
while true; do
  wait $PID; CODE=$?
  kill -0 $PID 2>/dev/null || break
done
set -e

if [ "$CODE" -eq 75 ]; then
  echo "$(date) checkpoint saved, requeueing"
  scontrol requeue "$SLURM_JOB_ID"
elif [ "$CODE" -eq 0 ] && [ -f "$RUN_DIR/DONE" ]; then
  mkdir -p "$FINAL_DIR"
  if [ "$(cd "$RUN_DIR" && pwd -P)" = "$(cd "$FINAL_DIR" && pwd -P)" ]; then
    echo "$(date) finished; results are in $RUN_DIR"
  else
    cp "$RUN_DIR"/ckpt*.pt "$RUN_DIR"/metrics.csv "$RUN_DIR"/heldout.json "$RUN_DIR"/jobs.txt "$FINAL_DIR"/
    echo "$(date) finished; copied results to $FINAL_DIR"
  fi
else
  echo "$(date) train_filtered.py exited with code $CODE"
  exit "$CODE"
fi
