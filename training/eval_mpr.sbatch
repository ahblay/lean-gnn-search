#!/bin/bash
# Scores checkpoints on MathlibMPR (step 3 of 3 of the benchmark evaluation; see RUNNING.md).
# Submit from the repo root, with the checkpoints as arguments:
#   sbatch --account=$ACCOUNT training/eval_mpr.sbatch outputs/runs/A/ckpt_epoch4.pt outputs/runs/B/ckpt_epoch1.pt
# Optional: MPR_DIR (default outputs/mpr), MPR_OUT (default $MPR_DIR/results).
#SBATCH --job-name=eval-mpr
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=logs/eval_mpr_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set -a; source training/.env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MPR_DIR="${MPR_DIR:-outputs/mpr}"

python training/eval_mpr.py --graph-dir "$GRAPH_DIR" --emb-dir "$EMB_DIR" --mpr-dir "$MPR_DIR" \
  --out "${MPR_OUT:-$MPR_DIR/results}" --ckpt "$@"
