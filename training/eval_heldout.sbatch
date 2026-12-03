#!/bin/bash
# Scores held-out training queries in the training (prefix) and MathlibMPR (full library) settings.
# Submit from the repo root, with the checkpoints as arguments:
#   sbatch --account=$ACCOUNT training/eval_heldout.sbatch outputs/runs/A/ckpt_epoch3.pt outputs/runs/B/ckpt_epoch3.pt
# Optional: HELDOUT_OUT (default outputs/heldout_eval), HELDOUT_N (default 200 queries).
#SBATCH --job-name=eval-heldout
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=logs/eval_heldout_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set -a; source training/.env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python training/eval_heldout.py --graph-dir "$GRAPH_DIR" --emb-dir "$EMB_DIR" \
  --out "${HELDOUT_OUT:-outputs/heldout_eval}" --n "${HELDOUT_N:-200}" --ckpt "$@"
