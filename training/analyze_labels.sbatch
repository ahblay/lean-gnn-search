#!/bin/bash
# Training gold-set distribution vs MathlibMPR (CPU only). Submit from the repo root:
#   sbatch --account=$ACCOUNT training/analyze_labels.sbatch [--per-problem outputs/mpr/results/per_problem.jsonl]
# Optional: LABELS_OUT (default outputs/label_analysis).
#SBATCH --job-name=analyze-labels
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=0:30:00
#SBATCH --output=logs/labels_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set -a; source training/.env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export PYTHONUNBUFFERED=1

python training/analyze_labels.py --graph-dir "$GRAPH_DIR" --out "${LABELS_OUT:-outputs/label_analysis}" "$@"
