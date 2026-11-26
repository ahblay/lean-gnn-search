#!/bin/bash
#SBATCH --job-name=filter-decls
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=logs/filter-decls-%j.out
# Reorders the jixia JSONL to match the embeddings' names.json, row for row.
# Submit from the repo root (logs/ must exist):
#   mkdir -p logs && sbatch --account=$ACCOUNT setup_scripts/filter_sort_decls.sh

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
set -a; source "$REPO_ROOT/setup_scripts/.env"; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u

echo "Started: $(date)"
python "$REPO_ROOT/setup_scripts/filter_sort_decls.py" \
  --decls "$DECLS" \
  --names "$EMB_DIR/names.json" \
  --out "$FILTERED" \
  --missing-out "$(dirname "$FILTERED")/missing_names.txt" \
  --keep name kind isProp auto_generated module typeReferences valueReferences
echo "Finished: $(date)"
ls -lh "$(dirname "$FILTERED")"
