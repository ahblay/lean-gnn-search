#!/bin/bash
#SBATCH --job-name=build-graphs
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --output=logs/build-graphs-%j.out
# Builds the typeRef and valueRef graphs with LeanGraphSearch's builder (CPU only).
# Run after filter_sort_decls.sh. Submit from the repo root:
#   mkdir -p logs && sbatch --account=$ACCOUNT setup_scripts/build_graphs.sh

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
set -a; source "$REPO_ROOT/setup_scripts/.env"; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u

echo "Started: $(date)"
python "$REPO_ROOT/setup_scripts/build_graphs.py" \
  --records "$FILTERED" \
  --out-dir "$GRAPH_DIR" \
  --emb-names "$EMB_DIR/names.json"
echo "Finished: $(date)"
