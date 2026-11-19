#!/bin/bash
#SBATCH --job-name=filter-decls
#SBATCH --account=aip-kacsmar
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=filter-decls-%j.out

set -euo pipefail

# ---- Paths: adjust these to your layout ------------------------------------
REPO=/home/sefeldma/projects/aip-kacsmar/sefeldma/leanGNNsearch/lean-gnn-search
VENV=$REPO/.venv
SCRIPT=$REPO/scripts/filter_sort_decls.py
DECLS=$REPO/LeanGraphSearch/data/corpus/merged/mathlib_declarations.jsonl
NAMES=$REPO/data/names.json
OUTDIR=$REPO/data/filtered
# -----------------------------------------------------------------------------

module load python/3.11
source "$VENV/bin/activate"
mkdir -p "$OUTDIR"

echo "Started: $(date)"
python "$SCRIPT" \
  --decls "$DECLS" \
  --names "$NAMES" \
  --out "$OUTDIR/mathlib_declarations.filtered.jsonl" \
  --missing-out "$OUTDIR/missing_names.txt"
  # To also slim records, add a trailing backslash above and uncomment:
  # --keep name kind isProp module auto_generated typeReferences valueReferences

echo "Finished: $(date)"
ls -lh "$OUTDIR"
