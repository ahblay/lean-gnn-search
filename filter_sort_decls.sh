#!/bin/bash
#SBATCH --job-name=filter-decls
#SBATCH --account=aip-kacsmar
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=filter-decls-%j.out

set -euo pipefail

module load python/3.11
source "$VENV/bin/activate"

echo "Started: $(date)"
python "filter_sort_decls.py" \
  --decls "LeanGraphSearch/data/corpus/merged/mathlib_declarations.jsonl" \
  --names "../outputs/embeddings_8b/names.json" \
  --out "LeanGraphSearch/data/corpus/merged/mathlib_declarations.filtered.jsonl" \
  --missing-out "LeanGraphSearch/data/corpus/merged/missing_names.txt"
  # To also slim records, add a trailing backslash above and uncomment:
  # --keep name kind isProp module auto_generated typeReferences valueReferences

echo "Finished: $(date)"
ls -lh "LeanGraphSearch/data/corpus/merged"
