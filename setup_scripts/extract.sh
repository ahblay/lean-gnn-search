#!/bin/bash
#SBATCH --job-name=jixia-extract
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/extract-%j.out
# Runs jixia over Mathlib and merges the result into data/corpus/merged/mathlib_declarations.jsonl.
# Submit from the repo root:  mkdir -p logs && sbatch --account=$ACCOUNT setup_scripts/extract.sh
# The time limit is a guess; adjust once a run has been timed.

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
set -a; source "$REPO_ROOT/setup_scripts/.env"; set +a
LGS_DIR="${LGS_DIR:-$REPO_ROOT/LeanGraphSearch}"
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export ELAN_HOME="${ELAN_HOME:-$HOME/.elan}"   # set in setup_scripts/.env to keep Lean inside the clone
source "$ELAN_HOME/env"
export XDG_CACHE_HOME="${XDG_CACHE_HOME_LEAN:-${XDG_CACHE_HOME:-$HOME/.cache}}"
cd "$LGS_DIR"
export PYTHONPATH="$LGS_DIR/src${PYTHONPATH:+:$PYTHONPATH}"   # leansearchv2 is not pip-installed

python -m leansearchv2.corpus.jixia_extract \
  --mathlib-dir "$PWD/external/Mathlib4" \
  --workdir "$PWD/data/corpus" \
  --jixia-bin "$PWD/external/jixia/.lake/build/bin/jixia" \
  --workers "${SLURM_CPUS_PER_TASK:-4}"

python -m leansearchv2.corpus.merge_to_jsonl --workdir "$PWD/data/corpus"
