#!/bin/bash
#SBATCH --job-name=mpr-extract
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/mpr-extract-%j.out
# Runs jixia on the 69 MathlibMPR statements (step 1 of 3 of the benchmark evaluation).
# Submit from the repo root:  mkdir -p logs && sbatch --account=$ACCOUNT setup_scripts/mpr_extract.sh
# Extra args go to mpr_extract.py, e.g. a smoke test:  ... setup_scripts/mpr_extract.sh --limit 2 --out-dir outputs/mpr_smoke

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
set -a; source setup_scripts/.env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export ELAN_HOME="${ELAN_HOME:-$HOME/.elan}"
source "$ELAN_HOME/env"
export XDG_CACHE_HOME="${XDG_CACHE_HOME_LEAN:-${XDG_CACHE_HOME:-$HOME/.cache}}"
export PYTHONUNBUFFERED=1

python setup_scripts/mpr_extract.py --out-dir "$REPO_ROOT/outputs/mpr" --workers "${SLURM_CPUS_PER_TASK:-4}" "$@"
