#!/bin/bash
# Submit from the repo root:
#   sbatch --account=$ACCOUNT embedding_scripts/embed.sbatch
# Rerun one failed shard:     sbatch --account=$ACCOUNT --array=2 embedding_scripts/embed.sbatch
# Extra args go to encode.py: sbatch ... embedding_scripts/embed.sbatch --limit 500 --num-shards 1 --out-dir /some/test/dir
#SBATCH --job-name=embed
#SBATCH --array=0-3
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/embed_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR/embedding_scripts"
set -a; source .env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes have no internet
NUM_SHARDS=4                                     # must match --array=0-3

mkdir -p "$OUT_DIR"
git rev-parse HEAD > "$OUT_DIR/git_commit.txt"   # which code produced these embeddings
nvidia-smi --query-gpu=name,memory.total --format=csv

python encode.py \
  --input "$DATA" --out-dir "$OUT_DIR" --model "$MODEL_DIR" \
  --batch-size 16 --max-seq-length 2048 \
  --num-shards "$NUM_SHARDS" --shard "$SLURM_ARRAY_TASK_ID" \
  "$@"
