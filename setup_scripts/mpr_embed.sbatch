#!/bin/bash
#SBATCH --job-name=mpr-embed
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --output=logs/mpr-embed-%j.out
# Qwen-embeds the MathlibMPR records (step 2 of 3 of the benchmark evaluation), with the same
# encode.py, model and settings as the Mathlib embeddings.
# Submit from the repo root, after mpr_extract.sh:
#   sbatch --account=$ACCOUNT setup_scripts/mpr_embed.sbatch
# Optional: MPR_DIR=outputs/mpr_smoke sbatch ...  (default outputs/mpr)

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
set -a; source setup_scripts/embedding_scripts/.env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
MPR_DIR="$(cd "${MPR_DIR:-outputs/mpr}" && pwd)"

rm -rf "$MPR_DIR/emb"   # tiny; always recompute so it matches records.jsonl
python setup_scripts/embedding_scripts/encode.py \
  --input "$MPR_DIR/records.jsonl" --out-dir "$MPR_DIR/emb" --model "$MODEL_DIR" \
  --batch-size 16 --max-seq-length 2048 --num-shards 1 --shard 0
echo "embeddings in $MPR_DIR/emb/shard_0_of_1/"
