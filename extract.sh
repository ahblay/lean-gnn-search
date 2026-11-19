#!/bin/bash
#SBATCH --account=aip-kacsmar
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=extract-%j.out

module load python/3.11
source $VENV/bin/activate
source ~/.elan/env
cd ~/projects/aip-kacsmar/sefeldma/leanGNNsearch/lean-gnn-search/LeanGraphSearch

python -m leansearchv2.corpus.jixia_extract \
  --mathlib-dir "$PWD/external/Mathlib4" \
  --workdir "$PWD/data/corpus" \
  --jixia-bin "$PWD/external/jixia/.lake/build/bin/jixia" \
  --workers $SLURM_CPUS_PER_TASK

python -m leansearchv2.corpus.merge_to_jsonl --workdir "$PWD/data/corpus"
