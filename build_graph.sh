#!/bin/bash
#SBATCH --job-name=lgs-build-graph
#SBATCH --account=aip-kacsmar
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/build_graph_%j.out
#SBATCH --error=logs/build_graph_%j.err

# Builds the forward-dependency graph used by LeanGraphSearch.
# CPU only: no GPU, no LLM calls, no embedding computation.
# Run inside an allocation:  bash build_graph.sh      (e.g. after salloc)
# Or submit as a job:        mkdir -p logs && sbatch build_graph.sh

module load python/3.11
source $VENV/bin/activate
cd ~/projects/aip-kacsmar/sefeldma/leanGNNsearch/lean-gnn-search/LeanGraphSearch

python -m leansearchv2.graph.build \
  --records-source "$PWD/data/corpus/merged/mathlib_declarations.filtered.jsonl" \
  --output-dir "$PWD/data/graph/dep_only" \
  --dep-weight 1 --rev-dep-weight 0 --same-module-weight 0 \
  --co-premise-weight 0 --dependency-source jixia_merged_jsonl
