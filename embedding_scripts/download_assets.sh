#!/bin/bash
# Run on the Vulcan login node after setup_env.sh:  bash embedding_scripts/download_assets.sh
set -euo pipefail
cd "$(dirname "$0")"
set -a; source .env; set +a
set +u; module load StdEnv/2023 python/3.11; source "$VENV/bin/activate"; set -u

# Same model snapshot LeanGraphSearch pins (LeanGraphSearch/assets.lock.json)
hf download Qwen/Qwen3-Embedding-8B \
  --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af \
  --local-dir "$MODEL_DIR"

if [ -f "$DATA" ]; then
  echo "input OK: $DATA ($(wc -l < "$DATA") rows)"
else
  echo "MISSING input: $DATA  (scp the collaborator's mathlib_declarations.jsonl there)"
fi
