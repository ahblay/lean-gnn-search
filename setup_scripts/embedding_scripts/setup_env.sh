#!/bin/bash

set -euo pipefail # halt script on failures
cd "$(dirname "$0")" # cd to embedding_scripts/ (this script's own directory)
set -a; source .env; set +a # export all environment vars from .env
set +u; module load StdEnv/2023 python/3.11; set -u # load python module (Lmod can trip set -u)
mkdir -p "$WORK" "$HF_HOME" ../logs # create directories for the main project, data, and logs

# create and activate virtual env
virtualenv --no-download "$VENV"
set +u; source "$VENV/bin/activate"; set -u

# instal dependencies and requirements
pip install --no-index --upgrade pip
pip install --no-index torch numpy
pip install -r embedding_requirements.txt

# check import success
python -c "import torch, transformers, sentence_transformers as st; print('torch', torch.__version__, '| transformers', transformers.__version__, '| st', st.__version__)"