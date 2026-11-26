# Running the pipeline on Vulcan

These are the steps for running everything, from Mathlib declarations to a trained model, on the Alliance Vulcan cluster. `PLAN.md` explains the design and `HANDOFF.md` explains the code. Do every step from the **repo root** unless a step says otherwise.

> Status: the code has not been run yet; only a syntax check has been done. Run the local tests (step 0) before using any cluster time.

## Overview

| Step | What | Where | Script | Output |
|---|---|---|---|---|
| 0 | Local tests | laptop | `pytest training/tests` | — |
| 1 | One-time setup | login node | venvs + `.env` files | — |
| 2 | Extract declarations | CPU job | `setup_scripts/extract.sh` | `mathlib_declarations.jsonl` |
| 3 | Qwen embeddings | GPU array job | `setup_scripts/embedding_scripts/*` | `embeddings.npy`, `names.json` |
| 4 | Align declarations to embeddings | CPU job | `setup_scripts/filter_sort_decls.sh` | `mathlib_declarations.filtered.jsonl` |
| 5 | Build the two graphs | CPU job | `setup_scripts/build_graphs.sh` | `$GRAPH_DIR/{type,value}/…` |
| 6 | Timing runs | GPU job | `training/train.sbatch --maxNodes …` | seconds per query, memory |
| 7 | Full training | GPU job (requeues itself) | `training/train.sbatch` | `metrics.csv`, checkpoints |
| 8 | Read the results | anywhere | pandas | numbers to report |

If steps 2–3 have already been done (the collaborator's JSONL and the `outputs/embeddings_8b` embeddings exist), start at step 4.

---

## 0. Local tests (laptop, a few minutes on CPU)

```bash
pip install torch numpy scipy pytest      # in the repo's .venv
python -m pytest training/tests -q
```

What the tests cover:
- **Data handling:** name normalisation, the alignment check, helper grouping, cycles, the dependency order, and labels.
- **Correctness:** the prefix graph compared against a slow reference version, and a leakage test.
- **Model:** forward and backward passes for any set of relations, in both fp32 and bf16.
- **Runs:** short smoke runs in both `--targets` modes, and an exact-resume test.
- **Graph build:** `test_build_graphs_on_sample` runs LeanGraphSearch's builder on the local 806-record sample. It is skipped unless LeanGraphSearch's requirements (httpx, openai, …) are installed.

## 1. One-time setup (login node)

```bash
git clone --recurse-submodules <repo-url> lean-gnn-search && cd lean-gnn-search
mkdir -p logs setup_scripts/logs            # Slurm will not create log directories itself
```

**Environment files.** Copy each example and fill it in; `ls -a` shows these hidden files. All three are untracked by git. To keep everything inside the clone, put every path under `$WORK/outputs/` (ignored by git), and in `training/.env` set `RUN_DIR=$WORK/outputs/runs/$RUN_NAME` and `FINAL_DIR=$RUN_DIR`. Always run `sbatch` from the repo root, or Slurm writes logs to the directory you submitted from.

| File | Used by | Key variables |
|---|---|---|
| `setup_scripts/.env` | extract, filter, build_graphs | `VENV`, `EMB_DIR`, `DECLS`, `FILTERED`, `GRAPH_DIR` |
| `setup_scripts/embedding_scripts/.env` | embedding scripts | `VENV`, `MODEL_DIR`, `DATA`, `OUT_DIR` |
| `training/.env` | `train.sbatch` | `VENV`, `GRAPH_DIR`, `EMB_DIR`, `RUN_NAME`, `RUN_DIR`, `FINAL_DIR` |

`EMB_DIR` (setup + training) should be the same directory as `OUT_DIR` (embeddings), and `DECLS` the same file as `DATA`.

**Virtual environment.** One venv is used for everything: embeddings, filtering, the graph build and training.

1. Create it with `bash setup_scripts/embedding_scripts/setup_env.sh`.
2. Add the packages the graph build and training need:
   ```bash
   module load StdEnv/2023 python/3.11          # load the module BEFORE activating
   set -a; source setup_scripts/embedding_scripts/.env; set +a
   source $VENV/bin/activate
   which python                                 # must point into $VENV
   pip install --no-index scipy pydantic openai
   python -c "import sys; sys.path.insert(0,'LeanGraphSearch/src'); from leansearchv2.graph.artifact import build_graph_artifact; print('ok')"
   ```
3. Set `VENV` to the same path in all three `.env` files.

Notes:
- **Don't install `LeanGraphSearch/requirements.txt`.** It pins torch 2.6 and transformers 4.57, which would break the embedding versions. It also wants GPU search packages (cupy, cuvs) that aren't available on the cluster. The graph builder only imports numpy, scipy, pyyaml, pydantic, httpx and openai.
- **Load variables into your shell before using them.** The `.env` files are only loaded inside scripts. In an interactive shell, run `set -a; source <file>; set +a` before using `$VENV` and the other variables.
- **If `which python` shows the system Python** even though the prompt says `(main)`, a later `module load` has overridden the venv. Activate it again.

Compute nodes have no internet access, so download everything on the login node.

## 2. Extract Mathlib declarations (if not done)

This needs Mathlib and jixia built inside `LeanGraphSearch/external/`; see `LeanGraphSearch/REPRODUCING.md`.

```bash
sbatch --account=$ACCOUNT setup_scripts/extract.sh
```

- **Output:** `LeanGraphSearch/data/corpus/merged/mathlib_declarations.jsonl`. Copy or point `DECLS` and `DATA` at it.
- **Resources:** the time limit (12 h) and CPU count (16) are guesses; adjust them after the first run.

## 3. Embeddings (if not done)

Submit from **`setup_scripts/`** (the embedding scripts resolve paths relative to it):

```bash
cd setup_scripts
bash embedding_scripts/download_assets.sh                     # login node: model weights
sbatch --account=$ACCOUNT embedding_scripts/embed.sbatch --limit 500 --num-shards 1 --out-dir /tmp/smoke   # smoke test
sbatch --account=$ACCOUNT embedding_scripts/embed.sbatch     # 4 shards, one L40S each
# after all shards finish:
python embedding_scripts/merge.py --out-dir $OUT_DIR --num-shards 4
python embedding_scripts/check.py --dir $OUT_DIR
cd ..
```

A failed shard can be rerun with `--array=<k>`; each shard resumes from its own progress file.

## 4. Align declarations with the embeddings

```bash
sbatch --account=$ACCOUNT setup_scripts/filter_sort_decls.sh
```

This writes `$FILTERED`: the JSONL reordered to match the embeddings' `names.json` row for row, with each record cut down to the fields the graph needs.

**What to check in `logs/filter-decls-<job>.out`:**
- `N/N names found`.
- The job exits with code 0. It now **fails** if any name is missing or duplicated; the names are listed in `missing_names.txt`. Don't use `--allow-missing` for training data, because the rows would no longer line up with the embeddings.
- `names with numeric parts`: private declarations, which the old version of this script dropped.

## 5. Build the graphs

```bash
sbatch --account=$ACCOUNT setup_scripts/build_graphs.sh
```

**Output in `$GRAPH_DIR`:**
- `type/` and `value/`: each holds `graph_adjacency.npz`, `nodes.json`, `edges.json` and `edge_stats.json`.
- `node_meta.json`.
- `build_report.json`.

The job fails if the node order differs between the two graphs, the records, or the embeddings' `names.json`.

**Read `build_report.json`:**
- `references.*.resolved / items`: how many references point to a declaration in the graph. Unresolved references are dropped.
- **`core_probe`**: whether `Init` / `Std` / `Batteries` / `Lean` declarations, and names like `Eq` and `Nat`, are nodes.
  - If they are, consider `--query-module-prefix Mathlib` in training, so that only Mathlib theorems are queries.
  - If they aren't, nothing changes, but statements lose their edges to core constants.
- `kinds`: counts of theorems, definitions, instances, etc., split by `auto_generated`.

To print graph statistics and check alignment again:

```bash
python training/graph_data.py --graph-dir $GRAPH_DIR --emb-dir $EMB_DIR
```

## 6. Timing runs (do these before a full run)

Each run uses the lowest dependency levels of Mathlib (at least N declarations) and a separate run name:

```bash
RUN_NAME=time20k  sbatch --account=$ACCOUNT --time=0:30:00 training/train.sbatch --maxNodes 20000
RUN_NAME=time50k  sbatch --account=$ACCOUNT --time=1:00:00 training/train.sbatch --maxNodes 50000
RUN_NAME=time100k sbatch --account=$ACCOUNT --time=2:00:00 training/train.sbatch --maxNodes 100000
```

**What the logs show** (`logs/train_<job>.out`):
- `schedule:` gives node, unit, cycle and query counts.
  - Look at `largest_cycle_groups`. If it is huge, many theorems can't be queries.
  - `queries` is the number of training examples.
- `label counts` (end of epoch) reports:
  - `queries_without_labels`: queries that have no target lemmas and are skipped;
  - `simp_rewritten`: `X._simp_N` labels rewritten to `X`;
  - `helper_inlined`: helper declarations from a theorem's own proof that were looked through.
- Each progress line shows `s/q` (seconds per query) and peak GPU memory.
  - Plot seconds per query against `|K|` (the `pos` column in `metrics.csv`) to extrapolate to full Mathlib.
  - If memory gets close to 48 GB, reduce `--dim` or `--rounds`.

## 7. Full training

```bash
sbatch --account=$ACCOUNT training/train.sbatch              # uses RUN_NAME from training/.env
```

**How the job behaves:**
- **Time limit:** 10 minutes before the 24 h limit, Slurm signals the job. `train.py` saves a checkpoint and exits with code 75, and the script runs `scontrol requeue`. The requeued job resumes from `$RUN_DIR/ckpt.pt` and appends to the same log.
- **Run directory:** checkpoints go in `$SCRATCH`, which is purged periodically. When the run finishes, `ckpt*.pt`, `metrics.csv`, `heldout.json` and `jobs.txt` are copied to `$FINAL_DIR` on `/project`. Keep an eye on long runs.
- **Resubmitting** the same `RUN_NAME` resumes it, or exits immediately if `DONE` exists.
- **Settings are fixed for a run.** Changing a setting that affects results (relations, targets, dim, seed, …) for an existing run is refused. Use a new `RUN_NAME` instead.
- **Epochs:** `--epochs` defaults to 1. To train further, resubmit the same run with a larger `--epochs`; that's allowed.

**Useful `train.py` options** (append after `train.sbatch`):

| Option | Meaning |
|---|---|
| `--relations type_fwd,type_rev,value_fwd,value_rev` | which edge types and directions to use (`""` for none = no message passing) |
| `--targets theorems\|all` | score only human-written theorems, or every declaration |
| `--rounds 3 --dim 1024` | message-passing rounds and width |
| `--heldout-frac 0.05 --seed 0` | held-out test set (saved in `heldout.json`) |
| `--query-module-prefix Mathlib` | only theorems from these modules are queries |
| `--maxNodes N` | timing and debug subset |
| `--ckpt-every-steps 500 --ckpt-every-min 20` | checkpoint frequency |
| `--no-amp`, `--no-grad-ckpt` | turn off bf16 / gradient checkpointing (debugging) |

**Example experiment set** (one job each):

```bash
RUN_NAME=all4        sbatch --account=$ACCOUNT training/train.sbatch
RUN_NAME=fwd_only    sbatch --account=$ACCOUNT training/train.sbatch --relations type_fwd,value_fwd
RUN_NAME=no_mp       sbatch --account=$ACCOUNT training/train.sbatch --relations ""
RUN_NAME=all4_alltgt sbatch --account=$ACCOUNT training/train.sbatch --targets all
```

## 8. Reading the results

`metrics.csv` has one row per query. Each row is computed **before** the model trains on that query.

| Column | Meaning |
|---|---|
| `held_out` | 1 = test query (never trained on) |
| `pos` | size of the known set at that query, i.e. how many nodes were candidates |
| `n_labels`, `n_scored` | number of true lemmas and number of scored nodes |
| `r1`, `r10`, `r100` | recall@k: fraction of the true lemmas in the top k |
| `all10`, `all100` | 1 if *every* true lemma is in the top k |
| `mrr` | 1 / rank of the best-ranked true lemma |
| `ranks` | rank of every true lemma (`;`-separated); any other metric can be recomputed from this |
| `cos_*` | the same metrics for the Qwen-cosine baseline (essentially LeanSearchv2's dense retrieval) |

Ranks treat ties pessimistically: a lemma's rank is the number of scored nodes scoring at least as high as it.

```python
import pandas as pd
df = pd.read_csv("metrics.csv")
last = df[df.epoch == df.epoch.max()]
test = last[last.held_out == 1]
print(test[["r1", "r10", "r100", "all100", "mrr", "cos_r10", "cos_mrr"]].mean())  # headline numbers

# progress during training (training queries, 1000-query windows)
train = df[df.held_out == 0].reset_index(drop=True)
print(train.groupby(train.index // 1000)[["loss", "r10", "cos_r10"]].mean())

# the candidate pool grows during an epoch, so compare at similar |K|
df["K_bucket"] = pd.cut(df.pos, 10)
print(df.groupby("K_bucket", observed=True)[["r10", "cos_r10"]].mean())
```

**Reporting:**
- Quote held-out metrics next to the cosine baseline on the same queries.
- Within one epoch, the queries the model sees early are scored against a smaller pool, so raw training curves are biased upwards early on. Compare by `pos` bucket.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Job fails immediately, with no log | `logs/` doesn't exist in the submit directory |
| `FAIL: graph (…) and embeddings (…) differ` | rows are misaligned. Rerun step 4 against the same `names.json` the embeddings were made from, then step 5 |
| `… was made with different settings` | resuming a run with changed options; use a new `RUN_NAME` |
| `epoch order differs from the checkpoint's` | schedule code or graph changed under a running run; start a new run |
| `units unreachable: condensed graph has a cycle` | bug in the schedule; this should be impossible |
| `addmm_sparse_dense not implemented for BFloat16` | a sparse matmul ran under autocast; all of them should go through `infer._spmm` |
| CUDA out of memory at large `pos` | lower `--dim`, `--rounds` or `--head-hidden`, and make sure gradient checkpointing is on |
