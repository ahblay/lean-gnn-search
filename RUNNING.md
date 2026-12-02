# Running the pipeline on Vulcan

These are the steps for running everything, from Mathlib declarations to a trained model, on the Alliance Vulcan cluster. `PLAN.md` explains the design and `HANDOFF.md` explains the code. Do every step from the **repo root** unless a step says otherwise.

> Status: steps 2–3 (extraction and embeddings) have run on Vulcan. Step 4 needs a de-duplication step for the full extraction (see step 4). Steps 5–7 haven't run on the cluster yet.

## Overview

| Step | What | Where | Script | Output |
|---|---|---|---|---|
| 0 | Local tests | laptop | `pytest training/tests` | — |
| 1 | One-time setup | login node | venv + `.env` files | — |
| 2 | Extract declarations | login node + CPU job | `setup_scripts/extract.sh` | `mathlib_declarations.jsonl` |
| 3 | Qwen embeddings | login node + GPU array job | `setup_scripts/embedding_scripts/*` | `embeddings.npy`, `names.json` |
| 4 | Align declarations to embeddings | CPU job | `setup_scripts/filter_sort_decls.sh` | `mathlib_declarations.filtered.jsonl` |
| 5 | Build the two graphs | CPU job | `setup_scripts/build_graphs.sh` | `$GRAPH_DIR/{type,value}/…` |
| 6 | Timing runs | GPU job | `training/train.sbatch --maxNodes …` | seconds per query, memory |
| 7 | Full training | GPU job (requeues itself) | `training/train.sbatch` | `metrics.csv`, checkpoints |
| 8 | Read the results | anywhere | pandas | numbers to report |
| 9 | MathlibMPR benchmark | CPU job + 2 GPU jobs | `setup_scripts/mpr_*`, `training/eval_mpr.sbatch` | `outputs/mpr/results/summary.md` |

If you already have a JSONL **and embeddings made from that exact JSONL**, skip steps 2–3 and start at step 4. Embeddings from a different extraction (another Mathlib version, or another run of jixia) don't line up row for row, and step 4 will fail.

### Cluster basics that trip people up

- **Compute nodes have no internet.** Download everything (packages, Mathlib cache, model weights) on the login node. A job that needs a download will fail.
- **Login nodes kill memory-hungry processes.** If a command ends with just `Killed` and no Python traceback, it ran out of memory. Run it inside a job instead: `srun --account=$ACCOUNT --mem=32G --time=0:30:00 <command>`.
- **Where you submit from matters.** Slurm resolves `--output=logs/...` against the directory you ran `sbatch` from, and doesn't create `logs/`. If that directory is missing, the job fails with no log at all.
- **Placeholders.** `<jobid>`, `<k>` and similar in this file are placeholders. Replace them with real values or a wildcard (`logs/embed_*.out`); typed literally, bash reads `<` as a redirect and fails with `No such file or directory`.
- **Keep everything inside the clone.** Put every output path under `$WORK/outputs/`, which git ignores, so nothing leaks into the parent directory or your home directory. `git pull` stays safe: `outputs/`, `logs/`, the `.env` files and `LeanGraphSearch/{data,external}/` are all ignored.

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

Two `sparse CSR tensor support is in beta` / invariant-check warnings are expected and harmless.

## 1. One-time setup (login node)

```bash
git clone --recurse-submodules <repo-url> lean-gnn-search && cd lean-gnn-search
mkdir -p logs setup_scripts/logs            # Slurm does not create log directories
```

### Environment files

There are three, one per group of scripts. Each has a tracked `.env.example` next to it. Copy it and edit the copy:

```bash
cp setup_scripts/.env.example setup_scripts/.env
cp setup_scripts/embedding_scripts/.env.example setup_scripts/embedding_scripts/.env
cp training/.env.example training/.env
nano setup_scripts/.env                     # or vim; Ctrl+O, Enter, Ctrl+X saves and exits nano
```

| File | Used by | Key variables |
|---|---|---|
| `setup_scripts/.env` | extract, filter, build_graphs | `ACCOUNT`, `WORK`, `VENV`, `EMB_DIR`, `DECLS`, `FILTERED`, `GRAPH_DIR`, `ELAN_HOME`, `XDG_CACHE_HOME_LEAN` |
| `setup_scripts/embedding_scripts/.env` | embedding scripts | `VENV`, `MODEL_DIR`, `DATA`, `OUT_DIR` |
| `training/.env` | `train.sbatch` | `VENV`, `GRAPH_DIR`, `EMB_DIR`, `RUN_NAME`, `RUN_DIR`, `FINAL_DIR` |

Rules:
- **Files starting with `.` are hidden.** Use `ls -a` to see them.
- **The lines are settings, not commands.** Edit them in a text editor; don't paste `DECLS=...` into the shell prefixed by a file name.
- **Keep paths consistent across files.** `VENV` is the same in all three. `EMB_DIR` (setup and training) is the same directory as `OUT_DIR` (embeddings). `DECLS` is the same file as `DATA`. `GRAPH_DIR` is the same in setup and training.
- **Keep everything in the clone.** Put every path under `$WORK/outputs/`. In `training/.env`, set `RUN_DIR=$WORK/outputs/runs/$RUN_NAME` and `FINAL_DIR=$RUN_DIR`.
- **Scripts load the `.env` files themselves, but your shell doesn't.** Before using `$VENV`, `$ACCOUNT` or the others interactively, run `set -a; source <file>; set +a`. A plain `source` doesn't export them, and without either, `--account=$ACCOUNT` expands to nothing.

### Virtual environment

One venv is used for everything: embeddings, filtering, the graph build and training.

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

Notes:
- **Don't install `LeanGraphSearch/requirements.txt`.** It pins torch 2.6 and transformers 4.57, which would break the embedding versions. It also wants GPU search packages (cupy, cuvs) that aren't on the cluster, so pip fails on `cupy-cuda12x`; when it fails, nothing from the file is installed. The graph builder only imports numpy, scipy, pyyaml, pydantic, httpx and openai.
- **`module load` after activation overrides the venv.** If `which python` shows the system Python even though the prompt says `(main)`, run `source $VENV/bin/activate` again. `pip list` printing nothing is the same symptom.
- **`/bin/activate: No such file`** means `$VENV` is empty: source the `.env` file first.
- **LeanGraphSearch isn't pip-installed.** Scripts that use it add `LeanGraphSearch/src` to the Python path themselves. For your own one-off commands, use `PYTHONPATH=LeanGraphSearch/src python ...`.

## 2. Extract Mathlib declarations (if needed)

This runs jixia over every Mathlib file. It needs Mathlib and jixia inside `LeanGraphSearch/external/`, and the Lean toolchain. Do the setup on the login node (it needs internet), from the repo root:

```bash
set -a; source setup_scripts/.env; set +a

# 1. Pinned Mathlib and jixia sources (not in git)
(cd LeanGraphSearch && python scripts/prepare_dependencies.py --download --only mathlib jixia)

# 2. The Lean toolchain manager (elan), installed inside the clone.
#    --no-modify-path stops it from editing ~/.bashrc.
export ELAN_HOME=$WORK/outputs/elan
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
  | sh -s -- -y --no-modify-path --default-toolchain none
source $ELAN_HOME/env && elan --version

# 3. Mathlib's precompiled files (several GB; avoids an hours-long build)
cd LeanGraphSearch/external/Mathlib4
XDG_CACHE_HOME=$WORK/outputs/cache lake exe cache get

# 4. Build jixia (a few minutes)
cd ../jixia && lake build
ls .lake/build/bin/jixia                    # must exist
cd ../../..                                 # back to the repo root

# 5. Extract
sbatch --account=$ACCOUNT setup_scripts/extract.sh
```

Notes:
- **`ELAN_HOME` and `XDG_CACHE_HOME_LEAN` must be in `setup_scripts/.env`** (see `.env.example`). `extract.sh` reads them; without them it looks for `~/.elan` and fails.
- **In every new terminal, `export ELAN_HOME=$WORK/outputs/elan` before running `lake` or `lean`.** Otherwise elan falls back to `~/.elan` and downloads a toolchain into your home directory.
- **The elan installer may print a `getpwuid` warning and an `rmdir` message.** Both are harmless; check with `elan --version`.
- **If the login node complains about load during `lake build`**, build inside `salloc --account=$ACCOUNT --cpus-per-task=4 --time=1:00:00`.
- **Timing:** with 16 CPUs, 7520 files took about 1.5 h, plus about 4 min to merge. The job resumes and skips finished files if resubmitted.
- **Check the result.** The log should end with `err=0` and `Wrote N rows`, and `wc -l` on the output should give the same N (about 498k for the pinned Mathlib).
- **Output:** `LeanGraphSearch/data/corpus/merged/mathlib_declarations.jsonl`. It's already inside the clone and ignored by git, so point `DECLS` (in `setup_scripts/.env`) and `DATA` (in `embedding_scripts/.env`) at it rather than copying it.
- **Scope:** only files under `Mathlib/` are extracted. Core declarations (`Init`, `Std`, `Batteries`, `Lean`, e.g. `Nat.add`, `Eq`) aren't nodes, so references to them are dropped when the graph is built.
- **New extraction means new embeddings.** Embeddings must be made from the exact JSONL you use, so step 3 has to be redone after every extraction.

## 3. Embeddings (if needed)

Submit from **`setup_scripts/`** (the embedding scripts resolve paths relative to it, and their logs go to `setup_scripts/logs/`):

```bash
cd setup_scripts
set -a; source embedding_scripts/.env; set +a

# 1. Model weights, on the login node (about 16 GB; compute nodes can't download them)
bash embedding_scripts/download_assets.sh   # ends with "input OK: … (N rows)" if DATA is set correctly
ls $MODEL_DIR                               # must exist before submitting any job

# 2. Smoke test: one task, 500 rows
sbatch --account=$ACCOUNT --array=0 embedding_scripts/embed.sbatch --limit 500 --num-shards 1 --out-dir $WORK/outputs/smoke
tail -n 5 logs/embed_*_0.out                # should end with "shard 0 complete"
ls $WORK/outputs/smoke/shard_0_of_1/        # embeddings.npy, names.json, progress.json

# 3. Full run: 4 shards, one L40S each
sbatch --account=$ACCOUNT embedding_scripts/embed.sbatch
squeue -u $USER
grep -L "complete" logs/embed_*.out         # lists logs of shards that did NOT finish

# 4. Merge and check (login node; a few minutes)
python embedding_scripts/merge.py --out-dir $OUT_DIR --num-shards 4
python embedding_scripts/check.py --dir $OUT_DIR
cd ..
```

Notes:
- **Pass `--array=0` for the smoke test.** Without it, Slurm also starts tasks 1–3, which embed nothing and waste GPU allocations.
- **Don't reuse an output directory.** If `OUT_DIR` already holds embeddings from another JSONL, use a new directory (e.g. `outputs/embeddings_8b_v2`) and update `EMB_DIR` in both `setup_scripts/.env` and `training/.env`.
- **A failed shard can be rerun with `--array=<k>`;** it resumes from its own progress file.
- **`merge.py`** checks that every shard finished, that they cover consecutive rows, and that every vector has unit length. It writes `embeddings.npy` (float16), `names.json` and `meta.json` to `$OUT_DIR`. The `shard_*` folders can be deleted once `check.py` passes.
- **`check.py`** additionally checks for NaN or all-zero rows, and prints nearest neighbours for three random declarations as a sanity check. It processes rows in chunks; older versions loaded the whole matrix in float32 (about 8 GB) and got killed on the login node.

## 4. Align declarations with the embeddings

```bash
sbatch --account=$ACCOUNT setup_scripts/filter_sort_decls.sh
tail -n 20 logs/filter-decls-*.out
```

This writes `$FILTERED`: the JSONL reordered to match the embeddings' `names.json` row for row, with each record cut down to the fields the graph needs. Takes about 3 minutes.

**What to check in the log:**
- `N/N names found`.
- The job exits with code 0. It **fails** if any name is missing or duplicated; missing names are listed in `missing_names.txt`. Don't use `--allow-missing` for training data, because the rows would no longer line up with the embeddings.
- `names with numeric parts`: private declarations (about 70k in full Mathlib), which an old version of this script dropped.

**Duplicate names.** The full Mathlib extraction contains a few hundred names that appear twice (863 for the pinned version). The filter then ends with `FAIL: 0 missing and N duplicate/invalid names`, because the embeddings still have a row for every copy. Graph edges refer to declarations by name, so only one copy can be a node. Drop the extra rows from the embeddings, keeping the first occurrence (the filter keeps the same one), then point `EMB_DIR` at the result and rerun the filter:

```bash
python setup_scripts/embedding_scripts/dedupe.py --in-dir $EMB_DIR --out-dir ${EMB_DIR}_dedup
# set EMB_DIR=..._dedup in setup_scripts/.env AND training/.env, then:
sbatch --account=$ACCOUNT setup_scripts/filter_sort_decls.sh   # now N/N found, exit 0
```

`dedupe.py` works in chunks, so it is fine on the login node.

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
- **Run directory:** checkpoints, `metrics.csv` and the rest go in `$RUN_DIR`. With the in-clone setup from step 1 (`FINAL_DIR=$RUN_DIR`), they stay there. If you point `RUN_DIR` at `$SCRATCH` instead (faster, but purged periodically), the script copies `ckpt*.pt`, `metrics.csv`, `heldout.json` and `jobs.txt` to `$FINAL_DIR` when the run finishes.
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

## 9. MathlibMPR benchmark (LeanGraphSearch)

This scores trained checkpoints on LeanGraphSearch's MathlibMPR: 69 theorems from recent Mathlib PRs, each with the premises its real proof used. The metric is LeanGraphSearch's own (group Recall@k and Covered@k, k = 5…50). Each problem is queried against the **whole** library, with the Qwen-cosine baseline on the same candidates.

- Most benchmark theorems aren't in our pinned Mathlib. Any that are get removed from K, along with their helpers and everything that depends on them. The summary also reports the "not in snapshot" subset separately.
- 21 statement files define new declarations before the main theorem, from the same PR. These are added to K with their own edges, as in training.
- Unextracted problems count as misses.

```bash
mkdir -p logs
set -a; source setup_scripts/.env; set +a

# 1. jixia on the 69 statements (CPU; needs the Lean setup from step 2)
sbatch --account=$ACCOUNT setup_scripts/mpr_extract.sh
#    -> outputs/mpr/records.jsonl, outputs/mpr/extract_report.json (check for failures)

# 2. Qwen embeddings of those records (GPU, a few minutes)
sbatch --account=$ACCOUNT setup_scripts/mpr_embed.sbatch

# 3. Score any number of checkpoints (GPU)
sbatch --account=$ACCOUNT training/eval_mpr.sbatch outputs/runs/<run>/ckpt_epoch4.pt [more ckpts...]
#    -> outputs/mpr/results/summary.md, summary.json, per_problem.jsonl
```

- Steps 1 and 2 only need to run once. Step 3 can be rerun for new checkpoints. Use `MPR_OUT=outputs/mpr/results_<name>` so earlier results aren't overwritten.
- `per_problem.jsonl` holds, for each problem and model, the rank of every gold premise and the top 20 retrieved names.
- **Recall ceiling:** a gold premise that is a definition, or isn't in the graph, can never be retrieved, because the model only ranks theorems. `summary.md` shows the resulting ceiling.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Job fails immediately, with no log | `logs/` doesn't exist in the submit directory |
| `-bash: <something>: No such file or directory` on a command containing `<…>` | a placeholder typed literally; replace it with a real value or `*` |
| `/bin/activate: No such file` | `$VENV` is empty; `set -a; source <.env>; set +a` first |
| `which python` shows the system Python inside the venv | `module load` ran after activation; activate again |
| pip fails on `cupy-cuda12x` | you installed `LeanGraphSearch/requirements.txt`; don't (step 1) |
| `No module named 'leansearchv2'` | `LeanGraphSearch/src` isn't on the Python path; use `PYTHONPATH=LeanGraphSearch/src` |
| `Killed` with no traceback | out of memory on the login node; run it under `srun --mem=32G` |
| Embedding job fails loading the model | weights not downloaded; run `download_assets.sh` on the login node |
| `TypeError: sequence item …: expected str instance, int found` | old code joining a Lean name with integer parts; pull the latest version |
| `FAIL: … duplicate/invalid names` in step 4 | duplicate names in the JSONL; run `dedupe.py` (step 4) |
| `FAIL: graph (…) and embeddings (…) differ` | rows are misaligned. Rerun step 4 against the same `names.json` the embeddings were made from, then step 5 |
| `… was made with different settings` | resuming a run with changed options; use a new `RUN_NAME` |
| `epoch order differs from the checkpoint's` | schedule code or graph changed under a running run; start a new run |
| `units unreachable: condensed graph has a cycle` | bug in the schedule; this should be impossible |
| `addmm_sparse_dense not implemented for BFloat16` | a sparse matmul ran under autocast; all of them should go through `infer._spmm` |
| CUDA out of memory at large `pos` | lower `--dim`, `--rounds` or `--head-hidden`, and make sure gradient checkpointing is on |
