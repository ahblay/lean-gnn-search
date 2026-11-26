# Implementation plan: two-relation dependency-order GNN for Lean premise selection

## Overview
1. **Data.** Fix `filter_sort_decls.py` so the filtered JSONL matches `names.json` row for row. A new `build_graphs.py` calls LeanGraphSearch's `build_graph_artifact` twice (typeRefs only, valueRefs only; all other edge weights 0) and writes `node_meta.json` and `build_report.json`.
2. **Schedule.** Collapse cycles (strongly connected components) over typeRef ∪ valueRef (∪ the `_simp_N` → base edges from item 8). Compute a dependency level for each group. Each epoch's order shuffles groups within each level.
3. **Prefix trick (the performance fix).** At the start of each epoch, renumber nodes by their position in that epoch's order. The known set K is then always positions `[0, t)` and the query sits at `t`. Because K always contains everything it references, K ∪ {c}'s adjacency is a cheap slice of a precomputed matrix, not a rebuild over the whole graph each step.
4. **Model and training.** Project 4096 → 1024. Each round: `Σ_r W_r · mean_r(H)` over the enabled relations, then the LSTM cell. Head: MLP on `[h_c, h_j, |h_c−h_j|, h_c·h_j]`. Softmax cross-entropy over multiple true lemmas. bf16, except the sparse matmuls, which stay fp32 (bf16 fails there in torch 2.15). Resumable checkpoints, per-query CSV metrics, automatic Slurm requeue.

### Verified in the code and the 806-record sample
- LeanGraphSearch keeps JSONL node order. Private names are joined with `str(part)`. Self-loops are dropped. Edges with weight ≤ 0 are never added, so `rev_dep=0` disables reverse edges.
- `src` is the referencing declaration and `dst` the referenced one, so `A[i,j]=1` means "i references j".
- valueRefs of every `isProp` record (theorems, but also Prop instances and Prop definitions) are skipped unless `include_theorem_value_references=True`.
- 37/806 names have integer parts; the current filter drops them. 303 human-written theorems; 643 theorems in total, 340 of them auto-generated.

## Work items, in order
1. **`setup_scripts/filter_sort_decls.py`**
   - Join name parts with `str(p)`.
   - Fail if any names are missing or duplicated, unless `--allow-missing` is passed.
   - Recommend `--keep name kind isProp auto_generated module typeReferences valueReferences` to keep the graph build's memory use down.
2. **`setup_scripts/filter_sort_decls.sh`**
   - Make every path absolute from `REPO_ROOT` (default `$SLURM_SUBMIT_DIR`).
   - Pass the account at submit time and read paths from `.env`.
3. **New `setup_scripts/build_graphs.py`** (replaces `build_graph.sh`)
   - Imports LeanGraphSearch's `build_graph_artifact` and `GraphConfig`, and builds `out/type/` and `out/value/`.
   - Fails hard unless node names are identical across both graphs and match the JSONL, all weights are 1, and there are no self-loops.
   - Writes `node_meta.json` with `{name, kind, auto_generated, isProp, module}`.
   - `build_report.json` contains:
     - resolved and unresolved reference counts, plus the most common unresolved names;
     - counts by kind;
     - a core probe (`Init.` / `Std.` / `Batteries.` / `Lean.` modules; whether `Eq`, `Nat`, `HAdd.hAdd` are nodes), which answers pending item 3.
   - Optional alignment check against the embeddings' `names.json`.
4. **New `setup_scripts/build_graphs.sh`**: CPU job, 128G memory. Delete `build_graph.sh`.
5. **`setup_scripts/extract.sh`**: remove the hard-coded collaborator path and account.
6. **`training/graph_data.py`**
   - `GraphData` holds names, kinds, `A_type`, `A_value`. `load_graph_dir()`, `load_embeddings()`, and `check_alignment()`, which fails hard.
   - `PrefixGraph`, built once per epoch from the order:
     - `mats(t, relations)` returns the 4 averaged relation matrices for K ∪ {c}; c's valueRef row is empty;
     - `features(t)`.
7. **New `training/schedule.py`**
   - Cycle grouping (scipy), longest-path levels; level 0 starts in K.
   - `is_query` = human-written theorem, alone in its cycle group, level > 0.
   - `epoch_order(epoch, seed)` shuffles within levels.
   - `closed_subset(max_nodes)` takes whole levels, which keeps the subset closed under both edge types.
   - Held-out 5% set, saved to `run_dir/heldout.json`.
8. **New `training/labels.py`**
   - Rewrites `X._simp_N` → `X`, also removing the `_private` prefix where needed.
   - `LabelBuilder(mode)`: the `theorems` mode rewrites, deduplicates, drops c itself, and keeps only theorem targets; the `all` mode leaves targets unchanged.
   - Counts what is dropped and why.
9. **`training/infer.py`**: `LeanGNN(in_dim=4096, dim=1024, rounds=3, relations, head_hidden, head_layers, grad_ckpt)`.
   - Shared projection, one `Linear` per relation, a shared `LSTMCell`, and the head with its last layer zero-initialised.
   - Gradient checkpointing for each message-passing round.
   - `forward(X, mats, cand, scored) -> logits[S]`.
10. **`training/train.py`** (rewrite; same dependency-order loop)
    - **CLI:**
      - Data and run paths: `--graph-dir`, `--emb-dir`, `--run-dir`.
      - Training: `--epochs`, `--rounds`, `--dim`, `--relations`, `--targets {theorems,all}`, `--lr`, `--clip`, `--seed`, `--heldout-frac`.
      - Checkpointing: `--ckpt-every-steps/min`.
      - Subsetting, switches and debugging: `--maxNodes`, `--no-amp`, `--no-grad-ckpt`, `--stop-after-steps`.
    - **Loop:** walk the epoch order. At each query:
      1. Compute labels, which must all be in K.
      2. Run the forward pass on `[0, t]` and score the target nodes in K.
      3. `loss = -log_softmax[labels].mean()`.
      4. Take a gradient step unless the query is held out.
      5. Write a CSV row.

      Then add the node (or its whole cycle group) to K. Non-queries are just added.
    - **Metrics:** recall@1/10/100, MRR, and mean rank, for the model and for the Qwen-cosine baseline. Each CSV row also records epoch, step, |K|, level, held-out flag, target and scored counts, loss, seconds, and peak memory.
    - **Checkpoint:** model, optimizer, epoch, position, step, order, K mask, RNG states, held-out set, metric totals, CSV row count, run arguments, and a data fingerprint.
      - On resume, extra CSV rows are truncated and mismatched arguments fail hard.
      - A checkpoint is also kept at the end of each epoch.
    - **Signals:** SIGUSR1 → save and exit 75.
    - Delete `chooseCandidates`, `buildLabels`, BCE, `pos_weight`.
11. **New `training/train.sbatch` + `training/.env.example`**
    - L40S, 24h, `--requeue`, `--signal=B:USR1@600`.
    - Run directory in `$SCRATCH`, offline mode.
    - Exit code 75 → `scontrol requeue`.
    - When the run finishes, copy the results to `/project` (scratch is purged).

## Local checks (CPU, 806-record sample, pytest)
1. **Filter fix:** 806/806 names found; the old code finds 769.
2. **Graph build:**
   - N = 806, identical node order in both graphs, weights all 1, no self-loops.
   - Edges match a naive recomputation.
   - The report lists unresolved names (`Eq`, `Semiring`, ...).
3. **Alignment check:** passes with fake embeddings; fails if two names are swapped or one row is dropped.
4. **Schedule:**
   - Every dependency comes earlier in the order (or is in the same cycle group).
   - Every query is alone in its group.
   - Orders are deterministic per seed.
   - The subset is closed.
5. **PrefixGraph:** matches a slow reference implementation; rows sum to 0 or 1; c has no valueRef edges.
6. **Labels:** the `_simp_N` rewrites happen as expected; report how many queries have zero labels in each mode.
7. **Model:**
   - Forward and backward work in fp32 and bf16, with any subset of relations, including none.
   - Logits don't change when later nodes or c's valueRefs are changed (leakage test).
8. **Smoke training in both modes:** loss is finite, one CSV row per query, about 5% held out.
9. **Resume:** an interrupted and resumed run gives the same results as an uninterrupted one.
10. **Shell scripts:** `bash -n` / shellcheck.
11. **First Vulcan job:** `--maxNodes 20000`, 15 minutes. Check:
    - the reverse sparse matmul works on CUDA;
    - seconds per step and memory;
    - requeue.

## Open risks / questions
- **Core declarations (pending).** `build_report.json` answers this.
  - If core is absent, references to it are dropped; no code change.
  - If core is present, core theorems also become queries, and hubs like `Eq` add cost. Possible fix: a `--query-module-prefix Mathlib` flag.
- **Leak through a theorem's own auxiliary declarations.**
  - `_private…c._simp_*` and `c.match_*` are generated by c's own proof, but they enter K *before* c because c references them.
  - With `type_rev` enabled, information about c's proof can reach c.
  - Suggested fix: add them as part of c's group, after c is queried.
  - Related: private self-simp lemmas hide the real lemmas, so those labels are lost.
- **Names misalignment.** If the embeddings and graph names differ, training refuses to run. Fallback: write a subset of the embeddings aligned to the graph (not in scope).
- **Graph build cost.** LeanGraphSearch writes large JSON twice. Use slim records and 128G.
- **Throughput.** Estimated 0.1–0.3 s per step at |K| ≈ 300k (unmeasured); `--maxNodes` runs will confirm.
- **Exact resume on GPU.** Sparse ops may not be bit-identical; order and state are restored exactly.
- **Metric definitions.** R@k = hits / #targets; MRR = 1 / best rank.

## Decisions after review (2026-11-25)
1. **Own-proof helper declarations are added with their owner theorem, after it is queried.**
   - A helper of c is an `auto_generated` declaration that c references and whose owner name equals c.
   - To get the owner name, strip `_private.<module>.0.` and trailing helper suffixes: `_simp_N(_M)`, `_proof_N(_M)`, `match_N(_M)`, `eq_N`, `eq_def`, `congr_simp`, `_unfold`.
   - In the sample, this resolves 350/364 auto-generated names to an existing node; the rest are suffix variants to add.
   - Note: `X._simp_N` where X is *not* c (created when a later proof uses `simp [X]`) is not a helper of c, and gets the label rewrite instead.
2. **`--query-module-prefix`** flag (default: none). Add it only once the core probe in `build_report.json` shows core declarations are present.
3. **Metrics: store the raw ranks.** Each CSV row stores the rank of every true lemma, for both the model and the Qwen-cosine baseline, as a `;`-separated list, plus `n_scored`. recall@k for any k, MRR, all-found@k and nDCG can then all be recomputed afterwards without retraining. Summary columns stay for convenience: R@1/10/100, MRR, all-found@10/100 (every true lemma in the top k).
4. **Embedding names.** `names.json` was generated on the cluster from the jixia JSONL (`encode.py` → `merge.py`), so filtering should be close to the identity. The hard alignment check confirms this.
