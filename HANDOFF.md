# Handoff: lean-gnn-search

This document supplements `PLAN.md` (the agreed design and work items) and `RUNNING.md` (how to run everything on the cluster). It covers what the project is, why it is built this way, what changed, what is known, and what is still open. It is meant for a person or an agent picking the project up.

**Status (2026-11-26):** the full plan is implemented but **has not been run**; only a syntax check was done. Nothing is committed (branch `main`; the last commit is `22b4c53`).

---

## 1. Goal

**Lemma (premise) selection for Lean 4 / Mathlib with a graph neural network.**

Mathlib is a graph of declarations with two kinds of edges:
- **typeRef**: declaration i's *statement* (type) mentions j;
- **valueRef**: i's *body* mentions j. For a theorem, the body is its proof term.

At inference a new theorem `c` is added as a node with **only its typeRef edges**. Its statement is known; its proof isn't. Message passing then runs, and the model **predicts c's valueRef edges**, i.e. which existing declarations its proof will use.

The research question is how the graph structure affects this. The main lever is which of the four relations (two edge types, each in two directions) message passing uses.

**Related work the project builds on:**
- **LeanGraphSearch** (git submodule `LeanGraphSearch/`, Python package `leansearchv2`): its jixia extraction and graph builder are reused.
- **LeanSearchv2**: the text format and Qwen3-Embedding-8B model used for node features.

## 2. Architecture

```
node features : Qwen3-Embedding-8B (4096, unit norm, fp16)  --Linear-->  1024
message passing, R rounds (default 3):
    msg_i = Σ_r  W_r · mean_{j ∈ N_r(i)} h_j        r ∈ {type_fwd, type_rev, value_fwd, value_rev}
    (h_i, c_i) = LSTMCell(msg_i, (h_i, c_i))        (shared across rounds)
score(c, j)   = MLP([h_c, h_j, |h_c − h_j|, h_c ⊙ h_j])   for every scored node j
loss          = − mean over true lemmas of log_softmax(scores)
```

**The four relations.** `A[i, j] = 1` means "i references j".
- `*_fwd` = `A @ M`: a node gathers from the declarations it references.
- `*_rev` = `Aᵀ @ M`: a node gathers from the declarations that reference it.

Edges are binary, and each relation is averaged over a node's neighbours. The `--relations` flag selects any subset, including none.

**How the candidate is attached:** through `type_fwd` (c gathers from its statement constants) and `type_rev` (those constants hear from c). It has **no** valueRef edges.

**Reverse edges matter for the design.** With forward edges only, no library node ever hears from c, so the library representations are the same for every query. `type_rev` is what makes the library representations depend on the query.

**Precision:** the model runs in bf16 autocast, with three exceptions:
- the sparse matmuls run in fp32 (`infer._spmm`), because there's no bf16 kernel;
- the head's last layer runs in fp32, so 10⁵ scores don't tie;
- gradient checkpointing is applied to each round.

## 3. Training scheme (matches inference)

Training follows the **dependency order** of Mathlib:
- The known set **K** starts with declarations that reference nothing in the graph.
- A declaration becomes eligible once everything it references (typeRef ∪ valueRef) is in K.
- For each eligible **query** c (a human-written theorem):
  1. Attach c to K with typeRef edges only.
  2. Run message passing over K + c.
  3. Score the target nodes in K.
  4. Loss and an optimizer step; held-out queries get no step.
  5. Add c to K with **all** its edges.
- Other declarations are added to K without a forward pass.

**Why there's no leakage:** nothing in K references c yet, so no message can carry c's proof to it, even with reverse edges. `test_no_leakage` checks this.

**The prefix trick** (the performance fix): each epoch, nodes are renumbered by their position in the epoch order. K is then always positions `[0, t)` and c is position `t`. Every relation matrix for K + c is a row prefix of a precomputed permuted CSR, with masks applied:

| Relation | Rows | Columns kept |
|---|---|---|
| type_fwd | 0..t | < t |
| type_rev | 0..t | ≤ t |
| value_fwd | 0..t−1 | < t |
| value_rev | 0..t | < t |

Each step costs O(edges in the prefix) of vector work, instead of rebuilding a submatrix from the whole graph.

**Epoch:** one full pass through the order, so every query is used once. Units at the same level are shuffled with a per-epoch seed (`np.random.default_rng([seed, epoch])`).

**Held-out set:** 5% of queries, fixed seed, stored in `heldout.json`. Held-out queries are scored under `no_grad` and then added to K like any other declaration. This is a random split, the standard setup for premise selection. LeanGraphSearch evaluates differently, on fixed benchmarks such as MathlibMPR (69 recent PR theorems, judged by an LLM). Adding MathlibMPR as an external test would need jixia run on those statements; it is future work.

## 4. Key decisions and rationale

| Decision | Why |
|---|---|
| Candidate is a node in the graph (not only an input to the head) | the user's design: query-conditioned representations through `type_rev` |
| Keep the dependency-order loop instead of random batches + edge deletion | the user wanted to keep the original scheme and see it run; it prevents leakage by construction |
| Two separate graphs built with LeanGraphSearch's `build_graph_artifact` (`dependency_fields=("typeReferences",)` / `("valueReferences",)`) | reuses tested code. LeanGraphSearch's own CLI merges edge types into one weighted matrix, which can't support per-relation weights |
| `--targets theorems` (default) / `all` | "theorems" = `kind == "theorem"` and not `auto_generated`: cleanest signal. The user wanted it switchable because where to draw the line is arbitrary |
| Queries are always human-written theorems, in both modes | the real use case; predicting what a definition's body uses is a different task |
| Helper grouping (see §5) | a theorem's own proof helpers would otherwise enter K before it and leak its proof |
| Helpers inlined into labels, in **both** modes | simp's real premises are hidden inside private helper lemmas; in `all` mode, labels pointing at helpers would be outside K |
| `X._simp_N` → `X` relabelling (theorems mode only) | a later proof using `simp [X]` references `X._simp_N` rather than `X` |
| Cycles condensed into units; units with a cycle are never queries | mutual definitions and similar would otherwise never become eligible |
| Softmax cross-entropy over the scored nodes, averaged over true lemmas | ranking objective; replaced BCE with a capped `pos_weight` |
| d = 1024, 3 rounds, LSTM cell kept | the old setup used 4096 wide and 5 rounds, which was too expensive. 5 hops in Mathlib reach almost everything. The user may raise the number of rounds later |
| Pessimistic tie handling in ranks | with a zero-initialised head every score ties at the start, and counting ties in the model's favour would report perfect recall |
| One CSV row per query, with raw ranks | any metric (any k, nDCG, by level or by \|K\|) can be computed afterwards; the user needs to report training performance from these logs |
| Qwen-cosine baseline logged in the same row | shows straight away whether the GNN beats dense retrieval |

## 5. Lean / data facts learned (from the 806-record local sample)

The local sample is `LeanGraphSearch/data/corpus/merged/mathlib_declarations.jsonl`. It's 10 MB, all from one Mathlib module, and its **last line is truncated**.

- **Record fields:** `name` (a list of parts, **which can be ints**, e.g. private names `['_private','Mathlib',…,0,…]`), `kind`, `isProp`, `auto_generated`, `module` (a string), `typeReferences`, `valueReferences`, `type`, `value`, `docstring`, …
- **Kinds in the sample:**

  | Kind | Count |
  |---|---|
  | Theorems, human-written | 303 |
  | Theorems, auto-generated | 340 |
  | Definitions | 84 |
  | Instances | 71 |
  | Other | 8 |

  More than half of all theorems are compiler helpers (`_proof_N`, `_simp_N`, `congr_simp`, …).
- **37/806 names have numeric parts.** The old `filter_sort_decls.py` dropped them, which silently misaligned the embeddings and graph rows. This is fixed.
- **References that point to theorems:**
  - from theorems' `typeReferences`: about 3%;
  - from their `valueReferences` (proofs): about 22%.

  Statements mention vocabulary (definitions, instances); proofs use lemmas.
- **In-sample proof targets of human-written theorems:** only about 18% are human-written theorems (162/900). The rest are instances, definitions and helpers, so labels in `theorems` mode are sparse.
- **Helper naming:** `c.match_N`, `c._proof_N`, `c.eq_N`, `c.congr_simp`, `_private.<module>.0.c._simp_N_M`. Stripping the private prefix and helper suffixes maps 350/364 auto-generated sample names to an existing owner node.
- **Two kinds of `_simp_N` helper:**
  - The private `_private.M.0.c._simp_1_1` is created while elaborating c, and its valueRefs hold the real premise (e.g. `SetLike.coe_set_eq`). These are inlined.
  - The public `X._simp_1` is a simp-normal form of lemma X; its valueRefs include X. It is relabelled to X.
- **No cycles** in the sample, even with both edge types. This needs checking on full Mathlib (`schedule:` log line).
- **LeanGraphSearch behaviour** (verified in `graph/artifact.py`):
  - edges go `src` = referencing declaration → `dst` = referenced declaration;
  - self-loops are dropped, and edges with weight ≤ 0 are never added;
  - valueRefs of any `isProp` record are skipped unless `include_theorem_value_references=True`;
  - for duplicate names, the first wins as a reference target;
  - `graph_adjacency.npz` stores only combined weights, with per-edge types in `edges.json`;
  - importing `leansearchv2` imports httpx and openai.
- **Old graph build lacked proof edges:** `build_graph.sh` (now deleted) didn't pass `--include-theorem-value-references`, so theorems had no proof edges at all.
- **The edge types LeanGraphSearch supports:** `dep`, `proof_dep`, `rev_dep`, `same_module`, `co_premise`, and a `semantic_knn` placeholder that is never built. None come from imports.

## 6. Changes made (relative to commit `22b4c53`)

### Data (`setup_scripts/`)
| File | Change |
|---|---|
| `filter_sort_decls.py` | `norm()` joins parts with `str(p)` (private-name fix). Counts names with numeric parts. **Exits 1** on missing or duplicate names unless `--allow-missing` |
| `filter_sort_decls.sh` | Paths made absolute from `REPO_ROOT` and read from `setup_scripts/.env`; account passed at submit time; `--keep` cuts records down |
| `extract.sh` | Removed the hard-coded collaborator path and account; uses `.env`. Time limit 10 min → 12 h and CPUs 4 → 16 (**both guesses**) |
| `build_graph.sh` | **Deleted** (replaced by the next two) |
| `build_graphs.py` (new) | Calls `build_graph_artifact` twice (type / value), checks node order, unit weights, no self-loops and range. Writes `node_meta.json` and `build_report.json` (reference resolution, kinds, core probe). Optional `--emb-names` alignment check |
| `build_graphs.sh` (new) | CPU sbatch wrapper (128G) |
| `.env.example` (new) | Variables for the data scripts |

### Training (`training/`)
| File | Change |
|---|---|
| `graph_data.py` | Rewritten: `load_adjacency` (binary scipy CSR), `GraphData` (+`subset`), `load_graph_dir`, `load_embeddings`, `check_alignment` (fails hard), `PrefixGraph` (per-epoch permuted CSRs on the device: `mats(t, relations)`, `features(t)`). Running it as a script prints statistics |
| `schedule.py` (new) | `helper_owner_name`, `helper_groups`, `build_schedule` (contract helper groups → strongly connected components → levels → units, `is_query`), `Schedule.epoch_order`, `closed_subset` (`--maxNodes`), `heldout_queries` |
| `labels.py` (new) | `LabelBuilder(mode, g, schedule)`: `is_target`, `labels(c)` with helper inlining, simp rewrite, filtering, and counters |
| `infer.py` | Rewritten `LeanGNN`: projection, per-relation `Linear`, shared `LSTMCell`, head with zero-init last layer, fp32 sparse matmul and last layer, gradient checkpointing |
| `train.py` | Rewritten. Same dependency-order idea, implemented with the prefix trick. CLI flags, softmax cross-entropy, held-out handling, per-query CSV with model and cosine ranks, atomic checkpoints with exact resume (order, RNG, CSV truncation, fingerprint and setting checks), SIGUSR1 → save + exit 75 |
| `train.sbatch` (new) | L40S, 24 h, `--requeue`, `--signal=B:USR1@600`, forwards the signal to Python, requeues on exit 75, copies results from `$SCRATCH` to `/project` at the end. `RUN_NAME=… sbatch …` overrides the `.env` value |
| `.env.example` (new) | Variables for training |
| `tests/` (new) | `conftest.py` (a toy library + random DAG fixtures, written in the `build_graphs.py` output format), `test_pipeline.py` (unit tests), `test_end_to_end.py` (smoke runs, exact resume, rejection of changed settings, LeanGraphSearch build on the sample with a naive edge recomputation) |

Removed from the old `train.py`: `chooseCandidates`, `submatrix_sparse_csr`, `buildLabels`, `closedSubset`, BCE / `pos_weight`, the 4096-wide model.

### Deviations from `PLAN.md`
- **Helper handling is stronger than planned.** Helpers are inlined into labels (plan: drop them as self-references, losing the premises), and grouping applies to every declaration, not only queries.
- **No extra "simp base" ordering edges:** they aren't needed, because `X._simp_N` is grouped with X, and c references it, so X is already in K.
- **No K mask in the checkpoint:** it can be derived as `order[:pos]`. The order is stored and must match on resume (`None` at epoch boundaries).
- **Reverse relations use precomputed transposed CSRs** with column masks, not `.t()` (CSC). That avoids the CUDA risk the plan raised.
- **Ties count against the model**, and the last layer runs in fp32 (both explained in §4).

## 7. Files and formats

```
$GRAPH_DIR/
  type/graph_adjacency.npz    src, dst (int64), weight (all 1), n      — typeRefs
  value/graph_adjacency.npz   same                                     — valueRefs
  {type,value}/nodes.json     [{node_id, name, record}]   (LeanGraphSearch format; large)
  node_meta.json              [{name, kind, auto_generated, isProp, module}]  (what training reads)
  build_report.json
$EMB_DIR/embeddings.npy       (N, 4096) fp16 unit-norm; row i = node i
$EMB_DIR/names.json           list of N dotted names (must equal the node order exactly)
$RUN_DIR/
  ckpt.pt, ckpt_epoch{e}.pt   model, opt, epoch, pos, step, csv_rows, order, rng, args, fingerprint, label_counts
  metrics.csv                 one row per query (columns in RUNNING.md §8)
  heldout.json                {seed, frac, names}
  jobs.txt, DONE
```

## 8. Open questions and risks

1. **Are core declarations nodes?** Not yet known, because the collaborator's JSONL is on their account. `build_report.json → core_probe` answers it. If present, decide whether to use `--query-module-prefix Mathlib`.
2. **Throughput and memory at full scale** are unmeasured.
   - The rough estimate is 0.1–1 s per query at |K| ≈ 300k on one L40S, which would be about a day per epoch with ~10⁵ queries.
   - Memory is the tighter limit.
   - Measure with the `--maxNodes` runs.
3. **Size of the largest cycle** on full Mathlib, once both edge types are included. Units with cycles are never queries.
4. **Label sparsity in `theorems` mode.** `queries_without_labels` in the epoch-end log shows how many queries are skipped.
5. **Distribution shift.** Early queries in an epoch see a small graph of early Mathlib, while inference sees the whole library. Compare metrics by `pos` bucket.
6. **GPU determinism.** CPU resume is exact (tested). On CUDA, sparse ops can be non-deterministic, so a resumed run may differ in low bits.
7. **CPU bf16 autocast with `LSTMCell`** is covered by `test_model_forward_backward` but hasn't been run. On CUDA, `lstm_cell` is in autocast's bf16 list.
8. **Embeddings text has no informal content.** The jixia JSONL has no informal names or descriptions, so only the formal block is embedded. `docstring` could fill the informal part.
9. **Leftovers in `embed.sbatch`:** its `cd "$SLURM_SUBMIT_DIR/embedding_scripts"` assumes submission from `setup_scripts/` (documented in RUNNING.md, not changed). The submodule has a stray staged `.DS_Store`; it isn't ours.

## 9. Suggested next steps

1. Run `python -m pytest training/tests -q` locally and fix anything that fails.
2. Run RUNNING.md steps 4–6 on Vulcan, then read `build_report.json` and the timing logs.
3. Settle open questions 1–4. Choose `--time` for full runs from the measured seconds per query.
4. Full runs: all four relations as the baseline, then ablations (forward only, no message passing, `--targets all`).
5. Later: a standalone inference script (rank lemmas for a new theorem given its typeRefs), the MathlibMPR external evaluation, and more rounds of message passing.

## 10. Working with the user

- They prefer **short messages**: one point at a time, no walls of text.
- **Permission to write code is not permission to run it.** The user runs scripts and jobs themselves; suggest commands instead of running them. Ask before writing to the repo unless asked to implement.
- They want **one settled architecture**, not many experiments, because time is limited. Discuss design choices before coding them, and confirm anything ambiguous.
- They are working with a collaborator who owns the jixia JSONL and the cluster paths under `aip-kacsmar`. The user's own account is `aip-lelis`.
