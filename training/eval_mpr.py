"""Evaluate checkpoints on LeanGraphSearch's MathlibMPR premise-selection benchmark.

For each problem, as in training: K is the library graph (minus any benchmark theorem already in
it, with its helpers and everything that depends on it), plus the declarations the statement file
adds (new definitions from the PR). The theorem is attached with only its typeRefs, message passing
runs, and the human theorems are ranked. Scored with LeanGraphSearch's group Recall@k / Covered@k,
next to a Qwen-cosine baseline.

Inputs come from setup_scripts/mpr_extract.py (records.jsonl) and setup_scripts/mpr_embed.sbatch.

Usage:
  python training/eval_mpr.py --graph-dir $GRAPH_DIR --emb-dir $EMB_DIR --mpr-dir outputs/mpr \
      --ckpt outputs/runs/A/ckpt_epoch4.pt [...] --out outputs/mpr/results
Writes <out>/per_problem.jsonl, <out>/summary.json and <out>/summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from graph_data import check_alignment, load_embeddings, load_graph_dir, parse_edge_weights
from infer import LeanGNN
from schedule import _gather_rows, helper_groups, human_theorem_mask

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "LeanGraphSearch" / "src"))
from leansearchv2.eval.premise_metrics import aggregate, score_one  # noqa: E402

KS = [5, 10, 16, 20, 30, 50]
TOP = 20   # top-ranked names saved per problem and model


def dotted(name) -> str:
    return ".".join(map(str, name)) if isinstance(name, list) else str(name)


# ---------------------------------------------------------------------------- graph

def users_of(g) -> sp.csr_matrix:
    """Row j lists the nodes that reference j, by type or value."""
    return ((g.A_type + g.A_value) > 0).T.tocsr()


def with_dependents(seen: np.ndarray, owner: np.ndarray, users: sp.csr_matrix) -> np.ndarray:
    """`seen`, plus the helpers of its nodes and every node that transitively references them."""
    seen = seen | seen[owner]
    frontier = np.flatnonzero(seen)
    while len(frontier):
        nxt = np.unique(_gather_rows(users.indptr, users.indices, frontier))
        frontier = nxt[~seen[nxt]]
        seen[frontier] = True
    return seen


def excluded_mask(g, names: set[str]) -> np.ndarray:
    """bool[N]: the nodes called `names`, their helpers, and everything that depends on them."""
    seen = np.array([n in names for n in g.names], dtype=bool)
    return with_dependents(seen, helper_groups(g), users_of(g))


def extend(A: sp.csr_matrix, rows: list[np.ndarray], n: int) -> sp.csr_matrix:
    """A widened to n columns, with `rows` (each a list of column indices) appended."""
    new = sp.csr_matrix((np.ones(sum(map(len, rows)), np.float32),
                         np.concatenate([np.empty(0, np.int64), *rows]),
                         np.cumsum([0, *map(len, rows)])), shape=(len(rows), n))
    A = sp.vstack([sp.csr_matrix((A.data, A.indices, A.indptr), shape=(A.shape[0], n)), new], format="csr")
    A.sort_indices()
    return A


def relation_mats(AT: sp.csr_matrix, AV: sp.csr_matrix, relations, kinds: dict, device) -> dict:
    """The model's input matrices, as PrefixGraph.mats builds them in training."""
    def to_torch(A, kind):
        deg = np.diff(A.indptr)
        d = np.maximum(deg, 1).astype(np.float32)
        w = {"mean": 1 / d, "sum": np.ones_like(d), "sqrt": d ** -0.5}[kind]
        return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                       torch.from_numpy(A.indices.astype(np.int64)),
                                       torch.from_numpy(np.repeat(w, deg)), size=A.shape).to(device)
    source = {"type_fwd": AT, "type_rev": AT.T, "value_fwd": AV, "value_rev": AV.T}
    return {r: to_torch(source[r].tocsr(), kinds[r]) for r in relations}


# ---------------------------------------------------------------------------- models and scoring

def load_model(path: Path, in_dim: int, device):
    """(label, model, edge-weight kinds, training args) of a checkpoint."""
    s = torch.load(path, map_location="cpu", weights_only=False)
    a = s["args"]
    model = LeanGNN(in_dim, a["dim"], a["rounds"], tuple(a["relations"]), a["head_hidden"], a["head_layers"],
                    grad_ckpt=False)
    model.load_state_dict(s["model"])
    return f"{path.parent.name}/{path.stem}", model.eval().to(device), parse_edge_weights(a.get("edge_weight", "mean")), a


def match_training_graph(g, E, models):
    """(g, E) as the checkpoints were trained on: without tactic declarations if they were trained
    by train_filtered.py. All checkpoints must agree."""
    drop = {bool(m[3].get("drop_tactics")) for m in models}
    if len(drop) > 1:
        sys.exit("mixing checkpoints trained with and without tactic declarations; evaluate them separately")
    if not drop.pop():
        return g, E
    from train_filtered import tactic_mask
    keep = np.flatnonzero(~tactic_mask(g))
    print(f"dropping {g.N - len(keep):,} tactic declarations, as in training", flush=True)
    return g.subset(keep), np.asarray(E)[keep]


def score_all(models, X: torch.Tensor, AT, AV, cand: int, scored: torch.Tensor) -> dict:
    """{label: score of every `scored` row against row `cand`}, for each model and for cosine."""
    out, mats = {}, {}
    with torch.no_grad():
        for label, model, kinds, _ in models:
            key = (model.relations, tuple(sorted(kinds.items())))
            if key not in mats:
                mats[key] = relation_mats(AT, AV, model.relations, kinds, X.device)
            with torch.autocast(X.device.type, dtype=torch.bfloat16, enabled=X.device.type == "cuda"):
                out[label] = model(X, mats[key], cand, scored).float()
        out["cosine"] = X[scored].float() @ X[cand].float()
    return out


def evaluate(scores: torch.Tensor, names: list[str], groups: list[dict], gold: dict[str, int]) -> dict:
    """LeanGraphSearch's metrics for one query, each gold premise's rank (ties count against it),
    and the top names. `gold` maps gold names to their index in `scores`."""
    top = [names[i] for i in torch.topk(scores, min(KS[-1], len(scores))).indices.tolist()]
    ranks = {name: int((scores >= scores[i]).sum()) for name, i in gold.items()}
    return {**score_one(top, groups, KS), "gold_ranks": ranks, "top": top[:TOP]}


def results_table(results: dict, extra_cols=()) -> list[str]:
    """Markdown table of {label: aggregate(...)} (plus any extra per-label columns)."""
    head = [f"R@{k}" for k in KS] + [f"Cov@{k}" for k in KS] + list(extra_cols)
    lines = ["| model | " + " | ".join(head) + " |", "|---|" + "---:|" * len(head)]
    for label, m in results.items():
        vals = [m["recall_group"][k] for k in KS] + [m["covered"][k] for k in KS] + [m[c] for c in extra_cols]
        lines.append(f"| {label} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    return lines


# ---------------------------------------------------------------------------- one problem

def problem_graph(records: list[dict], AT_K, AV_K, pos: dict[str, int]):
    """Append a problem's new declarations to K, then its main theorem as the last row (typeRefs only).
    Returns AT, AV, the appended records (main last) and the number of the main's unresolved typeRefs."""
    nK = AT_K.shape[0]
    main = next(r for r in records if r["role"] == "main")
    extras = [r for r in records if r["role"] == "extra" and dotted(r["name"]) not in pos]
    new_pos = {dotted(r["name"]): nK + j for j, r in enumerate(extras)}
    find = lambda ref: new_pos.get(dotted(ref), pos.get(dotted(ref)))  # noqa: E731

    def refs(r, field, me):
        return np.array(sorted({find(x) for x in r.get(field) or []} - {None, me}), dtype=np.int64)

    cand = nK + len(extras)
    AT = extend(AT_K, [refs(r, "typeReferences", nK + j) for j, r in enumerate(extras)]
                + [refs(main, "typeReferences", cand)], cand + 1)
    AV = extend(AV_K, [refs(r, "valueReferences", nK + j) for j, r in enumerate(extras)]
                + [np.empty(0, np.int64)], cand + 1)
    unresolved = sum(find(x) is None for x in main.get("typeReferences") or [])
    return AT, AV, extras + [main], unresolved


# ---------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--emb-dir", type=Path, required=True)
    p.add_argument("--mpr-dir", type=Path, required=True, help="output of mpr_extract.py + mpr_embed.sbatch")
    p.add_argument("--benchmark", type=Path, default=REPO_ROOT / "LeanGraphSearch" / "benchmark" / "MathlibMPR.json")
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    # the library, minus any benchmark theorem already in it
    g = load_graph_dir(args.graph_dir)
    E, emb_names = load_embeddings(args.emb_dir)
    check_alignment(g.names, emb_names)
    models = [load_model(path, E.shape[1], device) for path in args.ckpt]
    g, E = match_training_graph(g, E, models)
    problems = json.loads(args.benchmark.read_text(encoding="utf-8"))
    excluded = excluded_mask(g, {pr["formal_main_result"] for pr in problems})
    keep = np.flatnonzero(~excluded)
    nK = len(keep)
    print(f"|K| = {nK:,} ({int(excluded.sum()):,} nodes excluded)", flush=True)
    AT_K, AV_K = g.A_type[keep][:, keep].tocsr(), g.A_value[keep][:, keep].tocsr()
    K_names = [g.names[i] for i in keep]
    pos = {}
    for i, name in enumerate(K_names):
        pos.setdefault(name, i)
    K_scored = np.flatnonzero(human_theorem_mask(g)[keep])
    X_K = torch.from_numpy(np.asarray(E[keep], dtype=np.float16)).to(device)

    # the benchmark's extracted declarations and their embeddings
    records = [json.loads(line) for line in (args.mpr_dir / "records.jsonl").open(encoding="utf-8")]
    R, r_names = load_embeddings(args.mpr_dir / "emb" / "shard_0_of_1")
    check_alignment([dotted(r["name"]) for r in records], r_names, "records.jsonl", "mpr embeddings")
    for i, r in enumerate(records):
        r["row"] = i
    status = {e["id"]: e["status"] for e in json.loads((args.mpr_dir / "extract_report.json").read_text())}

    labels = [m[0] for m in models] + ["cosine"]
    per_label = {label: [] for label in labels}
    rows = []
    for prob in problems:
        groups = prob["premise_group"]
        row = {"id": prob["id"], "main_name": prob["formal_main_result"], "status": status.get(prob["id"], "missing")}
        rows.append(row)
        if row["status"] != "ok":   # an unextracted problem counts as a complete miss
            for label in labels:
                per_label[label].append(score_one([], groups, KS))
            continue

        AT, AV, new, unresolved = problem_graph([r for r in records if r["benchmark_id"] == prob["id"]],
                                                AT_K, AV_K, pos)
        new_scored = [nK + j for j, r in enumerate(new[:-1]) if r["kind"] == "theorem" and not r.get("auto_generated")]
        scored = np.concatenate([K_scored, np.array(new_scored, dtype=np.int64)])
        all_names = K_names + [dotted(r["name"]) for r in new]
        names = [all_names[i] for i in scored]
        docs = {d for grp in groups for d in grp["docs"]}
        gold = {name: i for i, name in enumerate(names) if name in docs}
        X = torch.cat([X_K, torch.from_numpy(np.asarray(R[[r["row"] for r in new]], dtype=np.float16)).to(device)])

        scores = score_all(models, X, AT, AV, len(X) - 1, torch.from_numpy(scored).to(device))
        row.update(n_type_refs=int(AT[-1].nnz), n_type_refs_unresolved=unresolved, gold_groups=len(groups),
                   gold_groups_reachable=sum(any(d in gold for d in grp["docs"]) for grp in groups),
                   models={label: evaluate(s, names, groups, gold) for label, s in scores.items()})
        for label in labels:
            per_label[label].append(row["models"][label])
        print(f"{prob['id']}: R@16 " + "  ".join(f"{label} {row['models'][label]['recall_group'][16]:.2f}"
                                                 for label in labels), flush=True)

    ceiling = 100 * np.mean([r.get("gold_groups_reachable", 0) / len(pr["premise_group"])
                             for r, pr in zip(rows, problems)])
    results = {label: aggregate(per_label[label], KS) for label in labels}
    n_ok = sum(r["status"] == "ok" for r in rows)
    summary = {"n_problems": len(problems), "n_extracted": n_ok, "excluded_nodes": int(excluded.sum()), "K": nK,
               "recall_ceiling": float(ceiling), "ks": KS, "results": results}
    md = ["# MathlibMPR premise retrieval\n",
          f"{n_ok}/{len(problems)} problems extracted (the rest count as misses). |K| = {nK:,}. "
          f"Recall ceiling {ceiling:.1f}% (gold groups with a premise among the scored theorems). "
          "Group Recall@k / Covered@k in percent.\n", *results_table(results)]
    (args.out / "per_problem.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
