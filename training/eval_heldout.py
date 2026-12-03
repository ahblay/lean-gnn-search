"""Score held-out training queries both in the training setting and in the MathlibMPR setting.

A sample of the queries held out by every given run (heldout.json next to its checkpoints) is
scored twice with each checkpoint:
  prefix  K = the nodes before the query in the epoch-0 training order (what training measures)
  full    K = the whole library minus the query, its helpers and its dependents (what eval_mpr does)
The gold set is the query's training labels, each its own group, so the table lines up with
MathlibMPR's; training's r10 / r100 / MRR are reported too.

Usage:
  python training/eval_heldout.py --graph-dir $GRAPH_DIR --emb-dir $EMB_DIR \
      --ckpt outputs/runs/A/ckpt_epoch3.pt [...] --out outputs/heldout_eval [--n 200]
Writes <out>/per_query.jsonl, <out>/summary.json and <out>/summary.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from eval_mpr import (KS, aggregate, evaluate, extend, load_model, match_training_graph, results_table, score_all,
                      users_of, with_dependents)
from graph_data import check_alignment, load_embeddings, load_graph_dir
from labels import LabelBuilder
from schedule import build_schedule, human_theorem_mask

TRAIN_METRICS = ("r10", "r100", "mrr")


def restrict(A: sp.csr_matrix, m: np.ndarray) -> sp.csr_matrix:
    """A with every edge into or out of a node outside m removed (same shape). Those nodes stay as
    isolated rows, which leaves the other nodes' representations exactly as without them."""
    D = sp.diags(m.astype(np.float32))
    A = (D @ A @ D).tocsr()
    A.eliminate_zeros()
    return A


def query_graph(g, m: np.ndarray, c: int):
    """(AT, AV): the graph restricted to m, plus the query c as an extra last row with only its typeRefs."""
    t = g.A_type[c].indices
    AT = extend(restrict(g.A_type, m), [np.sort(t[m[t]]).astype(np.int64)], g.N + 1)
    AV = extend(restrict(g.A_value, m), [np.empty(0, np.int64)], g.N + 1)
    return AT, AV


def train_metrics(ranks: dict) -> dict:
    r = np.array(list(ranks.values()))
    return {"r10": float((r <= 10).mean()), "r100": float((r <= 100).mean()), "mrr": float(1 / r.min())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--emb-dir", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=200, help="queries to sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    g = load_graph_dir(args.graph_dir)
    E, emb_names = load_embeddings(args.emb_dir)
    check_alignment(g.names, emb_names)
    models = [load_model(path, E.shape[1], device) for path in args.ckpt]
    g, E = match_training_graph(g, E, models)
    sched = build_schedule(g, log=lambda *_: None)
    labeler = LabelBuilder("theorems", g, sched)
    human = human_theorem_mask(g)
    labels = [m[0] for m in models] + ["cosine"]

    # the sample: queries held out by every run that have labels
    held = set.intersection(*(set(json.loads((path.parent / "heldout.json").read_text())["names"])
                              for path in args.ckpt))
    queries = [i for i in range(g.N) if g.names[i] in held]
    gold = {c: labeler.labels(c) for c in queries}
    queries = [c for c in queries if len(gold[c])]
    queries = sorted(np.random.default_rng(args.seed).choice(queries, min(args.n, len(queries)), replace=False))
    print(f"scoring {len(queries)} of {len(held):,} held-out queries", flush=True)

    order = sched.epoch_order(0, models[0][3]["seed"])[0]
    pos_of = np.empty(g.N, dtype=np.int64)
    pos_of[order] = np.arange(g.N)
    users = users_of(g)
    X = torch.from_numpy(np.asarray(E, dtype=np.float16)).to(device)
    X = torch.cat([X, X[:1]])   # the last row holds the query

    rows = []
    for n_done, c in enumerate(queries, 1):
        X[-1] = X[c]
        just_c = np.arange(g.N) == c
        settings = {"prefix": pos_of < pos_of[c], "full": ~with_dependents(just_c, sched.owner, users)}
        for setting, m in settings.items():
            lab = gold[c][m[gold[c]]]
            if not len(lab):
                continue
            AT, AV = query_graph(g, m, c)
            scored = np.flatnonzero(human & m)
            names = [g.names[i] for i in scored]
            groups = [{"kind": "original", "docs": [g.names[j]]} for j in lab]
            gold_idx = {g.names[j]: int(i) for j, i in zip(lab, np.searchsorted(scored, lab))}
            scores = score_all(models, X, AT, AV, g.N, torch.from_numpy(scored).to(device))
            rows.append({"name": g.names[c], "setting": setting, "K": int(m.sum()), "n_labels": len(lab),
                         "models": {label: evaluate(s, names, groups, gold_idx) for label, s in scores.items()}})
        print(f"{n_done}/{len(queries)} {g.names[c]}", flush=True)

    summary, md = {}, ["# Held-out queries in the training and MathlibMPR settings\n",
                       f"{len(queries)} held-out queries; gold = their training labels, each its own group. "
                       "prefix: K = the library before the query (training). full: K = the whole library minus "
                       "the query and its dependents (MathlibMPR). Percent.\n"]
    for setting in ("prefix", "full"):
        rs = [r for r in rows if r["setting"] == setting]
        results = {}
        for label in labels:
            ms = [r["models"][label] for r in rs]
            results[label] = aggregate(ms, KS)
            results[label].update({k: 100 * float(np.mean([train_metrics(m["gold_ranks"])[k] for m in ms]))
                                   for k in TRAIN_METRICS})
        summary[setting] = {"n": len(rs), "mean_K": float(np.mean([r["K"] for r in rs])), "results": results}
        md += [f"\n## {setting} (n = {len(rs)}, mean |K| {summary[setting]['mean_K']:,.0f})\n",
               *results_table(results, TRAIN_METRICS)]
    (args.out / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
