"""Score held-out training queries in the MathlibMPR setting, to separate "the benchmark's setting
is harder" from "the benchmark's gold premises are different".

A sample of each run's held-out queries (heldout.json in the run directory; queries that were
never trained on) is scored twice with the same checkpoint:
  prefix  K = the nodes before the query in a training epoch order (what training measures)
  full    K = the whole library minus the query, its helpers and everything that transitively
          uses them (what eval_mpr.py does for MathlibMPR)
In both, the query is attached with only its typeRefs, the human theorems in K are ranked, and
the gold set is the training labels (labels.py, --targets theorems). Metrics: training's
r10/r100/MRR, and LeanGraphSearch's group Recall@k / Covered@k with each gold lemma as its own
group, so the numbers sit next to MathlibMPR's. Cosine is scored on the same set.

Excluded nodes are kept as isolated rows (all their edges removed) instead of being re-indexed
away; that gives the K nodes exactly the representations they would have without them.

Usage:
  python training/eval_heldout.py --graph-dir $GRAPH_DIR --emb-dir $EMB_DIR \
      --ckpt outputs/runs/A/ckpt_epoch3.pt outputs/runs/B/ckpt_epoch3.pt --out outputs/heldout_eval [--n 200]
Writes <out>/per_query.jsonl, <out>/summary.json and <out>/summary.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from eval_mpr import KS, aggregate, close_over_users, extend, label_for, relation_mats, score_one, users_of
from graph_data import check_alignment, load_embeddings, load_graph_dir, parse_edge_weights
from infer import LeanGNN
from labels import LabelBuilder
from schedule import build_schedule, human_theorem_mask
from train import rank_metrics

SETTINGS = ("prefix", "full")
TRAIN_METRICS = ("r10", "r100", "mrr")


def entry_rows(A: sp.csr_matrix) -> np.ndarray:
    """Row index of every stored entry of A."""
    return np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr))


def mask_csr(A: sp.csr_matrix, rows: np.ndarray, m: np.ndarray) -> sp.csr_matrix:
    """A with every entry whose row or column is outside m removed (same shape)."""
    keep = m[rows] & m[A.indices]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[keep], minlength=A.shape[0]))])
    return sp.csr_matrix((A.data[keep], A.indices[keep], indptr), shape=A.shape)


def query_graph(g, rows_T, rows_V, m: np.ndarray, c: int):
    """(AT, AV) of size N+1: the graph restricted to m, plus the query c as row N with its
    typeRefs into m and no valueRefs."""
    n = g.N + 1
    t = g.A_type[c].indices
    cand_types = np.sort(t[m[t]]).astype(np.int64)
    AT = extend(mask_csr(g.A_type, rows_T, m), [cand_types], n)
    AV = extend(mask_csr(g.A_value, rows_V, m), [np.empty(0, np.int64)], n)
    return AT, AV


def load_ckpt(path: Path, in_dim: int, fingerprint_sha: str, device):
    s = torch.load(path, map_location="cpu", weights_only=False)
    a = s["args"]
    if a.get("maxNodes"):
        raise SystemExit(f"{path}: trained with --maxNodes {a['maxNodes']} (a subgraph); not supported")
    if a.get("targets", "theorems") != "theorems":
        raise SystemExit(f"{path}: trained with --targets {a['targets']}; only 'theorems' is supported")
    fp = s.get("fingerprint", {}).get("names_sha1")
    if fp and fp != fingerprint_sha:
        raise SystemExit(f"{path} was trained on a different graph")
    model = LeanGNN(in_dim, a["dim"], a["rounds"], tuple(a["relations"]), a["head_hidden"],
                    a["head_layers"], grad_ckpt=False)
    model.load_state_dict(s["model"])
    model.eval().to(device)
    heldout = path.parent / "heldout.json"
    if not heldout.exists():
        raise SystemExit(f"{heldout} not found (written by train.py next to the checkpoints)")
    names = set(json.loads(heldout.read_text())["names"])
    return model, parse_edge_weights(a.get("edge_weight", "mean")), a, s.get("epoch"), names


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--emb-dir", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=200, help="held-out queries to sample (0 = all)")
    p.add_argument("--seed", type=int, default=0, help="for the sample")
    p.add_argument("--order-epoch", type=int, default=0,
                   help="epoch whose training order defines the prefix K (seed: the first checkpoint's)")
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    g = load_graph_dir(args.graph_dir)
    E, emb_names = load_embeddings(args.emb_dir)
    check_alignment(g.names, emb_names)
    sha = hashlib.sha1("\n".join(g.names).encode()).hexdigest()
    sched = build_schedule(g, log=lambda *_: None)
    labeler = LabelBuilder("theorems", g, sched)
    human = human_theorem_mask(g)

    models, pool = [], None
    for path in args.ckpt:
        m, kinds, a, epoch, held = load_ckpt(path, E.shape[1], sha, device)
        models.append((label_for(path), m, kinds, a, epoch))
        pool = held if pool is None else pool & held
        print(f"model {label_for(path)}: dim {a['dim']}, rounds {a['rounds']}, epoch {epoch}, "
              f"{len(held):,} held-out queries", flush=True)
    labels_all = [lab for lab, *_ in models] + ["cosine"]

    # the sample: queries held out by every run, with at least one label
    first = {}
    for i, nm in enumerate(g.names):
        first.setdefault(nm, i)
    cands = sorted(first[nm] for nm in pool if nm in first)
    gold = {c: labeler.labels(c) for c in cands}
    cands = [c for c in cands if len(gold[c])]
    rng = np.random.default_rng(args.seed)
    if args.n and args.n < len(cands):
        cands = sorted(rng.choice(cands, size=args.n, replace=False).tolist())
    print(f"{len(pool):,} queries held out by every run; scoring {len(cands)} of them in "
          f"settings {args.settings}", flush=True)

    order, _, _ = sched.epoch_order(args.order_epoch, models[0][3]["seed"])
    pos_of = np.empty(g.N, dtype=np.int64)
    pos_of[order] = np.arange(g.N)
    users = users_of(g) if "full" in args.settings else None
    rows_T, rows_V = entry_rows(g.A_type), entry_rows(g.A_value)

    X = torch.empty(g.N + 1, E.shape[1], dtype=torch.float16, device=device)
    for s in range(0, g.N, 50_000):
        chunk = np.asarray(E[s:s + 50_000], dtype=np.float16)
        X[s:s + len(chunk)] = torch.from_numpy(chunk).to(device)
    cand_row = g.N

    per_query, scored_rows = [], {(st, lab): [] for st in args.settings for lab in labels_all}
    train_rows = {(st, lab): [] for st in args.settings for lab in labels_all}
    for qi, c in enumerate(cands):
        X[cand_row] = torch.from_numpy(np.asarray(E[c], dtype=np.float16)).to(device)
        for setting in args.settings:
            if setting == "prefix":
                m = pos_of < pos_of[c]
            else:
                seen = np.zeros(g.N, dtype=bool)
                seen[c] = True
                m = ~close_over_users(seen, sched.owner, users)
            lab = gold[c][m[gold[c]]]
            if not len(lab):
                continue
            AT, AV = query_graph(g, rows_T, rows_V, m, c)
            scored = np.flatnonzero(human & m)
            lab_idx = torch.from_numpy(np.searchsorted(scored, lab)).to(device)
            scored_t = torch.from_numpy(scored).to(device)
            groups = [{"kind": "original", "docs": [g.names[j]]} for j in lab]

            results, mats_cache = [], {}
            for name, model, kinds, _, _ in models:
                key = (model.relations, tuple(sorted(kinds.items())))
                if key not in mats_cache:
                    mats_cache[key] = relation_mats(AT, AV, model.relations, kinds, device)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    results.append((name, model(X, mats_cache[key], cand_row, scored_t).float()))
            with torch.no_grad():
                q = X[cand_row].float()
                results.append(("cosine", torch.cat([X[scored_t[s:s + 65536]].float() @ q
                                                     for s in range(0, len(scored), 65536)])))
            del mats_cache

            row = {"name": g.names[c], "setting": setting, "K": int(m.sum()), "n_scored": len(scored),
                   "n_labels": len(lab), "n_labels_outside_K": int(len(gold[c]) - len(lab)), "models": {}}
            for name, scores in results:
                top = torch.topk(scores, min(KS[-1], len(scores))).indices.cpu().numpy()
                sc = score_one([g.names[scored[t]] for t in top], groups, KS)
                rm = rank_metrics(scores, lab_idx, "")
                scored_rows[(setting, name)].append(sc)
                train_rows[(setting, name)].append(rm)
                row["models"][name] = {**{k: rm[k] for k in TRAIN_METRICS}, "ranks": rm["ranks"],
                                       "recall_group": sc["recall_group"], "covered": sc["covered"]}
            per_query.append(row)
        if (qi + 1) % 10 == 0 or qi + 1 == len(cands):
            msg = []
            for st in args.settings:
                msg.append(f"{st}: " + " ".join(f"{lab} {np.mean([r['r10'] for r in train_rows[(st, lab)]]):.3f}"
                                                for lab in labels_all if train_rows[(st, lab)]))
            print(f"{qi + 1}/{len(cands)} queries ({time.time() - t_start:.0f}s); mean r10  " + "  |  ".join(msg),
                  flush=True)

    # ---- summaries
    summary = {"n_queries": len(cands), "order_epoch": args.order_epoch, "ks": KS,
               "models": {lab: {"rounds": a["rounds"], "dim": a["dim"], "epoch": ep}
                          for lab, _, _, a, ep in models}, "settings": {}}
    md = ["# Held-out queries in the training and MathlibMPR settings\n",
          f"{len(cands)} held-out queries; gold = their training labels (each one its own group). "
          "prefix: K = the library before the query (training); full: K = the whole library minus "
          "the query and its dependents (MathlibMPR). Percent.\n"]
    for st in args.settings:
        rows = [r for r in per_query if r["setting"] == st]
        res = {"n": len(rows), "mean_K": float(np.mean([r["K"] for r in rows])) if rows else 0.0,
               "mean_scored": float(np.mean([r["n_scored"] for r in rows])) if rows else 0.0}
        for lab in labels_all:
            res[lab] = aggregate(scored_rows[(st, lab)], KS)
            res[lab].update({k: 100 * float(np.mean([r[k] for r in train_rows[(st, lab)]])) if rows else 0.0
                             for k in TRAIN_METRICS})
        summary["settings"][st] = res
        md.append(f"\n## {st} (n = {res['n']}, mean |K| {res['mean_K']:,.0f}, "
                  f"mean scored {res['mean_scored']:,.0f})\n")
        md.append("| model | " + " | ".join(f"R@{k}" for k in KS) + " | "
                  + " | ".join(f"Cov@{k}" for k in KS) + " | r10 | r100 | MRR |")
        md.append("|---|" + "---:|" * (2 * len(KS) + 3))
        for lab in labels_all:
            mm = res[lab]
            md.append(f"| {lab} | " + " | ".join(f"{mm['recall_group'][k]:.1f}" for k in KS) + " | "
                      + " | ".join(f"{mm['covered'][k]:.1f}" for k in KS) + " | "
                      + " | ".join(f"{mm[k]:.1f}" for k in TRAIN_METRICS) + " |")
    (args.out / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per_query))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {args.out}/summary.md, summary.json, per_query.jsonl in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
