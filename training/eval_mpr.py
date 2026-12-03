"""Evaluate trained checkpoints on LeanGraphSearch's MathlibMPR premise-selection benchmark.

Each MathlibMPR problem is a theorem from a recent Mathlib PR plus the premises its real proof
used (`premise_group`). For every problem, as in training:
  - K is the whole library graph, minus any benchmark theorem that is already in the snapshot
    together with its helpers and everything that depends on it (so nothing downstream of a
    benchmark theorem leaks in),
  - the declarations the statement file introduces before the theorem (new definitions from the
    PR, and their helpers) are added to K with their type and value edges,
  - the theorem is attached with only its typeRef edges, message passing runs, and the human
    theorems in K are ranked (the same scored set as training).
Scoring uses LeanGraphSearch's own `score_one`/`aggregate` (group Recall@k and Covered@k), next to
a Qwen-cosine baseline on the same scored set.

Inputs come from setup_scripts/mpr_extract.py (records.jsonl) and setup_scripts/mpr_embed.sbatch.

Usage:
  python training/eval_mpr.py --graph-dir $GRAPH_DIR --emb-dir $EMB_DIR --mpr-dir outputs/mpr \
      --ckpt outputs/runs/A/ckpt_epoch4.pt outputs/runs/B/ckpt_epoch1.pt --out outputs/mpr/results
Writes <out>/per_problem.jsonl, <out>/summary.json and <out>/summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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


def dotted(name) -> str:
    return ".".join(str(p) for p in name) if isinstance(name, list) else str(name)


# ---------------------------------------------------------------------------- graph pieces

def users_of(g) -> sp.csr_matrix:
    """Row j: the nodes that reference j, by type or value."""
    return ((g.A_type + g.A_value) > 0).T.tocsr()


def excluded_mask(g, start_names: set[str]) -> np.ndarray:
    """bool[N]: nodes named in start_names, their helpers, and every node that (transitively)
    references any of them, by type or value."""
    first = {}
    for i, n in enumerate(g.names):
        first.setdefault(n, i)
    seen = np.zeros(g.N, dtype=bool)
    seen[np.array([first[n] for n in start_names if n in first], dtype=np.int64)] = True
    return close_over_users(seen, helper_groups(g), users_of(g))


def close_over_users(seen: np.ndarray, owner: np.ndarray, users: sp.csr_matrix) -> np.ndarray:
    """Adds to `seen` (in place) the helpers of its nodes and everything that transitively uses them."""
    seen |= seen[owner]
    frontier = np.flatnonzero(seen)
    while len(frontier):
        nxt = np.unique(_gather_rows(users.indptr, users.indices, frontier))
        frontier = nxt[~seen[nxt]]
        seen[frontier] = True
    return seen


def extend(A_K: sp.csr_matrix, rows: list[np.ndarray], n: int) -> sp.csr_matrix:
    """A_K (K x K) with K's rows widened to n columns and `rows` appended (column lists)."""
    nK = A_K.shape[0]
    top = sp.csr_matrix((A_K.data, A_K.indices, A_K.indptr), shape=(nK, n))
    lens = [len(r) for r in rows]
    idx = np.concatenate(rows).astype(np.int64) if sum(lens) else np.empty(0, np.int64)
    bot = sp.csr_matrix((np.ones(len(idx), np.float32), idx, np.concatenate([[0], np.cumsum(lens)])),
                        shape=(len(rows), n))
    A = sp.vstack([top, bot], format="csr")
    A.sort_indices()
    return A


def weighted(A: sp.csr_matrix, kind: str, device) -> torch.Tensor:
    """Row-normalised torch CSR, with the same schemes as graph_data._edge_weights."""
    deg = np.diff(A.indptr)
    d = np.maximum(deg, 1).astype(np.float32)
    w = {"mean": 1.0 / d, "sum": np.ones_like(d), "sqrt": d ** -0.5}[kind]
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),
                                   torch.from_numpy(A.indices.astype(np.int64)),
                                   torch.from_numpy(np.repeat(w, deg).astype(np.float32)),
                                   size=A.shape).to(device)


def relation_mats(AT: sp.csr_matrix, AV: sp.csr_matrix, relations, kinds: dict, device) -> dict:
    """Same semantics as PrefixGraph.mats: the candidate has a type row but no value row, so
    type_rev hears from it and value_rev does not."""
    out = {}
    if "type_fwd" in relations:
        out["type_fwd"] = weighted(AT, kinds["type_fwd"], device)
    if "type_rev" in relations:
        out["type_rev"] = weighted(AT.T.tocsr(), kinds["type_rev"], device)
    if "value_fwd" in relations:
        out["value_fwd"] = weighted(AV, kinds["value_fwd"], device)
    if "value_rev" in relations:
        out["value_rev"] = weighted(AV.T.tocsr(), kinds["value_rev"], device)
    return out


# ---------------------------------------------------------------------------- models

def load_model(path: Path, in_dim: int, device):
    s = torch.load(path, map_location="cpu", weights_only=False)
    a = s["args"]
    model = LeanGNN(in_dim, a["dim"], a["rounds"], tuple(a["relations"]), a["head_hidden"],
                    a["head_layers"], grad_ckpt=False)
    model.load_state_dict(s["model"])
    model.eval().to(device)
    desc = (f"dim {a['dim']}, rounds {a['rounds']}, head {a['head_hidden']}x{a['head_layers']}, "
            f"relations {','.join(a['relations']) or 'none'}, epoch {s.get('epoch')}")
    return model, a.get("edge_weight", "mean"), desc


def label_for(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


# ---------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--emb-dir", type=Path, required=True)
    p.add_argument("--mpr-dir", type=Path, required=True, help="output of mpr_extract.py + mpr_embed.sbatch")
    p.add_argument("--benchmark", type=Path, default=REPO_ROOT / "LeanGraphSearch" / "benchmark" / "MathlibMPR.json")
    p.add_argument("--ckpt", type=Path, nargs="*", default=[], help="checkpoints (ckpt*.pt) to evaluate")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--top", type=int, default=20, help="top-ranked names saved per problem and model")
    args = p.parse_args()
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- library
    g = load_graph_dir(args.graph_dir)
    E, emb_names = load_embeddings(args.emb_dir)
    check_alignment(g.names, emb_names)
    problems = {pr["id"]: pr for pr in json.loads(args.benchmark.read_text(encoding="utf-8"))}
    snapshot = set(g.names)
    in_snapshot = {pid for pid, pr in problems.items() if pr["formal_main_result"] in snapshot}
    excl = excluded_mask(g, {problems[pid]["formal_main_result"] for pid in in_snapshot})
    keep = np.flatnonzero(~excl)
    nK = len(keep)
    print(f"library {g.N:,} nodes; {len(in_snapshot)} benchmark theorems already in it; "
          f"excluding {int(excl.sum()):,} nodes (them, their helpers and dependents) -> |K| {nK:,}", flush=True)
    AT_K = g.A_type[keep][:, keep].tocsr()
    AV_K = g.A_value[keep][:, keep].tocsr()
    pos_of = {}
    for pos, i in enumerate(keep):
        pos_of.setdefault(g.names[i], pos)
    K_names = [g.names[i] for i in keep]
    K_target = human_theorem_mask(g)[keep]

    # ---- benchmark records + their embeddings
    records = [json.loads(l) for l in (args.mpr_dir / "records.jsonl").open(encoding="utf-8") if l.strip()]
    shard = args.mpr_dir / "emb" / "shard_0_of_1"
    XR, r_names = load_embeddings(shard)
    check_alignment([dotted(r["name"]) for r in records], r_names, "records.jsonl", "mpr embeddings")
    if XR.shape[1] != E.shape[1]:
        raise SystemExit(f"embedding width {XR.shape[1]} != library {E.shape[1]}")
    by_problem: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_problem.setdefault(r["benchmark_id"], []).append(i)
    report = {e["id"]: e for e in json.loads((args.mpr_dir / "extract_report.json").read_text())}

    # ---- models
    models = []
    for path in args.ckpt:
        m, ew, desc = load_model(path, E.shape[1], device)
        models.append((label_for(path), m, parse_edge_weights(ew), desc))
        print(f"model {label_for(path)}: {desc}, edge weights {ew}", flush=True)
    labels = [lab for lab, *_ in models] + ["cosine"]

    max_extra = max((len(v) for v in by_problem.values()), default=0)
    X = torch.empty(nK + max_extra + 1, E.shape[1], dtype=torch.float16, device=device)
    for s in range(0, nK, 50_000):   # fill K's features in chunks (E is memory-mapped)
        ids = keep[s:s + 50_000]
        X[s:s + len(ids)] = torch.from_numpy(np.asarray(E[ids], dtype=np.float16)).to(device)

    rows_out, scored_rows = [], {lab: [] for lab in labels}
    for pid, prob in problems.items():
        rec_ids = by_problem.get(pid)
        groups = prob["premise_group"]
        info = {"id": pid, "main_name": prob["formal_main_result"], "in_snapshot": pid in in_snapshot,
                "status": report.get(pid, {}).get("status", "missing")}
        if not rec_ids or info["status"] != "ok":
            for lab in labels:   # an unextracted problem counts as a complete miss
                scored_rows[lab].append(score_one([], groups, KS))
            rows_out.append(info)
            print(f"{pid}: skipped ({info['status']})", flush=True)
            continue

        main_i = next(i for i in rec_ids if records[i]["role"] == "main")
        extras = [i for i in rec_ids if records[i]["role"] == "extra" and dotted(records[i]["name"]) not in pos_of]
        x_pos = {dotted(records[i]["name"]): nK + j for j, i in enumerate(extras)}
        cand = nK + len(extras)
        n = cand + 1
        unresolved = {"type": 0, "value": 0}

        def resolve(i, field, self_pos):
            out = set()
            for ref in records[i].get(field) or []:
                name = dotted(ref)
                q = x_pos.get(name, pos_of.get(name))
                if q is None:
                    if i == main_i:
                        unresolved["type" if field == "typeReferences" else "value"] += 1
                elif q != self_pos:
                    out.add(q)
            return np.array(sorted(out), dtype=np.int64)

        type_rows = [resolve(i, "typeReferences", nK + j) for j, i in enumerate(extras)]
        value_rows = [resolve(i, "valueReferences", nK + j) for j, i in enumerate(extras)]
        cand_types = resolve(main_i, "typeReferences", cand)
        AT = extend(AT_K, type_rows + [cand_types], n)
        AV = extend(AV_K, value_rows + [np.empty(0, np.int64)], n)

        x_target = np.array([records[i].get("kind") == "theorem" and not records[i].get("auto_generated")
                             for i in extras], dtype=bool)
        scored = np.concatenate([np.flatnonzero(K_target), nK + np.flatnonzero(x_target)])
        scored_names = K_names + [dotted(records[i]["name"]) for i in extras]
        scored_names = [scored_names[q] for q in scored]
        scored_set = set(scored_names)
        scored_t = torch.from_numpy(scored).to(device)

        for j, i in enumerate(extras):
            X[nK + j] = torch.from_numpy(np.asarray(XR[i], dtype=np.float16)).to(device)
        X[cand] = torch.from_numpy(np.asarray(XR[main_i], dtype=np.float16)).to(device)
        Xq = X[:n]

        reachable = [g_ for g_ in groups if any(d in scored_set for d in g_["docs"])]
        info.update(n_extra=len(extras), n_type_refs=int(len(cand_types)),
                    n_type_refs_unresolved=unresolved["type"],
                    gold_groups=len(groups), gold_groups_reachable=len(reachable),
                    unreachable_docs=sorted({d for g_ in groups for d in g_["docs"]} - scored_set),
                    models={})

        mats_cache = {}
        results = []
        for lab, model, kinds, _ in models:
            key = (model.relations, tuple(sorted(kinds.items())))
            if key not in mats_cache:
                mats_cache[key] = relation_mats(AT, AV, model.relations, kinds, device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(Xq, mats_cache[key], cand, scored_t)
            results.append((lab, logits.float()))
        with torch.no_grad():
            q = Xq[cand].float()
            cos = torch.cat([Xq[scored_t[s:s + 65536]].float() @ q for s in range(0, len(scored), 65536)])
        results.append(("cosine", cos))

        name_to_idx = {nm: k for k, nm in enumerate(scored_names)}
        gold_docs = {d for g_ in groups for d in g_["docs"]} & set(name_to_idx)
        for lab, scores in results:
            top = torch.topk(scores, min(max(KS[-1], args.top), len(scores))).indices.cpu().numpy()
            retrieved = [scored_names[t] for t in top]
            sc = score_one(retrieved, groups, KS)
            scored_rows[lab].append(sc)
            # pessimistic rank (ties count against) of every gold doc that can be ranked
            ranks = {d: int((scores >= scores[name_to_idx[d]]).sum()) for d in sorted(gold_docs)}
            info["models"][lab] = {"recall_group": sc["recall_group"], "covered": sc["covered"],
                                   "gold_ranks": ranks, "top": retrieved[: args.top]}
        rows_out.append(info)
        mr = {lab: info["models"][lab]["recall_group"][16] for lab in labels}
        print(f"{pid}: |K|+{len(extras)} typeRefs {len(cand_types)} (+{unresolved['type']} unresolved) "
              f"groups {len(reachable)}/{len(groups)} reachable  R@16 "
              + "  ".join(f"{lab} {v:.2f}" for lab, v in mr.items()), flush=True)
        del mats_cache

    # ---- summaries: all 69 (failures = misses), and the problems not in the training snapshot
    ids = list(problems)
    unseen = [k for k, pid in enumerate(ids) if pid not in in_snapshot]
    subsets = {"all": list(range(len(ids))), "not_in_snapshot": unseen}
    summary = {"n_problems": len(ids), "n_extracted": sum(r.get("status") == "ok" for r in rows_out),
               "in_snapshot": sorted(in_snapshot), "excluded_nodes": int(excl.sum()), "K": nK,
               "models": {lab: desc for lab, _, _, desc in models}, "ks": KS, "results": {}}
    ceiling = []
    for r in rows_out:
        gg = r.get("gold_groups") or len(problems[r["id"]]["premise_group"])
        ceiling.append(r.get("gold_groups_reachable", 0) / max(gg, 1))
    for sub, idx in subsets.items():
        summary["results"][sub] = {"n": len(idx), "recall_ceiling": 100 * float(np.mean([ceiling[k] for k in idx]))}
        for lab in labels:
            summary["results"][sub][lab] = aggregate([scored_rows[lab][k] for k in idx], KS)
    (args.out / "per_problem.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))

    md = [f"# MathlibMPR premise retrieval\n",
          f"{summary['n_extracted']}/{len(ids)} problems extracted; unextracted ones count as misses. "
          f"|K| = {nK:,} after excluding {int(excl.sum()):,} nodes. "
          f"Group Recall@k / Covered@k in percent (LeanGraphSearch's metric).\n"]
    for sub, res in summary["results"].items():
        md.append(f"\n## {sub} (n = {res['n']}; recall ceiling {res['recall_ceiling']:.1f}%: "
                  f"groups with a gold premise among the scored theorems)\n")
        md.append("| model | " + " | ".join(f"R@{k}" for k in KS) + " | " + " | ".join(f"Cov@{k}" for k in KS) + " |")
        md.append("|---|" + "---:|" * (2 * len(KS)))
        for lab in labels:
            m = res[lab]
            md.append(f"| {lab} | " + " | ".join(f"{m['recall_group'][k]:.1f}" for k in KS) + " | "
                      + " | ".join(f"{m['covered'][k]:.1f}" for k in KS) + " |")
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {args.out}/summary.md, summary.json, per_problem.jsonl in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
