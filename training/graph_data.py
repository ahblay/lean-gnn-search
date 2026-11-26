"""Graph and embedding loading, alignment checks, and the per-epoch prefix graph.

Conventions:
- Node ids 0..N-1; node i is row i of embeddings.npy and entry i of names.json.
- A[i, j] = 1 means "declaration i references declaration j" (type or value reference).
- Four relations, each a mean over neighbours:
    type_fwd / value_fwd : node gathers from the declarations it references   (A   @ M)
    type_rev / value_rev : node gathers from the declarations that reference it (A.T @ M)

Run as a script to print graph and embedding statistics:
  python training/graph_data.py --graph-dir <dir> --emb-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

RELATIONS = ("type_fwd", "type_rev", "value_fwd", "value_rev")


# ---------------------------------------------------------------------------- loading

def load_adjacency(npz_path: Path, n_expected: int | None = None) -> sp.csr_matrix:
    """graph_adjacency.npz (src, dst, weight, n) -> binary (N, N) scipy CSR, sorted indices."""
    z = np.load(npz_path)
    n = int(z["n"][0])
    if n_expected is not None and n != n_expected:
        raise SystemExit(f"{npz_path}: n={n}, expected {n_expected}")
    src, dst = z["src"].astype(np.int64), z["dst"].astype(np.int64)
    A = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0  # binary edges
    A.setdiag(0)
    A.eliminate_zeros()
    A.sort_indices()
    return A


@dataclass
class GraphData:
    names: list[str]
    kind: list[str]
    auto_generated: np.ndarray  # bool[N]
    module: list[str]
    A_type: sp.csr_matrix
    A_value: sp.csr_matrix

    @property
    def N(self) -> int:
        return len(self.names)

    def subset(self, ids: np.ndarray) -> "GraphData":
        """Induced subgraph on `ids` (in the given order)."""
        ids = np.asarray(ids, dtype=np.int64)
        pick = lambda xs: [xs[i] for i in ids]  # noqa: E731
        sub = lambda A: A[ids][:, ids].tocsr()  # noqa: E731
        return GraphData(pick(self.names), pick(self.kind), self.auto_generated[ids],
                         pick(self.module), sub(self.A_type), sub(self.A_value))


def load_graph_dir(graph_dir: Path) -> GraphData:
    """Reads the output of setup_scripts/build_graphs.py."""
    graph_dir = Path(graph_dir)
    meta = json.loads((graph_dir / "node_meta.json").read_text(encoding="utf-8"))
    names = [m["name"] for m in meta]
    for sub in ("type", "value"):
        nodes = json.loads((graph_dir / sub / "nodes.json").read_text(encoding="utf-8"))
        check_alignment([str(n["name"]) for n in nodes], names, f"{sub}/nodes.json", "node_meta.json")
    return GraphData(
        names=names,
        kind=[str(m.get("kind") or "") for m in meta],
        auto_generated=np.array([bool(m.get("auto_generated")) for m in meta], dtype=bool),
        module=[str(m.get("module") or "") for m in meta],
        A_type=load_adjacency(graph_dir / "type" / "graph_adjacency.npz", len(names)),
        A_value=load_adjacency(graph_dir / "value" / "graph_adjacency.npz", len(names)),
    )


def load_embeddings(emb_dir: Path) -> tuple[np.ndarray, list[str]]:
    """embeddings.npy (N, D) fp16 + names.json from the embedding pipeline's merge.py."""
    emb_dir = Path(emb_dir)
    X = np.load(emb_dir / "embeddings.npy", mmap_mode="r")
    names = json.loads((emb_dir / "names.json").read_text(encoding="utf-8"))
    if X.shape[0] != len(names):
        raise SystemExit(f"{emb_dir}: {X.shape[0]} embedding rows but {len(names)} names")
    return X, names


def check_alignment(a: list[str], b: list[str], a_label: str = "graph", b_label: str = "embeddings") -> None:
    """Fail hard unless the two name lists are identical, in order."""
    if a == b:
        return
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    detail = ""
    if first < min(len(a), len(b)):
        detail = f": {a_label}[{first}]={a[first]!r}, {b_label}[{first}]={b[first]!r}"
    raise SystemExit(f"FAIL: {a_label} ({len(a)} names) and {b_label} ({len(b)} names) "
                     f"differ, first at index {first}{detail}")


# ---------------------------------------------------------------------------- prefix graph

class _PermutedCSR:
    """One relation matrix in position space (rows/cols renumbered by the epoch order), on device."""

    def __init__(self, A: sp.csr_matrix, device: torch.device):
        A = A.tocsr()
        A.sort_indices()
        self.crow = torch.from_numpy(A.indptr.astype(np.int64)).to(device)
        self.col = torch.from_numpy(A.indices.astype(np.int64)).to(device)
        self.row = torch.repeat_interleave(
            torch.arange(A.shape[0], device=device), self.crow.diff())

    def prefix(self, n_rows: int, col_limit: int, n: int) -> torch.Tensor:
        """Rows [0, n_rows) keeping only entries with col < col_limit, as an (n, n) CSR whose
        rows are normalised to mean (each row sums to 1, or 0 if empty)."""
        end = int(self.crow[n_rows])
        col, row = self.col[:end], self.row[:end]
        keep = col < col_limit
        col, row = col[keep], row[keep]
        counts = torch.bincount(row, minlength=n)
        crow = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        vals = (1.0 / counts.clamp(min=1).float())[row]
        return torch.sparse_csr_tensor(crow, col, vals, size=(n, n))


class PrefixGraph:
    """The graph renumbered by one epoch's order, so that the known set K is always a prefix.

    order[p] = node at position p. At a query at position t, K = positions [0, t) and the
    candidate c sits at position t. Every node in K references only nodes in K (the schedule
    guarantees this), so K's relation matrices are row prefixes of the permuted matrices.
    The candidate keeps only its typeRef edges into K; it has no valueRef edges.
    """

    def __init__(self, g: GraphData, E: np.ndarray, order: np.ndarray, device: torch.device):
        self.order = np.asarray(order, dtype=np.int64)
        AT = g.A_type[self.order][:, self.order].tocsr()
        AV = g.A_value[self.order][:, self.order].tocsr()
        self.fwd_type = _PermutedCSR(AT, device)
        self.rev_type = _PermutedCSR(AT.T.tocsr(), device)
        self.fwd_value = _PermutedCSR(AV, device)
        self.rev_value = _PermutedCSR(AV.T.tocsr(), device)
        self.E = torch.from_numpy(np.ascontiguousarray(E[self.order])).to(device)  # fp16

    def mats(self, t: int, relations: tuple[str, ...]) -> dict[str, torch.Tensor]:
        """Mean-normalised relation matrices over positions [0, t] (K plus the candidate at t)."""
        n = t + 1
        out = {}
        if "type_fwd" in relations:   # K rows + the candidate's typeRefs into K
            out["type_fwd"] = self.fwd_type.prefix(n, t, n)
        if "type_rev" in relations:   # K nodes hear from K users and from the candidate
            out["type_rev"] = self.rev_type.prefix(n, n, n)
        if "value_fwd" in relations:  # K rows only; the candidate's value row is empty
            out["value_fwd"] = self.fwd_value.prefix(t, t, n)
        if "value_rev" in relations:  # K users only; never the candidate
            out["value_rev"] = self.rev_value.prefix(n, t, n)
        return out

    def features(self, t: int) -> torch.Tensor:
        return self.E[: t + 1]


# ---------------------------------------------------------------------------- stats

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--emb-dir", type=Path, help="embeddings.npy + names.json (optional)")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()

    g = load_graph_dir(args.graph_dir)
    print(f"nodes {g.N:,}")
    for label, A in (("type", g.A_type), ("value", g.A_value)):
        out_deg = np.diff(A.indptr)
        in_deg = np.bincount(A.indices, minlength=g.N)
        print(f"{label}: edges {A.nnz:,}  out-degree mean {out_deg.mean():.2f} max {out_deg.max()}  "
              f"in-degree max {in_deg.max()}  isolated {int(((out_deg == 0) & (in_deg == 0)).sum()):,}")
        for i in np.argsort(-in_deg)[: args.top]:
            print(f"    {in_deg[i]:>8,}  {g.names[i]}")

    if args.emb_dir:
        X, emb_names = load_embeddings(args.emb_dir)
        print(f"embeddings {X.shape} {X.dtype}")
        check_alignment(g.names, emb_names)
        print("embedding names match graph nodes row for row")


if __name__ == "__main__":
    main()
