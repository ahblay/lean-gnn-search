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

# How a relation's edges are weighted. All schemes depend only on a node's own neighbour count in
# the current prefix, so they never use information about declarations that are not yet in K.
#   mean : 1 / deg        (average of the neighbours)
#   sum  : 1              (sum of the neighbours)
#   sqrt : 1 / sqrt(deg)  (in between)
EDGE_WEIGHTS = ("mean", "sum", "sqrt")


def parse_edge_weights(spec: str | None) -> dict[str, str]:
    """'mean' -> every relation uses mean. 'sum' likewise. 'type_rev=sum,value_rev=sqrt' overrides
    single relations on top of mean. A bare scheme resets all relations, so put it first:
    'sqrt,type_rev=sum' = sqrt everywhere except type_rev."""
    out = {r: "mean" for r in RELATIONS}
    for tok in filter(None, (t.strip() for t in (spec or "").split(","))):
        if "=" in tok:
            r, k = (x.strip() for x in tok.split("=", 1))
            if r not in RELATIONS:
                raise ValueError(f"unknown relation {r!r} in edge weights {spec!r}")
            if k not in EDGE_WEIGHTS:
                raise ValueError(f"unknown edge weight {k!r}; choose from {EDGE_WEIGHTS}")
            out[r] = k
        else:
            if tok not in EDGE_WEIGHTS:
                raise ValueError(f"unknown edge weight {tok!r}; choose from {EDGE_WEIGHTS}")
            out = {r: tok for r in RELATIONS}
    return out


def _scalar_weight(kind: str, deg: int) -> float:
    return {"mean": 1.0 / deg, "sum": 1.0, "sqrt": deg ** -0.5}[kind]


def _edge_weights(kind: str, deg_per_edge: torch.Tensor) -> torch.Tensor:
    """Weight of every edge, given the neighbour count of the edge's row."""
    d = deg_per_edge.clamp(min=1).float()
    if kind == "mean":
        return 1.0 / d
    if kind == "sum":
        return torch.ones_like(d)
    if kind == "sqrt":
        return d.rsqrt()
    raise ValueError(kind)


def _row_max_col(A: sp.csr_matrix) -> np.ndarray:
    """Largest column index in each row (-1 for empty rows). Needs sorted indices."""
    last = A.indptr[1:] - 1
    out = np.full(A.shape[0], -1, dtype=np.int64)
    nz = A.indptr[1:] > A.indptr[:-1]
    out[nz] = A.indices[last[nz]]
    return out


class _FwdCSR:
    """A forward relation (row = referencing node) in position space, on device.

    Every row of a node already in K only points into K (the schedule guarantees it), so the
    matrix of K never changes during an epoch: its edge weights are computed once here, and a
    query just takes a row prefix (a view, no copy). Only the candidate's own row is built per query.
    """

    def __init__(self, A: sp.csr_matrix, device: torch.device, kind: str):
        A = A.tocsr()
        A.sort_indices()
        self.kind = kind
        self._indptr = A.indptr.astype(np.int64)    # host copies: no GPU sync to find slice bounds
        self._indices = A.indices.astype(np.int64)
        self.crow = torch.from_numpy(self._indptr).to(device)
        self.col = torch.from_numpy(self._indices).to(device)
        deg = self.crow.diff()
        row = torch.repeat_interleave(torch.arange(A.shape[0], device=device), deg)
        self.w = _edge_weights(kind, deg[row])      # full-row degrees = K-row degrees

    def matrix(self, t: int, candidate_row: bool) -> torch.Tensor:
        """(t+1, t+1) CSR over K plus the candidate at position t. With candidate_row the candidate's
        row keeps its entries with col < t (its typeRefs into K); otherwise that row is empty."""
        n = t + 1
        end = int(self._indptr[t])
        crow = self.crow[: t + 1]
        if not candidate_row:
            return torch.sparse_csr_tensor(torch.cat([crow, crow[t:t + 1]]), self.col[:end],
                                           self.w[:end], size=(n, n))
        a, b = end, int(self._indptr[t + 1])
        k = int(np.searchsorted(self._indices[a:b], t))   # row entries are sorted: col < t is a prefix
        if k == 0:
            return torch.sparse_csr_tensor(torch.cat([crow, crow[t:t + 1]]), self.col[:end],
                                           self.w[:end], size=(n, n))
        cw = self.w.new_full((k,), _scalar_weight(self.kind, k))
        return torch.sparse_csr_tensor(
            torch.cat([crow, crow.new_full((1,), end + k)]),
            torch.cat([self.col[:end], self.col[a:a + k]]),
            torch.cat([self.w[:end], cw]), size=(n, n))


class _RevCSR:
    """A reverse relation (row = referenced node, entries = its users) in position space, on device.

    Which users count depends on the prefix, so the weights are computed per query."""

    def __init__(self, A: sp.csr_matrix, device: torch.device, kind: str):
        A = A.tocsr()
        A.sort_indices()
        self.kind = kind
        self._indptr = A.indptr.astype(np.int64)
        self.crow = torch.from_numpy(self._indptr).to(device)
        self.col = torch.from_numpy(A.indices.astype(np.int64)).to(device)
        self.row = torch.repeat_interleave(
            torch.arange(A.shape[0], device=device), self.crow.diff())

    def prefix(self, n_rows: int, col_limit: int, n: int) -> torch.Tensor:
        """Rows [0, n_rows) keeping only entries with col < col_limit, as an (n, n) CSR, weighted
        by the row's remaining neighbour count."""
        end = int(self._indptr[n_rows])
        col, row = self.col[:end], self.row[:end]
        keep = col < col_limit
        col, row = col[keep], row[keep]
        counts = torch.bincount(row, minlength=n)
        crow = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        return torch.sparse_csr_tensor(crow, col, _edge_weights(self.kind, counts[row]), size=(n, n))


class PrefixGraph:
    """The graph renumbered by one epoch's order, so that the known set K is always a prefix.

    order[p] = node at position p. At a query at position t, K = positions [0, t) and the
    candidate c sits at position t. Every node in K references only nodes in K (the schedule
    guarantees this; check_closed verifies it), so K's relation matrices are row prefixes of the
    permuted matrices. The candidate keeps only its typeRef edges into K; it has no valueRef edges.

    edge_weights: a string for parse_edge_weights, or a {relation: scheme} dict (default: mean).
    """

    def __init__(self, g: GraphData, E: np.ndarray, order: np.ndarray, device: torch.device,
                 edge_weights: str | dict | None = None):
        self.order = np.asarray(order, dtype=np.int64)
        kinds = edge_weights if isinstance(edge_weights, dict) else parse_edge_weights(edge_weights)
        AT = g.A_type[self.order][:, self.order].tocsr()
        AV = g.A_value[self.order][:, self.order].tocsr()
        AT.sort_indices()
        AV.sort_indices()
        self._max_col = {"type": _row_max_col(AT), "value": _row_max_col(AV)}
        self.fwd_type = _FwdCSR(AT, device, kinds["type_fwd"])
        self.rev_type = _RevCSR(AT.T.tocsr(), device, kinds["type_rev"])
        self.fwd_value = _FwdCSR(AV, device, kinds["value_fwd"])
        self.rev_value = _RevCSR(AV.T.tocsr(), device, kinds["value_rev"])
        self.E = torch.from_numpy(np.ascontiguousarray(E[self.order])).to(device)  # fp16

    def check_closed(self, unit_len: np.ndarray) -> None:
        """Fail unless every node only references nodes of its own unit or earlier ones. The fast
        forward matrices rely on this; a violation would otherwise give out-of-range columns."""
        starts = np.flatnonzero(unit_len)
        lens = unit_len[starts]
        unit_end = np.repeat(starts + lens, lens)
        for name, mc in self._max_col.items():
            bad = np.flatnonzero(mc >= unit_end)
            if len(bad):
                raise SystemExit(f"{name} graph: {len(bad)} nodes reference a node outside their unit or "
                                 f"earlier units (first at position {int(bad[0])}); the schedule is wrong")

    def mats(self, t: int, relations: tuple[str, ...]) -> dict[str, torch.Tensor]:
        """Weighted relation matrices over positions [0, t] (K plus the candidate at t)."""
        n = t + 1
        out = {}
        if "type_fwd" in relations:   # K rows + the candidate's typeRefs into K
            out["type_fwd"] = self.fwd_type.matrix(t, candidate_row=True)
        if "type_rev" in relations:   # K nodes hear from K users and from the candidate
            out["type_rev"] = self.rev_type.prefix(n, n, n)
        if "value_fwd" in relations:  # K rows only; the candidate's value row is empty
            out["value_fwd"] = self.fwd_value.matrix(t, candidate_row=False)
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