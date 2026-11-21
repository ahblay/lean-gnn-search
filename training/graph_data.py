"""Load the dependency graph and Qwen embeddings, and print some stats.

Conventions:
- Nodes have ids 0..N-1; node i is row i of embeddings.npy (and line i of names.json).
- A[i, j] != 0 means "node i depends on node j" (src -> dst in graph_adjacency.npz).
"""

import argparse
import json

import numpy as np
import torch


def load_adjacency(npz_path):
    """graph_adjacency.npz (src, dst, weight, n) -> (N, N) sparse CSR tensor, float32.

    CSR stores only the nonzero entries, row by row, so A @ X costs O(edges), not O(N^2).
    Duplicate (src, dst) pairs are merged by summing their weights.
    """
    z = np.load(npz_path)
    n = int(z["n"][0])
    indices = torch.stack([torch.from_numpy(z["src"]), torch.from_numpy(z["dst"])])
    values = torch.from_numpy(z["weight"].astype(np.float32))
    A = torch.sparse_coo_tensor(indices, values, (n, n)).coalesce().to_sparse_csr()
    return A, len(values)  # also return the raw edge count, to detect duplicates


def load_embeddings(npy_path):
    """embeddings.npy -> (N, D) float16 tensor."""
    X = np.load(npy_path)
    if X.dtype != np.float16:
        X = X.astype(np.float16)
    return torch.from_numpy(X)


def degree_stats(name, deg):
    deg = deg.float()
    print(f"  {name:10s} mean {deg.mean():.2f}  median {deg.median():.0f}  max {deg.max():.0f}  "
          f"zero {(deg == 0).sum().item()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", required=True, help="graph_adjacency.npz")
    p.add_argument("--embeddings", required=True, help="embeddings.npy")
    p.add_argument("--names", help="names.json (optional, to label the top nodes)")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()

    A, raw_edges = load_adjacency(args.graph)
    X = load_embeddings(args.embeddings)
    names = json.loads(open(args.names).read()) if args.names else None
    N = A.shape[0]

    print("graph")
    print(f"  nodes {N:,}   edges {A._nnz():,}   duplicate edges merged {raw_edges - A._nnz():,}")
    print(f"  density {A._nnz() / N**2:.2e}")

    rows = torch.repeat_interleave(torch.arange(N), A.crow_indices().diff())
    cols = A.col_indices()
    vals = A.values()
    print(f"  self-loops {(rows == cols).sum().item()}")
    print(f"  weights: min {vals.min():.3g}  max {vals.max():.3g}  distinct {vals.unique().numel()}")

    out_deg = A.crow_indices().diff()             # how many nodes each node depends on
    in_deg = torch.bincount(cols, minlength=N)    # how many nodes depend on each node
    print("degrees")
    degree_stats("out (deps)", out_deg)
    degree_stats("in (users)", in_deg)
    print(f"  isolated nodes {((out_deg == 0) & (in_deg == 0)).sum().item()}")

    label = (lambda i: names[i]) if names else (lambda i: f"node {i}")
    print(f"most depended-on (top {args.top})")
    for i in in_deg.topk(args.top).indices.tolist():
        print(f"  {in_deg[i].item():>7,}  {label(i)}")

    print("embeddings")
    print(f"  shape {tuple(X.shape)}   dtype {X.dtype}   {X.numel() * X.element_size() / 2**30:.2f} GiB")
    norms = X[:10000].float().norm(dim=1)
    print(f"  norms (first 10k rows): min {norms.min():.4f}  max {norms.max():.4f}")

    print("alignment")
    print(f"  embedding rows == graph nodes: {X.shape[0] == N}")
    if names is not None:
        print(f"  names == graph nodes: {len(names) == N}")


if __name__ == "__main__":
    main()
