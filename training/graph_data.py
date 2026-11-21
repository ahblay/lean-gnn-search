"""Load the dependency graph and Qwen embeddings, and build inputs for LeanGNN.forward().

Conventions:
- Nodes have global ids 0..N-1; node i is row i of embeddings.npy.
- edge_index is a (2, E) int64 tensor; edge k is (src[k], dst[k]) = "src depends on dst".
- A subgraph is a set of global ids `nodes` (length k), renumbered locally to 0..k-1.
"""

import numpy as np
import torch


def load_graph(npz_path):
    """Edge list from LeanGraphSearch's graph_adjacency.npz -> (edge_index, N)."""
    z = np.load(npz_path)
    edge_index = torch.stack([torch.from_numpy(z["src"]), torch.from_numpy(z["dst"])])  # (2, E) int64
    n = int(z["n"][0])
    return edge_index, n


def load_embeddings(npy_path):
    """(N, 4096) float16, memory-mapped: rows are read from disk only when indexed."""
    return np.load(npy_path, mmap_mode="r")


def subgraph_inputs(X, edge_index, nodes, device):
    """Build (A, E) for LeanGNN.forward on the subgraph made of `nodes`.

    nodes: 1-D LongTensor of global ids, length k.
    Returns:
      A: (k, k) sparse; A[i, j] != 0 means local node i receives a message from j
         (i hears from what it depends on). Rows are mean-normalised.
      E: (k, 4096) float32 Qwen embeddings of the subgraph's nodes.
    """
    N, k = X.shape[0], len(nodes)

    # global id -> local id (0..k-1); -1 for nodes outside the subgraph
    local = torch.full((N,), -1, dtype=torch.long)
    local[nodes] = torch.arange(k)

    # keep edges with both ends in the subgraph, renumbered to local ids
    src, dst = edge_index
    keep = (local[src] >= 0) & (local[dst] >= 0)
    rows, cols = local[src[keep]], local[dst[keep]]  # swap to send messages the other way

    # mean aggregation: each row's weights sum to 1, so hubs don't blow up
    deg = torch.bincount(rows, minlength=k).clamp(min=1)
    vals = 1.0 / deg[rows].float()
    A = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (k, k)).coalesce().to(device)

    E = torch.from_numpy(X[nodes.numpy()].astype(np.float32)).to(device)
    return A, E


def frontier_edges(edge_index, in_set):
    """Edges leaving the subgraph: subgraph node s depends on outside node c.

    in_set: (N,) bool, True for nodes in the subgraph.
    Returns (f_src, f_dst): global ids of each leaving edge's endpoints.
    """
    src, dst = edge_index
    leaving = in_set[src] & ~in_set[dst]
    return src[leaving], dst[leaving]


def candidate_inputs(X, c, device):
    """(1, 4096) float32 embedding of candidate node c (global id), for LeanGNN.forward."""
    return torch.from_numpy(X[int(c)].astype(np.float32)).to(device).unsqueeze(0)


def candidate_labels(nodes, f_src, f_dst, c):
    """(k,) float: 1 where subgraph node nodes[i] depends on candidate c, else 0."""
    return torch.isin(nodes, f_src[f_dst == c]).float()
