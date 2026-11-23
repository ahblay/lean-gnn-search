import torch, torch.nn as nn
import numpy as np
from infer import LeanGNN


EMBEDDING_DIM = 4096
MSG_DIM = 4096
ROUNDS_MSG_PASSING = 20
MLP_LAYERS = 1
HEAD_LAYERS = 1


# assumes that columns denote all the inward edges
# Nat.add_comm ---> Nat.add (Nat.add_comm depends on Nat.add). Therefore there is a 1 in the column of Nat.add at the row of Nat.add_comm
def chooseCandidates(A, mask):
    '''Given the adjacency matrix and a filter (set of nodes already included),
    return the set of nodes that depend only on nodes in the filter.

    A is an (N, N) sparse CSR tensor, where A[i, j] != 0 means "i depends on j".
    Every stored entry counts as an edge.

    filter: a 1-D tensor (or list) of node ids. Start with [].

    Returns a 1-D LongTensor of node ids, ascending. Nodes already in the
    filter are included, so the output can be passed back in as the next filter.
    '''
    crow = A.crow_indices()

    # 1 for every stored edge whose destination is outside the filter
    bad = (~mask[A.col_indices()]).to(torch.long)

    # bad edges per row, via a cumulative sum over the CSR row boundaries
    c = torch.cat([bad.new_zeros(1), bad.cumsum(0)])
    bad_per_row = c[crow[1:]] - c[crow[:-1]]

    # returns a tensor of booleans on the same device as the matrix
    return bad_per_row == 0

def submatrix_sparse_csr(A, mask):
    '''Return (A_sub, idx), where A_sub = A[mask][:, mask] as a (k, k) sparse CSR
    tensor, and idx is a 1-D LongTensor mapping new node id -> original node id.

    Edges from masked nodes to unmasked nodes are dropped.
    '''
    n = A.shape[0]
    crow = A.crow_indices()
    cols = A.col_indices()
    vals = A.values()

    idx = mask.nonzero(as_tuple=True)[0]
    k = idx.numel()

    # old id -> new id (only meaningful where mask is True)
    new_id = torch.full((n,), -1, dtype=torch.long, device=crow.device)
    new_id[idx] = torch.arange(k, device=crow.device)

    # row index of every stored entry
    rows = torch.repeat_interleave(torch.arange(n, device=crow.device), crow.diff())

    # keep entries whose row AND column are both in the mask
    keep = mask[rows] & mask[cols]
    new_rows = new_id[rows[keep]]
    new_cols = new_id[cols[keep]]

    # new row pointers from per-row counts
    counts = torch.bincount(new_rows, minlength=k)
    new_crow = torch.cat([counts.new_zeros(1), counts.cumsum(0)])

    A_sub = torch.sparse_csr_tensor(new_crow, new_cols, vals[keep], size=(k, k))
    return A_sub, idx

def train(A, E):

    numNodes = A.shape[0]
    crow = A.crow_indices()

    kernelMask = chooseCandidates(A, torch.zeros(numNodes, dtype=torch.bool, device=crow.device))

    myGNN = LeanGNN(EMBEDDING_DIM, MSG_DIM, ROUNDS_MSG_PASSING, MLP_LAYERS, HEAD_LAYERS)

    # rounds of training is a function of numbers of nodes not in the kernel. Iteratively add a node and train on link prediction correctness
    while kernelMask.sum().item() != numNodes:

        # return result of chooseCandidates will include the old mask and some more
        # therefore the XOR gets us the 'some more'
        candidatesMask = chooseCandidates(A, kernelMask) ^ kernelMask

        idx = candidatesMask.nonzero(as_tuple=True)[0]

        for i in idx:

            predictedEdges = myGNN.forward(submatrix_sparse_csr(A, kernelMask), E[kernelMask], E[i])

            kernelMask[i] = True





        