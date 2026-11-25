import torch, torch.nn as nn
import numpy as np
from infer import LeanGNN
import os
import torch.nn.functional as F



LR = 1e-4 # learning rate
CLIP = 1.0
EPOCHS = 1
POS_WEIGHT_CAP = 100.0
CKPT_EVERY_STEPS = 500 # how often to save

EMBEDDING_DIM = 4096
MSG_DIM = 1024
HIDDEN_DIM_ENC = 1024
HIDDEN_DIM_HEAD = 1024
ROUNDS_MSG_PASSING = 5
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


def freshKernel(A):
    return chooseCandidates(A, torch.zeros(A.shape[0], dtype=torch.bool, device=A.device))


def buildLabels(A, i, kidx, n):
    """1 for each kernel node that candidate i depends on, in the kernel's local indexing."""
    crow, cols = A.crow_indices(), A.col_indices()
    deps = cols[int(crow[i]):int(crow[i + 1])]
    full = torch.zeros(n, device=A.device)
    full[deps] = 1.0
    return full[kidx]


def closedSubset(A, maxNodes):
    """Grow layer by layer until >= maxNodes. Closed under dependencies, so no edges are lost."""
    mask = freshKernel(A)
    while mask.sum().item() < maxNodes:
        new = chooseCandidates(A, mask) & ~mask
        if not new.any():
            break
        mask = mask | new
    return submatrix_sparse_csr(A, mask)   # (A_sub, idx)


def saveCheckpoint(path, model, opt, kernelMask, epoch, step):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "kernelMask": kernelMask.cpu(), "epoch": epoch, "step": step},
               path + ".tmp")
    os.replace(path + ".tmp", path)    # a job killed mid-write leaves the old file intact


def loadCheckpoint(path, model, opt, device):
    if not os.path.exists(path):
        return None
    s = torch.load(path, map_location=device)
    model.load_state_dict(s["model"])
    opt.load_state_dict(s["opt"])
    return s["epoch"], s["step"], s["kernelMask"].to(device)

def train(A, E, ckptPath="ckpt.pt"):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    A, E = A.to(device), E.to(device)
    numNodes = A.shape[0]

    model = LeanGNN(EMBEDDING_DIM, HIDDEN_DIM_ENC, HIDDEN_DIM_HEAD, MSG_DIM, ROUNDS_MSG_PASSING, MLP_LAYERS, HEAD_LAYERS).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    epoch, step, kernelMask = 0, 0, freshKernel(A)

    resumed = loadCheckpoint(ckptPath, model, opt, device)

    if resumed is not None:
        epoch, step, kernelMask = resumed
        print(f"resumed: epoch {epoch}, step {step}, kernel {kernelMask.sum().item()}/{numNodes}")

    while epoch < EPOCHS:

        while not kernelMask.all():

            candidatesMask = chooseCandidates(A, kernelMask) ^ kernelMask

            idx = candidatesMask.nonzero(as_tuple=True)[0]

            if idx.numel() == 0:    # self-loop or cycle: the rest can never become candidates
                print(f"{(~kernelMask).sum().item()} nodes unreachable; ending epoch")
                break

            for i in idx.tolist():
                A_sub, kidx = submatrix_sparse_csr(A, kernelMask)
                logits = model(A_sub, E[kidx].float(), E[i].float()).squeeze(1)
                labels = buildLabels(A, i, kidx, numNodes)

                p = labels.sum().item()
                pw = torch.tensor(min((len(labels) - p) / max(p, 1.0), POS_WEIGHT_CAP), device=device)
                loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()

                kernelMask[i] = True
                step += 1

                if step % 50 == 0:
                    print(f"epoch {epoch} step {step} kernel {len(kidx)} loss {loss.item():.4f}", flush=True)
                if step % CKPT_EVERY_STEPS == 0:
                    saveCheckpoint(ckptPath, model, opt, kernelMask, epoch, step)

        epoch += 1
        kernelMask = freshKernel(A)
        saveCheckpoint(ckptPath, model, opt, kernelMask, epoch, step)


if __name__ == "__main__":
    import argparse
    from graph_data import load_adjacency, load_embeddings
    p = argparse.ArgumentParser()
    p.add_argument("--graph", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--ckpt", default="ckpt.pt")
    p.add_argument("--maxNodes", type=int, default=0, help="train on a dependency-closed subset")
    args = p.parse_args()

    A, _ = load_adjacency(args.graph)
    E = load_embeddings(args.embeddings)
    if args.maxNodes:
        A, keep = closedSubset(A, args.maxNodes)
        E = E[keep]
    train(A, E, args.ckpt)