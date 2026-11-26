"""The LeanGNN model.

Every node (library declarations and the candidate) starts from its Qwen embedding, projected
to `dim`. Each round of message passing, for every enabled relation r, a node averages its
neighbours' states, transforms them with its own matrix W_r, and the sum over relations is fed
to a shared LSTM cell that updates the node. The head scores the candidate c against nodes j
with an MLP on [h_c, h_j, |h_c - h_j|, h_c * h_j].
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from graph_data import RELATIONS


def build_mlp(in_dim, hidden_dim, out_dim, n_layers):
    layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def _spmm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Sparse @ dense in fp32: sparse matmul has no bf16 kernel, so autocast is disabled here."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return torch.sparse.mm(A, X.float())


class LeanGNN(nn.Module):

    def __init__(self, in_dim=4096, dim=1024, rounds=3, relations=RELATIONS,
                 head_hidden=1024, head_layers=1, grad_ckpt=True):
        super().__init__()
        unknown = set(relations) - set(RELATIONS)
        if unknown:
            raise ValueError(f"unknown relations {sorted(unknown)}")
        self.relations = tuple(relations)
        self.rounds = rounds
        self.grad_ckpt = grad_ckpt
        self.proj = nn.Linear(in_dim, dim)  # shared by library nodes and the candidate
        self.rel = nn.ModuleDict({r: nn.Linear(dim, dim, bias=False) for r in self.relations})
        self.cell = nn.LSTMCell(dim, dim)
        self.head = build_mlp(4 * dim, head_hidden, 1, head_layers)
        nn.init.zeros_(self.head[-1].weight)  # start with uniform scores
        nn.init.zeros_(self.head[-1].bias)

    def _round(self, H, C, mats):
        msg = torch.zeros_like(H)
        for r in self.relations:
            msg = msg + self.rel[r](_spmm(mats[r], H).to(H.dtype))
        H, C = self.cell(msg, (H, C))
        return H, C

    def forward(self, X: torch.Tensor, mats: dict, cand: int, scored: torch.Tensor) -> torch.Tensor:
        """X: (n, in_dim) node features, mats: relation -> (n, n) sparse, cand: candidate's row,
        scored: (S,) rows to score. Returns (S,) float32 logits."""
        # cast the (fp16) features straight to the compute dtype, avoiding an fp32 copy under autocast
        dev = X.device.type
        X = X.to(torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.proj.weight.dtype)
        H = self.proj(X)
        C = torch.zeros_like(H)
        for _ in range(self.rounds):
            if self.training and self.grad_ckpt:
                H, C = checkpoint(partial(self._round, mats=mats), H, C, use_reentrant=False)
            else:
                H, C = self._round(H, C, mats)
        hj = H[scored]
        hc = H[cand].expand_as(hj)
        z = self.head[:-1](torch.cat([hc, hj, (hc - hj).abs(), hc * hj], dim=1))
        # last layer in fp32: bf16 logits would tie across many of the ~10^5 scored nodes
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self.head[-1](z.float()).squeeze(1)
