#!/usr/bin/env python3
"""Inspect embeddings.npy (dense fp16 matrix) and graph_adjacency.npz (sparse adjacency matrix)."""

import sys

import numpy as np
import scipy.sparse as sp

EMBEDDINGS_PATH = "embeddings.npy"
GRAPH_PATH = "graph_adjacency.npz"


def fmt_bytes(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def inspect_embeddings(path):
    print("=" * 60)
    print(f"EMBEDDINGS: {path}")
    print("=" * 60)

    # mmap so we don't double memory use while loading
    emb = np.load(path, mmap_mode="r")

    print(f"Type:            {type(emb).__name__}")
    print(f"Shape:           {emb.shape}")
    print(f"Dtype:           {emb.dtype}")
    print(f"Dimensions:      {emb.ndim}")
    print(f"Total elements:  {emb.size:,}")
    print(f"Memory size:     {fmt_bytes(emb.nbytes)}")

    if emb.ndim == 2:
        print(f"Num rows (nodes/items): {emb.shape[0]:,}")
        print(f"Embedding dim:          {emb.shape[1]:,}")

    # Compute stats in float32 to avoid fp16 overflow/precision problems
    data = np.asarray(emb)
    f32 = data.astype(np.float32)

    n_nan = int(np.isnan(f32).sum())
    n_inf = int(np.isinf(f32).sum())
    print(f"\nNaN count:       {n_nan:,}")
    print(f"Inf count:       {n_inf:,}")

    finite = f32[np.isfinite(f32)]
    if finite.size:
        print("\nValue statistics (finite values only, computed in fp32):")
        print(f"  min:    {finite.min():.6f}")
        print(f"  max:    {finite.max():.6f}")
        print(f"  mean:   {finite.mean():.6f}")
        print(f"  std:    {finite.std():.6f}")
        print(f"  median: {np.median(finite):.6f}")
        pcts = np.percentile(finite, [1, 5, 25, 75, 95, 99])
        print("  percentiles (1/5/25/75/95/99): " + ", ".join(f"{p:.4f}" for p in pcts))
        print(f"  zeros:  {int((finite == 0).sum()):,} "
              f"({100 * (finite == 0).mean():.2f}%)")

    if f32.ndim == 2:
        norms = np.linalg.norm(f32, axis=1)
        print("\nRow L2 norms:")
        print(f"  min:    {norms.min():.4f}")
        print(f"  max:    {norms.max():.4f}")
        print(f"  mean:   {norms.mean():.4f}")
        print(f"  std:    {norms.std():.4f}")
        print(f"  all-zero rows: {int((norms == 0).sum()):,}")

        col_mean = f32.mean(axis=0)
        col_std = f32.std(axis=0)
        print("\nPer-dimension (column) stats:")
        print(f"  mean of col means: {col_mean.mean():.6f} "
              f"(range {col_mean.min():.4f} .. {col_mean.max():.4f})")
        print(f"  mean of col stds:  {col_std.mean():.6f} "
              f"(range {col_std.min():.4f} .. {col_std.max():.4f})")
        print(f"  constant columns:  {int((col_std == 0).sum()):,}")

        n_unique_rows = len(np.unique(data, axis=0))
        print(f"\nUnique rows:     {n_unique_rows:,} / {data.shape[0]:,}")

        print("\nFirst 3 rows (first 8 dims):")
        print(data[:3, :8])

    return emb


def inspect_graph(path):
    print()
    print("=" * 60)
    print(f"GRAPH ADJACENCY: {path}")
    print("=" * 60)

    A = sp.load_npz(path)

    n_rows, n_cols = A.shape
    nnz = A.nnz
    print(f"Type:            {type(A).__name__}")
    print(f"Format:          {A.format}")
    print(f"Shape:           {A.shape}")
    print(f"Dtype:           {A.dtype}")
    print(f"Stored entries (nnz): {nnz:,}")
    total = n_rows * n_cols
    print(f"Density:         {nnz / total:.3e}  ({100 * nnz / total:.6f}%)")

    mem = 0
    for attr in ("data", "indices", "indptr", "row", "col"):
        arr = getattr(A, attr, None)
        if isinstance(arr, np.ndarray):
            mem += arr.nbytes
    print(f"Memory size:     {fmt_bytes(mem)}")

    A = A.tocsr()
    A.sum_duplicates()

    # Values
    if A.nnz:
        vals = A.data
        print("\nEdge value statistics:")
        print(f"  min:    {vals.min()}")
        print(f"  max:    {vals.max()}")
        print(f"  mean:   {vals.mean():.6f}")
        uniq = np.unique(vals)
        if len(uniq) <= 10:
            print(f"  unique values: {uniq.tolist()}")
        else:
            print(f"  unique values: {len(uniq):,}")
        print(f"  explicit zeros stored: {int((vals == 0).sum()):,}")
        print(f"  NaN values: {int(np.isnan(vals.astype(np.float64)).sum()):,}")

    # Structure
    square = n_rows == n_cols
    print(f"\nSquare matrix:   {square}")
    if square:
        diag = A.diagonal()
        n_self = int((diag != 0).sum())
        print(f"Self-loops:      {n_self:,}")

        # Symmetry check
        diff = A - A.T
        symmetric = (diff.nnz == 0) or (abs(diff).max() == 0)
        print(f"Symmetric (undirected): {symmetric}")

        # Weighted or binary
        binary = A.nnz == 0 or np.all(np.isin(np.unique(A.data), [0, 1]))
        print(f"Binary (unweighted):    {binary}")

    # Degrees
    out_deg = np.diff(A.indptr)                 # nonzeros per row
    in_deg = np.diff(A.tocsc().indptr)          # nonzeros per column
    for name, deg in (("Out-degree (row nnz)", out_deg), ("In-degree (col nnz)", in_deg)):
        print(f"\n{name}:")
        print(f"  min:    {deg.min()}")
        print(f"  max:    {deg.max()}")
        print(f"  mean:   {deg.mean():.3f}")
        print(f"  median: {np.median(deg):.1f}")
        print(f"  std:    {deg.std():.3f}")
        print(f"  isolated (degree 0): {int((deg == 0).sum()):,}")

    # Top-degree nodes
    top = np.argsort(-out_deg)[:5]
    print("\nTop 5 nodes by out-degree: " +
          ", ".join(f"{i} ({out_deg[i]})" for i in top))

    # Connected components
    if square:
        from scipy.sparse.csgraph import connected_components

        n_weak, labels_weak = connected_components(A, directed=True, connection="weak")
        sizes = np.bincount(labels_weak)
        print(f"\nWeakly connected components: {n_weak:,}")
        print(f"  largest component: {sizes.max():,} nodes "
              f"({100 * sizes.max() / n_rows:.2f}%)")
        print(f"  singleton components: {int((sizes == 1).sum()):,}")

        if not symmetric:
            n_strong, labels_strong = connected_components(
                A, directed=True, connection="strong"
            )
            s_sizes = np.bincount(labels_strong)
            print(f"Strongly connected components: {n_strong:,}")
            print(f"  largest: {s_sizes.max():,} nodes")

    return A


def check_consistency(emb, A):
    print()
    print("=" * 60)
    print("CONSISTENCY CHECK")
    print("=" * 60)
    n_emb = emb.shape[0]
    n_graph = A.shape[0]
    if n_emb == n_graph:
        print(f"OK: embeddings rows ({n_emb:,}) == graph nodes ({n_graph:,})")
    else:
        print(f"MISMATCH: embeddings rows ({n_emb:,}) != graph nodes ({n_graph:,})")


def main():
    emb_path = sys.argv[1] if len(sys.argv) > 1 else EMBEDDINGS_PATH
    graph_path = sys.argv[2] if len(sys.argv) > 2 else GRAPH_PATH

    emb = inspect_embeddings(emb_path)
	
    print("hi")

    A = inspect_graph(graph_path)
    if emb.ndim == 2:
        check_consistency(emb, A)


if __name__ == "__main__":
    main()
