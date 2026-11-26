import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True, help="dir with embeddings.npy + names.json")
    p.add_argument("--nodes", type=Path, help="graph nodes.json to check row order against")
    p.add_argument("--query", nargs="*", default=[], help="names to show neighbours for")
    p.add_argument("--k", type=int, default=5)
    args = p.parse_args()

    X = np.load(args.dir / "embeddings.npy", mmap_mode="r")
    names = json.loads((args.dir / "names.json").read_text())
    ok = True

    # 1. shape
    print(f"shape {X.shape}, dtype {X.dtype}, names {len(names)}")
    if X.ndim != 2 or X.shape[0] != len(names):
        print("FAIL: row count != number of names"); ok = False

    # 2. finite / non-zero  (float32 in chunks, so the whole matrix is never copied)
    CHUNK = 50_000
    bad = np.zeros(len(X), dtype=bool)
    norms = np.zeros(len(X), dtype=np.float32)
    for s in range(0, len(X), CHUNK):
        Xc = np.asarray(X[s : s + CHUNK], dtype=np.float32)
        bad[s : s + CHUNK] = ~np.isfinite(Xc).all(axis=1)
        norms[s : s + CHUNK] = np.linalg.norm(Xc, axis=1)
    zero = norms == 0
    print(f"non-finite rows {bad.sum()}, all-zero rows {zero.sum()}")
    if bad.any() or zero.any():
        ok = False

    # 3. norms
    print(f"norms min {norms.min():.4f} max {norms.max():.4f}")
    if np.abs(norms - 1).max() > 1e-2:
        print("FAIL: rows not unit-norm"); ok = False

    # duplicates (report only)
    dupes = len(names) - len(set(names))
    print(f"duplicate names {dupes}")

    # alignment with the graph
    if args.nodes:
        node_names = [n["name"] for n in json.loads(args.nodes.read_text())]
        if node_names == names:
            print("names match nodes.json row-for-row")
        else:
            first = next((i for i, (a, b) in enumerate(zip(names, node_names)) if a != b), None)
            print(f"FAIL: order mismatch (len {len(names)} vs {len(node_names)}, first diff at {first})")
            ok = False

    # 4. nearest neighbours
    index = {n: i for i, n in enumerate(names)}
    queries = args.query or [names[i] for i in np.random.default_rng(0).choice(len(names), 3, replace=False)]
    for q in queries:
        if q not in index:
            print(f"\n{q}: not found"); continue
        v = np.asarray(X[index[q]], dtype=np.float32)
        sims = np.concatenate([np.asarray(X[s : s + CHUNK], dtype=np.float32) @ v
                               for s in range(0, len(X), CHUNK)])
        top = np.argsort(-sims)[1 : args.k + 1]  # [0] is the query itself
        print(f"\n{q}")
        for j in top:
            print(f"  {sims[j]:.3f}  {names[j]}")

    print("\nOK" if ok else "\nCHECKS FAILED")


if __name__ == "__main__":
    main()