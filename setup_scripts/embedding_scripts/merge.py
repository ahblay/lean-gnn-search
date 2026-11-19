import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True, help="dir containing shard_k_of_S/ folders")
    p.add_argument("--num-shards", type=int, required=True)
    args = p.parse_args()

    shard_dirs = [args.out_dir / f"shard_{k}_of_{args.num_shards}" for k in range(args.num_shards)]

    # 1. every shard complete, same settings, contiguous rows
    metas, names, dim = [], [], None
    expected_start = 0
    for d in shard_dirs:
        prog_path = d / "progress.json"
        if not prog_path.exists():
            raise SystemExit(f"missing {prog_path}")
        prog = json.loads(prog_path.read_text())
        meta = prog["meta"]
        rows = meta["end"] - meta["start"]
        if prog["done"] != rows:
            raise SystemExit(f"{d.name} incomplete: {prog['done']}/{rows}")
        if meta["start"] != expected_start:
            raise SystemExit(f"{d.name} starts at {meta['start']}, expected {expected_start}")
        expected_start = meta["end"]

        X = np.load(d / "embeddings.npy", mmap_mode="r")
        shard_names = json.loads((d / "names.json").read_text())
        if X.shape[0] != rows or len(shard_names) != rows:
            raise SystemExit(f"{d.name}: {X.shape[0]} vectors, {len(shard_names)} names, expected {rows}")
        if dim is None:
            dim = X.shape[1]
        elif X.shape[1] != dim:
            raise SystemExit(f"{d.name} has dim {X.shape[1]}, expected {dim}")

        metas.append({k: v for k, v in meta.items() if k not in ("start", "end")})
        names.extend(shard_names)

    if any(m != metas[0] for m in metas):
        raise SystemExit("shards were made with different settings")
    n_total = metas[0]["n_total"]
    if expected_start != n_total or len(names) != n_total:
        raise SystemExit(f"shards cover {expected_start} rows, names {len(names)}, expected {n_total}")

    # 2. copy shards into one file, checking norms as we go
    out = open_memmap(args.out_dir / "embeddings.npy", mode="w+", dtype=np.float16, shape=(n_total, dim))
    row = 0
    for d in shard_dirs:
        X = np.load(d / "embeddings.npy", mmap_mode="r")
        norms = np.linalg.norm(X.astype(np.float32), axis=1)
        if np.abs(norms - 1).max() > 1e-2:
            raise SystemExit(f"{d.name}: norms in [{norms.min():.4f}, {norms.max():.4f}], expected ~1")
        out[row : row + len(X)] = X
        row += len(X)
    out.flush()

    (args.out_dir / "names.json").write_text(json.dumps(names, ensure_ascii=False))
    (args.out_dir / "meta.json").write_text(json.dumps(metas[0], indent=2))
    print(f"merged {args.num_shards} shards -> {args.out_dir / 'embeddings.npy'} {out.shape}")


if __name__ == "__main__":
    main()
