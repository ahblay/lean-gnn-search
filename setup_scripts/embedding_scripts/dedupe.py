"""Drop rows with duplicate names from merged embeddings, keeping the first occurrence.

filter_sort_decls.py also keeps the first occurrence of each name, so after this the
embeddings and the filtered JSONL line up row for row. Reads in chunks (low memory).

  python embedding_scripts/dedupe.py --in-dir $OUT_DIR --out-dir ${OUT_DIR}_dedup
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", type=Path, required=True, help="dir with embeddings.npy + names.json (from merge.py)")
    p.add_argument("--out-dir", type=Path, required=True, help="new dir to write the de-duplicated files to")
    p.add_argument("--chunk", type=int, default=50_000)
    args = p.parse_args()
    if args.out_dir.resolve() == args.in_dir.resolve():
        raise SystemExit("--out-dir must differ from --in-dir")

    X = np.load(args.in_dir / "embeddings.npy", mmap_mode="r")
    names = json.loads((args.in_dir / "names.json").read_text())
    if X.shape[0] != len(names):
        raise SystemExit(f"{X.shape[0]} rows but {len(names)} names")

    seen: set[str] = set()
    keep: list[int] = []
    for i, n in enumerate(names):
        if n not in seen:
            seen.add(n)
            keep.append(i)
    keep_idx = np.asarray(keep, dtype=np.int64)
    dropped = len(names) - len(keep)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = open_memmap(args.out_dir / "embeddings.npy", mode="w+", dtype=X.dtype, shape=(len(keep), X.shape[1]))
    for s in range(0, len(keep), args.chunk):
        out[s : s + args.chunk] = X[keep_idx[s : s + args.chunk]]
    out.flush()

    (args.out_dir / "names.json").write_text(json.dumps([names[i] for i in keep], ensure_ascii=False))
    meta_path = args.in_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"deduped_from": str(args.in_dir), "duplicates_dropped": dropped})
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"kept {len(keep):,} of {len(names):,} rows ({dropped:,} duplicates dropped) -> {args.out_dir}")


if __name__ == "__main__":
    main()
