#!/usr/bin/env python3
"""Filter mathlib_declarations.jsonl to the names in names.json, in names.json order.

Two passes, low memory:
  1. Stream the JSONL once, recording the byte offset and length of the first
     line for each wanted name (no record contents kept in memory).
  2. Seek to those offsets in names.json order and copy the lines out.

Usage:
  python filter_sort_decls.py \
      --decls data/corpus/merged/mathlib_declarations.jsonl \
      --names names.json \
      --out   mathlib_declarations.filtered.jsonl \
      [--keep name kind isProp module typeReferences valueReferences] \
      [--missing-out missing_names.txt]
"""
from __future__ import annotations

import argparse
import sys
import time

try:
    import orjson as _json          # much faster on 16 GB of JSON

    def loads(b): return _json.loads(b)
    def dumps(o): return _json.dumps(o)
except ImportError:
    import json as _json

    def loads(b): return _json.loads(b)
    def dumps(o): return _json.dumps(o, ensure_ascii=False).encode("utf-8")


def norm(name) -> str | None:
    """Normalize a Lean name to a dotted string (accepts list or string).

    Name parts can be numbers (private declarations look like
    ['_private', 'Mathlib', ..., 0, ...]); they are cast with str(), exactly as
    encode.py and LeanGraphSearch's declaration_name() do.
    """
    if isinstance(name, list):
        if not name:
            return None
        return ".".join(str(p) for p in name)
    if isinstance(name, str):
        return name
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decls", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", nargs="*", default=None,
                    help="Optional: keep only these fields in each output record.")
    ap.add_argument("--missing-out", default=None,
                    help="Optional: write names not found in the JSONL to this file.")
    ap.add_argument("--allow-missing", action="store_true",
                    help="Do not fail when names are missing or duplicated. The output then "
                         "no longer lines up row for row with names.json.")
    args = ap.parse_args()

    # --- Load the target order -------------------------------------------
    t0 = time.time()
    with open(args.names, "rb") as f:
        raw_names = loads(f.read())
    order: list[str] = []
    pos: dict[str, int] = {}
    n_dup_names = 0
    for n in raw_names:
        key = norm(n)
        if key is None or key in pos:
            n_dup_names += 1
            continue
        pos[key] = len(order)
        order.append(key)
    del raw_names
    print(f"names.json: {len(order):,} unique names, {n_dup_names:,} duplicate/invalid "
          f"({time.time()-t0:.0f}s)", file=sys.stderr)

    # --- Pass 1: find byte offsets ----------------------------------------
    t0 = time.time()
    offsets: list[tuple[int, int] | None] = [None] * len(order)
    n_lines = n_dupes = n_numeric = 0
    with open(args.decls, "rb") as f:
        off = 0
        for line in f:
            length = len(line)
            n_lines += 1
            if line.strip():
                raw = loads(line).get("name")
                if isinstance(raw, list) and any(not isinstance(p, str) for p in raw):
                    n_numeric += 1
                key = norm(raw)
                i = pos.get(key) if key is not None else None
                if i is not None:
                    if offsets[i] is None:
                        offsets[i] = (off, length)
                    else:
                        n_dupes += 1      # first occurrence wins
            off += length
            if n_lines % 100_000 == 0:
                print(f"  pass 1: {n_lines:,} lines, {off/1e9:.1f} GB", file=sys.stderr)
    found = sum(o is not None for o in offsets)
    print(f"pass 1 done: {n_lines:,} lines, {found:,}/{len(order):,} names found, "
          f"{n_dupes:,} duplicate rows skipped, {n_numeric:,} names with numeric parts "
          f"({time.time()-t0:.0f}s)", file=sys.stderr)

    # --- Pass 2: copy lines in names.json order --------------------------
    t0 = time.time()
    keep = set(args.keep) if args.keep else None
    written = 0
    with open(args.decls, "rb") as src, open(args.out, "wb") as out:
        for o in offsets:
            if o is None:
                continue
            src.seek(o[0])
            line = src.read(o[1])
            if keep is not None:
                rec = loads(line)
                line = dumps({k: v for k, v in rec.items() if k in keep}) + b"\n"
            elif not line.endswith(b"\n"):
                line += b"\n"
            out.write(line)
            written += 1
    print(f"pass 2 done: wrote {written:,} rows -> {args.out} ({time.time()-t0:.0f}s)",
          file=sys.stderr)

    # --- Report missing names --------------------------------------------
    missing = [order[i] for i, o in enumerate(offsets) if o is None]
    if missing:
        print(f"{len(missing):,} names from names.json not found in the JSONL "
              f"(e.g. {missing[:5]})", file=sys.stderr)
        if args.missing_out:
            with open(args.missing_out, "w", encoding="utf-8") as f:
                f.write("\n".join(missing) + "\n")
    if (missing or n_dup_names) and not args.allow_missing:
        print(f"FAIL: {len(missing):,} missing and {n_dup_names:,} duplicate/invalid names; the "
              f"output does not line up with names.json (pass --allow-missing to ignore)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
