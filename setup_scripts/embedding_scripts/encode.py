import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.lib.format import open_memmap
from sentence_transformers import SentenceTransformer

# turns each JSONL declaration into a string that we can embed
# copied verbatim from LeanSearch-v2: src/leansearchv2/corpus/build_cuvs.py
def construct_lean_representation(record: dict[str, Any]) -> str:
    kind_part: list[str] = []
    if record.get("kind"):
        kind_part.append(record["kind"])

    informal_parts: list[str] = []
    if record.get("informal_name"):
        informal_parts.append(record["informal_name"])
    if record.get("informal_description"):
        desc = record.get("informal_description", "") or ""
        if len(desc) > 10000:
            desc = desc[:10000] + "...(truncated)"
        informal_parts.append(desc)
    informal_text_p = ": ".join(informal_parts)
    informal_text = f"{kind_part}: {informal_text_p}" if kind_part else informal_text_p

    lean_parts: list[str] = []
    if record.get("name"):
        lean_parts.append(".".join(str(p) for p in record["name"]))
    if record.get("type"):
        lean_parts.append(record["type"])
    kind = record.get("kind") or ""
    if record.get("value") and kind in ("definition", "instance"):
        lean_parts.append(record["value"])
        lean_text = " ".join(lean_parts)
    else:
        lean_text = " ".join(lean_parts) + " := by sorry"

    if kind == "theorem":
        header = "Represent the following mathematical theorem in lean repository for semantic search"
    elif kind == "definition":
        header = "Represent the following mathematical definition in lean repository for semantic search"
    elif kind == "instance":
        header = "Represent the following typeclass instance in lean repository for semantic search"
    else:
        header = "Represent the following lean content for semantic search"

    return f"{header}: \n Informal content: \n {informal_text} \n Formal content: \n {lean_text}"

# load declarations into list
def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                r["name"] = [str(p) for p in r["name"]]  # cast numbers to strings
                records.append(r)
    return records

# write to a temp file then rename, so a crash never leaves a half-written file
def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", required=True, help="HF id or local path")
    p.add_argument("--batch-size", type=int, default=16)
    # how many embeddings we compute before saving
    p.add_argument("--chunk-size", type=int, default=1024, help="rows encoded between checkpoints")
    # max number of tokens in declaration before truncation
    p.add_argument("--max-seq-length", type=int, default=2048)
    # how many and which GPUs to use
    # running only operates on one shard
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, help="only use the first N records (smoke test)")
    args = p.parse_args()

    # load list of text declarations
    records = load_jsonl(args.input)
    if args.limit:
        records = records[: args.limit]
    n_total = len(records)

    # contiguous block of rows for this shard
    start = args.shard * n_total // args.num_shards
    end = (args.shard + 1) * n_total // args.num_shards
    records = records[start:end]
    n = len(records)

    shard_dir = args.out_dir / f"shard_{args.shard}_of_{args.num_shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    emb_path, prog_path = shard_dir / "embeddings.npy", shard_dir / "progress.json"
    meta = {"input": str(args.input), "model": args.model, "n_total": n_total,
            "start": start, "end": end, "max_seq_length": args.max_seq_length}

    # resume or start fresh
    if prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog["meta"] != meta:
            raise SystemExit(f"{prog_path} was made with different settings; delete {shard_dir} to restart")
        done = prog["done"]
        if done == n:
            print(f"shard {args.shard} already complete")
            return
    else:
        done = 0

    print(f"shard {args.shard}/{args.num_shards}: rows [{start}, {end}), resuming at {done}")
    # saves list of names to cross-reference embedding indices
    write_json_atomic(shard_dir / "names.json", [".".join(str(p) for p in r["name"]) for r in records])

    # bf16 + left padding on the cluster GPU; plain defaults locally
    if torch.cuda.is_available():
        device, kwargs = "cuda", {"dtype": torch.bfloat16}
    elif torch.backends.mps.is_available():
        device, kwargs = "mps", {}
    else:
        device, kwargs = "cpu", {}
    # add whitespace padding to ensure all inputs have the same length
    # padding on left because Qwen processes from right to left
    model = SentenceTransformer(args.model, device=device, model_kwargs=kwargs,
                                tokenizer_kwargs={"padding_side": "left"})
    model.max_seq_length = args.max_seq_length
    dim = model.encode(["x"]).shape[1]  # version-proof way to get the vector length

    if done == 0:
        # initialize output matrix
        X = open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n, dim))
    else:
        # write to existing output
        X = open_memmap(emb_path, mode="r+")
        assert X.shape == (n, dim), f"existing {emb_path} has shape {X.shape}, expected {(n, dim)}"

    # iterate over imcomplete embeddings in current shard
    for i in range(done, n, args.chunk_size):
        j = min(i + args.chunk_size, n)
        texts = [construct_lean_representation(r) for r in records[i:j]]
        emb = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
        # write to matrix
        X[i:j] = emb.astype(np.float16)
        X.flush()  # data on disk *before* we record it as done
        write_json_atomic(prog_path, {"meta": meta, "done": j})
        print(f"shard {args.shard}: {j}/{n} rows", flush=True)

    print(f"shard {args.shard} complete")


if __name__ == "__main__":
    main()
