"""Shared fixtures: small graph directories in the format of setup_scripts/build_graphs.py.

Run from the repo root:  python -m pytest training/tests -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "setup_scripts")]


def write_graph_dir(out: Path, records: list[dict], dim: int = 32, seed: int = 0) -> tuple[Path, Path]:
    """Graph dir + embedding dir from records with `name` (str), `kind`, `auto_generated`,
    `module`, `typeReferences`, `valueReferences` (lists of names). References are resolved by
    name, unresolved ones dropped, duplicates and self-loops removed (as LeanGraphSearch does)."""
    graph_dir, emb_dir = out / "graph", out / "emb"
    names = [r["name"] for r in records]
    idx = {}
    for i, n in enumerate(names):
        idx.setdefault(n, i)
    for sub, field in (("type", "typeReferences"), ("value", "valueReferences")):
        src, dst = [], []
        for i, r in enumerate(records):
            for t in dict.fromkeys(idx[x] for x in r.get(field, []) if x in idx):
                if t != i:
                    src.append(i)
                    dst.append(t)
        (graph_dir / sub).mkdir(parents=True, exist_ok=True)
        np.savez(graph_dir / sub / "graph_adjacency.npz", src=np.array(src, dtype=np.int64),
                 dst=np.array(dst, dtype=np.int64), weight=np.ones(len(src)),
                 n=np.array([len(records)], dtype=np.int64))
        (graph_dir / sub / "nodes.json").write_text(json.dumps([{"node_id": i, "name": n} for i, n in enumerate(names)]))
    meta = [{"name": r["name"], "kind": r["kind"], "auto_generated": bool(r.get("auto_generated")),
             "isProp": r["kind"] == "theorem", "module": r.get("module", "Mathlib.Test")} for r in records]
    (graph_dir / "node_meta.json").write_text(json.dumps(meta))
    emb_dir.mkdir(parents=True, exist_ok=True)
    X = np.random.default_rng(seed).standard_normal((len(records), dim)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    np.save(emb_dir / "embeddings.npy", X.astype(np.float16))
    (emb_dir / "names.json").write_text(json.dumps(names))
    return graph_dir, emb_dir


def R(name, kind, type_refs=(), value_refs=(), auto=False):
    return {"name": name, "kind": kind, "auto_generated": auto,
            "typeReferences": list(type_refs), "valueReferences": list(value_refs)}


# A hand-made library exercising helpers, simp rewrites, a cycle and an unlabelled query.
TOY = [
    R("Nat", "inductive"),
    R("Nat.add", "definition", ["Nat"]),
    R("Nat.add_zero", "theorem", ["Nat.add", "Nat"], ["Nat.add"]),
    # add_comm's proof only reaches add_zero through its own private simp helper
    R("Nat.add_comm", "theorem", ["Nat.add"], ["Nat.add", "_private.M.0.Nat.add_comm._simp_1_1"]),
    R("_private.M.0.Nat.add_comm._simp_1_1", "theorem", ["Nat.add"], ["Nat.add_zero"], auto=True),
    # simp helper of add_comm created by a later proof
    R("Nat.add_comm._simp_1", "theorem", ["Nat.add"], ["Nat.add_comm"], auto=True),
    R("Nat.add_assoc", "theorem", ["Nat.add"], ["Nat.add_comm"]),
    R("Nat.mul", "definition", ["Nat"], ["Nat.add", "Nat.mul.match_1"]),
    R("Nat.mul.match_1", "definition", ["Nat"], [], auto=True),
    R("Nat.mul_comm", "theorem", ["Nat.mul"], ["Nat.add_assoc", "Nat.add_comm._simp_1", "Nat.mul.match_1"]),
    R("A.f", "definition", [], ["A.g"]),
    R("A.g", "definition", [], ["A.f"]),
    R("A.thm", "theorem", ["A.f"], ["A.g"]),
]


def random_records(n: int = 400, seed: int = 0) -> list[dict]:
    """A random DAG library: each declaration references a few earlier ones."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        kind = "theorem" if i >= 20 and rng.random() < 0.6 else "definition"
        earlier = [f"d{j}" for j in rng.choice(i, size=min(i, rng.integers(1, 6)), replace=False)] if i else []
        k = len(earlier) // 2
        recs.append(R(f"d{i}", kind, earlier[:k + 1], earlier[k:]))
    return recs


@pytest.fixture
def toy(tmp_path):
    return write_graph_dir(tmp_path, TOY)


@pytest.fixture
def rand(tmp_path):
    return write_graph_dir(tmp_path, random_records())
