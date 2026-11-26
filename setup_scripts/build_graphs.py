"""Build the two dependency graphs (typeRefs, valueRefs) with LeanGraphSearch's own builder.

Writes, under --out-dir:
  type/   graph_adjacency.npz, nodes.json, edges.json, edge_stats.json   (typeReferences only)
  value/  same files                                                    (valueReferences only)
  node_meta.json     [{name, kind, auto_generated, isProp, module}] in node order
  build_report.json  reference resolution counts, kinds, core-declaration probe

In both graphs node i is line i of --records, and A[i, j] = 1 means "i references j".
Only forward dependency edges are built (rev_dep, same_module, co_premise weights are 0);
the training code adds the reverse directions itself.

Usage (in a venv with LeanGraphSearch's requirements):
  python setup_scripts/build_graphs.py --records <filtered.jsonl> --out-dir <graph dir> \
      [--emb-names <embeddings names.json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LGS_SRC = REPO_ROOT / "LeanGraphSearch" / "src"
if str(LGS_SRC) not in sys.path:
    sys.path.insert(0, str(LGS_SRC))

from leansearchv2.graph.artifact import (  # noqa: E402
    _as_ref_list,
    _load_records,
    _ref_name,
    build_graph_artifact,
    declaration_name,
)
from leansearchv2.graph.config import GraphConfig, GraphEdgeWeights  # noqa: E402

FIELDS = {"type": "typeReferences", "value": "valueReferences"}
CORE_PREFIXES = ("Init", "Std", "Batteries", "Lean")
CORE_PROBE_NAMES = ("Eq", "Nat", "HAdd.hAdd", "Nat.add", "Eq.mpr")


def make_config(field: str) -> GraphConfig:
    """Dependency edges from one reference field only, weight 1, no other edge types."""
    return GraphConfig(
        dependency_fields=(field,),
        # LGS skips valueReferences of Prop declarations (theorems) unless this is set
        include_theorem_value_references=(field == "valueReferences"),
        theorem_value_reference_weight=1.0,
        generated_declaration_weight=1.0,
        infer_text_references=False,
        enable_co_premise_edges=False,
        dependency_source="jixia_merged_jsonl",
        edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0,
                                      semantic_knn=0.0, co_premise=0.0),
    )


def module_str(record: dict) -> str:
    m = record.get("module") or record.get("module_name") or ""
    return ".".join(str(p) for p in m) if isinstance(m, list) else str(m)


def check_graph(sub: Path, names: list[str]) -> dict:
    """Fail hard unless the graph in `sub` has our node order, unit weights and no self-loops."""
    nodes = json.loads((sub / "nodes.json").read_text(encoding="utf-8"))
    node_names = [str(n["name"]) for n in nodes]
    if node_names != names:
        first = next((i for i, (a, b) in enumerate(zip(node_names, names)) if a != b), None)
        raise SystemExit(f"{sub}: node order differs from the records "
                         f"(len {len(node_names)} vs {len(names)}, first diff at {first})")
    z = np.load(sub / "graph_adjacency.npz")
    n = int(z["n"][0])
    src, dst, w = z["src"], z["dst"], z["weight"]
    if n != len(names):
        raise SystemExit(f"{sub}: n={n}, expected {len(names)}")
    if len(src) and (src.min() < 0 or dst.min() < 0 or src.max() >= n or dst.max() >= n):
        raise SystemExit(f"{sub}: edge endpoints out of range")
    if np.any(src == dst):
        raise SystemExit(f"{sub}: {int(np.sum(src == dst))} self-loops")
    if len(w) and not np.all(w == 1.0):
        raise SystemExit(f"{sub}: weights not all 1 (min {w.min()}, max {w.max()})")
    return {"nodes": n, "edges": int(len(src))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--records", type=Path, required=True, help="filtered JSONL, one declaration per line")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--emb-names", type=Path, help="embeddings names.json, to check row alignment")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # the same loader build_graph_artifact uses, so node i == records[i]
    records = _load_records(args.records)
    names = [declaration_name(r, i) for i, r in enumerate(records)]
    name_to_node: dict[str, int] = {}
    for i, n in enumerate(names):
        name_to_node.setdefault(n, i)
    n_dup = len(names) - len(name_to_node)
    print(f"{len(records):,} records, {n_dup:,} duplicate names (duplicates keep no edges)")

    report: dict = {"records": len(records), "duplicate_names": n_dup, "graphs": {}, "references": {}}
    for sub, field in FIELDS.items():
        print(f"building {sub} graph from {field} ...", flush=True)
        build_graph_artifact(args.records, args.out_dir / sub, make_config(field))
        report["graphs"][sub] = check_graph(args.out_dir / sub, names)
        print(f"  {report['graphs'][sub]}")

    # how many references resolve to a node (decision: unresolved ones are dropped)
    for sub, field in FIELDS.items():
        total = resolved = 0
        unresolved_names: Counter[str] = Counter()
        unresolved_roots: Counter[str] = Counter()
        for r in records:
            for ref in _as_ref_list(r.get(field)):
                total += 1
                name = _ref_name(ref)
                if name in name_to_node:
                    resolved += 1
                else:
                    unresolved_names[name] += 1
                    unresolved_roots[name.split(".")[0]] += 1
        report["references"][field] = {
            "items": total,
            "resolved": resolved,
            "unresolved": total - resolved,
            "top_unresolved_roots": unresolved_roots.most_common(30),
            "top_unresolved_names": unresolved_names.most_common(30),
        }
        print(f"  {field}: {resolved:,}/{total:,} references resolve to a node")

    kinds = Counter((str(r.get("kind")), bool(r.get("auto_generated"))) for r in records)
    report["kinds"] = [{"kind": k, "auto_generated": a, "count": c} for (k, a), c in kinds.most_common()]

    # pending question: are core declarations (Init, Std, ...) nodes at all?
    modules = [module_str(r) for r in records]
    report["core_probe"] = {
        "nodes_by_module_root": {pre: sum(1 for m in modules if m.split(".")[0] == pre)
                                 for pre in CORE_PREFIXES + ("Mathlib",)},
        "probe_names_present": {n: n in name_to_node for n in CORE_PROBE_NAMES},
    }
    print(f"  core probe: {report['core_probe']}")

    meta = [{"name": names[i], "kind": r.get("kind"), "auto_generated": bool(r.get("auto_generated")),
             "isProp": bool(r.get("isProp")), "module": modules[i]} for i, r in enumerate(records)]
    (args.out_dir / "node_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    (args.out_dir / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    if args.emb_names:
        emb_names = json.loads(args.emb_names.read_text(encoding="utf-8"))
        if emb_names != names:
            first = next((i for i, (a, b) in enumerate(zip(emb_names, names)) if a != b), None)
            raise SystemExit(f"FAIL: embeddings names.json does not match the graph nodes "
                             f"(len {len(emb_names)} vs {len(names)}, first diff at {first})")
        print("embeddings names.json matches the graph nodes row for row")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
