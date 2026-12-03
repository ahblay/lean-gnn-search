"""How the training gold sets are distributed, how much of them is routine, and how that compares
with MathlibMPR's gold premises and with what each model retrieves on it. CPU only, no model.

Training gold set of a query = its labels exactly as train.py builds them (labels.py, --targets
theorems): the human theorems in its elaborated proof term. A lemma's *frequency* is the number of
queries whose gold set contains it, so a lemma at frequency 20,000 is in the gold set of 20,000
training examples.

Usage:
  python training/analyze_labels.py --graph-dir $GRAPH_DIR --out outputs/label_analysis \
      [--per-problem outputs/mpr/results/per_problem.jsonl]
Writes <out>/report.md (also printed) and <out>/label_freq.csv (every lemma that is ever a label).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from graph_data import load_graph_dir
from labels import LabelBuilder
from schedule import build_schedule

REPO_ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (100, 1000, 10000)          # "popular" = gold for at least this many queries
CORE = ("Init", "Std", "Lean", "Batteries")


def origin(module: str) -> str:
    top = module.split(".", 1)[0]
    return "Mathlib" if top == "Mathlib" else ("core/Std/Batteries" if top in CORE else (top or "?"))


def q(a, ps=(10, 25, 50, 75, 90, 99)) -> str:
    a = np.asarray(a, dtype=float)
    return "  ".join(f"p{p} {np.percentile(a, p):,.0f}" for p in ps) if len(a) else "-"


def table(header: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--benchmark", type=Path, default=REPO_ROOT / "LeanGraphSearch" / "benchmark" / "MathlibMPR.json")
    p.add_argument("--per-problem", type=Path, help="eval_mpr.py's per_problem.jsonl: popularity of what each model retrieves")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--top", type=int, default=50, help="most frequent labels to list")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    g = load_graph_dir(args.graph_dir)
    sched = build_schedule(g, log=lambda *_: None)
    labeler = LabelBuilder("theorems", g, sched)
    queries = np.flatnonzero(sched.is_query)
    gold = [labeler.labels(int(c)) for c in queries]
    freq = np.bincount(np.concatenate(gold) if gold else np.empty(0, np.int64), minlength=g.N)
    n_lab = np.array([len(x) for x in gold])
    total = int(n_lab.sum())
    md = ["# Training gold sets vs MathlibMPR\n",
          f"{len(queries):,} training queries; {total:,} (query, label) pairs; "
          f"{int((freq > 0).sum()):,} distinct lemmas are ever a label. "
          "Frequency = number of queries whose gold set contains the lemma.\n"]

    # ---- size of a gold set
    md += ["\n## Gold set size per query\n",
           f"{q(n_lab)}  (mean {n_lab.mean():.1f}; {int((n_lab == 0).sum()):,} queries have no labels "
           "and are skipped in training)\n"]

    # ---- concentration
    order = np.argsort(-freq)
    cum = np.cumsum(freq[order]) / max(total, 1)
    md += ["\n## How concentrated the labels are\n"]
    md += table(["most frequent lemmas", "share of all (query, label) pairs"],
                [[f"top {k:,}", pct(cum[k - 1])] for k in (10, 100, 1000, 10000) if k <= len(cum)])

    # ---- per query: how much is left once popular lemmas are removed
    md += ["\n\n## Per query, after removing popular lemmas\n",
           "popular = gold for at least T queries. 'share of pairs' = fraction of all (query, label) pairs "
           "whose lemma is popular; 'queries left empty' = queries whose whole gold set is popular.\n"]
    rows = []
    for T in THRESHOLDS:
        pop = freq >= T
        rare_left = np.array([int((~pop[x]).sum()) for x in gold])
        frac_pop = np.array([pop[x].mean() for x in gold if len(x)])
        rows.append([f"T = {T:,}", f"{int(pop.sum()):,}", pct(freq[pop].sum() / max(total, 1)),
                     f"{np.median(frac_pop) * 100:.0f}%", pct(float(((rare_left == 0) & (n_lab > 0)).mean())),
                     f"{np.median(rare_left[n_lab > 0]):.0f}"])
    md += table(["threshold", "popular lemmas", "share of pairs", "median popular share per query",
                 "queries left empty", "median labels left"], rows)

    # ---- where labels come from
    by_origin = Counter()
    for j in np.flatnonzero(freq):
        by_origin[origin(g.module[j])] += int(freq[j])
    md += ["\n\n## Where the labels come from\n"]
    md += table(["origin", "share of pairs"], [[k, pct(v / max(total, 1))] for k, v in by_origin.most_common()])

    # ---- the most frequent ones
    md += [f"\n\n## The {args.top} most frequent labels\n"]
    md += table(["#", "lemma", "frequency", "% of queries", "module"],
                [[r + 1, f"`{g.names[j]}`", f"{freq[j]:,}", f"{100 * freq[j] / len(queries):.1f}", g.module[j]]
                 for r, j in enumerate(order[: args.top])])

    # ---- MathlibMPR gold vs training gold
    first = {}
    for i, nm in enumerate(g.names):
        first.setdefault(nm, i)
    bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
    mpr_docs = sorted({d for pr in bench for grp in pr["premise_group"] for d in grp["docs"]})
    mpr_f = np.array([freq[first[d]] for d in mpr_docs if d in first])
    train_f = freq[np.concatenate(gold)] if total else np.empty(0)   # frequency of each (query, label) pair's lemma
    md += ["\n\n## Frequency of a gold lemma: training vs MathlibMPR\n",
           f"MathlibMPR: {len(mpr_docs)} distinct gold premises, {len(mpr_f)} in the graph.\n"]
    md += table(["gold set", "n", "frequency percentiles"] + [f"≥ {T:,}" for T in THRESHOLDS],
                [["training (per query-label pair)", f"{len(train_f):,}", q(train_f)]
                 + [pct(float((train_f >= T).mean())) for T in THRESHOLDS],
                 ["MathlibMPR (per gold premise)", f"{len(mpr_f):,}", q(mpr_f)]
                 + [pct(float((mpr_f >= T).mean())) if len(mpr_f) else "-" for T in THRESHOLDS]])

    # ---- what the models retrieve on MathlibMPR
    if args.per_problem:
        rows_pp = [json.loads(l) for l in args.per_problem.read_text().splitlines() if l.strip()]
        tops: dict[str, list[int]] = {}
        for r in rows_pp:
            for lab, m in (r.get("models") or {}).items():
                tops.setdefault(lab, []).extend(int(freq[first[n]]) for n in m["top"][:10] if n in first)
        md += ["\n\n## Frequency of what each model puts in its top 10 on MathlibMPR\n"]
        md += table(["model", "n", "frequency percentiles"] + [f"≥ {T:,}" for T in THRESHOLDS],
                    [[lab, f"{len(v):,}", q(v)] + [pct(float((np.array(v) >= T).mean())) for T in THRESHOLDS]
                     for lab, v in tops.items()])

    with (args.out / "label_freq.csv").open("w") as f:
        f.write("name,frequency,module\n")
        for j in order[: int((freq > 0).sum())]:
            f.write(f"\"{g.names[j]}\",{freq[j]},{g.module[j]}\n")
    (args.out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {args.out}/report.md and label_freq.csv")


if __name__ == "__main__":
    main()
