"""How popular the training labels are, compared with MathlibMPR's gold premises and with what the
models retrieve on MathlibMPR. CPU only.

A lemma's frequency = the number of training queries whose labels (labels.py, --targets theorems)
contain it.

Usage:
  python training/analyze_labels.py --graph-dir $GRAPH_DIR --out outputs/label_analysis \
      [--per-problem outputs/mpr/results/per_problem.jsonl]
Writes <out>/report.md and <out>/label_freq.csv (every lemma that is ever a label, most frequent first).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from graph_data import load_graph_dir
from labels import LabelBuilder
from schedule import build_schedule

REPO_ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (100, 1000, 10000)   # "popular" = a label of at least this many queries


def percentiles(a) -> str:
    return "  ".join(f"p{p} {np.percentile(a, p):,.0f}" for p in (10, 25, 50, 75, 90, 99)) if len(a) else "-"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def popularity_row(name: str, freqs: np.ndarray) -> list:
    """name, count, percentiles, and the share at or above each threshold."""
    return [name, f"{len(freqs):,}", percentiles(freqs)] + [f"{100 * np.mean(freqs >= t):.1f}%" for t in THRESHOLDS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True)
    p.add_argument("--benchmark", type=Path, default=REPO_ROOT / "LeanGraphSearch" / "benchmark" / "MathlibMPR.json")
    p.add_argument("--per-problem", type=Path, help="eval_mpr.py's per_problem.jsonl")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    g = load_graph_dir(args.graph_dir)
    sched = build_schedule(g, log=lambda *_: None)
    labeler = LabelBuilder("theorems", g, sched)
    gold = [labeler.labels(c) for c in np.flatnonzero(sched.is_query)]
    pairs = np.concatenate(gold)                       # one entry per (query, label) pair
    freq = np.bincount(pairs, minlength=g.N)
    sizes = np.array([len(x) for x in gold])
    by_freq = np.argsort(-freq)[: int((freq > 0).sum())]
    index = {}
    for i, name in enumerate(g.names):
        index.setdefault(name, i)
    freq_of = lambda names: np.array([freq[index[n]] for n in names if n in index])  # noqa: E731
    header = ["", "n", "frequency percentiles"] + [f"≥ {t:,}" for t in THRESHOLDS]

    md = ["# Training labels vs MathlibMPR\n",
          f"{len(gold):,} training queries, {len(pairs):,} (query, label) pairs, {len(by_freq):,} distinct labels.\n",
          "\n## Labels per query\n",
          f"{percentiles(sizes)}  (mean {sizes.mean():.1f}; {int((sizes == 0).sum()):,} queries have none)\n",
          "\n## Share of all pairs taken by the most frequent labels\n",
          *table(["top", "share"], [[f"{k:,}", f"{100 * freq[by_freq[:k]].sum() / len(pairs):.1f}%"]
                                    for k in (10, 100, 1000, 10000)]),
          "\n\n## Removing popular labels (frequency ≥ T)\n",
          *table(["T", "popular labels", "share of pairs", "queries left with no labels"],
                 [[f"{t:,}", f"{int((freq >= t).sum()):,}", f"{100 * np.mean(freq[pairs] >= t):.1f}%",
                   f"{100 * np.mean([len(x) and (freq[x] >= t).all() for x in gold]):.1f}%"] for t in THRESHOLDS]),
          "\n\n## The 50 most frequent labels\n",
          *table(["lemma", "frequency", "module"], [[f"`{g.names[j]}`", f"{freq[j]:,}", g.module[j]]
                                                   for j in by_freq[:50]])]

    bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
    mpr_gold = {d for pr in bench for grp in pr["premise_group"] for d in grp["docs"]}
    md += ["\n\n## Frequency of a gold lemma: training vs MathlibMPR\n",
           *table(header, [popularity_row("training (per pair)", freq[pairs]),
                           popularity_row("MathlibMPR (per gold premise)", freq_of(mpr_gold))])]

    if args.per_problem:
        top10: dict[str, list[str]] = {}
        for line in args.per_problem.read_text().splitlines():
            for label, m in json.loads(line).get("models", {}).items():
                top10.setdefault(label, []).extend(m["top"][:10])
        md += ["\n\n## Frequency of what each model puts in its top 10 on MathlibMPR\n",
               *table(header, [popularity_row(label, freq_of(names)) for label, names in top10.items()])]

    (args.out / "label_freq.csv").write_text("name,frequency,module\n" + "".join(
        f'"{g.names[j]}",{freq[j]},{g.module[j]}\n' for j in by_freq))
    (args.out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
