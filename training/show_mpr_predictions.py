"""List each model's top-ranked premises for every MathlibMPR problem, next to the gold premises.

Reads eval_mpr.py's per_problem.jsonl (which keeps each model's top 20) and the benchmark.
A prediction that is a gold premise is marked with *.

Usage:
  python training/show_mpr_predictions.py outputs/mpr/results_filtered_ep3/per_problem.jsonl \
      [--k 10] [--out predictions.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("per_problem", type=Path)
    p.add_argument("--benchmark", type=Path, default=REPO_ROOT / "LeanGraphSearch" / "benchmark" / "MathlibMPR.json")
    p.add_argument("--k", type=int, default=10, help="predictions shown per model (at most 20)")
    p.add_argument("--out", type=Path, help="write here instead of printing")
    args = p.parse_args()

    problems = {pr["id"]: pr for pr in json.loads(args.benchmark.read_text(encoding="utf-8"))}
    md = []
    for row in map(json.loads, args.per_problem.read_text(encoding="utf-8").splitlines()):
        pr = problems[row["id"]]
        md += [f"## {row['id']}: `{row['main_name']}`\n", pr["NL_main_result"].strip() + "\n", "Gold premises:"]
        md += [f"- {grp['kind']}: " + ", ".join(f"`{d}`" for d in grp["docs"]) for grp in pr["premise_group"]]
        if "models" not in row:
            md += ["", f"_not scored ({row['status']})_\n"]
            continue
        gold = {d for grp in pr["premise_group"] for d in grp["docs"]}
        for label, m in row["models"].items():
            ranks = ", ".join(f"`{n}` {r}" for n, r in sorted(m["gold_ranks"].items(), key=lambda x: x[1]))
            md += ["", f"**{label}** (gold ranks: {ranks or 'none scored'})"]
            md += [f"{i}. {'*' if n in gold else ''}`{n}`" for i, n in enumerate(m["top"][:args.k], 1)]
        md.append("")
    text = "\n".join(md) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
