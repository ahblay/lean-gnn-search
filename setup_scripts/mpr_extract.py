#!/usr/bin/env python3
"""Run jixia on the MathlibMPR benchmark statements, for evaluating a trained model on them.

Each benchmark problem's `formal_statement` (imports, any new definitions from the PR, then the
main result with `:= sorry`) is written to <out-dir>/lean/<id>.lean and run through jixia exactly
as Mathlib was (same binary, `lake env` from the Mathlib checkout). The per-file output is merged
with LeanGraphSearch's own merge code, so the records have the same fields as the training
corpus (typeReferences, valueReferences, kind, type, ...).

Writes:
  <out-dir>/records.jsonl         every declaration of every problem, with two extra fields:
                                    benchmark_id   the problem id
                                    role           "main" (the theorem to query),
                                                   "main_helper" (auto-generated helpers of it),
                                                   "extra" (anything else the file declares)
  <out-dir>/extract_report.json   per problem: status, main name, counts, jixia errors
  <out-dir>/raw/                  jixia's .sym/.decl/.mod.json per problem

Usage (from the repo root, with Lean on PATH; see setup_scripts/mpr_extract.sh):
  python setup_scripts/mpr_extract.py --out-dir outputs/mpr [--workers 8] [--limit 3]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LGS = REPO_ROOT / "LeanGraphSearch"
sys.path.insert(0, str(LGS / "src"))
sys.path.insert(0, str(REPO_ROOT / "training"))

from leansearchv2.corpus.merge_to_jsonl import _merge_one  # noqa: E402
from schedule import helper_owner_name  # noqa: E402


def dotted(name) -> str:
    return ".".join(str(p) for p in name) if isinstance(name, list) else str(name)


def run_jixia(lean_file: Path, raw_dir: Path, mathlib_dir: Path, jixia: Path, timeout: int) -> str | None:
    """Returns None on success, else an error message."""
    base = raw_dir / lean_file.stem
    cmd = ["lake", "env", str(jixia), "-s", f"{base}.sym.json", "-d", f"{base}.decl.json",
           "-m", f"{base}.mod.json", "-i", str(lean_file)]
    try:
        r = subprocess.run(cmd, cwd=mathlib_dir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"timeout {timeout}s"
    if r.returncode != 0:
        return f"exit {r.returncode}: {(r.stderr or r.stdout).strip()[:3000]}"
    if not Path(f"{base}.sym.json").exists():
        return "no .sym.json written"
    return None


def pick_main(rows: list[dict], main_name: str) -> int | None:
    """Index of the main theorem: exact name match, else the last hand-written theorem."""
    for i, r in enumerate(rows):
        if dotted(r.get("name")) == main_name:
            return i
    cands = [i for i, r in enumerate(rows) if r.get("kind") == "theorem" and not r.get("auto_generated")]
    return cands[-1] if cands else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", type=Path, default=LGS / "benchmark" / "MathlibMPR.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mathlib-dir", type=Path, default=LGS / "external" / "Mathlib4")
    p.add_argument("--jixia-bin", type=Path, default=LGS / "external" / "jixia" / ".lake" / "build" / "bin" / "jixia")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--timeout", type=int, default=900, help="seconds per file")
    p.add_argument("--limit", type=int, help="only the first N problems (smoke test)")
    args = p.parse_args()

    for path in (args.mathlib_dir, args.jixia_bin):
        if not path.exists():
            raise SystemExit(f"not found: {path}")
    problems = json.loads(args.benchmark.read_text(encoding="utf-8"))[: args.limit]
    lean_dir, raw_dir = args.out_dir / "lean", args.out_dir / "raw"
    lean_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for prob in problems:
        f = (lean_dir / f"{prob['id']}.lean").resolve()
        f.write_text(prob["formal_statement"], encoding="utf-8")
        files.append(f)

    print(f"running jixia on {len(files)} files with {args.workers} workers", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:   # each call is its own process
        errors = list(ex.map(lambda f: run_jixia(f, raw_dir.resolve(), args.mathlib_dir.resolve(),
                                                 args.jixia_bin.resolve(), args.timeout), files))

    report, n_rows = [], 0
    with (args.out_dir / "records.jsonl").open("w", encoding="utf-8") as out:
        for prob, err in zip(problems, errors):
            entry = {"id": prob["id"], "main_name": prob["formal_main_result"], "status": "ok"}
            if err is not None:
                entry.update(status="jixia_error", error=err)
                report.append(entry)
                print(f"{prob['id']}: {err.splitlines()[0]}", flush=True)
                continue
            rows = _merge_one(raw_dir, raw_dir / f"{prob['id']}.sym.json")
            m = pick_main(rows, prob["formal_main_result"])
            if m is None:
                entry.update(status="no_main_theorem", n_records=len(rows))
                report.append(entry)
                print(f"{prob['id']}: no theorem found among {len(rows)} records", flush=True)
                continue
            main_name = dotted(rows[m]["name"])
            for i, r in enumerate(rows):
                name = dotted(r.get("name"))
                if i == m:
                    role = "main"
                elif r.get("auto_generated") and helper_owner_name(name) == main_name:
                    role = "main_helper"
                else:
                    role = "extra"
                r.update(benchmark_id=prob["id"], role=role)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_rows += 1
            entry.update(jixia_main_name=main_name, name_matches=main_name == prob["formal_main_result"],
                         n_records=len(rows), n_extra=sum(r["role"] == "extra" for r in rows),
                         n_type_refs=len(rows[m].get("typeReferences") or []))
            report.append(entry)

    (args.out_dir / "extract_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    ok = sum(e["status"] == "ok" for e in report)
    renamed = [e["id"] for e in report if e["status"] == "ok" and not e["name_matches"]]
    print(f"{ok}/{len(problems)} problems extracted, {n_rows} records -> {args.out_dir / 'records.jsonl'}")
    if renamed:
        print(f"main theorem found by position, not by name, in: {renamed}")
    if ok < len(problems):
        print(f"see {args.out_dir / 'extract_report.json'} for the failures")


if __name__ == "__main__":
    main()
