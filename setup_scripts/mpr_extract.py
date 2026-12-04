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


# Mathlib's lakefile `mathlibLeanOptions` (without the linters), used when compiling the statements
MATHLIB_OPTIONS = ["-Dpp.unicode.fun=true", "-DautoImplicit=false", "-DmaxSynthPendingDepth=3"]
PKG = "MathlibMPR"   # statements become modules MathlibMPR.<id>

# per-problem lines inserted after the imports, for statements that use notation without opening its scope
EXTRA_OPEN = {"mathlibmpr_022": "open scoped Real"}


def with_opens(pid: str, text: str) -> str:
    extra = EXTRA_OPEN.get(pid)
    if not extra:
        return text
    lines = text.splitlines()
    last_import = max((i for i, l in enumerate(lines) if l.startswith("import ")), default=-1)
    lines.insert(last_import + 1, extra)
    return "\n".join(lines) + "\n"

def lake_env(mathlib_dir: Path, src_root: Path, olean_root: Path) -> dict:
    """The environment `lake env` gives inside Mathlib, plus our own source and .olean roots.

    jixia's symbol pass finds a file's module name on the source search path and then imports
    that module's compiled .olean, so each statement must be a compiled module that both search
    paths can see (Mathlib's own files are, after `lake exe cache get`)."""
    out = subprocess.run(["lake", "env", "env", "-0"], cwd=mathlib_dir, capture_output=True, check=True).stdout
    env = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    for var, extra in (("LEAN_PATH", olean_root), ("LEAN_SRC_PATH", src_root)):
        env[var] = os.pathsep.join(p for p in (env.get(var, ""), str(extra)) if p)
    return env


def run_one(pid: str, src_root: Path, olean_root: Path, raw_dir: Path, mathlib_dir: Path, jixia: Path,
            env: dict, timeout: int) -> str | None:
    """Compile <src_root>/MathlibMPR/<pid>.lean to an .olean, then run jixia on it.
    Returns None on success, else an error message."""
    lean_file = src_root / PKG / f"{pid}.lean"
    olean = olean_root / PKG / f"{pid}.olean"
    base = raw_dir / pid
    steps = [
        ("lean", ["lean", *MATHLIB_OPTIONS, "-R", str(src_root), "-o", str(olean), str(lean_file)]),
        ("jixia", [str(jixia), "-s", f"{base}.sym.json", "-d", f"{base}.decl.json",
                   "-m", f"{base}.mod.json", "-i", str(lean_file)]),
    ]
    for step, cmd in steps:
        try:
            r = subprocess.run(cmd, cwd=mathlib_dir, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"{step}: timeout {timeout}s"
        if r.returncode != 0:
            return f"{step}: exit {r.returncode}: {(r.stdout + r.stderr).strip()[:3000]}"
    if not Path(f"{base}.sym.json").exists():
        return "jixia: no .sym.json written"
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
    out_dir = args.out_dir.resolve()
    src_root, olean_root, raw_dir = out_dir / "lean", out_dir / "olean", out_dir / "raw"
    for d in (src_root / PKG, olean_root / PKG, raw_dir):
        d.mkdir(parents=True, exist_ok=True)
    for prob in problems:
        (src_root / PKG / f"{prob['id']}.lean").write_text(
            with_opens(prob["id"], prob["formal_statement"]), encoding="utf-8")

    mathlib_dir = args.mathlib_dir.resolve()
    env = lake_env(mathlib_dir, src_root, olean_root)
    print(f"compiling and running jixia on {len(problems)} files with {args.workers} workers", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:   # each call is its own process
        errors = list(ex.map(lambda pr: run_one(pr["id"], src_root, olean_root, raw_dir, mathlib_dir,
                                                args.jixia_bin.resolve(), env, args.timeout), problems))

    report, n_rows = [], 0
    with (args.out_dir / "records.jsonl").open("w", encoding="utf-8") as out:
        for prob, err in zip(problems, errors):
            entry = {"id": prob["id"], "main_name": prob["formal_main_result"], "status": "ok"}
            if err is not None:
                entry.update(status="jixia_error", error=err)
                report.append(entry)
                lines = err.splitlines()
                first = next((l for l in lines if "error" in l.lower()), lines[0] if lines else err)
                print(f"{prob['id']}: {err.split(':', 1)[0]}: {first[:300]}", flush=True)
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
