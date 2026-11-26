"""End-to-end: training smoke runs, exact resume, and the LeanGraphSearch build on the local sample."""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, random_records, write_graph_dir

TRAIN = ROOT / "training" / "train.py"
SAMPLE = ROOT / "LeanGraphSearch" / "data" / "corpus" / "merged" / "mathlib_declarations.jsonl"
SMALL = ["--dim", "16", "--head-hidden", "16", "--rounds", "2", "--device", "cpu", "--log-every", "10"]


def train(graph_dir, emb_dir, run_dir, *extra):
    cmd = [sys.executable, str(TRAIN), "--graph-dir", str(graph_dir), "--emb-dir", str(emb_dir),
           "--run-dir", str(run_dir), *SMALL, *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def read_rows(path):
    with open(path, newline="") as f:
        return [{k: v for k, v in r.items() if k not in ("sec", "peak_mem_gb")} for r in csv.DictReader(f)]


@pytest.mark.parametrize("targets", ["theorems", "all"])
def test_smoke(tmp_path, targets):
    graph_dir, emb_dir = write_graph_dir(tmp_path, random_records(300))
    run = tmp_path / "run"
    r = train(graph_dir, emb_dir, run, "--targets", targets, "--heldout-frac", "0.1")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = read_rows(run / "metrics.csv")
    assert rows and (run / "DONE").exists() and (run / "heldout.json").exists()
    assert all(np.isfinite(float(x["loss"])) for x in rows)
    held = sum(int(x["held_out"]) for x in rows)
    assert 0 < held < len(rows)
    assert all(x["cos_ranks"] and x["ranks"] for x in rows)
    assert all(int(x["n_labels_dropped"]) == 0 for x in rows)


def test_resume_is_exact(tmp_path):
    graph_dir, emb_dir = write_graph_dir(tmp_path, random_records(300))
    full, split = tmp_path / "full", tmp_path / "split"
    assert train(graph_dir, emb_dir, full, "--epochs", "2").returncode == 0
    r = train(graph_dir, emb_dir, split, "--epochs", "2", "--stop-after-steps", "40")
    assert r.returncode == 75, r.stdout + r.stderr
    r = train(graph_dir, emb_dir, split, "--epochs", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert read_rows(full / "metrics.csv") == read_rows(split / "metrics.csv")
    a = torch.load(full / "ckpt.pt", weights_only=False)["model"]
    b = torch.load(split / "ckpt.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_rejects_changed_settings(tmp_path):
    graph_dir, emb_dir = write_graph_dir(tmp_path, random_records(100))
    run = tmp_path / "run"
    assert train(graph_dir, emb_dir, run, "--stop-after-steps", "5").returncode == 75
    r = train(graph_dir, emb_dir, run, "--targets", "all")
    assert r.returncode != 0 and "different settings" in (r.stdout + r.stderr)


@pytest.mark.skipif(not SAMPLE.exists(), reason="local JSONL sample not present")
def test_build_graphs_on_sample(tmp_path):
    pytest.importorskip("httpx")  # leansearchv2's package __init__ needs its requirements
    pytest.importorskip("openai")
    records = []
    with SAMPLE.open() as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break  # the local sample is cut off mid-line
    src = tmp_path / "sample.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "graphs"
    r = subprocess.run([sys.executable, str(ROOT / "setup_scripts" / "build_graphs.py"),
                        "--records", str(src), "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr

    # naive recomputation of both edge sets
    nm = lambda n: ".".join(str(p) for p in n) if isinstance(n, list) else str(n)  # noqa: E731
    names = [nm(r["name"]) for r in records]
    idx = {}
    for i, n in enumerate(names):
        idx.setdefault(n, i)
    sys.path.insert(0, str(ROOT / "training"))
    from graph_data import load_graph_dir
    g = load_graph_dir(out)
    assert g.names == names
    for A, field in ((g.A_type, "typeReferences"), (g.A_value, "valueReferences")):
        want = {(i, idx[nm(x)]) for i, r in enumerate(records) for x in r.get(field) or []
                if nm(x) in idx and idx[nm(x)] != i}
        Ac = A.tocoo()
        assert set(zip(Ac.row.tolist(), Ac.col.tolist())) == want, field
    report = json.loads((out / "build_report.json").read_text())
    assert report["records"] == len(records)
