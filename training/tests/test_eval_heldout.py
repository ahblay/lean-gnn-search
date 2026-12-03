"""eval_heldout: the prefix setting must reproduce training's logits, and the script must run end to end."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, random_records, write_graph_dir
from eval_heldout import entry_rows, query_graph
from eval_mpr import relation_mats
from graph_data import RELATIONS, PrefixGraph, load_embeddings, load_graph_dir, parse_edge_weights
from schedule import build_schedule, human_theorem_mask
from test_eval_mpr import random_model


@pytest.mark.parametrize("edge_weight", ["mean", "sqrt,type_rev=sum"])
def test_prefix_matches_training_path(rand, edge_weight):
    g = load_graph_dir(rand[0])
    E, _ = load_embeddings(rand[1])
    E = np.asarray(E)
    s = build_schedule(g, log=lambda *_: None)
    order, _, _ = s.epoch_order(0, 0)
    pos = np.flatnonzero(s.is_query[order])
    t = int(pos[len(pos) * 3 // 4])
    c = int(order[t])
    model = random_model(E.shape[1], rounds=2)
    target = human_theorem_mask(g)

    pg = PrefixGraph(g, E, order, torch.device("cpu"), edge_weight)
    scored_pos = np.flatnonzero(target[order[:t]])
    with torch.no_grad():
        ref = model(pg.features(t), pg.mats(t, RELATIONS), t, torch.from_numpy(scored_pos))
    ref_by_node = dict(zip(order[scored_pos].tolist(), ref.tolist()))

    m = np.zeros(g.N, dtype=bool)
    m[order[:t]] = True
    AT, AV = query_graph(g, entry_rows(g.A_type), entry_rows(g.A_value), m, c)
    mats = relation_mats(AT, AV, RELATIONS, parse_edge_weights(edge_weight), torch.device("cpu"))
    X = torch.from_numpy(np.concatenate([E, E[c:c + 1]]))
    scored = np.flatnonzero(target & m)
    with torch.no_grad():
        out = model(X, mats, g.N, torch.from_numpy(scored))
    out_by_node = dict(zip(scored.tolist(), out.tolist()))

    assert out_by_node.keys() == ref_by_node.keys()
    a = np.array([ref_by_node[k] for k in sorted(ref_by_node)])
    b = np.array([out_by_node[k] for k in sorted(ref_by_node)])
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5)


def test_end_to_end(tmp_path):
    graph_dir, emb_dir = write_graph_dir(tmp_path / "lib", random_records(200, seed=1), dim=32)
    g = load_graph_dir(graph_dir)
    s = build_schedule(g, log=lambda *_: None)
    queries = [g.names[i] for i in np.flatnonzero(s.is_query)][:15]

    ckpts = []
    for run, rounds in (("run_a", 0), ("run_b", 1)):
        d = tmp_path / run
        d.mkdir()
        (d / "heldout.json").write_text(json.dumps({"seed": 0, "frac": 0.1, "names": queries}))
        args = {"dim": 16, "rounds": rounds, "relations": RELATIONS, "head_hidden": 16, "head_layers": 1,
                "edge_weight": "mean", "seed": 0, "targets": "theorems", "maxNodes": None}
        torch.save({"model": random_model(32, rounds=rounds).state_dict(), "args": args, "epoch": 3},
                   d / "ckpt_epoch3.pt")
        ckpts.append(str(d / "ckpt_epoch3.pt"))

    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "eval_heldout.py"), "--graph-dir", str(graph_dir),
                        "--emb-dir", str(emb_dir), "--ckpt", *ckpts, "--out", str(out), "--n", "8",
                        "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(l) for l in (out / "per_query.jsonl").read_text().splitlines()]
    assert 0 < summary["n_queries"] <= 8
    assert {r["setting"] for r in rows} == {"prefix", "full"}
    for r_ in rows:
        assert set(r_["models"]) == {"run_a/ckpt_epoch3", "run_b/ckpt_epoch3", "cosine"}
        assert r_["name"] in queries
    full = {r_["name"]: r_ for r_ in rows if r_["setting"] == "full"}
    prefix = {r_["name"]: r_ for r_ in rows if r_["setting"] == "prefix"}
    for name in full.keys() & prefix.keys():
        assert full[name]["K"] >= prefix[name]["K"]   # the prefix never contains the query's dependents
    assert (out / "summary.md").exists()
