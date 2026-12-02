"""eval_mpr: the benchmark path must score a query exactly as training does, and run end to end."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, TOY, random_records, write_graph_dir
from eval_mpr import excluded_mask, extend, relation_mats
from graph_data import RELATIONS, PrefixGraph, load_embeddings, load_graph_dir, parse_edge_weights
from infer import LeanGNN
from schedule import build_schedule, human_theorem_mask


def random_model(in_dim, rounds, seed=0):
    torch.manual_seed(seed)
    m = LeanGNN(in_dim, 16, rounds, RELATIONS, 16, 1, grad_ckpt=False)
    torch.nn.init.normal_(m.head[-1].weight)   # the real init is zero, which scores everything equally
    return m.eval()


@pytest.mark.parametrize("edge_weight", ["mean", "sqrt,type_rev=sum"])
def test_matches_training_path(rand, edge_weight):
    g = load_graph_dir(rand[0])
    E, _ = load_embeddings(rand[1])
    E = np.asarray(E)
    s = build_schedule(g, log=lambda *_: None)
    order, _, _ = s.epoch_order(0, 0)
    pos = np.flatnonzero(s.is_query[order])
    t = int(pos[len(pos) * 3 // 4])            # a query late in the order, so K is large
    c = int(order[t])
    model = random_model(E.shape[1], rounds=2)
    target = human_theorem_mask(g)

    # training path: K = positions [0, t), candidate at t
    pg = PrefixGraph(g, E, order, torch.device("cpu"), edge_weight)
    scored_pos = np.flatnonzero(target[order[:t]])
    with torch.no_grad():
        ref = model(pg.features(t), pg.mats(t, RELATIONS), t, torch.from_numpy(scored_pos))
    ref_by_node = dict(zip(order[scored_pos].tolist(), ref.tolist()))

    # eval path: K = the same nodes in id order, candidate appended with its typeRefs into K
    keep = np.sort(order[:t])
    pos_in_K = {int(i): k for k, i in enumerate(keep)}
    n = len(keep) + 1
    row = g.A_type[c].indices
    cand_types = np.array(sorted(pos_in_K[int(j)] for j in row if int(j) in pos_in_K), dtype=np.int64)
    AT = extend(g.A_type[keep][:, keep].tocsr(), [cand_types], n)
    AV = extend(g.A_value[keep][:, keep].tocsr(), [np.empty(0, np.int64)], n)
    mats = relation_mats(AT, AV, RELATIONS, parse_edge_weights(edge_weight), torch.device("cpu"))
    X = torch.from_numpy(np.concatenate([E[keep], E[c:c + 1]]))
    scored = np.flatnonzero(target[keep])
    with torch.no_grad():
        out = model(X, mats, len(keep), torch.from_numpy(scored))
    out_by_node = dict(zip(keep[scored].tolist(), out.tolist()))

    assert out_by_node.keys() == ref_by_node.keys()
    a = np.array([ref_by_node[k] for k in sorted(ref_by_node)])
    b = np.array([out_by_node[k] for k in sorted(ref_by_node)])
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5)


def test_excluded_mask(toy):
    g = load_graph_dir(toy[0])
    ex = excluded_mask(g, {"Nat.add_comm"})
    got = {g.names[i] for i in np.flatnonzero(ex)}
    assert got == {"Nat.add_comm", "_private.M.0.Nat.add_comm._simp_1_1", "Nat.add_comm._simp_1",
                   "Nat.add_assoc", "Nat.mul_comm"}
    assert not excluded_mask(g, set()).any()


def test_end_to_end(tmp_path):
    lib = random_records(200, seed=1)
    graph_dir, emb_dir = write_graph_dir(tmp_path / "lib", lib, dim=32)
    g = load_graph_dir(graph_dir)
    thm = [n for n, k in zip(g.names, g.kind) if k == "theorem"]

    # problem p1: new theorem; its file also defines a new def `New.f` that it mentions
    # problem p2: its main result is already in the library (must be excluded from K)
    # problem p3: extraction failed
    recs = [
        {"name": ["New", "f"], "kind": "definition", "auto_generated": False, "benchmark_id": "p1",
         "role": "extra", "typeReferences": [["d0"]], "valueReferences": [["d1"]]},
        {"name": ["New", "thm"], "kind": "theorem", "auto_generated": False, "benchmark_id": "p1",
         "role": "main", "typeReferences": [["New", "f"], ["d3"], ["Unknown", "x"]], "valueReferences": []},
        {"name": [lib[150]["name"]], "kind": "theorem", "auto_generated": False, "benchmark_id": "p2",
         "role": "main", "typeReferences": [[r] for r in lib[150]["typeReferences"]], "valueReferences": []},
    ]
    bench = [
        {"id": "p1", "formal_main_result": "New.thm",
         "premise_group": [{"kind": "original", "docs": [thm[5]]}, {"kind": "original", "docs": ["New.f"]}]},
        {"id": "p2", "formal_main_result": lib[150]["name"],
         "premise_group": [{"kind": "original", "docs": [thm[2], thm[3]]}]},
        {"id": "p3", "formal_main_result": "Gone.thm", "premise_group": [{"kind": "original", "docs": [thm[1]]}]},
    ]
    mpr = tmp_path / "mpr"
    (mpr / "emb" / "shard_0_of_1").mkdir(parents=True)
    (mpr / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (mpr / "extract_report.json").write_text(json.dumps(
        [{"id": "p1", "status": "ok"}, {"id": "p2", "status": "ok"}, {"id": "p3", "status": "jixia_error"}]))
    X = np.random.default_rng(5).standard_normal((len(recs), 32)).astype(np.float16)
    np.save(mpr / "emb" / "shard_0_of_1" / "embeddings.npy", X)
    (mpr / "emb" / "shard_0_of_1" / "names.json").write_text(json.dumps([".".join(r["name"]) for r in recs]))
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(bench))

    ckpt = tmp_path / "run_a" / "ckpt_epoch1.pt"
    ckpt.parent.mkdir()
    model = random_model(32, rounds=1)
    args = {"dim": 16, "rounds": 1, "relations": RELATIONS, "head_hidden": 16, "head_layers": 1,
            "edge_weight": "mean"}
    torch.save({"model": model.state_dict(), "args": args, "epoch": 1}, ckpt)

    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "eval_mpr.py"), "--graph-dir", str(graph_dir),
                        "--emb-dir", str(emb_dir), "--mpr-dir", str(mpr), "--benchmark", str(bench_path),
                        "--ckpt", str(ckpt), "--out", str(out), "--device", "cpu"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    summary = json.loads((out / "summary.json").read_text())
    rows = {x["id"]: x for x in map(json.loads, (out / "per_problem.jsonl").read_text().splitlines())}

    assert summary["in_snapshot"] == ["p2"]
    assert summary["results"]["not_in_snapshot"]["n"] == 2
    assert rows["p3"]["status"] == "jixia_error" and "models" not in rows["p3"]
    p1 = rows["p1"]
    assert p1["n_extra"] == 1 and p1["n_type_refs"] == 2 and p1["n_type_refs_unresolved"] == 1
    assert p1["unreachable_docs"] == ["New.f"]          # a definition: never scored
    assert p1["gold_groups_reachable"] == 1
    for lab in ("run_a/ckpt_epoch1", "cosine"):
        assert set(p1["models"][lab]["gold_ranks"]) == {thm[5]}
    # p2's own theorem and everything depending on it are gone from K, so it can't retrieve them
    lib_names = {x["name"] for x in lib}
    assert lib[150]["name"] in lib_names
    for lab in ("run_a/ckpt_epoch1", "cosine"):
        assert lib[150]["name"] not in rows["p2"]["models"][lab]["top"]
    assert (out / "summary.md").exists()
