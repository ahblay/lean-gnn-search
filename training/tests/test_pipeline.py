"""Unit tests for the data, schedule, label, prefix-graph and model code (CPU, seconds)."""

import json

import numpy as np
import pytest
import torch

from graph_data import RELATIONS, PrefixGraph, check_alignment, load_embeddings, load_graph_dir
from infer import LeanGNN
from labels import LabelBuilder
from schedule import build_schedule, closed_subset, heldout_queries, helper_owner_name


def ids(g, *names):
    return [g.names.index(n) for n in names]


# ---------------------------------------------------------------- filter + alignment

def test_filter_norm_keeps_numeric_parts():
    from filter_sort_decls import norm
    assert norm(["_private", "Mathlib", "A", 0, "foo"]) == "_private.Mathlib.A.0.foo"
    assert norm(["Nat", "add"]) == "Nat.add"
    assert norm([]) is None


def test_alignment_check_fails_on_mismatch(toy):
    graph_dir, emb_dir = toy
    g = load_graph_dir(graph_dir)
    _, names = load_embeddings(emb_dir)
    check_alignment(g.names, names)
    swapped = names[:]
    swapped[1], swapped[2] = swapped[2], swapped[1]
    with pytest.raises(SystemExit):
        check_alignment(g.names, swapped)
    with pytest.raises(SystemExit):
        check_alignment(g.names, names[:-1])


# ---------------------------------------------------------------- schedule

def test_helper_owner_name():
    assert helper_owner_name("_private.Mathlib.X.0.Foo.bar._simp_1_2") == "Foo.bar"
    assert helper_owner_name("Foo.bar.match_1_1") == "Foo.bar"
    assert helper_owner_name("Foo._proof_3") == "Foo"
    assert helper_owner_name("Foo.bar") is None


def test_toy_schedule(toy):
    g = load_graph_dir(toy[0])
    s = build_schedule(g, log=lambda *_: None)
    q = {g.names[i] for i in np.flatnonzero(s.is_query)}
    assert q == {"Nat.add_zero", "Nat.add_comm", "Nat.add_assoc", "Nat.mul_comm", "A.thm"}
    add_comm, priv, simp = ids(g, "Nat.add_comm", "_private.M.0.Nat.add_comm._simp_1_1", "Nat.add_comm._simp_1")
    assert s.owner[priv] == add_comm and s.owner[simp] == add_comm
    u = s.unit_of[add_comm]
    assert s.unit_members[u][0] == add_comm and set(s.unit_members[u]) == {add_comm, priv, simp}
    f, gg = ids(g, "A.f", "A.g")
    assert s.unit_of[f] == s.unit_of[gg]  # the cycle is one unit
    assert s.stats["cycle_units"] == 1


@pytest.mark.parametrize("fixture", ["toy", "rand"])
def test_epoch_order_respects_dependencies(fixture, request):
    g = load_graph_dir(request.getfixturevalue(fixture)[0])
    s = build_schedule(g, log=lambda *_: None)
    D = ((g.A_type + g.A_value) > 0).tocoo()
    for epoch in range(3):
        order, unit_len, _ = s.epoch_order(epoch, seed=0)
        assert sorted(order) == list(range(g.N))
        pos = np.empty(g.N, dtype=np.int64)
        pos[order] = np.arange(g.N)
        start = np.maximum.accumulate(np.where(unit_len > 0, np.arange(g.N), 0))  # unit start per position
        for i, j in zip(D.row, D.col):
            # a reference points to an earlier unit, or into the node's own unit
            assert pos[j] < start[pos[i]] or start[pos[j]] == start[pos[i]], (g.names[i], g.names[j])
        for c in np.flatnonzero(s.is_query):
            assert unit_len[pos[c]] > 0  # queries open their unit
    a, b = s.epoch_order(0, 0)[0], s.epoch_order(0, 0)[0]
    assert np.array_equal(a, b)
    if fixture == "rand":
        assert not np.array_equal(a, s.epoch_order(1, 0)[0])


def test_closed_subset_is_closed(rand):
    g = load_graph_dir(rand[0])
    s = build_schedule(g, log=lambda *_: None)
    keep = closed_subset(s, 100)
    assert len(keep) >= 100
    mask = np.zeros(g.N, bool)
    mask[keep] = True
    D = ((g.A_type + g.A_value) > 0).tocoo()
    assert np.all(mask[D.col[mask[D.row]]])


def test_heldout_saved_and_reloaded(rand, tmp_path):
    g = load_graph_dir(rand[0])
    s = build_schedule(g, log=lambda *_: None)
    m1 = heldout_queries(g, s, 0.1, 0, tmp_path / "h.json")
    m2 = heldout_queries(g, s, 0.1, 0, tmp_path / "h.json")
    assert np.array_equal(m1, m2) and m1.sum() == round(0.1 * s.is_query.sum())
    assert not (m1 & ~s.is_query).any()


# ---------------------------------------------------------------- labels

def test_toy_labels(toy):
    g = load_graph_dir(toy[0])
    s = build_schedule(g, log=lambda *_: None)
    lt, la = LabelBuilder("theorems", g, s), LabelBuilder("all", g, s)
    name = lambda xs: {g.names[i] for i in xs}  # noqa: E731
    c = ids(g, "Nat.add_comm")[0]
    assert name(lt.labels(c)) == {"Nat.add_zero"}             # found through its own simp helper
    assert name(la.labels(c)) == {"Nat.add", "Nat.add_zero"}
    c = ids(g, "Nat.mul_comm")[0]
    assert name(lt.labels(c)) == {"Nat.add_assoc", "Nat.add_comm"}  # Nat.add_comm._simp_1 -> Nat.add_comm
    assert name(la.labels(c)) == {"Nat.add_assoc", "Nat.add_comm._simp_1", "Nat.mul.match_1"}
    c = ids(g, "A.thm")[0]
    assert len(lt.labels(c)) == 0 and name(la.labels(c)) == {"A.g"}


@pytest.mark.parametrize("mode", ["theorems", "all"])
def test_labels_are_known_and_targets(rand, mode):
    g = load_graph_dir(rand[0])
    s = build_schedule(g, log=lambda *_: None)
    lb = LabelBuilder(mode, g, s)
    order, _, _ = s.epoch_order(0, 0)
    pos = np.empty(g.N, dtype=np.int64)
    pos[order] = np.arange(g.N)
    for c in np.flatnonzero(s.is_query):
        lab = lb.labels(c)
        assert np.all(pos[lab] < pos[c]) and np.all(lb.is_target[lab])


# ---------------------------------------------------------------- prefix graph

def dense_oracle(g, order, t):
    """Expected mean-normalised matrices for K = positions [0, t) plus the candidate at t."""
    AT = g.A_type[order][:, order].toarray()[: t + 1, : t + 1]
    AV = g.A_value[order][:, order].toarray()[: t + 1, : t + 1]
    AT[:, t] = 0          # nothing in K references the candidate (and it has no self-loop)
    AV[t, :] = 0          # the candidate has no valueRef edges
    AV[:, t] = 0

    def mean(A):
        rows = A.sum(1, keepdims=True)
        return np.divide(A, rows, out=np.zeros_like(A), where=rows > 0)
    return {"type_fwd": mean(AT), "type_rev": mean(AT.T), "value_fwd": mean(AV), "value_rev": mean(AV.T)}


def test_prefix_graph_matches_oracle(rand):
    graph_dir, emb_dir = rand
    g = load_graph_dir(graph_dir)
    E, _ = load_embeddings(emb_dir)
    s = build_schedule(g, log=lambda *_: None)
    order, _, _ = s.epoch_order(0, 0)
    pg = PrefixGraph(g, np.asarray(E), order, torch.device("cpu"))
    pos = np.empty(g.N, dtype=np.int64)
    pos[order] = np.arange(g.N)
    for c in np.flatnonzero(s.is_query)[:25]:
        t = int(pos[c])
        mats, want = pg.mats(t, RELATIONS), dense_oracle(g, order, t)
        for r in RELATIONS:
            np.testing.assert_allclose(mats[r].to_dense().numpy(), want[r], atol=1e-6, err_msg=r)


# ---------------------------------------------------------------- model

@pytest.mark.parametrize("relations", [RELATIONS, ("type_fwd",), ("type_rev", "value_rev"), ()])
def test_model_forward_backward(rand, relations):
    graph_dir, emb_dir = rand
    g = load_graph_dir(graph_dir)
    E, _ = load_embeddings(emb_dir)
    s = build_schedule(g, log=lambda *_: None)
    order, _, _ = s.epoch_order(0, 0)
    pg = PrefixGraph(g, np.asarray(E), order, torch.device("cpu"))
    torch.manual_seed(0)
    model = LeanGNN(E.shape[1], 16, 2, relations, 16, 1)
    t = g.N - 1
    scored = torch.arange(t)
    for amp in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            logits = model(pg.features(t), pg.mats(t, relations), t, scored)
        assert logits.shape == (t,) and logits.dtype == torch.float32
        torch.nn.functional.log_softmax(logits, 0)[:3].mean().backward()


def test_no_leakage(rand):
    """Logits at a query don't depend on later nodes or on the candidate's own valueRefs."""
    graph_dir, emb_dir = rand
    g = load_graph_dir(graph_dir)
    E, _ = load_embeddings(emb_dir)
    E = np.asarray(E).copy()
    s = build_schedule(g, log=lambda *_: None)
    order, _, _ = s.epoch_order(0, 0)
    pos = np.empty(g.N, dtype=np.int64)
    pos[order] = np.arange(g.N)
    c = [q for q in np.flatnonzero(s.is_query) if g.N // 2 < pos[q] < g.N - 5][0]
    t = int(pos[c])
    torch.manual_seed(0)
    model = LeanGNN(E.shape[1], 16, 3, RELATIONS, 16, 1).eval()
    for p in model.head[-1].parameters():  # non-trivial head
        torch.nn.init.normal_(p)
    scored = torch.arange(t)

    def logits(E_, g_):
        pg = PrefixGraph(g_, E_, order, torch.device("cpu"))
        with torch.no_grad():
            return model(pg.features(t), pg.mats(t, RELATIONS), t, scored)

    base = logits(E, g)
    E2 = E.copy()
    E2[order[t + 1:]] = 0.5  # change every later node
    torch.testing.assert_close(logits(E2, g), base)
    g2 = load_graph_dir(graph_dir)
    g2.A_value = g2.A_value.tolil()
    g2.A_value[c, :] = 0      # remove the candidate's own valueRefs
    g2.A_value = g2.A_value.tocsr()
    torch.testing.assert_close(logits(E, g2), base)
