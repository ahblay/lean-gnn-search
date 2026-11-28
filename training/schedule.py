"""Dependency-order schedule: helper grouping, cycle condensation, levels, epoch orders, held-out set.

A *unit* is added to the known set K in one go. Units are built in two steps:
1. Helper grouping. Lean auto-generates helper declarations named after their owner
   (`c.match_1`, `c._proof_2`, `_private.<module>.0.c._simp_1_1`, `c.eq_1`, ...). Each helper is
   grouped with its owner, so a theorem's own proof helpers enter K together with it, *after*
   it has been queried (otherwise they would leak its proof).
2. Cycle condensation. Groups that reference each other in a cycle (over typeRef + valueRef)
   become one unit.

Each unit gets a level: 0 if it references nothing outside itself, else 1 + the highest level
of the units it references. A unit can be added once every lower level is in K, so an epoch
order is the units sorted by level, shuffled within each level.

A *query* is a unit made of one group whose owner is a human-written theorem, at level > 0.
The owner is placed first in its unit, so at a query K is exactly the positions before it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from graph_data import GraphData

PRIVATE_RE = re.compile(r"^_private\..*?\.0\.")
HELPER_SUFFIX_RE = re.compile(
    r"^(_simp_\d+(_\d+)*|_proof_\d+(_\d+)*|proof_\d+(_\d+)*|match_\d+(_\d+)*|eq_\d+|eq_def"
    r"|congr_simp|_unfold|_sunfold|_cstage\d+|_spec_\d+)$")


def strip_private(name: str) -> str:
    return PRIVATE_RE.sub("", name)


def helper_owner_name(name: str) -> str | None:
    """`_private.M.0.foo.bar._simp_1_2` -> `foo.bar`; None if the name has no helper suffix."""
    parts = strip_private(name).split(".")
    n = len(parts)
    while len(parts) > 1 and HELPER_SUFFIX_RE.match(parts[-1]):
        parts.pop()
    return ".".join(parts) if len(parts) < n else None


def helper_groups(g: GraphData) -> np.ndarray:
    """owner[i] = node id of i's group owner (i itself if i is not a helper of another node)."""
    name_to_id: dict[str, int] = {}
    for i, n in enumerate(g.names):
        name_to_id.setdefault(n, i)
    owner = np.arange(g.N, dtype=np.int64)
    for i in np.flatnonzero(g.auto_generated):
        base = helper_owner_name(g.names[i])
        if base is None:
            continue
        j = name_to_id.get(base)
        if j is None:  # private helper of a private declaration: try the private spelling
            m = PRIVATE_RE.match(g.names[i])
            if m:
                j = name_to_id.get(m.group(0) + base)
        if j is not None and j != i:
            owner[i] = j
    # follow chains (helper of a helper) to the root owner
    for _ in range(64):
        nxt = owner[owner]
        if np.array_equal(nxt, owner):
            break
        owner = nxt
    return owner


def _gather_rows(indptr: np.ndarray, indices: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Concatenation of the column indices of the given CSR rows."""
    starts, ends = indptr[rows], indptr[rows + 1]
    lens = ends - starts
    if lens.sum() == 0:
        return np.empty(0, dtype=indices.dtype)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return indices[np.arange(lens.sum()) + offs]


def unit_levels(C: sp.csr_matrix) -> np.ndarray:
    """Longest-path level on a DAG given as CSR (C[u, v] = 1: u references v). Level 0 = no refs."""
    n = C.shape[0]
    remaining = np.diff(C.indptr).astype(np.int64)  # unprocessed references per unit
    CT = C.T.tocsr()                                  # CT[v, u] = 1: u references v
    level = np.full(n, -1, dtype=np.int64)
    frontier = np.flatnonzero(remaining == 0)
    lvl = 0
    while len(frontier):
        level[frontier] = lvl
        users = _gather_rows(CT.indptr, CT.indices, frontier)
        np.subtract.at(remaining, users, 1)
        cand = np.unique(users)
        frontier = cand[remaining[cand] == 0]
        lvl += 1
    if (level < 0).any():
        raise RuntimeError(f"{int((level < 0).sum())} units unreachable: condensed graph has a cycle")
    return level


@dataclass
class Schedule:
    unit_of: np.ndarray        # int[N]: unit id of each node
    unit_level: np.ndarray     # int[U]
    unit_members: list[np.ndarray]  # members of each unit, owner first for query units
    owner: np.ndarray          # int[N]: helper-group owner of each node
    is_query: np.ndarray       # bool[N]: node is a query (first member of a query unit)
    stats: dict

    @property
    def num_units(self) -> int:
        return len(self.unit_members)

    def epoch_order(self, epoch: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(order[N], unit_len_at_pos[N], level_at_pos[N]). Units are contiguous, sorted by
        level, shuffled within a level with a per-epoch seed. unit_len_at_pos is the unit's
        length at its first position and 0 elsewhere."""
        rng = np.random.default_rng([seed, epoch])
        units = np.arange(self.num_units)
        keys = rng.permutation(self.num_units)          # random tiebreak within a level
        units = units[np.lexsort((keys, self.unit_level))]
        order = np.concatenate([self.unit_members[u] for u in units]) if len(units) else np.empty(0, np.int64)
        lens = np.array([len(self.unit_members[u]) for u in units], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        unit_len_at_pos = np.zeros(len(order), dtype=np.int64)
        unit_len_at_pos[starts] = lens
        level_at_pos = np.repeat(self.unit_level[units], lens)
        return order.astype(np.int64), unit_len_at_pos, level_at_pos


def human_theorem_mask(g: GraphData) -> np.ndarray:
    return np.array([k == "theorem" for k in g.kind], dtype=bool) & ~g.auto_generated


def build_schedule(g: GraphData, query_module_prefix: str | None = None, log=print) -> Schedule:
    N = g.N
    D = ((g.A_type + g.A_value) > 0).tocsr()  # i references j, either field
    owner = helper_groups(g)

    # contract each helper group to one node, then condense cycles
    group_ids, gid = np.unique(owner, return_inverse=True)   # gid[i] = group index of node i
    Dc = D.tocoo()
    Cg = sp.csr_matrix((np.ones(Dc.nnz, dtype=np.int32), (gid[Dc.row], gid[Dc.col])),
                       shape=(len(group_ids), len(group_ids)))
    Cg.setdiag(0)
    Cg.eliminate_zeros()
    n_comp, comp = connected_components(Cg, directed=True, connection="strong")
    unit_of = comp[gid]                                       # unit id per node

    # condensed DAG between units, and levels
    Cu = sp.csr_matrix((np.ones(Dc.nnz, dtype=np.int32), (unit_of[Dc.row], unit_of[Dc.col])),
                       shape=(n_comp, n_comp))
    Cu.setdiag(0)
    Cu.eliminate_zeros()
    Cu.data[:] = 1
    unit_level = unit_levels(Cu)

    # members per unit, owner first
    groups_per_unit = np.bincount(comp, minlength=n_comp)
    sort = np.lexsort((np.arange(N), owner != np.arange(N), unit_of))  # by unit, owners first
    bounds = np.concatenate([[0], np.cumsum(np.bincount(unit_of, minlength=n_comp))])
    unit_members = [sort[bounds[u]:bounds[u + 1]] for u in range(n_comp)]

    human = human_theorem_mask(g)
    if query_module_prefix:
        human &= np.array([m.startswith(query_module_prefix) for m in g.module], dtype=bool)
    is_query = np.zeros(N, dtype=bool)
    for u in np.flatnonzero((groups_per_unit == 1) & (unit_level > 0)):
        first = unit_members[u][0]
        if human[first] and owner[first] == first:
            is_query[first] = True

    sizes = np.bincount(comp, minlength=n_comp)
    cyc = np.flatnonzero(sizes > 1)
    biggest = int(cyc[np.argmax(sizes[cyc])]) if len(cyc) else None
    n_helpers = int((owner != np.arange(N)).sum())
    stats = {
        "nodes": N,
        "helper_nodes_grouped": n_helpers,
        "units": int(n_comp),
        "cycle_units": int(len(cyc)),
        "groups_in_cycles": int(sizes[cyc].sum()) if len(cyc) else 0,
        "largest_cycle_groups": int(sizes[biggest]) if biggest is not None else 0,
        "largest_cycle_examples": [g.names[i] for i in unit_members[biggest][:5]] if biggest is not None else [],
        "levels": int(unit_level.max() + 1) if n_comp else 0,
        "level0_nodes": int(sum(len(unit_members[u]) for u in np.flatnonzero(unit_level == 0))),
        "human_theorems": int(human.sum()),
        "queries": int(is_query.sum()),
    }
    log(f"schedule: {json.dumps(stats)}")
    return Schedule(unit_of, unit_level, unit_members, owner, is_query, stats)


def closed_subset(s: Schedule, max_nodes: int) -> np.ndarray:
    """Node ids of whole levels, lowest first, until at least max_nodes. Closed under both edge types."""
    out, total = [], 0
    for lvl in range(int(s.unit_level.max()) + 1):
        for u in np.flatnonzero(s.unit_level == lvl):
            out.append(s.unit_members[u])
            total += len(s.unit_members[u])
        if total >= max_nodes:
            break
    return np.sort(np.concatenate(out)) if out else np.empty(0, np.int64)


def heldout_queries(g: GraphData, s: Schedule, frac: float, seed: int, path: Path) -> np.ndarray:
    """bool[N] held-out mask over queries. Saved to / reloaded from `path` (names, seed, frac)."""
    queries = np.flatnonzero(s.is_query)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["seed"] != seed or saved["frac"] != frac:
            raise SystemExit(f"{path} was made with seed={saved['seed']} frac={saved['frac']}")
        names = set(saved["names"])
        mask = np.array([g.names[i] in names for i in range(g.N)], dtype=bool)
        if int(mask.sum()) != len(names):
            raise SystemExit(f"{path}: {len(names)} held-out names but {int(mask.sum())} found in the graph")
        return mask
    rng = np.random.default_rng(seed)
    pick = rng.choice(queries, size=int(round(frac * len(queries))), replace=False) if len(queries) else []
    mask = np.zeros(g.N, dtype=bool)
    mask[pick] = True
    path.write_text(json.dumps({"seed": seed, "frac": frac,
                                "names": sorted(g.names[i] for i in np.flatnonzero(mask))}))
    return mask
