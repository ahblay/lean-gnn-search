"""Prediction targets: which nodes are scored, and which are a query's true lemmas.

--targets theorems : scored nodes are human-written theorems (kind == "theorem", not
                     auto_generated). Labels are the query's valueRefs with simp helpers
                     `X._simp_N` rewritten to X, kept only if they are theorems.
--targets all      : every node is scored; labels are the valueRefs as they are.

In both modes the query's own proof helpers (auto-generated declarations named after it,
e.g. `_private.M.0.c._simp_1_1`, `c.match_1`) are inlined: they are not in K when c is
queried, so instead of them c's labels get *their* valueRefs (this is where simp's real
premises end up). The query itself and its helpers are never labels.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from graph_data import GraphData
from schedule import Schedule, human_theorem_mask, strip_private

SIMP_RE = re.compile(r"\._simp_\d+(_\d+)*$")


class LabelBuilder:

    def __init__(self, mode: str, g: GraphData, s: Schedule):

        if mode not in ("theorems", "all"):
            raise ValueError(mode)
        
        self.mode = mode
        self.s = s
        self.AV = g.A_value.tocsr()
        self.is_target = human_theorem_mask(g) if mode == "theorems" else np.ones(g.N, dtype=bool)

        # X._simp_N -> X, where X is the helper-group owner (only used in "theorems" mode)
        self.simp_base = np.full(g.N, -1, dtype=np.int64)

        for i in np.flatnonzero(g.auto_generated):
            if SIMP_RE.search(strip_private(g.names[i])) and s.owner[i] != i:
                self.simp_base[i] = s.owner[i]

        self.counts: Counter[str] = Counter()

    def _value_refs(self, i: int) -> np.ndarray:
        return self.AV.indices[self.AV.indptr[i]:self.AV.indptr[i + 1]]

    def labels(self, c: int) -> np.ndarray:
        """Sorted node ids of c's true lemmas (may be empty)."""

        own = self.s.owner == c  # c and its helpers
        refs, seen, stack = [], {c}, [c]

        while stack:  # c's valueRefs, looking through its own helpers (transitively)
            for j in self._value_refs(stack.pop()):
                j = int(j)
                if own[j]:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
                        self.counts["helper_inlined"] += 1
                else:
                    refs.append(j)

        refs = np.unique(np.asarray(refs, dtype=np.int64))

        if self.mode == "theorems":
            base = self.simp_base[refs]
            rewrite = base >= 0
            self.counts["simp_rewritten"] += int(rewrite.sum())
            refs = np.unique(np.where(rewrite, base, refs))
            refs = refs[refs != c]
            keep = self.is_target[refs]
            self.counts["dropped_not_target"] += int((~keep).sum())
            refs = refs[keep]

        self.counts["labels"] += len(refs)
        self.counts["queries"] += 1

        if len(refs) == 0:
            self.counts["queries_without_labels"] += 1
            
        return refs
