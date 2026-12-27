"""Vectorised evaluation of a UCTP assignment.

A weekly pattern is at most 102 slots, so it fits in two 64-bit words.  Every
overlap test is then a bitwise AND plus a population count, which numpy applies
to all conflict edges at once (``np.bitwise_count``, numpy >= 2.0).  This is
what keeps a 9.700-turma instance evaluable inside a genetic algorithm.

An assignment is a vector ``x`` with one pattern index per turma.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

WORDS = 2  # 2 x 64 bits >= 102 slots


def pattern_masks(patterns, n_slots: int) -> np.ndarray:
    """``(n_patterns, WORDS)`` uint64 bitmask of each weekly pattern."""
    if n_slots > WORDS * 64:
        raise ValueError(f"{n_slots} slots do not fit in {WORDS} words")
    masks = np.zeros((len(patterns), WORDS), dtype=np.uint64)
    for index, slots in enumerate(patterns):
        for slot in slots:
            word, bit = divmod(int(slot), 64)
            masks[index, word] |= np.uint64(1) << np.uint64(bit)
    return masks


def edge_list(matrix: sparse.spmatrix):
    """Upper-triangle ``(rows, cols, weights)`` of a symmetric conflict matrix."""
    coo = sparse.triu(matrix, k=1).tocoo()
    return (
        coo.row.astype(np.int64),
        coo.col.astype(np.int64),
        coo.data.astype(np.float64),
    )


def teacher_edges(turma_teachers):
    """All pairs of turmas sharing a teacher, as an edge list.

    ``turma_teachers[i]`` is the list of teacher indices of turma ``i``: UFRN
    turmas are often co-taught, so one turma can appear in several groups.  A
    pair sharing two teachers would be produced twice, hence the dedup.
    """
    by_teacher = {}
    for turma, teachers in enumerate(turma_teachers):
        for teacher in teachers:
            by_teacher.setdefault(teacher, []).append(turma)

    rows, cols = [], []
    for group in by_teacher.values():
        if len(group) < 2:
            continue
        group = np.asarray(sorted(group), dtype=np.int64)
        left, right = np.triu_indices(group.size, k=1)
        rows.append(group[left])
        cols.append(group[right])

    if not rows:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    pairs = np.unique(
        np.stack([np.concatenate(rows), np.concatenate(cols)], axis=1), axis=0
    )
    return pairs[:, 0], pairs[:, 1]


@dataclass
class ConflictModel:
    """Everything the fitness needs, pre-compiled into flat arrays."""

    masks: np.ndarray
    curriculum: tuple
    coenroll: tuple
    teacher: tuple

    @classmethod
    def from_instance(cls, instance) -> "ConflictModel":
        start, end = instance.turma_start, instance.turma_end

        def in_term(edges):
            """Drop pairs whose date windows do not overlap.

            Modular turmas (internato, cursos de 4 semanas) share slots with
            full-term ones without ever meeting; counting those as clashes
            invents violations that the real timetable does not have.
            """
            rows, cols, weights = edges
            if rows.size == 0:
                return edges
            keep = (start[rows] <= end[cols]) & (start[cols] <= end[rows])
            return rows[keep], cols[keep], weights[keep]

        t_rows, t_cols = teacher_edges(instance.turma_teachers)
        return cls(
            masks=pattern_masks(instance.patterns, instance.n_slots),
            curriculum=in_term(edge_list(instance.curriculum)),
            coenroll=in_term(edge_list(instance.coenroll)),
            teacher=in_term((t_rows, t_cols, np.ones(t_rows.size))),
        )

    # ------------------------------------------------------------------
    def _overlaps(self, assignment: np.ndarray, rows, cols) -> np.ndarray:
        """Number of shared slots for every edge, vectorised."""
        if rows.size == 0:
            return np.empty(0, dtype=np.int64)
        left = self.masks[assignment[rows]]
        right = self.masks[assignment[cols]]
        return np.bitwise_count(left & right).sum(axis=1).astype(np.int64)

    def breakdown(self, assignment) -> dict:
        """Unweighted diagnostics of one assignment."""
        assignment = np.asarray(assignment, dtype=np.int64)
        result = {}
        for name, (rows, cols, weights) in (
            ("curriculum", self.curriculum),
            ("coenroll", self.coenroll),
            ("teacher", self.teacher),
        ):
            overlap = self._overlaps(assignment, rows, cols)
            clashing = overlap > 0
            result[f"{name}_pairs"] = int(clashing.sum())
            result[f"{name}_slots"] = int(overlap.sum())
            result[f"{name}_weighted"] = float((overlap * weights).sum())
        return result
