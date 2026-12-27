"""Room-aware timetabling over the UFRN Setores de Aulas.

Scope: the five *Setores de Aulas* are the shared classroom pool a central
ensalamento would actually allocate.  Departmental labs, hospitals and health
units are assigned locally and never enter a campus-wide room assignment, so
turmas whose ``local`` does not resolve to a Setor room are out of scope here.

Room catalogue: the Campus Virtual inventory (``uctp.campus_virtual``) unioned
with the codes observed in ``turmas.local`` - the inventory misses a few rooms
that are demonstrably in use (blocks D and E of Setor IV), and the observed set
misses rooms simply not used that semester.

Capacity is **estimated**, never official: the larger of the biggest enrolment
ever seen in the room and the biggest declared ``capacidade_aluno``.  It is a
lower bound, and rooms with no observed use inherit their block's median.

Decision per turma: a weekly pattern *and* a room.  Costs:

* curriculum and teacher clashes - depend on the pattern only;
* room double-booking - two turmas in the same room at the same slot;
* capacity overflow - students above the room's estimated capacity.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from .evaluate import ConflictModel, pattern_masks
from .otimizador import W_CURRICULUM, W_TEACHER

#: A room double-booking is physically impossible, like a teacher clash.
W_ROOM = 5.0
#: Per student above the room's estimated capacity.
W_CAPACITY = 0.5

CODE = re.compile(r"\b([1-5])([A-H])(\d{1,2})\b")
VERBOSE = re.compile(
    r"SETOR\s+(?:DE\s+AULAS\s+)?([IV]+|[1-5])\D{0,20}?BLOCO\s+([A-H]|[IVX]+)\D{0,20}?SALA\s+(\d{1,2})"
)
ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5",
         "1": "1", "2": "2", "3": "3", "4": "4", "5": "5"}
ROMAN_BLOCK = {"I": "A", "II": "B", "III": "C", "IV": "D", "V": "E",
               "VI": "F", "VII": "G", "VIII": "H"}


def resolve_room(local: object) -> str | None:
    """Normalise a ``turmas.local`` cell to a Setor room code, or ``None``."""
    if not isinstance(local, str) or not local.strip():
        return None
    text = local.upper()

    match = CODE.search(text)
    if match:
        return f"{match.group(1)}{match.group(2)}{int(match.group(3))}"

    match = VERBOSE.search(text)
    if match:
        setor = ROMAN.get(match.group(1))
        block = match.group(2)
        block = ROMAN_BLOCK.get(block, block) if len(block) > 1 or block in ROMAN_BLOCK else block
        if setor and len(block) == 1 and block.isalpha():
            return f"{setor}{block}{int(match.group(3))}"
    return None


@dataclass
class RoomCatalogue:
    codes: list
    capacity: np.ndarray
    source: list
    index: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {code: i for i, code in enumerate(self.codes)}

    @property
    def n_rooms(self) -> int:
        return len(self.codes)


def build_catalogue(inventory_path, observed: dict) -> RoomCatalogue:
    """Union the scraped inventory with the rooms seen in use.

    ``observed`` maps room code -> best capacity evidence seen for it.
    """
    inventory = pd.read_csv(inventory_path, dtype=str)
    codes = sorted(
        set(inventory["sala"]) | set(observed),
        key=lambda c: (c[0], c[1], int(c[2:])),
    )

    known = {c: v for c, v in observed.items() if v > 0}
    # Rooms never used have no evidence; fall back to the median of their block,
    # then of their setor, so they are usable without inventing a large room.
    by_block, by_setor = {}, {}
    for code, value in known.items():
        by_block.setdefault(code[:2], []).append(value)
        by_setor.setdefault(code[0], []).append(value)

    capacity, source = [], []
    for code in codes:
        if code in known:
            capacity.append(known[code])
            source.append("observado")
        elif code[:2] in by_block:
            capacity.append(int(np.median(by_block[code[:2]])))
            source.append("mediana_bloco")
        elif code[0] in by_setor:
            capacity.append(int(np.median(by_setor[code[0]])))
            source.append("mediana_setor")
        else:
            capacity.append(40)
            source.append("padrao")

    return RoomCatalogue(codes, np.asarray(capacity, dtype=np.int64), source)


@dataclass
class RoomProblem:
    """A room-aware sub-instance: turmas that live in the Setores de Aulas."""

    turma_ids: list
    labels: list
    students: np.ndarray
    candidates: list
    pattern_of_turma: np.ndarray
    real_room: np.ndarray
    masks: np.ndarray
    patterns: list
    catalogue: RoomCatalogue
    neighbours: list
    weights: list
    n_slots: int

    @property
    def n_turmas(self) -> int:
        return len(self.turma_ids)


def build_room_problem(instance, model: ConflictModel, locals_by_turma: dict,
                       inventory_path, verbose: bool = True) -> RoomProblem:
    """Restrict ``instance`` to Setor turmas and attach the room catalogue."""
    resolved = {
        turma_id: resolve_room(locals_by_turma.get(turma_id))
        for turma_id in instance.turma_ids
    }
    keep = [i for i, t in enumerate(instance.turma_ids) if resolved[t]]
    keep_array = np.asarray(keep, dtype=np.int64)
    if verbose:
        print(f"turmas com sala nos Setores de Aulas: {len(keep)} de {instance.n_turmas}")

    # capacity evidence from the turmas themselves
    observed: dict = {}
    for i in keep:
        code = resolved[instance.turma_ids[i]]
        observed[code] = max(observed.get(code, 0), int(instance.turma_demand[i]))
    catalogue = build_catalogue(inventory_path, observed)
    if verbose:
        print(f"catalogo de salas: {catalogue.n_rooms} "
              f"(capacidade mediana {int(np.median(catalogue.capacity))})")

    # conflict graph restricted to the kept turmas, reindexed
    n = instance.n_turmas
    rows, cols, weights = [], [], []
    for (r, c, w), scale in ((model.curriculum, W_CURRICULUM), (model.teacher, W_TEACHER)):
        rows.append(r); cols.append(c); weights.append(w * scale)
    r = np.concatenate(rows); c = np.concatenate(cols); w = np.concatenate(weights)
    graph = sparse.csr_matrix(
        (np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
        shape=(n, n),
    )
    graph.sum_duplicates()
    sub = graph[keep_array][:, keep_array].tocsr()

    neighbours, neighbour_weights = [], []
    for i in range(len(keep)):
        start, end = sub.indptr[i], sub.indptr[i + 1]
        neighbours.append(sub.indices[start:end])
        neighbour_weights.append(sub.data[start:end])

    return RoomProblem(
        turma_ids=[instance.turma_ids[i] for i in keep],
        labels=[instance.component_names[i] for i in keep],
        students=instance.turma_demand[keep_array],
        candidates=[instance.candidates[i] for i in keep],
        pattern_of_turma=np.asarray(instance.pattern_of_turma, dtype=np.int64)[keep_array],
        real_room=np.asarray(
            [catalogue.index[resolved[instance.turma_ids[i]]] for i in keep], dtype=np.int64
        ),
        masks=model.masks,
        patterns=instance.patterns,
        catalogue=catalogue,
        neighbours=neighbours,
        weights=neighbour_weights,
        n_slots=instance.n_slots,
    )


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def occupancy(problem: RoomProblem, patterns: np.ndarray, rooms: np.ndarray) -> np.ndarray:
    """``(n_rooms, n_slots)`` count of turmas in each room at each slot."""
    occ = np.zeros((problem.catalogue.n_rooms, problem.n_slots), dtype=np.int64)
    for turma in range(problem.n_turmas):
        for slot in problem.patterns[patterns[turma]]:
            occ[rooms[turma], slot] += 1
    return occ


def report(problem: RoomProblem, patterns: np.ndarray, rooms: np.ndarray) -> dict:
    """Unweighted diagnostics of a room-aware solution."""
    masks = problem.masks
    graph_pairs = graph_slots = 0
    seen = set()
    for i in range(problem.n_turmas):
        for j, weight in zip(problem.neighbours[i], problem.weights[i]):
            if (j, i) in seen:
                continue
            seen.add((i, j))
            overlap = int(np.bitwise_count(masks[patterns[i]] & masks[patterns[j]]).sum())
            if overlap:
                graph_pairs += 1
                graph_slots += overlap

    occ = occupancy(problem, patterns, rooms)
    room_clash_slots = int(np.maximum(0, occ - 1).sum())
    room_clash_cells = int((occ > 1).sum())

    capacity = problem.catalogue.capacity[rooms]
    over = np.maximum(0, problem.students - capacity)

    used = np.unique(rooms).size
    return {
        "pares_em_conflito": graph_pairs,
        "slots_em_conflito": graph_slots,
        "salas_sobrepostas_slots": room_clash_slots,
        "celulas_sala_slot_sobrepostas": room_clash_cells,
        "turmas_acima_da_capacidade": int((over > 0).sum()),
        "alunos_acima_da_capacidade": int(over.sum()),
        "salas_utilizadas": int(used),
        "ocupacao_media_pct": round(
            float(100 * np.mean(problem.students / np.maximum(1, capacity))), 1
        ),
    }


# ---------------------------------------------------------------------------
# optimisation
# ---------------------------------------------------------------------------
def optimise(problem: RoomProblem, max_passes: int = 30, seed: int = 42,
             verbose: bool = True):
    """Best-improvement local search over (pattern, room) jointly.

    For a fixed pattern the room cost of every room is one vectorised slice of
    the occupancy table, so the whole (pattern x room) neighbourhood of a turma
    costs a handful of numpy operations instead of a double Python loop.
    """
    rng = np.random.default_rng(seed)
    patterns = problem.pattern_of_turma.copy()
    rooms = problem.real_room.copy()
    masks = problem.masks
    capacity = problem.catalogue.capacity
    occ = occupancy(problem, patterns, rooms)

    def graph_cost(turma: int, pattern: int) -> float:
        neighbours = problem.neighbours[turma]
        if neighbours.size == 0:
            return 0.0
        overlap = np.bitwise_count(masks[pattern] & masks[patterns[neighbours]]).sum(axis=1)
        return float((overlap * problem.weights[turma]).sum())

    penalty = np.zeros(problem.catalogue.n_rooms)

    started = time.time()
    history, moves = [], 0
    for step in range(1, max_passes + 1):
        order = rng.permutation(problem.n_turmas)
        gain = 0.0
        for turma in order:
            slots_now = problem.patterns[patterns[turma]]
            # lift the turma out so it never collides with itself
            occ[rooms[turma], slots_now] -= 1

            students = problem.students[turma]
            np.multiply(np.maximum(0, students - capacity), W_CAPACITY, out=penalty)

            best = (float("inf"), patterns[turma], rooms[turma])
            for pattern in problem.candidates[turma]:
                slots = problem.patterns[pattern]
                room_cost = W_ROOM * occ[:, slots].sum(axis=1) + penalty
                room = int(np.argmin(room_cost))
                total = graph_cost(turma, pattern) + float(room_cost[room])
                if total < best[0]:
                    best = (total, pattern, room)

            _, pattern, room = best
            if pattern != patterns[turma] or room != rooms[turma]:
                moves += 1
            slots_before = problem.patterns[patterns[turma]]
            room_before, pattern_before = rooms[turma], patterns[turma]
            current = graph_cost(turma, pattern_before) + \
                W_ROOM * float(occ[room_before, slots_before].sum()) + \
                float(max(0, students - capacity[room_before]) * W_CAPACITY)
            gain += max(0.0, current - best[0])

            patterns[turma], rooms[turma] = pattern, room
            occ[room, problem.patterns[pattern]] += 1

        history.append({"passe": step, "ganho": gain})
        if verbose:
            print(f"  passe {step:2d} | ganho {gain:10.1f} | movimentos {moves}", flush=True)
        if gain <= 1e-9:
            break

    return patterns, rooms, {
        "passes": step, "movimentos": moves,
        "segundos": round(time.time() - started, 1), "historico": history,
    }
