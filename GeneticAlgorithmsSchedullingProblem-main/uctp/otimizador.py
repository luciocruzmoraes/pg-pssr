"""Local-search optimiser for the room-free UFRN timetabling instance.

Exploratory tool, not a protocol experiment: the PG-PSSR cells run on ITC2019.
This exists so the real UFRN timetable can be compared against an optimised one
on the same conflict model.

Hard and soft
-------------
Clashes (curriculum, teacher) are the hard part and are always on.  Registered
teacher preferences are the soft part: they come from a CSV the user maintains
(:mod:`uctp.preferencias`), every weight is overridable per row and globally, and
the result reports how much of the final cost is clash and how much is
preference.  No preference ever removes a pattern from a turma's candidate list,
so a timetable that violates preferences stays reachable - which is what lets the
search cross it on the way to something better.

    python -m uctp.otimizador --dados <dir dos CSVs brutos> \\
        --preferencias data_ufrn/preferencias_docentes.csv \\
        --peso-indisponivel 8 --peso-max-dias 3

Method: iterated best-improvement local search over weekly patterns.  Each
turma may move to any pattern with the same number of aulas and the same shift
(the catalogue of patterns actually practised at UFRN), so every solution stays
institutionally plausible - no turma is moved from evening to morning, and none
gains or loses a lesson.

Cost of one turma is evaluated incrementally against its neighbours only, which
is what makes 4.276 turmas tractable: patterns are 102-bit masks, overlap is a
bitwise AND plus a population count, and numpy applies both across all of a
turma's candidates at once.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from . import sigaa_horario as sh
from .evaluate import ConflictModel, pattern_masks
from .preferencias import PreferenceModel, Pesos

#: Curriculum clashes break a student's ideal path; teacher clashes are
#: physically impossible. Both are hard, the teacher one strictly worse.
#: Kept as module constants for the callers that import them; the authoritative
#: definition is :class:`uctp.preferencias.Pesos`, which also carries the soft
#: weights, so one object describes a whole run.
W_CURRICULUM = Pesos().curriculo
W_TEACHER = Pesos().docente


@dataclass
class Neighbourhood:
    """Per-turma adjacency, the weight of each conflict edge, and the soft terms.

    The cost of putting turma *t* on pattern *p* has three parts:

    ``edge``       clashes with t's neighbours - depends on the other turmas;
    ``unary``      registered teacher preferences about slots - depends on *p*
                   alone, so it is a precomputed lookup;
    ``aggregate``  ``max_dias`` / ``sem_janela`` of t's teachers - depends on
                   the rest of that teacher's week, recomputed on demand and
                   only for teachers who registered such a rule.

    Each is available on its own, because the search needs the sum while the
    report needs to say how much of the final cost is preference and how much is
    clash.
    """

    indices: list
    weights: list
    masks: np.ndarray
    candidates: list
    preferences: PreferenceModel
    #: per turma, aligned with ``candidates``: the price of each candidate that
    #: sits in a different shift than the pattern the turma really used
    troca: list = field(default_factory=list)

    @classmethod
    def build(cls, instance, model: ConflictModel, preferences=None,
              pesos: Pesos | None = None) -> "Neighbourhood":
        n = instance.n_turmas
        pesos = pesos or Pesos()
        preferences = preferences or PreferenceModel.empty(instance)
        rows, cols, weights = [], [], []

        for (r, c, w), scale in (
            (model.curriculum, pesos.curriculo),
            (model.teacher, pesos.docente),
        ):
            rows.append(r)
            cols.append(c)
            weights.append(w * scale)

        r = np.concatenate(rows)
        c = np.concatenate(cols)
        w = np.concatenate(weights)
        # Symmetric adjacency so a move sees every edge it touches.
        graph = sparse.csr_matrix(
            (np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
            shape=(n, n),
        )
        graph.sum_duplicates()

        indices, weight_list = [], []
        for turma in range(n):
            start, end = graph.indptr[turma], graph.indptr[turma + 1]
            indices.append(graph.indices[start:end])
            weight_list.append(graph.data[start:end])

        # Shift change is priced, not forbidden.  With candidatos="mesmo-turno"
        # every candidate shares the original shift and this is all zeros; with
        # "mesma-carga" it is the toll a turma pays to cross shifts, which is
        # what lets a teacher preference with nowhere else to go be worked
        # around instead of merely reported as impossible.
        troca = []
        for turma in range(n):
            original = frozenset(
                sh.slot_parts(slot)[1]
                for slot in instance.patterns[instance.pattern_of_turma[turma]]
            )
            options = instance.candidates[turma]
            custos = np.zeros(len(options))
            if pesos.troca_turno:
                for k, pattern in enumerate(options):
                    shifts = frozenset(
                        sh.slot_parts(slot)[1] for slot in instance.patterns[pattern]
                    )
                    if shifts != original:
                        custos[k] = pesos.troca_turno
            troca.append(custos)

        return cls(
            indices=indices,
            weights=weight_list,
            masks=model.masks,
            candidates=instance.candidates,
            preferences=preferences,
            troca=troca,
        )

    # -- the three parts, separately ------------------------------------
    def edge_cost_of(self, turma: int, pattern: int, assignment: np.ndarray) -> float:
        neighbours = self.indices[turma]
        if neighbours.size == 0:
            return 0.0
        overlap = np.bitwise_count(
            self.masks[pattern] & self.masks[assignment[neighbours]]
        ).sum(axis=1)
        return float((overlap * self.weights[turma]).sum())

    def edge_costs_for_candidates(self, turma: int, assignment: np.ndarray) -> np.ndarray:
        """Clash cost of every candidate pattern of ``turma``, vectorised."""
        options = self.candidates[turma]
        neighbours = self.indices[turma]
        if neighbours.size == 0:
            return np.zeros(len(options))
        neighbour_masks = self.masks[assignment[neighbours]]
        candidate_masks = self.masks[options]
        # (candidates, neighbours, words) -> overlap slots per pair
        overlap = np.bitwise_count(
            candidate_masks[:, None, :] & neighbour_masks[None, :, :]
        ).sum(axis=2)
        return overlap @ self.weights[turma]

    def aggregate_costs_for_candidates(self, turma: int,
                                       assignment: np.ndarray) -> np.ndarray:
        """``max_dias``/``sem_janela`` cost of each candidate, for this turma.

        Empty for every turma none of whose teachers registered an aggregate
        rule, which is the normal case and costs one dict lookup.
        """
        options = self.candidates[turma]
        teachers = self.preferences.teachers_agregados_of(turma)
        if not teachers:
            return np.zeros(len(options))
        costs = np.zeros(len(options))
        for k, pattern in enumerate(options):
            costs[k] = sum(
                self.preferences.aggregate_cost(t, assignment, (turma, pattern))
                for t in teachers
            )
        return costs

    # -- what the search compares ---------------------------------------
    def cost_of(self, turma: int, pattern: int, assignment: np.ndarray) -> float:
        """Full cost attributable to turma ``turma`` sitting on ``pattern``."""
        total = self.edge_cost_of(turma, pattern, assignment)
        options = self.candidates[turma]
        position = options.index(pattern) if pattern in options else None
        if position is not None:
            total += float(self.preferences.unary[turma][position])
            total += float(self.troca[turma][position])
        for teacher in self.preferences.teachers_agregados_of(turma):
            total += self.preferences.aggregate_cost(
                teacher, assignment, (turma, pattern)
            )
        return total

    def costs_for_candidates(self, turma: int, assignment: np.ndarray) -> np.ndarray:
        return (
            self.edge_costs_for_candidates(turma, assignment)
            + self.preferences.unary[turma]
            + self.troca[turma]
            + self.aggregate_costs_for_candidates(turma, assignment)
        )


@dataclass
class OptimisationResult:
    assignment: np.ndarray
    initial_cost: float
    final_cost: float
    passes: int
    moves: int
    elapsed: float
    history: list = field(default_factory=list)
    #: cost split into clash / preference, before and after
    initial_parts: dict = field(default_factory=dict)
    final_parts: dict = field(default_factory=dict)


def cost_parts(neighbourhood: Neighbourhood, assignment: np.ndarray) -> dict:
    """The objective, split by what it is made of.

    Edges are halved because summing ``edge_cost_of`` over all turmas counts
    every edge twice; the unary and aggregate terms belong to one turma and one
    teacher respectively, so they are counted once and must not be halved.
    """
    edges = sum(
        neighbourhood.edge_cost_of(t, assignment[t], assignment)
        for t in range(len(neighbourhood.indices))
    ) / 2.0
    unary = neighbourhood.preferences.unary_total(assignment)
    aggregate = neighbourhood.preferences.aggregate_total(assignment)
    troca = 0.0
    for turma, pattern in enumerate(assignment):
        options = neighbourhood.candidates[turma]
        if pattern in options:
            troca += float(neighbourhood.troca[turma][options.index(pattern)])
    return {
        "choques": float(edges),
        "troca_de_turno": float(troca),
        "preferencias_slot": float(unary),
        "preferencias_agregadas": float(aggregate),
        "total": float(edges + troca + unary + aggregate),
    }


def total_cost(neighbourhood: Neighbourhood, assignment: np.ndarray) -> float:
    """The full objective: clashes plus registered preferences."""
    return cost_parts(neighbourhood, assignment)["total"]


def optimise(instance, model: ConflictModel, start=None, max_passes: int = 30,
             seed: int = 42, verbose: bool = True, preferences=None,
             pesos: Pesos | None = None, on_pass=None) -> OptimisationResult:
    """Best-improvement local search from ``start`` (default: the real timetable).

    ``preferences`` is a :class:`~uctp.preferencias.PreferenceModel`; without one
    the objective is clashes only, exactly as before.  ``pesos`` carries every
    weight of the run, hard and soft, so what was optimised can be reported from
    a single object.

    ``on_pass(passe, max_passes, custo, ganho)`` is called after each pass.  It
    exists so a caller that is not a terminal - a web request waiting on a job,
    say - can report progress without scraping stdout.
    """
    rng = np.random.default_rng(seed)
    neighbourhood = Neighbourhood.build(instance, model, preferences, pesos)
    assignment = (
        np.array(instance.pattern_of_turma, dtype=np.int64)
        if start is None else np.array(start, dtype=np.int64)
    )

    started = time.time()
    initial_parts = cost_parts(neighbourhood, assignment)
    initial = initial_parts["total"]
    current = initial
    history, moves = [], 0

    order = np.arange(instance.n_turmas)
    for step in range(1, max_passes + 1):
        rng.shuffle(order)
        improved = 0.0
        for turma in order:
            options = neighbourhood.candidates[turma]
            if len(options) < 2:
                continue
            costs = neighbourhood.costs_for_candidates(turma, assignment)
            best = int(np.argmin(costs))
            current_cost = neighbourhood.cost_of(turma, assignment[turma], assignment)
            if costs[best] < current_cost - 1e-9:
                improved += current_cost - costs[best]
                assignment[turma] = options[best]
                moves += 1

        current -= improved
        history.append({"passe": step, "custo": current, "ganho": improved})
        if verbose:
            print(f"  passe {step:2d} | custo {current:12.1f} | ganho {improved:10.1f}",
                  flush=True)
        if on_pass is not None:
            on_pass(step, max_passes, float(current), float(improved))
        if improved <= 1e-9:
            break

    final_parts = cost_parts(neighbourhood, assignment)
    return OptimisationResult(
        assignment=assignment,
        initial_cost=initial,
        final_cost=final_parts["total"],
        passes=step,
        moves=moves,
        elapsed=time.time() - started,
        history=history,
        initial_parts=initial_parts,
        final_parts=final_parts,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _pesos_from_args(args) -> Pesos:
    """Build the weight object, letting any flag override its default."""
    base = Pesos()
    return Pesos(
        curriculo=args.peso_curriculo if args.peso_curriculo is not None else base.curriculo,
        docente=args.peso_docente if args.peso_docente is not None else base.docente,
        indisponivel=(args.peso_indisponivel if args.peso_indisponivel is not None
                      else base.indisponivel),
        evita=args.peso_evita if args.peso_evita is not None else base.evita,
        prefere=args.peso_prefere if args.peso_prefere is not None else base.prefere,
        max_dias=args.peso_max_dias if args.peso_max_dias is not None else base.max_dias,
        sem_janela=(args.peso_sem_janela if args.peso_sem_janela is not None
                    else base.sem_janela),
    )


def main(argv=None) -> int:
    import argparse
    from pathlib import Path

    from .ingest import build_instance
    from .preferencias import load_registry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", required=True,
                        help="diretorio com turmas-<sem>.csv e matricula-componente-<sem>.csv")
    parser.add_argument("--semestre", default="2019.2")
    parser.add_argument("--campus", default="Campus Central")
    parser.add_argument("--preferencias", metavar="CSV",
                        help="cadastro de preferencias dos docentes")
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None,
                        help="prefixo para gravar a atribuicao e o relatorio")
    for nome in ("curriculo", "docente", "indisponivel", "evita", "prefere",
                 "max-dias", "sem-janela"):
        parser.add_argument(f"--peso-{nome}", type=float, default=None,
                            help=f"sobrepoe o peso de {nome.replace('-', '_')}")
    args = parser.parse_args(argv)

    pesos = _pesos_from_args(args)
    instance = build_instance(args.dados, semester=args.semestre, campus=args.campus)
    instance.describe()
    model = ConflictModel.from_instance(instance)

    preferences, preferencias = None, []
    if args.preferencias:
        preferencias, problemas = load_registry(args.preferencias)
        if problemas:
            print(f"\n{len(problemas)} linhas invalidas no cadastro:")
            for linha, motivo in problemas:
                print(f"  linha {linha}: {motivo}")
            print("corrija-as ou remova-as; as demais seguem aplicadas")
        preferences = PreferenceModel.build(instance, preferencias, pesos)
        preferences.describe()

    print(f"\npesos do run: {pesos}")
    result = optimise(instance, model, max_passes=args.passes, seed=args.seed,
                      preferences=preferences, pesos=pesos)

    print(f"\ncusto  inicial {result.initial_parts}")
    print(f"       final   {result.final_parts}")
    print(f"movimentos {result.moves} em {result.passes} passes "
          f"({result.elapsed:.1f}s)")

    if preferences is not None and preferences.ativo:
        antes = preferences.breakdown(np.array(instance.pattern_of_turma))
        depois = preferences.breakdown(result.assignment)
        print(f"\npreferencias atendidas: {int(antes['atendida'].sum())}/{len(antes)} "
              f"no horario real  ->  {int(depois['atendida'].sum())}/{len(depois)} "
              f"no otimizado")
        print(depois.to_string(index=False))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out.with_suffix(".npy"), result.assignment)
        if preferences is not None and preferences.ativo:
            preferences.breakdown(result.assignment).to_csv(
                out.with_name(out.name + "_preferencias.csv"),
                index=False, encoding="utf-8-sig",
            )
        print(f"\ngravado em {out.with_suffix('.npy')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
