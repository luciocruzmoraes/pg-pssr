"""Registered teacher preferences, as controllable soft constraints.

Why this is a separate model
----------------------------
The hard constraints of this instance are **edge** terms: two turmas clash when
they overlap in time and share a teacher or a curriculum semester.  A teacher
preference is not an edge - it is a statement about *where in the week* a
teacher's own turmas may sit.  Most preferences therefore cost something that
depends on **one turma's pattern alone**, which makes them *unary* terms: the
cost of every candidate pattern of every turma can be precomputed once, and the
local search pays nothing to honour them.

Two preferences are genuinely aggregate, because they talk about the teacher's
week as a whole rather than about any single turma:

``max_dias``
    how many distinct days the teacher is willing to come to campus;
``sem_janela``
    idle slots between the teacher's first and last class on the same day.

Those are recomputed for the affected teacher when a turma moves.  Only teachers
who actually registered such a rule are ever touched, so the cost is bounded by
the size of the registry, not by the size of the instance.

Hard or soft
------------
Everything here is **soft**: a preference adds cost, it never removes a pattern
from a turma's candidate list.  That is deliberate - an infeasible-by-preference
timetable must still be reachable, or the search cannot cross it to find
something better.  ``indisponivel`` simply carries a large default weight.  Set
it higher to make a preference behave as good as hard, or to zero to switch it
off without editing the registry.

The registry file
-----------------
One preference per row, ``sep=";"``, header required::

    siape;tipo;valor;peso
    1234567;indisponivel;Segunda;
    1234567;prefere;N;
    7654321;evita;Sexta T;2
    7654321;max_dias;3;
    9999999;sem_janela;;

``peso`` is optional: empty means the default for that ``tipo`` (see
:class:`Pesos`).  ``valor`` accepts, for the slot-based kinds:

=====================  ==================================================
``Segunda``            the whole weekday
``N``                  one shift, every day
``Segunda N``          one shift on one day
``Segunda N1``         one exact slot
``35N12``              a SIGAA block (same syntax as ``descricao_horario``)
=====================  ==================================================

What not to register
--------------------
A turma's candidate patterns all carry the **same load and the same shift** as
the one it really used, because a night course cannot move to the morning.  So a
whole-shift rule - ``prefere N`` for someone teaching in the morning, or
``indisponivel M`` for someone whose turmas are all morning - can never be
honoured: it adds a constant to the objective and changes no decision.
Measured on UFRN 2019.2 with a synthetic registry, 167 of 200 ``prefere <turno>``
rules were irreducible in exactly this way.

``build`` therefore computes each rule's **floor**: what it still costs at every
turma's best candidate.  ``describe()`` prints the rules whose floor is above
zero and ``breakdown()`` marks them ``irredutivel``, so an impossible rule reads
as a registry problem instead of an optimiser failure.  Prefer rules about days
and about specific slots - ``indisponivel Segunda``, ``evita Sexta T``,
``max_dias``, ``sem_janela`` - which the catalogue can actually act on.

    python -m uctp.preferencias --validar data_ufrn/preferencias_docentes.csv
    python -m uctp.preferencias --modelo data_ufrn/preferencias_docentes.csv
"""

from __future__ import annotations

import argparse
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import sigaa_horario as sh

#: The kinds of preference the registry accepts.
SLOT_KINDS = ("indisponivel", "evita", "prefere")
AGGREGATE_KINDS = ("max_dias", "sem_janela")
KINDS = SLOT_KINDS + AGGREGATE_KINDS


@dataclass(frozen=True)
class Pesos:
    """Every weight of the objective, in one declared place.

    ``curriculo`` and ``docente`` are the existing hard-constraint weights,
    repeated here so a run is described by a single object.  The preference
    weights are per unit of violation: one occupied slot inside an unavailable
    window, one day above ``max_dias``, one idle slot of a janela.
    """

    curriculo: float = 1.0
    docente: float = 5.0
    #: Price of moving a turma to a pattern in a different shift.  Only
    #: reachable with ``candidatos="mesma-carga"``; it is what turns "a night
    #: course may never become a morning course" from a prohibition into a
    #: cost, so a preference that has nowhere else to go can still be worked
    #: around - at a price the run declares.
    troca_turno: float = 3.0
    indisponivel: float = 4.0
    evita: float = 1.0
    prefere: float = 1.0
    max_dias: float = 2.0
    sem_janela: float = 0.5

    def of(self, tipo: str) -> float:
        return float(getattr(self, tipo))


@dataclass(frozen=True)
class Preferencia:
    """One registered row, already resolved against the weekly grid.

    ``peso`` is ``None`` when the row left the column empty.  It stays ``None``
    all the way to :meth:`PreferenceModel.build`, which is the only place that
    applies the default from :class:`Pesos` - otherwise a weight typed in the
    registry and a weight left to the default would be indistinguishable, and
    changing ``Pesos`` on a run would change nothing at all.
    """

    siape: str
    tipo: str
    valor: str
    peso: float | None = None
    #: slots the rule talks about (empty for the aggregate kinds)
    slots: frozenset = frozenset()
    #: numeric argument of an aggregate rule (``max_dias``)
    limite: int | None = None
    linha: int = 0

    def peso_com(self, pesos: "Pesos") -> float:
        """The weight this row uses: its own if typed, else the default."""
        return float(self.peso) if self.peso is not None else pesos.of(self.tipo)


# ---------------------------------------------------------------------------
# parsing the ``valor`` column
# ---------------------------------------------------------------------------
def _fold(text: str) -> str:
    """Lowercase without accents, so ``Terça`` and ``terca`` are one thing."""
    stripped = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in stripped if not unicodedata.combining(c)).strip().lower()


#: folded weekday name -> SIGAA digit
_DAY_BY_NAME = {_fold(name): digit for digit, name in sh.WEEKDAYS.items()}
#: folded shift name and letter -> letter
_SHIFT_BY_NAME = {_fold(name): letter for letter, name in sh.SHIFTS.items()}
_SHIFT_BY_NAME.update({letter.lower(): letter for letter in sh.SHIFTS})


def _slots_of_day(day_digit: int) -> set:
    base = sh.DAY_INDEX[day_digit] * sh.SLOTS_PER_DAY
    return set(range(base, base + sh.SLOTS_PER_DAY))


def _slots_of_shift(shift: str, days=None) -> set:
    days = sorted(sh.WEEKDAYS) if days is None else days
    return {
        sh.slot_index(day, shift, period)
        for day in days
        for period in range(1, sh.PERIODS_PER_SHIFT[shift] + 1)
    }


def parse_alvo(valor: str) -> frozenset:
    """Resolve a ``valor`` cell into the set of weekly slots it names.

    Raises ``ValueError`` with the offending text, so a typo in the registry is
    reported instead of silently resolving to "no slots at all", which would
    look exactly like a preference that is being honoured.
    """
    text = str(valor).strip()
    if not text:
        raise ValueError("valor vazio")

    # a SIGAA block first: it is the only form with no spaces and digits+letter
    parsed = sh.parse(text)
    if parsed is not None:
        return frozenset(parsed.slots)

    parts = text.split()
    folded = [_fold(p) for p in parts]

    # "Segunda" / "N" / "Noite"
    if len(parts) == 1:
        if folded[0] in _DAY_BY_NAME:
            return frozenset(_slots_of_day(_DAY_BY_NAME[folded[0]]))
        if folded[0] in _SHIFT_BY_NAME:
            return frozenset(_slots_of_shift(_SHIFT_BY_NAME[folded[0]]))
        raise ValueError(f"nao e dia, turno nem bloco SIGAA: {text!r}")

    # "Segunda N" / "Segunda N1" / "Segunda Noite"
    if len(parts) == 2 and folded[0] in _DAY_BY_NAME:
        day = _DAY_BY_NAME[folded[0]]
        tail = parts[1]
        letter = _fold(tail[:1])
        if _fold(tail) in _SHIFT_BY_NAME:
            return frozenset(_slots_of_shift(_SHIFT_BY_NAME[_fold(tail)], [day]))
        if letter in _SHIFT_BY_NAME and tail[1:].isdigit():
            shift = _SHIFT_BY_NAME[letter]
            period = int(tail[1:])
            if not 1 <= period <= sh.PERIODS_PER_SHIFT[shift]:
                raise ValueError(
                    f"turno {shift} tem {sh.PERIODS_PER_SHIFT[shift]} aulas, "
                    f"pedido {tail!r}"
                )
            return frozenset({sh.slot_index(day, shift, period)})
        raise ValueError(f"nao entendi o turno/aula em {text!r}")

    raise ValueError(f"formato nao reconhecido: {text!r}")


# ---------------------------------------------------------------------------
# the registry file
# ---------------------------------------------------------------------------
COLUMNS = ("siape", "tipo", "valor", "peso")

TEMPLATE = """siape;tipo;valor;peso
# tipo: indisponivel | evita | prefere | max_dias | sem_janela
# valor: "Segunda" | "N" | "Segunda N" | "Segunda N1" | "35N12"
#        (max_dias usa um numero; sem_janela nao usa valor)
# peso: vazio = padrao do tipo
1234567;indisponivel;Segunda;
1234567;prefere;N;
7654321;evita;Sexta T;2
7654321;max_dias;3;
"""


def write_template(path) -> Path:
    """Write a commented example registry, without overwriting a real one."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} ja existe; apague ou escolha outro caminho")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE, encoding="utf-8")
    return path


def load_registry(path):
    """Read and validate the registry; returns ``(preferencias, problemas)``.

    A bad row never aborts the load: it is collected into ``problemas`` with its
    line number and the reason, so a 200-row registry reports every mistake in
    one pass instead of one per run.  Weights are **not** resolved here - see
    :meth:`Preferencia.peso_com`.
    """
    frame = pd.read_csv(
        path, sep=";", dtype=str, encoding="utf-8",
        comment="#", skip_blank_lines=True, keep_default_na=False,
    )
    frame.columns = [c.strip().lower() for c in frame.columns]
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: faltam as colunas {missing}")

    preferencias, problemas = [], []
    for position, row in frame.iterrows():
        linha = int(position) + 2  # header is line 1
        siape = str(row["siape"]).strip()
        tipo = _fold(row["tipo"])
        valor = str(row["valor"]).strip()
        bruto = str(row["peso"]).strip()

        if not siape:
            problemas.append((linha, "siape vazio"))
            continue
        if tipo not in KINDS:
            problemas.append((linha, f"tipo desconhecido {row['tipo']!r}; "
                                     f"use um de {', '.join(KINDS)}"))
            continue
        try:
            peso = float(bruto.replace(",", ".")) if bruto else None
        except ValueError:
            problemas.append((linha, f"peso nao numerico {bruto!r}"))
            continue

        slots, limite = frozenset(), None
        if tipo in SLOT_KINDS:
            try:
                slots = parse_alvo(valor)
            except ValueError as error:
                problemas.append((linha, str(error)))
                continue
        elif tipo == "max_dias":
            if not valor.isdigit() or int(valor) < 1:
                problemas.append((linha, f"max_dias precisa de um inteiro >= 1, "
                                         f"veio {valor!r}"))
                continue
            limite = int(valor)

        preferencias.append(
            Preferencia(siape=siape, tipo=tipo, valor=valor, peso=peso,
                        slots=slots, limite=limite, linha=linha)
        )
    return preferencias, problemas


# ---------------------------------------------------------------------------
# preferencias reveladas pelo horario praticado
# ---------------------------------------------------------------------------
#: Minimo de turmas para que a agenda de um docente conte como evidencia.
MIN_TURMAS_EVIDENCIA = 2
#: Minimo de turmas para que um dia vazio conte como indisponibilidade.
MIN_TURMAS_DIA_VAZIO = 4


def derivar_do_horario(instance, min_turmas: int = MIN_TURMAS_EVIDENCIA,
                       min_turmas_dia: int = MIN_TURMAS_DIA_VAZIO):
    """Cadastro derivado do horario efetivamente praticado.

    Nada aqui e inventado.  Cada regra descreve o que o docente de facto fez no
    semestre, que e a unica evidencia de preferencia que os dados abertos
    carregam - a UFRN nao publica declaracao de disponibilidade.  Tres regras,
    cada uma com o seu limiar de evidencia declarado:

    ``max_dias``
        o numero de dias distintos que o docente realmente ocupou.  Exigido
        ``min_turmas`` turmas, senao um docente de uma turma so "prefere" um dia.
    ``sem_janela``
        so para quem teve semana **sem nenhuma janela**: revelou compactacao.
    ``indisponivel <dia>``
        um dia sem nenhuma aula, e apenas para quem tem ``min_turmas_dia``
        turmas ou mais - com poucas turmas o dia vazio e acaso, nao escolha.

    **Endogeneidade, e e grave:** estas regras vem do horario praticado, o mesmo
    horario que o otimizador esta tentando melhorar.  Otimizar para satisfaze-las
    e, em parte, pedir para o resultado parecer com o ponto de partida - o mesmo
    defeito que torna o grafo de co-matricula impropio como objetivo.  Servem
    como cadastro inicial plausivel e como baseline ("o quanto o horario atual
    ja respeita o que os docentes praticam"), nunca como prova de que o
    otimizador atende preferencias reais.  Preferencia declarada pelo docente,
    quando existir, substitui isto.

    Devolve ``(preferencias, notas)``.
    """
    por_docente: dict = {}
    for turma, teachers in enumerate(instance.turma_teachers):
        for teacher in teachers:
            por_docente.setdefault(teacher, []).append(turma)

    preferencias, notas = [], []
    linha = 0
    contagem = {"max_dias": 0, "sem_janela": 0, "indisponivel": 0}
    poucos = 0

    for teacher, turmas in sorted(por_docente.items()):
        if len(turmas) < min_turmas:
            poucos += 1
            continue
        siape = str(instance.teacher_ids[teacher])
        slots = set()
        for turma in turmas:
            slots.update(instance.patterns[instance.pattern_of_turma[turma]])
        if not slots:
            continue

        por_dia: dict = {}
        for slot in slots:
            dia, resto = divmod(slot, sh.SLOTS_PER_DAY)
            por_dia.setdefault(dia, []).append(resto)

        linha += 1
        contagem["max_dias"] += 1
        preferencias.append(Preferencia(
            siape=siape, tipo="max_dias", valor=str(len(por_dia)),
            limite=len(por_dia), linha=linha,
        ))

        janelas = sum((max(v) - min(v) + 1) - len(v) for v in por_dia.values())
        if janelas == 0:
            linha += 1
            contagem["sem_janela"] += 1
            preferencias.append(Preferencia(
                siape=siape, tipo="sem_janela", valor="", linha=linha,
            ))

        if len(turmas) >= min_turmas_dia:
            for digito in sorted(sh.WEEKDAYS):
                if sh.DAY_INDEX[digito] in por_dia:
                    continue
                linha += 1
                contagem["indisponivel"] += 1
                preferencias.append(Preferencia(
                    siape=siape, tipo="indisponivel",
                    valor=sh.WEEKDAYS[digito],
                    slots=frozenset(_slots_of_day(digito)),
                    linha=linha,
                ))

    notas.append(
        f"{len(por_docente)} docentes com turma; {poucos} com menos de "
        f"{min_turmas} turmas ficaram fora por falta de evidencia"
    )
    notas.append(
        "regras derivadas: " + ", ".join(f"{k} {v}" for k, v in contagem.items())
    )
    notas.append(
        "TODAS derivadas do horario praticado em "
        f"{instance.semester} - nenhuma declarada pelo docente"
    )
    return preferencias, notas


def escrever_cadastro(preferencias, path, cabecalho=()) -> Path:
    """Grava um cadastro no formato do arquivo de preferencias."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("siape;tipo;valor;peso\n")
        for texto in cabecalho:
            fh.write(f"# {texto}\n")
        for pref in preferencias:
            peso = "" if pref.peso is None else f"{pref.peso:g}"
            fh.write(f"{pref.siape};{pref.tipo};{pref.valor};{peso}\n")
    return path


# ---------------------------------------------------------------------------
# the model the optimiser consumes
# ---------------------------------------------------------------------------
@dataclass
class PreferenceModel:
    """Preferences compiled against one instance.

    ``unary[t]`` is aligned with ``instance.candidates[t]``: entry *k* is the
    preference cost of putting turma *t* on its *k*-th candidate pattern.
    """

    unary: list
    #: teacher index -> (limite de dias, peso); only registered teachers
    max_dias: dict = field(default_factory=dict)
    #: teacher index -> peso; only registered teachers
    sem_janela: dict = field(default_factory=dict)
    #: teacher index -> turmas taught, for the aggregate rules
    turmas_of_teacher: dict = field(default_factory=dict)
    masks: np.ndarray | None = None
    patterns: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    #: audit trail
    aplicadas: int = 0
    siapes_desconhecidos: list = field(default_factory=list)
    por_tipo: dict = field(default_factory=dict)
    #: turma -> teachers with an aggregate rule, filled by ``index_aggregates``
    agregados_por_turma: dict = field(default_factory=dict)
    #: ``(preferencia, peso resolvido, indice do docente)`` of every applied row
    resolvidas: list = field(default_factory=list)
    #: registry line -> cost the rule still carries at each turma's best
    #: candidate, summed.  A floor above zero means the pattern catalogue
    #: cannot honour the rule however well the search does.
    pisos: dict = field(default_factory=dict)

    # -- construction ---------------------------------------------------
    @classmethod
    def build(cls, instance, preferencias, pesos: Pesos | None = None
              ) -> "PreferenceModel":
        pesos = pesos or Pesos()
        n_turmas = instance.n_turmas
        by_siape = {str(s): i for i, s in enumerate(instance.teacher_ids)}

        turmas_of_teacher: dict = {}
        for turma, teachers in enumerate(instance.turma_teachers):
            for teacher in teachers:
                turmas_of_teacher.setdefault(teacher, []).append(turma)

        # slot sets of every pattern, for the unary pass
        pattern_slots = [frozenset(p) for p in instance.patterns]
        unary = [np.zeros(len(instance.candidates[t])) for t in range(n_turmas)]

        max_dias: dict = {}
        sem_janela: dict = {}
        desconhecidos, por_tipo, aplicadas, resolvidas = [], {}, 0, []
        pisos: dict = {}

        for pref in preferencias:
            teacher = by_siape.get(pref.siape)
            if teacher is None:
                desconhecidos.append(pref.siape)
                continue
            peso = pref.peso_com(pesos)
            por_tipo[pref.tipo] = por_tipo.get(pref.tipo, 0) + 1
            aplicadas += 1
            resolvidas.append((pref, peso, teacher))

            if pref.tipo == "max_dias":
                # keep the strictest registered limit, and its weight
                current = max_dias.get(teacher)
                if current is None or pref.limite < current[0]:
                    max_dias[teacher] = (int(pref.limite), peso)
                continue
            if pref.tipo == "sem_janela":
                sem_janela[teacher] = max(sem_janela.get(teacher, 0.0), peso)
                continue

            piso = 0.0
            for turma in turmas_of_teacher.get(teacher, ()):
                options = instance.candidates[turma]
                costs = unary[turma]
                own = np.zeros(len(options))
                for k, pattern in enumerate(options):
                    slots = pattern_slots[pattern]
                    if pref.tipo == "prefere":
                        # cost of the part that falls OUTSIDE the preference,
                        # so the objective stays non-negative and a bonus can
                        # never make a worse timetable look better
                        hit = len(slots - pref.slots)
                    else:
                        hit = len(slots & pref.slots)
                    own[k] = peso * hit
                costs += own
                # The catalogue only offers patterns of the same load and the
                # same shift, so a rule can be impossible to honour no matter
                # what the search does.  The floor is what it costs even at the
                # turma's best candidate; a rule whose floor is the whole cost
                # is telling the user something, not the optimiser.
                piso += float(own.min()) if own.size else 0.0
            pisos[pref.linha] = piso

        built = cls(
            unary=unary,
            max_dias=max_dias,
            sem_janela=sem_janela,
            turmas_of_teacher=turmas_of_teacher,
            masks=None,
            patterns=instance.patterns,
            candidates=instance.candidates,
            aplicadas=aplicadas,
            siapes_desconhecidos=sorted(set(desconhecidos)),
            por_tipo=por_tipo,
            resolvidas=resolvidas,
            pisos=pisos,
        )
        built.index_aggregates(instance)
        return built

    @classmethod
    def empty(cls, instance) -> "PreferenceModel":
        """A model that costs nothing, so the optimiser needs no special case."""
        return cls(unary=[np.zeros(len(c)) for c in instance.candidates],
                   patterns=instance.patterns, candidates=instance.candidates)

    @property
    def ativo(self) -> bool:
        return bool(self.aplicadas)

    @property
    def teachers_agregados(self) -> set:
        return set(self.max_dias) | set(self.sem_janela)

    # -- aggregate rules -------------------------------------------------
    def _week_of_teacher(self, teacher: int, assignment, override=None):
        """The slots a teacher occupies, with one turma optionally overridden."""
        slots = set()
        for turma in self.turmas_of_teacher.get(teacher, ()):
            pattern = (override[1] if override and override[0] == turma
                       else assignment[turma])
            slots.update(self.patterns[pattern])
        return slots

    def _aggregate_of_week(self, teacher: int, slots) -> float:
        cost = 0.0
        if not slots:
            return cost
        if teacher in self.max_dias:
            limite, peso = self.max_dias[teacher]
            dias = {s // sh.SLOTS_PER_DAY for s in slots}
            cost += peso * max(0, len(dias) - limite)
        if teacher in self.sem_janela:
            peso = self.sem_janela[teacher]
            by_day: dict = {}
            for slot in slots:
                day, rest = divmod(slot, sh.SLOTS_PER_DAY)
                by_day.setdefault(day, []).append(rest)
            janelas = sum(
                (max(v) - min(v) + 1) - len(v) for v in by_day.values()
            )
            cost += peso * janelas
        return cost

    def aggregate_cost(self, teacher: int, assignment, override=None) -> float:
        return self._aggregate_of_week(
            teacher, self._week_of_teacher(teacher, assignment, override)
        )

    def aggregate_total(self, assignment) -> float:
        return sum(self.aggregate_cost(t, assignment)
                   for t in self.teachers_agregados)

    def index_aggregates(self, instance) -> None:
        """Precompute turma -> affected aggregate teachers.

        Without this the search would scan every teacher on every candidate
        evaluation; with it, a turma taught by nobody with an aggregate rule -
        the overwhelming majority - costs a single empty-tuple lookup.
        """
        agregados = self.teachers_agregados
        mapping: dict = {}
        for teacher in agregados:
            for turma in self.turmas_of_teacher.get(teacher, ()):
                mapping.setdefault(turma, []).append(teacher)
        self.agregados_por_turma = {t: tuple(v) for t, v in mapping.items()}

    def teachers_agregados_of(self, turma: int) -> tuple:
        """Registered aggregate-rule teachers affected by moving ``turma``."""
        return getattr(self, "agregados_por_turma", {}).get(turma, ())

    # -- totals and reporting -------------------------------------------
    def unary_total(self, assignment) -> float:
        total = 0.0
        for turma, pattern in enumerate(assignment):
            options = self.candidates[turma]
            position = int(np.flatnonzero(np.asarray(options) == pattern)[0]) \
                if pattern in options else None
            if position is not None:
                total += float(self.unary[turma][position])
        return total

    def total(self, assignment) -> float:
        return self.unary_total(assignment) + self.aggregate_total(assignment)

    def breakdown(self, assignment) -> pd.DataFrame:
        """Per-preference satisfaction of one assignment, for the report.

        Reads the weights this model was actually built with, so the report can
        never disagree with what was optimised.
        """
        rows = []
        for pref, peso, teacher in self.resolvidas:
            turmas = self.turmas_of_teacher.get(teacher, ())
            if pref.tipo in SLOT_KINDS:
                violacoes = 0
                for turma in turmas:
                    slots = frozenset(self.patterns[assignment[turma]])
                    violacoes += (len(slots - pref.slots) if pref.tipo == "prefere"
                                  else len(slots & pref.slots))
                custo = peso * violacoes
                unidade = "aulas fora da preferencia" if pref.tipo == "prefere" \
                    else "aulas dentro da janela"
            else:
                slots = self._week_of_teacher(teacher, assignment)
                if pref.tipo == "max_dias":
                    dias = {s // sh.SLOTS_PER_DAY for s in slots}
                    violacoes = max(0, len(dias) - int(pref.limite))
                    unidade = "dias acima do limite"
                else:
                    by_day: dict = {}
                    for slot in slots:
                        day, rest = divmod(slot, sh.SLOTS_PER_DAY)
                        by_day.setdefault(day, []).append(rest)
                    violacoes = sum((max(v) - min(v) + 1) - len(v)
                                    for v in by_day.values())
                    unidade = "slots de janela"
                custo = peso * violacoes
            piso = float(self.pisos.get(pref.linha, 0.0))
            rows.append({
                "linha": pref.linha,
                "siape": pref.siape,
                "tipo": pref.tipo,
                "valor": pref.valor,
                "peso": peso,
                "turmas": len(turmas),
                "violacoes": int(violacoes),
                "unidade": unidade,
                "custo": float(custo),
                "piso": piso,
                # a rule the catalogue cannot honour is not a scheduling
                # failure, it is a registry problem - separate them or the
                # report blames the optimiser for the wrong thing
                "irredutivel": bool(piso > 0),
                "atendida": bool(violacoes == 0),
            })
        return pd.DataFrame(rows)

    def describe(self) -> None:
        print(f"\npreferencias aplicadas .... {self.aplicadas}")
        for tipo, n in sorted(self.por_tipo.items()):
            print(f"  {tipo:<14} {n}")
        if self.siapes_desconhecidos:
            print(f"  SIAPEs fora da instancia: "
                  f"{len(self.siapes_desconhecidos)} "
                  f"({', '.join(self.siapes_desconhecidos[:5])}"
                  f"{'...' if len(self.siapes_desconhecidos) > 5 else ''})")
        if self.teachers_agregados:
            print(f"  docentes com regra agregada: {len(self.teachers_agregados)}")

        impossiveis = [(p, self.pisos.get(p.linha, 0.0))
                       for p, _, _ in self.resolvidas
                       if self.pisos.get(p.linha, 0.0) > 0]
        if impossiveis:
            por_tipo: dict = {}
            for pref, piso in impossiveis:
                acc = por_tipo.setdefault(pref.tipo, [0, 0.0])
                acc[0] += 1
                acc[1] += piso
            print(f"\n  ATENCAO: {len(impossiveis)} regras tem piso irredutivel "
                  f"— o catalogo de padroes nao permite honra-las,")
            print("  porque cada turma so pode migrar para padroes de mesma carga "
                  "e mesmo turno:")
            for tipo, (n, piso) in sorted(por_tipo.items()):
                print(f"    {tipo:<14} {n:>4} regras, custo minimo {piso:,.0f} "
                      "que nenhuma solucao evita")
            print("  elas nao mudam a ordem das solucoes; so somam constante "
                  "ao objetivo.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validar", metavar="CSV",
                        help="le o cadastro e lista todos os problemas")
    parser.add_argument("--modelo", metavar="CSV",
                        help="escreve um cadastro de exemplo comentado")
    parser.add_argument("--derivar", metavar="CSV",
                        help="deriva o cadastro do horario praticado e grava aqui")
    parser.add_argument("--dados", default="data_ufrn/bruto",
                        help="pasta dos CSVs brutos, para --derivar")
    parser.add_argument("--semestre", default="2019.2")
    args = parser.parse_args(argv)

    if args.derivar:
        from .ingest import build_instance
        instancia = build_instance(args.dados, semester=args.semestre,
                                   matriculas_opcional=True)
        preferencias, notas = derivar_do_horario(instancia)
        escrever_cadastro(
            preferencias, args.derivar,
            cabecalho=["CADASTRO DERIVADO DO HORARIO PRATICADO - nao editado a mao.",
                       f"fonte: turmas-{args.semestre}.csv (dados.ufrn.br)"] + notas
            + ["ATENCAO: endogeno. Vem do horario que o otimizador quer melhorar.",
               "Substitua por preferencia declarada pelo docente quando houver."],
        )
        for nota in notas:
            print(f"  {nota}")
        print(f"\n{len(preferencias)} regras gravadas em "
              f"{Path(args.derivar).resolve()}")
        return 0

    if args.modelo:
        path = write_template(args.modelo)
        print(f"modelo escrito em {path.resolve()}")
        return 0

    if not args.validar:
        parser.error("informe --validar ou --modelo")

    preferencias, problemas = load_registry(args.validar)
    print(f"{len(preferencias)} preferencias validas, {len(problemas)} problemas")
    for linha, motivo in problemas:
        print(f"  linha {linha}: {motivo}")

    por_tipo: dict = {}
    for pref in preferencias:
        por_tipo.setdefault(pref.tipo, []).append(pref)
    print()
    for tipo, items in sorted(por_tipo.items()):
        docentes = len({p.siape for p in items})
        print(f"  {tipo:<14} {len(items):>4} regras, {docentes} docentes")
        if tipo in SLOT_KINDS:
            slots = sorted({len(p.slots) for p in items})
            print(f"                 alvo de {slots[0]} a {slots[-1]} slots por regra")
    return 1 if problemas else 0


if __name__ == "__main__":
    raise SystemExit(main())
