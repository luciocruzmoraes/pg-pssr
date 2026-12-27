"""Build a UCTP instance from the UFRN open data (https://dados.ufrn.br).

Formulation
-----------
Decision: assign every *turma* (course section) to a weekly **pattern** - a set
of slots in the 6 x 17 grid, e.g. ``35N12`` = Tuesday and Thursday, evening,
periods 1 and 2.  Rooms are **not** allocated: UFRN publishes no room
catalogue (``local`` is free text without capacity), so this is the room-free
variant of the University Course Timetabling Problem.

Two conflict graphs are produced, because they answer different questions:

``co-enrollment``
    Two turmas share at least one enrolled student.  Built from
    ``matriculas-componentes``.  **Endogenous**: a student could not enrol in
    two turmas that already clashed, so the timetable actually practised is
    nearly conflict-free by construction.  Useful as a demand weight,
    misleading as an objective.

``curriculum``
    Two turmas offer components that some curriculum places in the same ideal
    semester (``curriculo-componente.semestre_oferta``).  This is the ITC-2007
    Track-3 (curriculum-based) notion and is *independent* of the timetable
    actually practised, so it can be optimised honestly.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import sigaa_horario as sh

CSV_KWARGS = dict(sep=";", dtype=str, encoding="utf-8")

#: Turmas longer than this are modular blocks (internato, estagio, campo) whose
#: "schedule" occupies whole shifts; they are not classroom timetabling.
DEFAULT_MAX_AULAS = 10


@dataclass
class UCTPInstance:
    """A room-free university course timetabling instance."""

    semester: str
    turma_ids: list
    turma_labels: list
    component_ids: np.ndarray
    component_names: list
    #: one list of teacher indices per turma (co-teaching is common at UFRN)
    turma_teachers: list
    teacher_ids: list
    turma_demand: np.ndarray
    turma_n_aulas: np.ndarray
    #: first/last day of each turma, as day numbers; disjoint windows never clash
    turma_start: np.ndarray
    turma_end: np.ndarray

    patterns: list
    pattern_of_turma: np.ndarray
    candidates: list

    coenroll: sparse.csr_matrix
    curriculum: sparse.csr_matrix

    n_slots: int = sh.N_SLOTS
    #: how the candidate lists were built (see :func:`build_patterns`)
    candidatos: str = "mesmo-turno"
    #: True when the enrolment file was present, so demand and co-enrolment are real
    tem_matriculas: bool = True
    notes: list = field(default_factory=list)

    @property
    def n_turmas(self) -> int:
        return len(self.turma_ids)

    @property
    def n_teachers(self) -> int:
        return len(self.teacher_ids)

    @property
    def n_patterns(self) -> int:
        return len(self.patterns)

    def describe(self) -> None:
        sizes = [len(c) for c in self.candidates]
        print(f"\nUCTP instance - UFRN {self.semester}")
        print("-" * 70)
        print(f"  turmas ................. {self.n_turmas}")
        print(f"  componentes ............ {len(set(self.component_ids.tolist()))}")
        print(f"  docentes ............... {self.n_teachers}")
        print(f"  slots semanais ......... {self.n_slots} (6 dias x 17 aulas)")
        print(f"  padroes no catalogo .... {self.n_patterns}")
        print(f"  aulas/semana por turma . min {self.turma_n_aulas.min()}"
              f" / mediana {int(np.median(self.turma_n_aulas))}"
              f" / max {self.turma_n_aulas.max()}")
        print(f"  candidatos por turma ... min {min(sizes)}"
              f" / mediana {int(np.median(sizes))} / max {max(sizes)}")
        print(f"  arestas co-matricula ... {self.coenroll.nnz // 2}")
        print(f"  arestas curriculares ... {self.curriculum.nnz // 2}")
        for note in self.notes:
            print(f"  - {note}")
        print("-" * 70)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_turmas(path, campus="Campus Central", nivel="GRADUAÇÃO",
                max_aulas=DEFAULT_MAX_AULAS):
    """Read one ``turmas-AAAA.S.csv`` and keep the schedulable rows.

    The file carries **one row per (turma, docente) pair**, so a co-taught
    turma appears several times.  Rows are collapsed to one per ``id_turma``
    with the list of SIAPEs kept in ``siapes``; the weekly schedule is
    identical across the rows of a turma, so nothing is lost.
    """
    df = pd.read_csv(path, **CSV_KWARGS)
    notes = [f"{len(df)} linhas (turma x docente) no arquivo bruto"]

    df = df[df["nivel_ensino"] == nivel]
    df = df[df["distancia"] == "false"]
    df = df[df["situacao_turma"] != "EXCLUÍDA"]
    if campus:
        df = df[df["campus_turma"] == campus]
    notes.append(
        f"{len(df)} linhas apos filtrar {nivel}/presencial/{campus or 'todos os campi'}"
    )

    inconsistent = int((df.groupby("id_turma")["descricao_horario"].nunique() > 1).sum())
    if inconsistent:
        notes.append(f"ATENCAO: {inconsistent} turmas com horarios divergentes entre linhas")

    siapes = df.groupby("id_turma")["siape"].apply(lambda s: sorted(set(s.dropna())))
    df = df.drop_duplicates("id_turma").set_index("id_turma")
    df["siapes"] = siapes
    df = df.reset_index()
    co_taught = int((df["siapes"].map(len) > 1).sum())
    notes.append(f"{len(df)} turmas distintas, {co_taught} com co-docencia")

    parsed = df["descricao_horario"].map(sh.parse)
    sem_horario = int(parsed.isna().sum())
    df = df[parsed.notna()].copy()
    df["horario"] = parsed[parsed.notna()]
    df["n_aulas"] = df["horario"].map(lambda h: h.n_aulas)
    notes.append(f"{sem_horario} descartadas por horario ausente ou ilegivel")

    modulares = int((df["n_aulas"] > max_aulas).sum())
    df = df[df["n_aulas"] <= max_aulas].copy()
    notes.append(
        f"{modulares} descartadas por n_aulas > {max_aulas} "
        "(internato/estagio/campo, nao sao ensalamento)"
    )

    df, group_notes = merge_grouped(df)
    notes.extend(group_notes)

    # Not every turma runs the whole term: modular ones occupy a sub-window.
    # Two turmas in disjoint windows never clash, even in the same slot.
    df["inicio"] = pd.to_datetime(df["data_inicio"], errors="coerce")
    df["fim"] = pd.to_datetime(df["data_fim"], errors="coerce")
    span = df["inicio"].astype(str) + " -> " + df["fim"].astype(str)
    full_term = span.value_counts().idxmax()
    notes.append(
        f"{int((span == full_term).sum())} turmas no periodo integral, "
        f"{int((span != full_term).sum())} em janelas modulares"
    )
    return df.reset_index(drop=True), notes


def merge_grouped(df: pd.DataFrame):
    """Collapse the shared block of grouped turmas into a single meeting.

    A *turma agrupadora* splits one component into sections that share the
    theory block and differ only in the practical one: five turmas carrying
    ``36T34`` in common, each with its own ``2M12`` / ``2M34`` / ... .  Those
    five rows describe **one** lecture plus five practicals, not five
    simultaneous lectures.  Counting them literally invents teacher clashes,
    room double-bookings and student conflicts that do not exist - which is
    exactly what made the real UFRN timetable look like it had hundreds of
    impossible overlaps.

    The shared slots are kept on one member (the lowest ``id_turma``) and
    removed from the others.  A member left with nothing but the shared block
    is dropped: it is that same lecture, already accounted for.
    """
    notes: list = []
    if "id_turma_agrupadora" not in df.columns:
        return df, notes

    grouped = df[df["id_turma_agrupadora"].notna()]
    if grouped.empty:
        return df, notes

    slots_by_turma = {
        row["id_turma"]: set(row["horario"].slots) for _, row in grouped.iterrows()
    }
    stripped = collapsed = drop_count = 0
    to_drop: list = []

    for _, members in grouped.groupby("id_turma_agrupadora"):
        ids = sorted(members["id_turma"])
        if len(ids) < 2:
            continue
        shared = set.intersection(*(slots_by_turma[i] for i in ids))
        if not shared:
            continue
        collapsed += 1
        keeper = ids[0]
        for turma_id in ids[1:]:
            remaining = slots_by_turma[turma_id] - shared
            if remaining:
                slots_by_turma[turma_id] = remaining
                stripped += 1
            else:
                to_drop.append(turma_id)
                drop_count += 1

    if not collapsed:
        return df, notes

    df = df.copy()
    keep_mask = ~df["id_turma"].isin(to_drop)
    df = df[keep_mask]
    df["horario"] = [
        sh.Horario(raw=row["horario"].raw,
                   slots=tuple(sorted(slots_by_turma.get(row["id_turma"],
                                                         row["horario"].slots))),
                   blocks=row["horario"].blocks)
        for _, row in df.iterrows()
    ]
    df["n_aulas"] = df["horario"].map(lambda h: h.n_aulas)

    notes.append(
        f"{collapsed} grupos de turmas agrupadas fundidos: bloco comum mantido "
        f"em um membro, removido de {stripped}, {drop_count} turma(s) redundante(s) descartada(s)"
    )
    return df.reset_index(drop=True), notes


def load_matriculas(path, turma_ids: set) -> pd.DataFrame:
    """Unique ``(id_turma, discente)`` pairs restricted to the turmas in scope."""
    df = pd.read_csv(path, usecols=["id_turma", "discente"], **CSV_KWARGS)
    df = df[df["id_turma"].isin(turma_ids)]
    return df.drop_duplicates(["id_turma", "discente"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# conflict graphs
# ---------------------------------------------------------------------------
def build_coenrollment(df_matriculas: pd.DataFrame, turma_index: dict) -> sparse.csr_matrix:
    """Symmetric turma x turma matrix weighted by the number of shared students."""
    n = len(turma_index)
    if df_matriculas.empty:
        return sparse.csr_matrix((n, n), dtype=np.int32)

    students = {s: i for i, s in enumerate(df_matriculas["discente"].unique())}
    rows = df_matriculas["discente"].map(students).to_numpy()
    cols = df_matriculas["id_turma"].map(turma_index).to_numpy()
    enrolment = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, cols)),
        shape=(len(students), n),
    )
    conflict = (enrolment.T @ enrolment).tocsr()
    conflict.setdiag(0)
    conflict.eliminate_zeros()
    return conflict


def build_curriculum(df_turmas: pd.DataFrame, curriculo_path, turma_index: dict,
                     only_mandatory: bool = True):
    """Turmas whose components share a (curriculum, ideal semester) cell.

    Weight = how many curricula put the two components together, i.e. how many
    study plans a clash between them would break.
    """
    n = len(turma_index)
    cur = pd.read_csv(curriculo_path, **CSV_KWARGS)
    cur = cur[cur["nivel_ensino"] == "GRADUAÇÃO"]
    if only_mandatory:
        # The column is accented in the source file ("OBRIGATÓRIO"); matching
        # the unaccented spelling silently discards every mandatory row.
        cur = cur[cur["tipo_vinculo_componente"].str.upper() == "OBRIGATÓRIO"]
    cur = cur[cur["semestre_oferta"].fillna("0") != "0"]

    wanted = set(df_turmas["id_componente_curricular"])
    cur = cur[cur["id_componente_curricular"].isin(wanted)]

    turmas_of_component = defaultdict(list)
    for turma_id, component in zip(
        df_turmas["id_turma"], df_turmas["id_componente_curricular"]
    ):
        turmas_of_component[component].append(turma_index[turma_id])

    pairs: dict = defaultdict(int)
    grouped = cur.groupby(["id_curriculo", "semestre_oferta"])["id_componente_curricular"]
    for _, components in grouped:
        block = sorted(set(components))
        for i, left in enumerate(block):
            for right in block[i + 1:]:
                for a in turmas_of_component[left]:
                    for b in turmas_of_component[right]:
                        if a != b:
                            pairs[(min(a, b), max(a, b))] += 1

    notes = [
        f"{cur['id_curriculo'].nunique()} curriculos cobrem as turmas em escopo",
        f"{len(pairs)} pares de turmas conflitam por estrutura curricular",
    ]
    if not pairs:
        return sparse.csr_matrix((n, n), dtype=np.int32), notes

    keys = np.asarray(list(pairs.keys()))
    values = np.asarray(list(pairs.values()), dtype=np.int32)
    upper = sparse.csr_matrix((values, (keys[:, 0], keys[:, 1])), shape=(n, n))
    return (upper + upper.T).tocsr(), notes


# ---------------------------------------------------------------------------
# pattern catalogue
# ---------------------------------------------------------------------------
#: How wide a turma's candidate list is.
#: ``mesmo-turno``  nobody crosses shifts.  The institutional default.
#: ``integral``     only turmas whose component is required *exclusively* by
#:                  courses declared integral may cross shifts.
#: ``mesma-carga``  anybody may.  Experimental only - it breaks the shift
#:                  contract of every course that is not integral.
CANDIDATOS_MESMO_TURNO = "mesmo-turno"
CANDIDATOS_INTEGRAL = "integral"
CANDIDATOS_MESMA_CARGA = "mesma-carga"
CANDIDATOS_MODOS = (CANDIDATOS_MESMO_TURNO, CANDIDATOS_INTEGRAL,
                    CANDIDATOS_MESMA_CARGA)

#: Registry of the courses that really are full-day, written by whoever knows
#: the institution - the open data cannot say.
CURSOS_INTEGRAIS_MODELO = """id_curso;nome;observacao
# Cursos INTEGRAIS: os unicos em que uma turma pode mudar de turno.
#
# O campo `turno` de cursos-de-graduacao.csv NAO resolve isto: DIREITO e
# ENGENHARIA CIVIL aparecem os dois como "Matutino, Vespertino e Noturno",
# mas Direito tem coorte matutina e coorte noturna - mudar o turno de uma
# turma quebraria uma das duas - e Engenharia Civil e integral de verdade.
# Sem declaracao, nenhuma turma troca de turno, que e o comportamento certo.
#
# Preencha id_curso a partir de data_ufrn/bruto/cursos-de-graduacao.csv.
"""


def load_cursos_integrais(path) -> set:
    """Ids dos cursos declarados integrais.  Ausente ou vazio => conjunto vazio."""
    path = Path(path)
    if not path.exists():
        return set()
    frame = pd.read_csv(path, sep=";", dtype=str, comment="#",
                        skip_blank_lines=True, keep_default_na=False)
    frame.columns = [c.strip().lower() for c in frame.columns]
    if "id_curso" not in frame.columns:
        raise ValueError(f"{path}: falta a coluna id_curso")
    return {str(v).strip() for v in frame["id_curso"] if str(v).strip()}


def cursos_por_componente(data_dir) -> dict:
    """``{id_componente: {id_curso, ...}}`` - quem exige cada componente."""
    data_dir = Path(data_dir)
    cur = pd.read_csv(data_dir / "curriculo-componente-graduacao.csv",
                      usecols=["id_curriculo", "id_componente_curricular"],
                      **CSV_KWARGS)
    est = pd.read_csv(data_dir / "estruturas-curriculares.csv",
                      usecols=["id_curriculo", "id_curso"], **CSV_KWARGS)
    juntos = cur.merge(est, on="id_curriculo", how="inner")
    mapa: dict = defaultdict(set)
    for componente, curso in zip(juntos["id_componente_curricular"],
                                 juntos["id_curso"]):
        mapa[componente].add(curso)
    return mapa


def flexibilidade_de_turno(df_turmas, data_dir, integrais: set):
    """Boolean por turma: pode mudar de turno?

    Uma turma so pode se **todos** os cursos que exigem o seu componente forem
    integrais.  Um unico curso noturno exigindo aquele componente prende a
    turma na noite: e a mesma turma que atende os dois cursos, e mover para a
    manha quebraria a coorte noturna.  Componente que nenhuma estrutura exige
    fica preso por falta de evidencia, nunca liberado por omissao.
    """
    if not integrais:
        return np.zeros(len(df_turmas), dtype=bool), [
            "nenhum curso declarado integral: nenhuma turma troca de turno"
        ]
    mapa = cursos_por_componente(data_dir)
    flex, sem_curso = [], 0
    for componente in df_turmas["id_componente_curricular"]:
        cursos = mapa.get(componente, set())
        if not cursos:
            sem_curso += 1
            flex.append(False)
            continue
        flex.append(cursos <= integrais)
    flex = np.asarray(flex, dtype=bool)
    notes = [
        f"{len(integrais)} cursos declarados integrais; "
        f"{int(flex.sum())} de {len(flex)} turmas podem trocar de turno"
    ]
    if sem_curso:
        notes.append(
            f"{sem_curso} turmas cujo componente nenhuma estrutura curricular "
            "exige: mantidas no turno por falta de evidencia"
        )
    return flex, notes


def build_patterns(df_turmas: pd.DataFrame, modo: str = CANDIDATOS_MESMO_TURNO,
                   pode_trocar_turno=None):
    """Catalogue of the weekly patterns actually practised.

    Restricting the search to observed patterns keeps every solution
    institutionally plausible (geminadas, day spacing, shift conventions)
    without hand-coding any of those conventions.

    ``modo`` decides how far a turma may move:

    ``"mesmo-turno"``
        same number of aulas **and** the same shift as the pattern it really
        used.  Institutionally safe, and the default - a night course does not
        become a morning course.
    ``"mesma-carga"``
        same number of aulas, any shift.  A teacher who genuinely cannot teach
        on Monday morning has to be worked around, and with the narrow list
        there is often nowhere to go: every candidate of that turma carries the
        same shift, so the preference is unreachable however good the search is.
        Widening the list opens that door; crossing a shift is then priced by
        ``Pesos.troca_turno`` instead of being forbidden outright, so it happens
        only where something actually demands it.

    Returns ``(patterns, pattern_of_turma, candidates, notes)``.
    """
    if modo not in CANDIDATOS_MODOS:
        raise ValueError(
            f"modo de candidatos desconhecido: {modo!r}; use um de "
            f"{', '.join(map(repr, CANDIDATOS_MODOS))}"
        )

    catalogue: dict = {}
    pattern_of_turma = []
    for horario in df_turmas["horario"]:
        key = sh.pattern_key(horario.slots)
        pattern_of_turma.append(catalogue.setdefault(key, len(catalogue)))

    patterns = [None] * len(catalogue)
    for key, index in catalogue.items():
        patterns[index] = key

    def turnos(key):
        return frozenset(sh.slot_parts(slot)[1] for slot in key)

    por_carga_turno = defaultdict(list)
    por_carga = defaultdict(list)
    for index, key in enumerate(patterns):
        por_carga_turno[(len(key), turnos(key))].append(index)
        por_carga[len(key)].append(index)

    if modo == CANDIDATOS_MESMA_CARGA:
        livre = np.ones(len(pattern_of_turma), dtype=bool)
    elif modo == CANDIDATOS_INTEGRAL:
        if pode_trocar_turno is None:
            raise ValueError(
                "modo 'integral' exige pode_trocar_turno, um booleano por turma"
            )
        livre = np.asarray(pode_trocar_turno, dtype=bool)
        if livre.size != len(pattern_of_turma):
            raise ValueError("pode_trocar_turno tem tamanho diferente das turmas")
    else:
        livre = np.zeros(len(pattern_of_turma), dtype=bool)

    candidates = []
    for turma, index in enumerate(pattern_of_turma):
        key = patterns[index]
        if livre[turma]:
            candidates.append(por_carga[len(key)])
        else:
            candidates.append(por_carga_turno[(len(key), turnos(key))])

    sizes = [len(c) for c in candidates]
    descricao = {
        CANDIDATOS_MESMO_TURNO: "mesma carga e mesmo turno, sem excecao",
        CANDIDATOS_INTEGRAL: (
            f"mesma carga; mesmo turno, exceto {int(livre.sum())} turmas de "
            "curso integral, que podem trocar"),
        CANDIDATOS_MESMA_CARGA: "mesma carga, qualquer turno (EXPERIMENTAL)",
    }[modo]
    notes = [
        f"{len(patterns)} padroes semanais distintos observados",
        (f"candidatos de cada turma = {descricao} "
         f"(mediana {int(np.median(sizes))}, maximo {max(sizes)})"),
    ]
    return patterns, np.asarray(pattern_of_turma, dtype=np.int64), candidates, notes


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def build_instance(data_dir, semester="2019.2", campus="Campus Central",
                   nivel="GRADUAÇÃO", max_aulas=DEFAULT_MAX_AULAS,
                   matriculas_opcional: bool = False,
                   candidatos: str = CANDIDATOS_MESMO_TURNO,
                   cursos_integrais=None) -> UCTPInstance:
    """Assemble the full instance from the raw UFRN CSVs in ``data_dir``.

    ``matriculas_opcional`` lets the instance be built without the enrolment
    file.  That file is the largest of the set by far, and the timetabling
    objective does not use it: ``coenroll`` is a diagnostic (and endogenous, so
    never an objective) and ``turma_demand`` only matters to the room-aware
    variant.  Without it the two come back empty and ``tem_matriculas`` is
    False, so anything that does need demand can refuse instead of silently
    optimising against zeros.
    """
    data_dir = Path(data_dir)
    compact = semester.replace(".", "")

    df, notes = load_turmas(
        data_dir / f"turmas-{semester}.csv",
        campus=campus, nivel=nivel, max_aulas=max_aulas,
    )
    turma_index = {t: i for i, t in enumerate(df["id_turma"])}

    matriculas_path = data_dir / f"matricula-componente-{compact}.csv"
    tem_matriculas = matriculas_path.exists()
    if not tem_matriculas and not matriculas_opcional:
        raise FileNotFoundError(
            f"{matriculas_path} nao encontrado. Passe matriculas_opcional=True "
            "para montar a instancia sem co-matricula e sem demanda."
        )

    if tem_matriculas:
        matriculas = load_matriculas(matriculas_path, set(turma_index))
        sem_matricula = len(turma_index) - matriculas["id_turma"].nunique()
        notes.append(
            f"{sem_matricula} turmas sem matricula registrada "
            f"({100 * sem_matricula / max(1, len(turma_index)):.1f}%)"
        )
    else:
        matriculas = pd.DataFrame(columns=["id_turma", "discente"], dtype=str)
        notes.append(
            "SEM arquivo de matriculas: co-matricula vazia e demanda zerada "
            "(o objetivo sala-livre nao usa nenhuma das duas)"
        )

    coenroll = build_coenrollment(matriculas, turma_index)
    curriculum, curriculum_notes = build_curriculum(
        df, data_dir / "curriculo-componente-graduacao.csv", turma_index
    )
    notes.extend(curriculum_notes)

    pode_trocar = None
    if candidatos == CANDIDATOS_INTEGRAL:
        integrais = (cursos_integrais if isinstance(cursos_integrais, set)
                     else load_cursos_integrais(
                         cursos_integrais or data_dir / "cursos-integrais.csv"))
        pode_trocar, flex_notes = flexibilidade_de_turno(df, data_dir, integrais)
        notes.extend(flex_notes)

    patterns, pattern_of_turma, candidates, pattern_notes = build_patterns(
        df, modo=candidatos, pode_trocar_turno=pode_trocar
    )
    notes.extend(pattern_notes)

    componentes = (
        pd.read_csv(
            data_dir / "componentes-curriculares-presenciais.csv",
            usecols=["id_componente", "codigo", "nome"], **CSV_KWARGS,
        )
        .drop_duplicates("id_componente")
        .set_index("id_componente")
    )

    def component_name(cid):
        if cid in componentes.index:
            row = componentes.loc[cid]
            return f"{row['codigo']} {row['nome']}"
        return str(cid)

    teacher_ids = sorted({s for siapes in df["siapes"] for s in siapes})
    teacher_index = {t: i for i, t in enumerate(teacher_ids)}
    turma_teachers = [
        [teacher_index[s] for s in siapes] for siapes in df["siapes"]
    ]
    sem_docente = sum(1 for siapes in df["siapes"] if not siapes)
    if sem_docente:
        notes.append(f"{sem_docente} turmas sem SIAPE de docente")

    demand = matriculas.groupby("id_turma").size()

    return UCTPInstance(
        semester=semester,
        turma_ids=df["id_turma"].tolist(),
        turma_labels=[
            f"{tid}-{code}" for tid, code in zip(df["id_turma"], df["codigo_turma"])
        ],
        component_ids=df["id_componente_curricular"].to_numpy(),
        component_names=[component_name(c) for c in df["id_componente_curricular"]],
        turma_teachers=turma_teachers,
        teacher_ids=list(teacher_ids),
        turma_demand=np.asarray(
            [int(demand.get(t, 0)) for t in df["id_turma"]], dtype=np.int64
        ),
        turma_n_aulas=df["n_aulas"].to_numpy(dtype=np.int64),
        turma_start=(
            df["inicio"].astype("int64") // 86_400_000_000_000
        ).to_numpy(dtype=np.int64),
        turma_end=(
            df["fim"].astype("int64") // 86_400_000_000_000
        ).to_numpy(dtype=np.int64),
        patterns=patterns,
        pattern_of_turma=pattern_of_turma,
        candidates=candidates,
        coenroll=coenroll,
        curriculum=curriculum,
        candidatos=candidatos,
        tem_matriculas=tem_matriculas,
        notes=notes,
    )
