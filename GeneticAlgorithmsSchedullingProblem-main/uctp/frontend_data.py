"""Generate ``frontend/data.js``, the only input the static front has.

The front is a single HTML file with no backend: it reads a global
``window.UFRN_DATA`` and draws everything from it.  This module is what produces
that object, so the page can never drift from the pipeline again - which is
exactly what happened while the file was built by hand: it kept showing 4.276
turmas and 1.254 teacher clashes, the numbers from *before* grouped turmas were
merged, against 4.256 and 918 once they are.

What goes in the file
---------------------
``slotLabels`` / ``dias`` / ``periodos``
    the weekly grid, straight from :mod:`uctp.sigaa_horario`.
``padroes``
    the catalogue of observed weekly patterns, each a list of slot indices.
``turmas``
    one row per turma: id, component label, SIAPEs, local, vagas, matriculados,
    load, and **for every scenario** the pattern it was given and how many of
    its neighbours it clashes with there.
``cenarios``
    what was run, in order: key, name, the description shown on the page, the
    weights, and the conflict breakdown.  ``pr``/``xr`` (real) and ``po``/``xo``
    (optimised, no preferences) are also written under their legacy names so an
    older ``index.html`` keeps working.
``semestres`` / ``demanda``
    the demand panel: the semester axis and one series per component.  **The
    axis is derived from the panel**, not hard-coded, so dropping a new
    ``demanda-AAAA.S.csv`` into the folder and re-running is all it takes to
    extend the history.  Components in the panel but not in the instance are
    skipped; components in the instance with no history get no series.
``compNome``
    component id -> "CODIGO NOME", for the labels.

    python -m uctp.frontend_data --dados data_ufrn/bruto \\
        --preferencias data_ufrn/preferencias_docentes.csv \\
        --out frontend/data.js
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import sigaa_horario as sh
from .evaluate import ConflictModel
from .ingest import (CANDIDATOS_INTEGRAL, CANDIDATOS_MESMO_TURNO, CSV_KWARGS,
                     build_instance, cursos_por_componente)
from .otimizador import Neighbourhood, cost_parts, optimise
from .preferencias import Pesos, PreferenceModel, load_registry


@dataclass
class Cenario:
    """One timetable the page can show."""

    chave: str
    nome: str
    descricao: str
    assignment: np.ndarray
    pesos: Pesos | None = None
    candidatos: str = CANDIDATOS_MESMO_TURNO
    metricas: dict = field(default_factory=dict)
    custo: dict = field(default_factory=dict)
    preferencias: dict = field(default_factory=dict)


def conflitos_por_turma(model: ConflictModel, assignment) -> np.ndarray:
    """How many neighbours each turma actually clashes with.

    Counts a neighbour once, whether the pair shares one slot or four, and
    whether it is a curriculum neighbour, a teacher neighbour or both - the
    column on the page reads "conflitos", not "slots".
    """
    assignment = np.asarray(assignment, dtype=np.int64)
    n = assignment.size
    total = np.zeros(n, dtype=np.int64)
    for rows, cols, _ in (model.curriculum, model.teacher):
        if rows.size == 0:
            continue
        overlap = model._overlaps(assignment, rows, cols)
        hit = overlap > 0
        np.add.at(total, rows[hit], 1)
        np.add.at(total, cols[hit], 1)
    return total


def painel_demanda(demanda_dir, component_ids):
    """``(eixo de semestres, {id_componente: serie})`` a partir do painel.

    O eixo sai dos arquivos, nunca de uma lista fixa: acrescentar um semestre e
    largar o CSV na pasta basta.  Ausencia e ``None`` na serie, nunca zero -
    zero quer dizer turma ofertada sem ninguem matriculado.
    """
    demanda_dir = Path(demanda_dir)
    arquivos = sorted(demanda_dir.glob("demanda-*.csv"))
    if not arquivos:
        return [], {}

    painel = pd.concat(
        (pd.read_csv(f, dtype={"id_componente": str, "semestre": str})
         for f in arquivos),
        ignore_index=True,
    )
    eixo = (painel[["ano", "periodo", "semestre"]]
            .drop_duplicates()
            .sort_values(["ano", "periodo"])["semestre"]
            .tolist())
    posicao = {label: i for i, label in enumerate(eixo)}

    querido = {str(c) for c in component_ids}
    painel = painel[painel["id_componente"].isin(querido)]

    series: dict = {}
    for componente, rows in painel.groupby("id_componente", sort=False):
        serie = [None] * len(eixo)
        for label, valor in zip(rows["semestre"], rows["matriculas"]):
            slot = posicao.get(label)
            if slot is not None:
                serie[slot] = int(valor)
        series[str(componente)] = serie
    return eixo, series


def rodar_cenarios(instance, model, registry_path=None, pesos_base=None,
                   passes=30, seed=42, dados=None, semester="2019.2",
                   campus="Campus Central", cursos_integrais=None,
                   verbose=True):
    """Real timetable, optimised without preferences, optimised with them.

    The preference scenario runs with ``candidatos="integral"``: a turma keeps
    its shift unless **every** course requiring its component is declared
    integral, because a night cohort and a morning cohort are different
    students and moving the turma would break one of them.  With no course
    declared - the default - nothing crosses shifts at all, so a preference
    about a whole shift simply cannot be honoured and is reported as
    ``irredutivel`` rather than silently costed.
    """
    pesos_base = pesos_base or Pesos()
    cenarios = []

    real = np.asarray(instance.pattern_of_turma, dtype=np.int64)
    cenarios.append(Cenario(
        chave="real", nome="Horário real",
        descricao=f"O quadro efetivamente praticado na UFRN em {semester}.",
        assignment=real, candidatos=instance.candidatos,
    ))

    if verbose:
        print("\n> otimizando sem preferencias")
    sem = optimise(instance, model, max_passes=passes, seed=seed, verbose=False)
    cenarios.append(Cenario(
        chave="otim", nome="Otimizado",
        descricao=("Busca local sobre os padrões praticados, só choques: "
                   "cada turma migra para padrão de mesma carga e mesmo turno."),
        assignment=sem.assignment, pesos=pesos_base,
        candidatos=instance.candidatos,
    ))

    prefs = []
    if registry_path:
        prefs, problemas = load_registry(registry_path)
        if problemas:
            print(f"\n{len(problemas)} linhas invalidas no cadastro:")
            for linha, motivo in problemas:
                print(f"  linha {linha}: {motivo}")

    if prefs:
        if verbose:
            print("> montando a instancia com a regra de turno institucional")
        ampla = build_instance(dados, semester=semester, campus=campus,
                               candidatos=CANDIDATOS_INTEGRAL,
                               cursos_integrais=cursos_integrais,
                               matriculas_opcional=True)
        model_ampla = ConflictModel.from_instance(ampla)
        pm = PreferenceModel.build(ampla, prefs, pesos_base)
        if verbose:
            pm.describe()
            print("\n> otimizando com preferencias")
        com = optimise(ampla, model_ampla, max_passes=passes, seed=seed,
                       verbose=False, preferences=pm, pesos=pesos_base)

        # The widened run lives on its own instance, but the turma order is the
        # same (same filters, same file), so its assignment indexes the same
        # pattern catalogue only if the catalogues match.  They do - the
        # catalogue is the set of observed patterns and does not depend on the
        # candidate mode - but assert it rather than trust it.
        if list(ampla.patterns) != list(instance.patterns):
            raise RuntimeError(
                "o catalogo de padroes divergiu entre os dois modos de "
                "candidatos; o front nao pode indexar os dois cenarios"
            )
        if ampla.turma_ids != instance.turma_ids:
            raise RuntimeError("a ordem das turmas divergiu entre as instancias")

        relatorio = pm.breakdown(com.assignment)
        antes = pm.breakdown(np.asarray(ampla.pattern_of_turma))
        cenarios.append(Cenario(
            chave="pref", nome="Otimizado com preferências",
            descricao=(f"Mesma busca, agora com {len(prefs)} preferências de "
                       f"docentes cadastradas. Cada turma mantém o turno, "
                       f"exceto as de curso declarado integral; trocar de "
                       f"turno custa {pesos_base.troca_turno:g}."),
            assignment=com.assignment, pesos=pesos_base,
            candidatos=CANDIDATOS_INTEGRAL,
            preferencias={
                "regras": int(len(relatorio)),
                "atendidas_real": int(antes["atendida"].sum()),
                "atendidas": int(relatorio["atendida"].sum()),
                "irredutiveis": int(relatorio["irredutivel"].sum()),
                "por_tipo": {
                    tipo: {
                        "regras": int(len(g)),
                        "atendidas_real": int(antes.loc[g.index, "atendida"].sum()),
                        "atendidas": int(g["atendida"].sum()),
                        "violacoes": int(g["violacoes"].sum()),
                    }
                    for tipo, g in relatorio.groupby("tipo")
                },
            },
        ))
        # the widened instance is what the preference scenario was scored on
        cenarios[-1].custo = com.final_parts

    # métricas de conflito de todos os cenários, sempre no mesmo modelo
    for cenario in cenarios:
        cenario.metricas = model.breakdown(cenario.assignment)
    # custo dividido dos dois primeiros, no modelo sem preferências
    nb = Neighbourhood.build(instance, model, None, pesos_base)
    for cenario in cenarios[:2]:
        cenario.custo = cost_parts(nb, cenario.assignment)
    return cenarios


def turno_do_padrao(patterns, indice) -> str:
    """``"M"``, ``"T"``, ``"N"`` ou a combinação, para um padrão semanal."""
    turnos = sorted({sh.slot_parts(slot)[1] for slot in patterns[indice]},
                    key=lambda t: "MTN".index(t))
    return "".join(turnos)


def entidades(instance, dados):
    """As entidades que o front precisa além da turma: curso, docente, sala.

    Tudo vem dos dados abertos da UFRN - nada é gerado.  O que não existe na
    fonte fica ``None``, e a sala é o caso crítico: ``local`` é texto livre e
    sem capacidade, então a capacidade vem do cruzamento já feito em
    ``salas_estimadas.csv`` quando ele está disponível, marcada como estimada.
    """
    dados = Path(dados)

    cursos_frame = pd.read_csv(
        dados / "cursos-de-graduacao.csv",
        usecols=["id_curso", "nome", "turno", "grau_academico",
                 "modalidade_educacao", "unidade_responsavel"],
        **CSV_KWARGS,
    ).drop_duplicates("id_curso")
    cursos = {
        str(r.id_curso): {
            "nome": r.nome,
            "turno": r.turno,
            "grau": r.grau_academico,
            "modalidade": r.modalidade_educacao,
            "unidade": r.unidade_responsavel,
        }
        for r in cursos_frame.itertuples()
    }

    por_componente = cursos_por_componente(dados)
    cursos_da_turma = [
        sorted(por_componente.get(componente, set()))
        for componente in instance.component_ids
    ]

    docentes: dict = {}
    caminho = dados / "docentes.csv"
    if caminho.exists():
        frame = pd.read_csv(
            caminho,
            usecols=["siape", "nome", "formacao", "lotacao",
                     "tipo_jornada_trabalho", "categoria"],
            **CSV_KWARGS,
        ).drop_duplicates("siape")
        usados = {str(s) for s in instance.teacher_ids}
        for r in frame.itertuples():
            if str(r.siape) in usados:
                docentes[str(r.siape)] = {
                    "nome": r.nome,
                    "formacao": r.formacao,
                    "lotacao": r.lotacao,
                    "jornada": r.tipo_jornada_trabalho,
                    "categoria": r.categoria,
                }

    salas: dict = {}
    estimadas = dados.parent / "salas_estimadas.csv"
    if estimadas.exists():
        frame = pd.read_csv(estimadas, dtype=str)
        colunas = {c.lower(): c for c in frame.columns}
        codigo = colunas.get("sala") or colunas.get("codigo") or list(frame)[0]
        capacidade = colunas.get("capacidade") or colunas.get("capacidade_estimada")
        for r in frame.itertuples(index=False):
            linha = dict(zip(frame.columns, r))
            cap = linha.get(capacidade) if capacidade else None
            salas[str(linha[codigo])] = {
                "capacidade": int(float(cap)) if cap not in (None, "", "nan") else None,
                "fonte": "estimada (maximo entre matricula observada e vaga declarada)",
            }
    return cursos, cursos_da_turma, docentes, salas


def montar(instance, model, cenarios, dados, demanda_dir):
    """The ``window.UFRN_DATA`` payload, as a plain dict."""
    turmas_raw = pd.read_csv(
        Path(dados) / f"turmas-{instance.semester}.csv",
        usecols=["id_turma", "local", "capacidade_aluno", "total_solicitacoes",
                 "codigo_turma"], **CSV_KWARGS,
    ).drop_duplicates("id_turma").set_index("id_turma")

    def campo(turma_id, coluna):
        if turma_id in turmas_raw.index:
            valor = turmas_raw.at[turma_id, coluna]
            return None if pd.isna(valor) else valor
        return None

    cursos, cursos_da_turma, docentes, salas = entidades(instance, dados)

    conflitos = {c.chave: conflitos_por_turma(model, c.assignment) for c in cenarios}

    turmas = []
    for i, turma_id in enumerate(instance.turma_ids):
        vagas = campo(turma_id, "capacidade_aluno")
        solicitacoes = campo(turma_id, "total_solicitacoes")
        linha = {
            "id": turma_id,
            "cod": campo(turma_id, "codigo_turma"),
            "n": instance.component_names[i],
            "comp": str(instance.component_ids[i]),
            "d": [str(instance.teacher_ids[t]) for t in instance.turma_teachers[i]],
            "l": campo(turma_id, "local"),
            "c": int(vagas) if vagas and str(vagas).isdigit() else None,
            "m": int(instance.turma_demand[i]),
            "sol": int(solicitacoes) if solicitacoes and str(solicitacoes).isdigit() else None,
            "a": int(instance.turma_n_aulas[i]),
            # turno praticado, derivado do proprio padrao semanal
            "t": turno_do_padrao(instance.patterns, instance.pattern_of_turma[i]),
            "cursos": cursos_da_turma[i],
        }
        for c in cenarios:
            linha[f"p_{c.chave}"] = int(c.assignment[i])
            linha[f"x_{c.chave}"] = int(conflitos[c.chave][i])
        # nomes legados, para um index.html anterior a este gerador
        linha["pr"] = linha["p_real"]
        linha["xr"] = linha["x_real"]
        if "p_otim" in linha:
            linha["po"] = linha["p_otim"]
            linha["xo"] = linha["x_otim"]
        turmas.append(linha)

    eixo, demanda = painel_demanda(demanda_dir, instance.component_ids)

    payload = {
        "semestre": instance.semester,
        "campus": "Campus Central",
        "geradoPor": "uctp.frontend_data",
        "slotLabels": [sh.slot_label(i) for i in range(instance.n_slots)],
        "dias": [sh.WEEKDAYS[d] for d in sorted(sh.WEEKDAYS)],
        "periodos": [f"{turno}{p}"
                     for turno in ("M", "T", "N")
                     for p in range(1, sh.PERIODS_PER_SHIFT[turno] + 1)],
        "padroes": [list(p) for p in instance.patterns],
        "turmas": turmas,
        "cenarios": [
            {
                "chave": c.chave,
                "nome": c.nome,
                "descricao": c.descricao,
                "candidatos": c.candidatos,
                "pesos": (c.pesos.__dict__ if c.pesos else None),
                "metricas": c.metricas,
                "custo": c.custo,
                "preferencias": c.preferencias or None,
            }
            for c in cenarios
        ],
        # legado: o index.html atual le metricas.real e metricas.otim
        "metricas": {
            "real": next(c.metricas for c in cenarios if c.chave == "real"),
            "otim": next((c.metricas for c in cenarios if c.chave == "otim"),
                         next(c.metricas for c in cenarios if c.chave == "real")),
        },
        "cursos": cursos,
        "docentes": docentes,
        "salas": salas,
        "notas": list(instance.notes),
        "semestres": eixo,
        "demanda": demanda,
        "compNome": {
            str(cid): nome
            for cid, nome in zip(instance.component_ids, instance.component_names)
        },
    }
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", default="data_ufrn/bruto",
                        help="pasta dos CSVs brutos da UFRN")
    parser.add_argument("--demanda", default="data_ufrn/demanda",
                        help="pasta dos agregados demanda-AAAA.S.csv")
    parser.add_argument("--semestre", default="2019.2")
    parser.add_argument("--campus", default="Campus Central")
    parser.add_argument("--preferencias", default=None, metavar="CSV",
                        help="cadastro de preferencias; sem ele, so dois cenarios")
    parser.add_argument("--out", default="frontend/data.js")
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--peso-troca-turno", type=float, default=None,
                        help="preco de mudar o turno de uma turma (padrao 3)")
    parser.add_argument("--cursos-integrais", default=None, metavar="CSV",
                        help="cadastro dos cursos integrais; sem ele, nenhuma "
                             "turma troca de turno")
    args = parser.parse_args(argv)

    pesos = Pesos() if args.peso_troca_turno is None else Pesos(
        troca_turno=args.peso_troca_turno
    )

    instance = build_instance(args.dados, semester=args.semestre,
                              campus=args.campus, matriculas_opcional=True)
    instance.describe()
    model = ConflictModel.from_instance(instance)

    cenarios = rodar_cenarios(
        instance, model, registry_path=args.preferencias, pesos_base=pesos,
        passes=args.passes, seed=args.seed, dados=args.dados,
        semester=args.semestre, campus=args.campus,
        cursos_integrais=args.cursos_integrais,
    )

    print("\nCENARIOS")
    for c in cenarios:
        m = c.metricas
        print(f"  {c.nome}")
        print(f"    curriculares {m['curriculum_pairs']:>6,} | "
              f"docente {m['teacher_pairs']:>6,} | "
              f"co-matricula {m['coenroll_pairs']:>6,}")
        if c.custo:
            print(f"    custo {c.custo}")
        if c.preferencias:
            p = c.preferencias
            print(f"    preferencias {p['atendidas_real']} -> {p['atendidas']} "
                  f"de {p['regras']} ({p['irredutiveis']} irredutiveis)")

    payload = montar(instance, model, cenarios, args.dados, args.demanda)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    corpo = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    out.write_text(f"window.UFRN_DATA={corpo};\n", encoding="utf-8")
    print(f"\n{out.resolve()}  ({out.stat().st_size / 1e6:.2f} MB)")
    print(f"  {len(payload['turmas']):,} turmas | {len(payload['padroes'])} padroes | "
          f"{len(payload['cenarios'])} cenarios | "
          f"{len(payload['semestres'])} semestres de demanda "
          f"({payload['semestres'][0]} a {payload['semestres'][-1]})"
          if payload["semestres"] else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
