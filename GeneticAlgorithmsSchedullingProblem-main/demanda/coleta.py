"""Collect the per-component enrollment demand series from the UFRN open data.

Target (Resumo, §3): "uma série de matrículas por semestre" for each curricular
component, across every level (médio, técnico, graduação, pós-graduação).

One semester needs two files: ``turmas-<sem>`` maps turma -> component, and
``matriculas-<sem>`` holds one row per (turma, student, grading unit).  The
matriculas files are ~70 MB each and there are ~38 of them, so this module
downloads one semester at a time, writes a small aggregate, and deletes the raw
file.  Aggregates already on disk are skipped, which makes the run resumable.

Resource filenames are inconsistent across years (``matriculas-2021-2.csv`` vs
``matricula-componente-20206.csv``), so semesters are resolved from the CKAN
resource *name* ("Matrículas de 2021.2"), never from the filename.

    python -m demanda.coleta --out data_ufrn
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

CKAN = "https://dados.ufrn.br/api/3/action/package_show?id={}"
CSV_KWARGS = dict(sep=";", dtype=str, encoding="utf-8")

#: Extra emergency terms created during the pandemic; they break the
#: even/odd parity that period-2 seasonality assumes, so they are kept but
#: flagged (see ``semester_parts``).
EMERGENCY_TERMS = {"2020.5", "2020.6"}

_SEMESTER = re.compile(r"(20\d\d)[.\-](\d)")


def fetch_json(package: str, cache: Path) -> dict:
    """Download a CKAN ``package_show`` document (curl: the site's TLS chain
    is not accepted by the default Python/requests trust store)."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        subprocess.run(
            ["curl", "-sS", "-L", "-o", str(cache), CKAN.format(package)],
            check=True,
        )
    return json.loads(cache.read_text(encoding="utf-8"))


def resource_map(package_json: dict) -> dict:
    """``{"2019.2": url}`` built from the resource names, not the filenames."""
    found: dict = {}
    for resource in package_json["result"]["resources"]:
        if resource.get("format") != "CSV":
            continue
        match = _SEMESTER.search(resource.get("name", ""))
        if match:
            found[f"{match.group(1)}.{match.group(2)}"] = resource["url"]
    return found


def semester_parts(semester: str) -> dict:
    """Ordinal position, parity and emergency flag of a semester label."""
    year, period = semester.split(".")
    return {
        "semestre": semester,
        "ano": int(year),
        "periodo": int(period),
        # Parity drives the period-2 seasonality; the emergency terms have no
        # meaningful parity, so they get -1 and are identified by the flag.
        "paridade": int(period) if int(period) in (1, 2) else -1,
        "emergencial": int(semester in EMERGENCY_TERMS),
    }


def download(url: str, target: Path) -> None:
    subprocess.run(["curl", "-sS", "-L", "-o", str(target), url], check=True)


def _first_column(df: pd.DataFrame, *candidates: str) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def collect_semester(semester: str, turmas_url: str, matriculas_url: str,
                     out_dir: Path, work_dir: Path) -> Path | None:
    """Aggregate one semester to ``(component, semester) -> demand``."""
    target = out_dir / f"demanda-{semester}.csv"
    if target.exists():
        print(f"  {semester}: ja agregado, pulando")
        return target

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_turmas = work_dir / f"turmas-{semester}.csv"
    raw_matriculas = work_dir / f"matriculas-{semester}.csv"

    try:
        download(turmas_url, raw_turmas)
        turmas = pd.read_csv(raw_turmas, **CSV_KWARGS)
        turmas.columns = [c.strip().lower() for c in turmas.columns]

        component_col = _first_column(
            turmas, "id_componente_curricular", "id_componente"
        )
        if component_col is None or "id_turma" not in turmas.columns:
            print(f"  {semester}: turmas sem colunas esperadas, pulando")
            return None

        if "situacao_turma" in turmas.columns:
            turmas = turmas[turmas["situacao_turma"] != "EXCLUÍDA"]
        # One row per (turma, docente) in the source; collapse to the turma.
        turmas = turmas.drop_duplicates("id_turma")

        download(matriculas_url, raw_matriculas)
        header = pd.read_csv(raw_matriculas, nrows=0, **CSV_KWARGS)
        header.columns = [c.strip().lower() for c in header.columns]
        student_col = _first_column(header, "discente", "id_discente", "matricula")
        if student_col is None or "id_turma" not in header.columns:
            print(f"  {semester}: matriculas sem colunas esperadas, pulando")
            return None

        matriculas = pd.read_csv(
            raw_matriculas, usecols=["id_turma", student_col], **CSV_KWARGS
        )
        matriculas.columns = [c.strip().lower() for c in matriculas.columns]
        # One row per grading unit: the same student appears 2-4 times.
        matriculas = matriculas.drop_duplicates(["id_turma", student_col])

        per_turma = matriculas.groupby("id_turma").size().rename("matriculas")
        turmas = turmas.join(per_turma, on="id_turma")
        turmas["matriculas"] = turmas["matriculas"].fillna(0).astype(int)

        keep = {
            "nivel_ensino": "nivel_ensino",
            "campus_turma": "campus",
            "total_solicitacoes": "solicitacoes",
            "capacidade_aluno": "capacidade",
        }
        for source in list(keep):
            if source not in turmas.columns:
                keep.pop(source)

        turmas["solicitacoes_n"] = pd.to_numeric(
            turmas.get("total_solicitacoes"), errors="coerce"
        ).fillna(0)
        turmas["capacidade_n"] = pd.to_numeric(
            turmas.get("capacidade_aluno"), errors="coerce"
        ).fillna(0)

        grouped = turmas.groupby(component_col).agg(
            turmas_ofertadas=("id_turma", "nunique"),
            matriculas=("matriculas", "sum"),
            solicitacoes=("solicitacoes_n", "sum"),
            capacidade=("capacidade_n", "sum"),
            nivel_ensino=("nivel_ensino", "first")
            if "nivel_ensino" in turmas.columns else ("id_turma", "first"),
        ).reset_index().rename(columns={component_col: "id_componente"})

        for key, value in semester_parts(semester).items():
            grouped[key] = value

        out_dir.mkdir(parents=True, exist_ok=True)
        grouped.to_csv(target, index=False, encoding="utf-8")
        print(
            f"  {semester}: {len(grouped)} componentes, "
            f"{int(grouped['matriculas'].sum()):,} matriculas"
        )
        return target
    finally:
        for path in (raw_turmas, raw_matriculas):
            path.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data_ufrn/demanda")
    parser.add_argument("--work", default=None, help="scratch dir for raw downloads")
    parser.add_argument("--since", default="2007.1")
    parser.add_argument("--until", default="2025.2")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    work_dir = Path(args.work) if args.work else out_dir.parent / "_raw"
    meta_dir = out_dir.parent / "_meta"

    turmas = resource_map(fetch_json("turmas", meta_dir / "turmas.json"))
    matriculas = resource_map(
        fetch_json("matriculas-componentes", meta_dir / "matriculas.json")
    )

    # A serie por componente precisa dos DOIS arquivos: matriculas identifica a
    # turma, e so turmas mapeia turma -> componente.  Logo o painel nunca passa
    # do ultimo semestre com turmas publicado, mesmo que haja matriculas depois.
    ambos = sorted(set(turmas) & set(matriculas))
    semesters = [s for s in ambos if args.since <= s <= args.until]
    if not semesters:
        so_matriculas = sorted(set(matriculas) - set(turmas))
        print(f"nenhum semestre entre {args.since} e {args.until} tem turmas E "
              "matriculas.")
        if ambos:
            print(f"  disponiveis (os dois arquivos): {ambos[0]} a {ambos[-1]}")
        if so_matriculas:
            print(f"  com matriculas mas SEM turmas: {', '.join(so_matriculas)}"
                  " - sem o arquivo de turmas nao ha como saber o componente")
        return 0
    print(f"{len(semesters)} semestres com turmas e matriculas: "
          f"{semesters[0]} a {semesters[-1]}")

    for semester in semesters:
        try:
            collect_semester(
                semester, turmas[semester], matriculas[semester], out_dir, work_dir
            )
        except Exception as exc:
            print(f"  {semester}: FALHOU ({exc})")

    print(f"\nAgregados em {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
