"""Selection of the stratified multi-department sample.

The spec reads "turmas e matrículas filtradas pelo departamento" but names no
department.  Measurement showed that **no single department sustains the
factorial**: with an absolute |ACF1| >= 0.5 cut, none of the 209 units reaches
30 components in all four B x C cells, and the largest units by volume (FACISA,
Artes) have zero or one component in the high-autocorrelation cell, which would
leave H1b untestable.

So the department filter is applied as **stratification, not exclusion**: every
unit that supports all four cells enters the sample, and the unit becomes a
blocking factor.  This mirrors the idiom the Proposta already uses for
ITC2019 - an intentional, stratified sample whose inclusion criteria are
registered in advance.

Criteria registered here (declared, auditable, reproducible from the data):

* component offered in at least ``MIN_SEMESTERS`` semesters (spec §5.1);
* the component's factor C is assignable, i.e. ACF1 is computable;
* the unit has at least ``MIN_CELL`` such components in **each** of the four
  B x C cells.

The counts in the paragraph above were measured while §5.3 (annual resampling of
alternating offer) was not being applied, which left ACF1 uncomputable for most
alternating series.  With §5.3 in place the same criteria admit many more
components, so the ``|ACF1|`` median that splits factor C moves too - and that
threshold, being an implementation choice the spec does not fix, has to be
reported with the date it was set.

``python -m demanda.amostra`` writes the sample and prints the audit trail.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .series import attach_department, build_series, features_frame, load_panel

#: Minimum components per B x C cell for a unit to enter the sample.
MIN_CELL = 15
#: Units without a catalogue entry cannot be stratified by department.
UNKNOWN_UNIT = "(sem catalogo)"


def factor_c(features: pd.DataFrame, threshold: float | None = None):
    """Assign factor C, and say which components cannot receive a level.

    ``threshold`` is the |ACF1| cut separating low from high autocorrelation.
    The spec fixes no value; ``None`` uses the median of the computable ACF1,
    which is a median split by construction rather than a tuned constant.
    """
    assignable = features["acf1"].notna()
    if threshold is None:
        threshold = float(features.loc[assignable, "acf1"].abs().median())
    level = pd.Series(pd.NA, index=features.index, dtype="object")
    level[assignable] = np.where(
        features.loc[assignable, "acf1"].abs() >= threshold, "alta", "baixa"
    )
    return level, threshold


def cell_counts(features: pd.DataFrame) -> pd.DataFrame:
    """Components per unit per B x C cell."""
    table = features.pivot_table(
        index="unidade_responsavel",
        columns=["bloco_historico", "regime_serie"],
        values="id_componente",
        aggfunc="count",
        fill_value=0,
    )
    table.columns = [f"{b}_{c}" for b, c in table.columns]
    for column in ("curto_alta", "curto_baixa", "longo_alta", "longo_baixa"):
        if column not in table.columns:
            table[column] = 0
    table = table[["curto_alta", "curto_baixa", "longo_alta", "longo_baixa"]]
    table["total"] = table.sum(axis=1)
    table["menor_celula"] = table.drop(columns="total").min(axis=1)
    return table.sort_values("menor_celula", ascending=False)


def select(features: pd.DataFrame, min_cell: int = MIN_CELL):
    """Apply the registered criteria and return ``(sample, units, counts)``."""
    eligible = features[
        (features["unidade_responsavel"] != UNKNOWN_UNIT)
        & features["regime_serie"].notna()
    ].copy()
    counts = cell_counts(eligible)
    units = counts.index[counts["menor_celula"] >= min_cell].tolist()
    sample = eligible[eligible["unidade_responsavel"].isin(units)].copy()
    return sample, units, counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demanda", default="data_ufrn/demanda")
    parser.add_argument("--out", default="data_ufrn/amostra.csv")
    parser.add_argument("--min-cell", type=int, default=MIN_CELL)
    parser.add_argument("--acf-threshold", type=float, default=None,
                        help="|ACF1| cut; default = median of the computable ACF1")
    args = parser.parse_args(argv)

    panel = attach_department(load_panel(args.demanda))
    features = features_frame(build_series(panel))

    level, threshold = factor_c(features, args.acf_threshold)
    features["regime_serie"] = level

    sample, units, counts = select(features, args.min_cell)

    print("CRITERIOS REGISTRADOS")
    print(f"  inclusao ................ >= 4 semestres de oferta (spec 5.1)")
    print(f"  fator C ................. |ACF1| >= {threshold:.4f} "
          f"({'mediana dos computaveis' if args.acf_threshold is None else 'valor fixado'})")
    print(f"  celula minima por unidade >= {args.min_cell} componentes nas 4 celulas")
    print(f"\n  componentes com >=4 semestres ......... {len(features):,}")
    print(f"  com fator C atribuivel ............... "
          f"{int(features['regime_serie'].notna().sum()):,} "
          f"({100 * features['regime_serie'].notna().mean():.0f}%)")
    print(f"  unidades selecionadas ................ {len(units)} de {len(counts)}")
    print(f"  componentes na amostra ............... {len(sample):,}")

    # §5.3 puts the alternating-offer components on an annual basis; how many
    # ended up there, and how much of the factor-C coverage that buys, is the
    # audit trail for the rule having been applied at all.
    print("\nBASE DE CADA SERIE (spec 5.3)")
    base_audit = (
        features.assign(atribuivel=features["regime_serie"].notna())
        .groupby("base")["atribuivel"]
        .agg(componentes="size", com_fator_c="sum", taxa="mean")
    )
    print(base_audit.to_string())
    print("\n  na amostra selecionada:")
    print(sample["base"].value_counts().to_string())

    print("\nCELULAS POR UNIDADE SELECIONADA")
    print(counts.loc[units].to_string())

    print("\nAMOSTRA CONSOLIDADA (B x C)")
    print(pd.crosstab(sample["bloco_historico"], sample["regime_serie"]).to_string())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False, encoding="utf-8-sig")
    counts.to_csv(out.with_name("celulas_por_unidade.csv"), encoding="utf-8-sig")
    print(f"\nAmostra escrita em {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
