"""Statistical analysis of the five-method comparison (Resumo §5.6).

Plan fixed by the spec:

* Friedman over the ranks of the five methods across curricular components,
  requiring a valid result from all five in every component included;
* post-hoc by Nemenyi **or** paired Wilcoxon with Holm correction;
* components whose fit failed are *not* discarded - they concentrate in the
  short-history block and dropping them would bias the test against H1a.

Ranking note: within one component MASE is MAE divided by a constant, so the
two induce **identical ranks**.  The Friedman result on MAE is therefore also
the Friedman result on MASE; RMSE and MAPE are ranked separately because they
are not monotone transforms of MAE.

The hypotheses are read off the stratified tables: H1a in the short-history
block, H1b in the high-autocorrelation block, H1c in the long-history block.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METHODS = ["naive", "media_movel", "regressao_linear", "sarima", "random_forest"]
ALPHA = 0.05


def pivot(results: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """Components x methods matrix, keeping only complete rows."""
    table = results.pivot_table(
        index="id_componente", columns="metodo", values=metric, aggfunc="first"
    )
    missing = [m for m in METHODS if m not in table.columns]
    if missing:
        raise ValueError(f"Metodos ausentes nos resultados: {missing}")
    table = table[METHODS]
    complete = table.dropna()
    return complete


def average_ranks(table: pd.DataFrame) -> pd.Series:
    """Mean rank of each method (1 = best) across components."""
    return table.rank(axis=1).mean().sort_values()


def friedman(table: pd.DataFrame) -> dict:
    if len(table) < 2:
        return {"n": len(table), "statistic": float("nan"), "p": float("nan")}
    statistic, p_value = stats.friedmanchisquare(*[table[m] for m in METHODS])
    return {"n": int(len(table)), "statistic": float(statistic), "p": float(p_value)}


def nemenyi_critical_difference(n_methods: int, n_blocks: int, alpha: float = ALPHA) -> float:
    """Critical difference for the Nemenyi test at ``alpha`` (two-tailed).

    ``q`` values are the studentised range statistic divided by sqrt(2), the
    tabulation Demsar uses; only the entry for five methods is needed here.
    """
    q_alpha = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}.get(n_methods)
    if q_alpha is None or n_blocks == 0:
        return float("nan")
    return float(
        q_alpha * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_blocks))
    )


def wilcoxon_holm(table: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """All pairwise paired Wilcoxon tests, Holm-corrected, with Rosenthal's r."""
    rows = []
    for left, right in itertools.combinations(METHODS, 2):
        a, b = table[left].to_numpy(float), table[right].to_numpy(float)
        differences = a - b
        if np.allclose(differences, 0):
            rows.append(
                {"a": left, "b": right, "p": 1.0, "z": 0.0, "r": 0.0,
                 "mediana_dif": 0.0}
            )
            continue
        try:
            statistic, p_value = stats.wilcoxon(a, b, zero_method="wilcox")
        except ValueError:
            rows.append(
                {"a": left, "b": right, "p": float("nan"), "z": float("nan"),
                 "r": float("nan"), "mediana_dif": float(np.median(differences))}
            )
            continue
        n_effective = int(np.sum(differences != 0))
        # Normal approximation of the signed-rank statistic, for Rosenthal's r.
        mean = n_effective * (n_effective + 1) / 4.0
        sd = np.sqrt(n_effective * (n_effective + 1) * (2 * n_effective + 1) / 24.0)
        z = (statistic - mean) / sd if sd > 0 else 0.0
        rows.append(
            {
                "a": left, "b": right, "p": float(p_value), "z": float(z),
                "r": float(abs(z) / np.sqrt(n_effective)) if n_effective else float("nan"),
                "mediana_dif": float(np.median(differences)),
                # The median difference is a bad direction label: ties can make
                # it exactly zero while one method still wins far more often.
                # Count wins instead (lower error = win).
                "vitorias_a": int((differences < 0).sum()),
                "vitorias_b": int((differences > 0).sum()),
                "empates": int((differences == 0).sum()),
            }
        )

    frame = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    # Holm-Bonferroni over the family of pairwise comparisons.
    m = len(frame)
    adjusted, running = [], 0.0
    for index, p_value in enumerate(frame["p"]):
        value = (m - index) * p_value
        running = max(running, value)
        adjusted.append(min(1.0, running))
    frame["p_holm"] = adjusted
    frame["significativo"] = frame["p_holm"] < alpha
    return frame


def report_block(results: pd.DataFrame, features: pd.DataFrame, metric: str,
                 label: str, mask=None) -> dict:
    subset = results
    if mask is not None:
        keep = set(features.loc[mask, "id_componente"])
        subset = results[results["id_componente"].isin(keep)]
    table = pivot(subset, metric)
    if len(table) < 5:
        print(f"\n### {label}: apenas {len(table)} componentes completos, sem teste")
        return {}

    ranks = average_ranks(table)
    test = friedman(table)
    cd = nemenyi_critical_difference(len(METHODS), len(table))

    print(f"\n### {label}  (n = {test['n']} componentes, metrica = {metric})")
    print("  rank medio (1 = melhor):")
    for method, rank in ranks.items():
        print(f"    {method:<18} {rank:.3f}")
    print(f"  Friedman: chi2 = {test['statistic']:.2f}, p = {test['p']:.3g}")
    print(f"  Nemenyi CD (alpha={ALPHA}) = {cd:.3f}"
          f"  -> diferenca de rank abaixo disso nao e significativa")

    pairs = wilcoxon_holm(table)
    significant = pairs[pairs["significativo"]]
    print(f"  Wilcoxon+Holm: {len(significant)} de {len(pairs)} pares significativos")
    for row in significant.itertuples():
        better, worse = (
            (row.a, row.b) if row.vitorias_a >= row.vitorias_b else (row.b, row.a)
        )
        wins = max(row.vitorias_a, row.vitorias_b)
        losses = min(row.vitorias_a, row.vitorias_b)
        print(
            f"    {better} melhor que {worse}: {wins}x{losses} "
            f"({row.empates} empates), p_holm = {row.p_holm:.3g}, r = {row.r:.3f}"
        )
    return {"ranks": ranks, "friedman": test, "cd": cd, "pairs": pairs}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", default="data_ufrn/resultados/resultados_por_componente.csv")
    parser.add_argument("--amostra", default="data_ufrn/amostra.csv")
    parser.add_argument("--metric", default="mae", choices=["mae", "rmse", "mape", "mase"])
    parser.add_argument("--out", default=None,
                        help="destino dos ranks; por omissao, a pasta de --resultados")
    args = parser.parse_args(argv)

    # The ranks belong next to the results they came from.  A fixed default
    # silently overwrote the ranks of a previous run whenever --resultados
    # pointed somewhere else, which is how one run's table ended up describing
    # another run's numbers.
    if args.out is None:
        args.out = Path(args.resultados).parent

    results = pd.read_csv(args.resultados, dtype={"id_componente": str})
    features = pd.read_csv(args.amostra, dtype={"id_componente": str})
    features = features[features["id_componente"].isin(set(results["id_componente"]))]

    print("=" * 74)
    print(f"ANALISE ESTATISTICA - metrica primaria de ranqueamento: {args.metric}")
    print("=" * 74)

    tiers = results[results["metodo"] == "sarima"]["sarima_tier"].value_counts()
    print(f"\nFallback SARIMA registrado por componente: {tiers.to_dict()}")

    blocks = {
        "GLOBAL": None,
        "H1a - historico CURTO": features["bloco_historico"] == "curto",
        "H1c - historico LONGO": features["bloco_historico"] == "longo",
        "H1b - autocorrelacao ALTA": features["regime_serie"] == "alta",
        "contraste - autocorrelacao BAIXA": features["regime_serie"] == "baixa",
    }
    collected = {}
    for label, mask in blocks.items():
        collected[label] = report_block(results, features, args.metric, label, mask)

    out = Path(args.out)
    rows = []
    for label, data in collected.items():
        if not data:
            continue
        for method, rank in data["ranks"].items():
            rows.append(
                {
                    "bloco": label, "metodo": method, "rank_medio": rank,
                    "n": data["friedman"]["n"], "friedman_p": data["friedman"]["p"],
                    "nemenyi_cd": data["cd"],
                }
            )
    pd.DataFrame(rows).to_csv(out / f"ranks_{args.metric}.csv",
                              index=False, encoding="utf-8-sig")
    print(f"\nRanks escritos em {(out / f'ranks_{args.metric}.csv').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
