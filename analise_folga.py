"""Folga entre o Random Forest e o naive na Etapa 1.

Pergunta: o quase empate no rank medio esconde um grupo de componentes em que o Random Forest
vale a pena?

    folga = (MAE do naive - MAE do Random Forest) / MAE do naive

Folga positiva: o Random Forest errou menos. Folga de 0,20: errou 20% menos.

Analise exploratoria, feita depois do trabalho final. A autocorrelacao (acf1) que separa os grupos
usa o historico completo, inclusive o periodo de teste; por isso os grupos descrevem o resultado,
mas ainda nao servem como regra para escolher o modelo.

Uso: python analise_folga.py
"""
import math
from pathlib import Path

import pandas as pd

DADOS = Path(__file__).resolve().parent / "CSV_dos_dados"
SAIDA = DADOS / "analise_folga_grupos.csv"
FOLGA_MINIMA = 0.20
FRACAO_EXTREMOS = 0.01


def montar_tabela(resultados, amostra):
    """Uma linha por componente: MAE dos dois metodos, folga e grupo de autocorrelacao."""
    mae = resultados.pivot(index="id_componente", columns="metodo", values="mae")
    tabela = mae[["naive", "random_forest"]].join(amostra.set_index("id_componente")["acf1"])
    if tabela.isna().any().any():
        raise ValueError("ha componente sem MAE ou sem acf1")
    diferenca = tabela["naive"] - tabela["random_forest"]
    tabela["ganho"] = diferenca
    # Com MAE zero no naive a folga relativa nao existe: fica ausente e nao conta como folga.
    tabela["folga"] = diferenca / tabela["naive"].where(tabela["naive"] > 0)
    tabela["zigue_zague"] = tabela["acf1"] < 0
    return tabela


def resumir(tabela):
    """Resumo de um grupo de componentes."""
    return {
        "componentes": len(tabela),
        "rf_vence_pct": 100 * (tabela["ganho"] > 0).mean(),
        "rf_vence_com_folga_pct": 100 * (tabela["folga"] >= FOLGA_MINIMA).mean(),
        "mae_medio_rf": tabela["random_forest"].mean(),
        "mae_medio_naive": tabela["naive"].mean(),
        "mae_mediano_rf": tabela["random_forest"].median(),
        "mae_mediano_naive": tabela["naive"].median(),
    }


def sem_extremos(tabela):
    """Retira o 1% de componentes em que o Random Forest mais ganhou, em alunos."""
    n = math.ceil(FRACAO_EXTREMOS * len(tabela))
    return tabela.drop(tabela["ganho"].nlargest(n).index)


def analisar(tabela):
    """Compara todos os componentes e os dois grupos, com e sem os casos extremos."""
    linhas = []
    for recorte, dados in (("completo", tabela), ("sem_extremos", sem_extremos(tabela))):
        grupos = (("todos", dados),
                  ("zigue_zague", dados[dados["zigue_zague"]]),
                  ("demais", dados[~dados["zigue_zague"]]))
        linhas += [{"recorte": recorte, "grupo": nome, **resumir(g)} for nome, g in grupos]
    return pd.DataFrame(linhas)


def main():
    resultados = pd.read_csv(DADOS / "dados_etapa1_resultados.csv", encoding="utf-8-sig")
    amostra = pd.read_csv(DADOS / "dados_etapa1_amostra.csv", encoding="utf-8-sig")
    resumo = analisar(montar_tabela(resultados, amostra)).round(3)
    resumo.to_csv(SAIDA, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"Folga minima: {FOLGA_MINIMA:.0%}. Zigue-zague: acf1 < 0.\n")
    print(resumo.to_string(index=False))


if __name__ == "__main__":
    main()
