"""Compara o que reproduzir.ps1 regenerou com os resultados originais que vêm no pacote.

    python comparar.py

Nada é sobrescrito: os originais ficam nos caminhos de sempre e as reproduções em
pastas com sufixo _reproduzido.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
D = RAIZ / 'GeneticAlgorithmsSchedullingProblem-main' / 'data_ufrn'
P = RAIZ / 'output' / 'ensaio_pg_pssr'
falhas = 0


def linha(ok, texto):
    global falhas
    falhas += not ok
    print(f"[{'ok' if ok else 'DIFERE'}] {texto}")


def ler(p):
    return pd.read_csv(p, dtype={'id_componente': str}, encoding='utf-8-sig')


def comparar(nome, a, b, chave, numericas, tol=1e-9):
    if not b.exists():
        print(f'[--] {nome}: {b.relative_to(RAIZ)} não existe (etapa não executada)')
        return
    x, y = ler(a).sort_values(chave).reset_index(drop=True), ler(b).sort_values(chave).reset_index(drop=True)
    if len(x) != len(y) or list(x[chave].astype(str).values.ravel()) != list(y[chave].astype(str).values.ravel()):
        linha(False, f'{nome}: linhas diferentes ({len(x)} × {len(y)})')
        return
    outras = [c for c in x.columns if c not in numericas]
    iguais = all((x[c].astype(object).where(x[c].notna(), "").astype(str) == y[c].astype(object).where(y[c].notna(), "").astype(str)).all() for c in outras if c in y)
    num = all(np.allclose(x[c].astype(float), y[c].astype(float), rtol=0, atol=tol, equal_nan=True) for c in numericas)
    linha(iguais and num, f'{nome}: {len(x)} linhas, colunas textuais {"iguais" if iguais else "diferentes"}, '
                          f'numéricas {"iguais" if num else "diferentes"} (tolerância {tol})')


comparar('Etapa 1 · amostra estratificada', D / 'amostra_53.csv', D / 'amostra_reproduzida' / 'amostra_53.csv',
         ['id_componente'], ['media', 'desvio', 'acf1', 'acf2', 'forca_tendencia'])
comparar('Etapa 1 · erros por componente e método', D / 'resultados_53' / 'resultados_por_componente.csv',
         D / 'resultados_53_reproduzido' / 'resultados_por_componente.csv',
         ['id_componente', 'metodo'], ['mae', 'rmse', 'mape', 'mase'], tol=1e-6)
comparar('Etapa 1 · ranks médios (MAE)', D / 'resultados_53' / 'ranks_mae.csv',
         D / 'resultados_53_reproduzido' / 'ranks_mae.csv', ['bloco', 'metodo'],
         ['rank_medio', 'friedman_p', 'nemenyi_cd'], tol=1e-9)
comparar('Etapa 1 · ranks a partir dos resultados originais', D / 'resultados_53' / 'ranks_mae.csv',
         D / 'ranks_dos_originais' / 'ranks_mae.csv', ['bloco', 'metodo'],
         ['rank_medio', 'friedman_p', 'nemenyi_cd'], tol=1e-9)
for f in ('resultados.csv', 'solucoes.csv', 'turmas_previsoes.csv', 'treino_ridge.csv'):
    a = P / 'dados_ufrn' / f
    b = P / 'dados_ufrn_reproduzido' / f
    cols = pd.read_csv(a, nrows=0).columns
    chave = [c for c in ('arm', 'seed', 'turma', 'component', 'id_componente', 'semestre') if c in cols] or [cols[0]]
    tempo = [c for c in cols if c in ('seconds',)]
    if b.exists():
        x, y = pd.read_csv(a).drop(columns=tempo), pd.read_csv(b).drop(columns=tempo)
        linha(x.equals(y), f'Piloto · {f}: {len(x)} linhas' + (' (sem a coluna de tempo de relógio)' if tempo else ''))
    else:
        print(f'[--] Piloto · {f}: reprodução não executada')
print('\nTudo confere.' if not falhas else f'\n{falhas} comparação(ões) divergente(s).')
