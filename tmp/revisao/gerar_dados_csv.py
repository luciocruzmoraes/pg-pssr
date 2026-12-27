"""Monta os arquivos de dados da Etapa 1 que acompanham o texto final.

Fontes (não alteradas): data_ufrn/amostra_53.csv, data_ufrn/resultados_53/resultados_por_componente.csv
e data_ufrn/resultados_53/componentes_sem_ponto_avaliavel.csv.
Saída: output/dados/ (dois CSV em UTF-8 com BOM, para abrir no Excel, e um .xlsx com dicionário).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'GeneticAlgorithmsSchedullingProblem-main/data_ufrn'
OUT = ROOT / 'output/dados'
OUT.mkdir(parents=True, exist_ok=True)

amostra = pd.read_csv(SRC / 'amostra_53.csv', encoding='utf-8-sig')
res = pd.read_csv(SRC / 'resultados_53/resultados_por_componente.csv', encoding='utf-8-sig')
sem = pd.read_csv(SRC / 'resultados_53/componentes_sem_ponto_avaliavel.csv', encoding='utf-8-sig')

cols_amostra = ['id_componente', 'codigo', 'nome', 'unidade_responsavel', 'nivel_ensino',
                'bloco_historico', 'regime_serie', 'base', 'n_semestres', 'n_observacoes',
                'acf1', 'regime_oferta', 'oferta_alternada']
a = amostra[cols_amostra].copy()
a['avaliavel'] = a['id_componente'].isin(res['id_componente'])
a = a.merge(sem[['id_componente', 'motivo']], on='id_componente', how='left')
a['motivo_exclusao'] = a.pop('motivo').fillna('')

r = res[['id_componente', 'metodo', 'mae', 'rmse', 'mape', 'mase', 'n_teste', 'sarima_tier']]
r = a[['id_componente', 'codigo', 'bloco_historico', 'regime_serie', 'base']].merge(r, on='id_componente')

# conferências: as contagens do texto têm de sair destes arquivos
assert len(a) == 4300 and a['avaliavel'].sum() == 3660
assert len(r) == 18300 and r['id_componente'].nunique() == 3660
assert (a.loc[~a['avaliavel'], 'motivo_exclusao'] != '').all()

dicionario = pd.DataFrame([
    ('id_componente', 'Identificador do componente curricular no portal dados.ufrn.br'),
    ('codigo, nome', 'Código e nome do componente'),
    ('unidade_responsavel', 'Unidade acadêmica responsável (estrato da amostra)'),
    ('nivel_ensino', 'Graduação, técnico ou lato sensu'),
    ('bloco_historico', 'Fator B: curto (4 a 10 observações) ou longo (mais de 10)'),
    ('regime_serie', 'Fator C: autocorrelação baixa ou alta (|ACF1| abaixo ou acima de 0,2502)'),
    ('base', 'semestral, ou anual quando a oferta é alternada'),
    ('n_semestres, n_observacoes', 'Períodos com oferta e observações na base da série'),
    ('acf1', 'Autocorrelação de defasagem 1, calculada sobre o histórico completo'),
    ('avaliavel', 'Verdadeiro se há ponto de teste com janela de defasagens completa'),
    ('motivo_exclusao', 'Por que o componente não é avaliável (vazio quando é)'),
    ('metodo', 'naive, media_movel, sarima, regressao_linear (= Ridge, alfa = 1) ou random_forest'),
    ('mae, rmse, mape, mase', 'Erros de previsão no conjunto de teste do componente (alunos; MAPE em %)'),
    ('n_teste', 'Número de pontos de teste do componente'),
    ('sarima_tier', 'Ajuste efetivo do SARIMA: sarima, arima ou falha (contingência pelo último valor)'),
], columns=['coluna', 'descrição'])

a.to_csv(OUT / 'dados_etapa1_amostra.csv', index=False, encoding='utf-8-sig')
r.to_csv(OUT / 'dados_etapa1_resultados.csv', index=False, encoding='utf-8-sig')
with pd.ExcelWriter(OUT / 'dados_etapa1_ufrn.xlsx') as xw:
    dicionario.to_excel(xw, sheet_name='dicionario', index=False)
    a.to_excel(xw, sheet_name='amostra', index=False)
    r.to_excel(xw, sheet_name='resultados', index=False)
print('amostra:', len(a), 'avaliáveis:', int(a['avaliavel'].sum()), '| resultados:', len(r))
print(sorted(p.name for p in OUT.iterdir()))
