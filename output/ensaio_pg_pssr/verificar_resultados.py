"""Independent verification using exported CSVs and ordinary Python sets."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dados_ufrn'

def inputs(path):
    domains = pd.read_csv(path/'dominios.csv')
    edges = pd.read_csv(path/'arestas_internas.csv')
    patterns = pd.read_csv(path/'padroes.csv').set_index('pattern').slots.map(
        lambda s: set(map(int, s.split('|')))).to_dict()
    return domains, edges, patterns

domains, edges, patterns = inputs(DATA)
results = pd.read_csv(DATA/'resultados.csv')
solutions = pd.read_csv(DATA/'solucoes.csv')
assert len(results) == 120 and len(solutions) == 4800
assert results.groupby('arm').size().eq(30).all()
assert results.evaluations.eq(6000).all()
assert results[['eval_construction','eval_evolution','eval_repair','eval_local']].sum(axis=1).eq(results.evaluations).all()
lookup = domains.set_index(['turma','pattern'])
for (arm,seed), solution in solutions.groupby(['arm','seed']):
    assignment = solution.set_index('turma').pattern.to_dict()
    score = {'C':0., 'H':0., 'G':0.}
    for turma,pattern in assignment.items():
        row = lookup.loc[(turma,pattern)]
        for name in score:
            score[name] += row[name+'_boundary']
    for _,edge in edges.iterrows():
        if patterns[assignment[int(edge.turma_a)]] & patterns[assignment[int(edge.turma_b)]]:
            score[edge.kind] += edge.weight
    reported = results[(results.arm==arm)&(results.seed==seed)].iloc[0]
    assert score['C'] == reported.C_p and score['H'] == reported.H and score['G'] == reported.coenroll_pairs
    assert bool(reported.valid) == (score['H']==0)

# Check the diagnostic selection by exact backtracking on its teacher CSP.
old_domains, old_edges, old_patterns = inputs(ROOT/'dados')
choices = {int(k):g.pattern.tolist() for k,g in old_domains[old_domains.H_boundary==0].groupby('turma')}
adj = {k:set() for k in choices}
for _,edge in old_edges[old_edges.kind=='H'].iterrows():
    a,b=int(edge.turma_a),int(edge.turma_b)
    adj[a].add(b); adj[b].add(a)
nodes = 0
def feasible(assignment):
    global nodes
    nodes += 1
    if len(assignment)==len(choices): return True
    options = {k:[v for v in values if all(not(old_patterns[v]&old_patterns[assignment[j]])
                 for j in adj[k] if j in assignment)] for k,values in choices.items() if k not in assignment}
    k=min(options,key=lambda t:len(options[t]))
    return any(feasible(assignment|{k:v}) for v in options[k])
initial_feasible = feasible({})
assert not initial_feasible

forecast = pd.read_csv(DATA/'turmas_previsoes.csv').drop_duplicates('component')
training = pd.read_csv(DATA/'treino_ridge.csv', dtype={'target_semester':str})
assert training.target_semester.max() == '2019.1'
assert (training.target_semester < '2019.2').all()
report = dict(verified_runs=len(results),evaluations=int(results.evaluations.sum()),
              all_scores_recomputed=True,all_final_solutions_teacher_feasible=bool(results.valid.all()),
              initial_selection_teacher_feasible=initial_feasible,exact_search_nodes=nodes,
              unique_forecast_components=len(forecast),forecast_MAE=float(np.abs(forecast.predicted-forecast.actual_enrollment).mean()),
              forecast_RMSE=float(np.sqrt(np.mean((forecast.predicted-forecast.actual_enrollment)**2))),
              data_origin='Observed UFRN; no fabricated enrollment or synthetic histories')
(DATA/'verificacao.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
for arm,g in results.groupby('arm',sort=False):
    print(arm,'median Cp=',g.C_p.median(),'median coenroll=',g.coenroll_pairs.median(),
          'restricted mean=',g.restricted_evaluations.mean(),'median seconds=',g.seconds.median())
