"""Exploratory PG-PSSR pilot on observed UFRN data, never an ITC evaluator.

Run from the workspace root: .venv/Scripts/python.exe output/ensaio_pg_pssr/piloto_ufrn.py
Original inputs and historical forecasting results are not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'GeneticAlgorithmsSchedullingProblem-main'
sys.path.insert(0, str(REPO))
from uctp.ingest import build_instance
from uctp.evaluate import ConflictModel

PARAMS = dict(semester='2019.2', training_end='2019.1', max_turmas=40,
              max_candidates=20, min_training_rows=8, population=6, budget=6000,
              seeds=list(range(30)), epsilon=.15, tau=2., lambda_=2., gamma=.01,
              C_ref=100., crossover=.8, mutation=.2, local_trials=24,
              ridge_alpha=1., repair_mode='targeted_teacher_one_or_two_genes',
              common_observed_individual=True,
              sampling='observed_teacher_feasible_then_curricular_degree_desc_then_turma_id')
ARMS = {'estatico': (1., 0., 0.), 'heuristico': (.15, 0., 0.),
        'reforco_uniforme': (.15, 0., .01), 'pg_pssr_ridge': (.15, 2., .01)}

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def forecast(demand_dir):
    """Three-lag Ridge, no full-series attributes and no future files read."""
    files = sorted(p for p in demand_dir.glob('demanda-*.csv')
                   if p.stem.removeprefix('demanda-') <= PARAMS['training_end'])
    panel = pd.concat([pd.read_csv(p, dtype={'id_componente': str, 'semestre': str})
                       for p in files], ignore_index=True)
    calendar = sorted(panel['semestre'].unique())
    grid = panel.pivot(index='id_componente', columns='semestre', values='matriculas')
    grid = grid.reindex(columns=calendar)
    X, Y, training_rows, eligible = [], [], [], []
    for cid, row in grid.iterrows():
        y = row.to_numpy(float)
        count = 0
        for t in range(3, len(y)):
            if np.isfinite(y[t-3:t+1]).all():
                X.append(y[t-3:t]); Y.append(y[t]); count += 1
                training_rows.append((cid, calendar[t], *y[t-3:t], y[t]))
        if count >= PARAMS['min_training_rows'] and np.isfinite(y[-3:]).all():
            eligible.append((cid, y[-3:].copy(), count))
    if not eligible:
        raise ValueError('No course has the required pre-2019.2 lag window')
    model = Ridge(alpha=PARAMS['ridge_alpha']).fit(np.asarray(X), np.asarray(Y))
    p = np.maximum(0, model.predict(np.asarray([v[1] for v in eligible])))
    predictions = {v[0]: float(pred) for v, pred in zip(eligible, p)}
    return predictions, panel, training_rows, files, len(X)

class PilotModel:
    def __init__(self, instance, selected, predictions):
        self.instance, self.selected = instance, np.asarray(selected, dtype=int)
        self.n = len(selected)
        self.options = [np.asarray(instance.candidates[i], dtype=int) for i in selected]
        self.masks = ConflictModel.from_instance(instance).masks
        self.original = np.array([int(np.where(o == instance.pattern_of_turma[i])[0][0])
                                  for i, o in zip(selected, self.options)])
        p = np.asarray([predictions[str(instance.component_ids[i])] for i in selected])
        # Normalization across ALL forecastable offered components in this instance,
        # including boundary courses; the selected sample cannot change the scale.
        all_p = {str(c): predictions[str(c)] for c in instance.component_ids
                 if str(c) in predictions}
        denom = max(1., max(all_p.values()))
        self.z = p / denom
        self.z_all = np.asarray([predictions.get(str(c), 0.)/denom
                                 for c in instance.component_ids])
        self.boundary_missing_prediction = 0
        self.edges = {}
        self.unary = {}
        lookup = {int(g): k for k, g in enumerate(selected)}
        full = ConflictModel.from_instance(instance)
        for name, edges in [('C', full.curriculum), ('H', full.teacher), ('G', full.coenroll)]:
            rr, cc, ww = edges
            ir, ic, iw, iz = [], [], [], []
            unary = [np.zeros((len(o), 2)) for o in self.options]
            for a, b, w in zip(rr, cc, ww):
                aa, bb = lookup.get(int(a)), lookup.get(int(b))
                if aa is None and bb is None:
                    continue
                zsum = (self.z_all[a] + self.z_all[b])/2
                if name == 'G' and (str(instance.component_ids[a]) not in predictions or
                                    str(instance.component_ids[b]) not in predictions):
                    self.boundary_missing_prediction += 1
                if aa is not None and bb is not None:
                    ir.append(aa); ic.append(bb); iw.append(float(w)); iz.append(zsum)
                else:
                    k, fixed = (aa, b) if aa is not None else (bb, a)
                    overlaps = np.any(self.masks[self.options[k]] &
                                      self.masks[instance.pattern_of_turma[fixed]], axis=1)
                    unary[k][:, 0] += overlaps * w
                    unary[k][:, 1] += overlaps * w * zsum
            self.edges[name] = (np.asarray(ir, int), np.asarray(ic, int),
                                np.asarray(iw, float), np.asarray(iz, float))
            self.unary[name] = unary

    def score(self, x, lam, gamma):
        assigned = x >= 0
        safe = np.maximum(x, 0)
        masks = np.asarray([self.masks[o[v]] for o, v in zip(self.options, safe)])
        values = {}
        guided = 0.
        for name, (r, c, w, z) in self.edges.items():
            overlaps = np.any(masks[r] & masks[c], axis=1) & assigned[r] & assigned[c]
            base = sum(float(self.unary[name][k][safe[k], 0]) for k in np.flatnonzero(assigned))
            values[name] = float(np.dot(overlaps, w) + base)
            if name == 'G':
                extra = sum(float(self.unary[name][k][safe[k], 1])
                            for k in np.flatnonzero(assigned))
                guided = values[name] + lam*(float(np.dot(overlaps, w*z)) + extra)
        return values['H'], values['C']/PARAMS['C_ref'] + gamma*guided, values['C'], values['G']

def probabilities(delta, epsilon, tau):
    logits = -tau*np.asarray(delta, float)
    weights = np.exp(logits - logits.max())
    return epsilon/len(weights) + (1-epsilon)*weights/weights.sum()

def run_one(model, arm, seed, budget, population):
    epsilon, lam, gamma = ARMS[arm]
    rng = np.random.default_rng(seed)
    counts = Counter()
    best, best_score = None, None
    target = .9*model.score(model.original, 0, 0)[2]
    target_eval = None
    started = time.perf_counter()
    def evaluate(x, stage):
        nonlocal best, best_score, target_eval
        if sum(counts.values()) >= budget:
            raise StopIteration
        counts[stage] += 1
        score = model.score(x, lam, gamma)
        if np.all(x >= 0) and score[0] == 0:
            if best_score is None or score[2] < best_score[2]:
                best, best_score = x.copy(), score
            if target_eval is None and score[2] <= target:
                target_eval = sum(counts.values())
        return score
    def improve(x, score, stage, trials):
        # A fixed number of proposals is common to every configuration.
        for _ in range(trials):
            y = x.copy()
            if stage == 'repair':
                bad = [k for k in range(model.n) if model.unary['H'][k][x[k],0] > 0]
                r,c,_,_ = model.edges['H']
                masks = np.asarray([model.masks[o[v]] for o,v in zip(model.options,x)])
                active = np.any(masks[r] & masks[c], axis=1)
                bad = sorted(set(bad + r[active].tolist() + c[active].tolist()))
                if not bad:
                    break
                k = int(rng.choice(bad))
            else:
                k = int(rng.integers(model.n))
            y[k] = int(rng.integers(len(model.options[k])))
            if stage == 'repair' and rng.random() < .5:
                neighbours = np.unique(np.concatenate([c[r==k],r[c==k]]))
                if len(neighbours):
                    j = int(rng.choice(neighbours))
                    y[j] = int(rng.integers(len(model.options[j])))
            candidate = evaluate(y, stage)
            if candidate[:2] < score[:2]:
                x, score = y, candidate
        return x, score
    pool = []
    try:
        # Every configuration receives the same feasible observed timetable.
        # The guide changes the OTHER initial individuals and subsequent search.
        for individual in range(population):
            x = np.full(model.n, -1, int)
            for k, options in enumerate(model.options):
                if individual == 0:
                    x[k] = model.original[k]
                elif epsilon == 1:
                    x[k] = int(rng.integers(len(options)))
                else:
                    base = evaluate(x, 'construction')[1]
                    delta = []
                    for v in range(len(options)):
                        x[k] = v
                        delta.append(evaluate(x, 'construction')[1] - base)
                    x[k] = int(rng.choice(len(options), p=probabilities(delta, epsilon, PARAMS['tau'])))
            s = evaluate(x, 'evolution')
            # Repair proposals act only while teacher clashes remain. Domain
            # validity is maintained by encoding, not by an invented penalty.
            if s[0] > 0:
                x, s = improve(x, s, 'repair', 48)
            x, s = improve(x, s, 'local', PARAMS['local_trials'])
            pool.append((x, s))
        while True:
            def tournament():
                return min([pool[int(rng.integers(len(pool)))] for _ in range(3)], key=lambda v: v[1][:2])
            a, b = tournament()[0], tournament()[0]
            child = np.where(rng.random(model.n) < .5, a, b) if rng.random() < PARAMS['crossover'] else a.copy()
            if rng.random() < PARAMS['mutation']:
                k = int(rng.integers(model.n)); child[k] = int(rng.integers(len(model.options[k])))
            s = evaluate(child, 'evolution')
            if s[0] > 0:
                child, s = improve(child, s, 'repair', 48)
            child, s = improve(child, s, 'local', PARAMS['local_trials'])
            worst = max(range(len(pool)), key=lambda k: pool[k][1][:2])
            if s[:2] < pool[worst][1][:2]:
                pool[worst] = (child, s)
    except StopIteration:
        pass
    if best is None:
        current = min(pool, key=lambda v: v[1][:2]) if pool else (model.original, model.score(model.original, lam, gamma))
        # If no valid solution was visited, report an invalid result. Do not
        # count the source timetable as a searched solution after budget expiry.
        best, best_score = current[0], current[1]
        valid = False
    else:
        valid = True
    row = dict(arm=arm, seed=seed, valid=valid, C_p=best_score[2], H=best_score[0],
               coenroll_pairs=best_score[3], target=target, hit=target_eval is not None,
               restricted_evaluations=target_eval if target_eval is not None else budget,
               evaluations=sum(counts.values()), seconds=time.perf_counter()-started,
               **{f'eval_{s}': counts[s] for s in ['construction', 'repair', 'local', 'evolution']})
    return row, best

def self_test():
    q = probabilities([0, 2, -1], .15, 2)
    assert np.isclose(q.sum(), 1) and np.all(q >= .15/3)
    assert np.allclose(probabilities([2, 4, 1], .15, 2), q)
    assert np.allclose(probabilities([0, 2, -1], 1, 2), 1/3)
    # Simultaneous attendance contributes once per pair, not once per slot.
    masks = np.array([[3, 0], [2, 0], [4, 0]], dtype=np.uint64)
    assert np.any(masks[0] & masks[1]) and not np.any(masks[0] & masks[2])
    print('Self-test passed: mixture, positive support, translation and overlap')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent/'dados'))
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    predictions, panel, rows, demand_files, n_train = forecast(REPO/'data_ufrn/demanda')
    instance = build_instance(REPO/'data_ufrn/bruto')
    degree = np.diff(instance.curriculum.indptr)
    eligible = [i for i, cid in enumerate(instance.component_ids)
                if str(cid) in predictions and 2 <= len(instance.candidates[i]) <= PARAMS['max_candidates']]
    pre_feasibility_count = len(eligible)
    checked = ConflictModel.from_instance(instance)
    teacher_neighbours = [[] for _ in range(instance.n_turmas)]
    for a,b in zip(checked.teacher[0], checked.teacher[1]):
        teacher_neighbours[a].append(int(b)); teacher_neighbours[b].append(int(a))
    def observed_teacher_feasible(i):
        neighbours = teacher_neighbours[i]
        if not neighbours:
            return True
        clash = np.any(checked.masks[instance.pattern_of_turma[i]] &
                       checked.masks[instance.pattern_of_turma[neighbours]], axis=1)
        return not bool(np.any(clash))
    # A feasible observed assignment is an explicit witness for the new sample.
    # Individual candidate feasibility was insufficient in diagnostic rounds.
    eligible = [i for i in eligible if observed_teacher_feasible(i)]
    selected = sorted(eligible, key=lambda i: (-int(degree[i]), str(instance.turma_ids[i])))[:PARAMS['max_turmas']]
    if len(selected) < 10:
        raise ValueError(f'Only {len(selected)} eligible turmas, pilot cannot use intended sample')
    model = PilotModel(instance, selected, predictions)
    assert model.score(model.original,0,0)[0] == 0, 'Observed feasibility witness failed'
    pd.DataFrame(rows, columns=['component','target_semester','lag3','lag2','lag1','y']).to_csv(out/'treino_ridge.csv', index=False)
    cids = set(str(instance.component_ids[i]) for i in selected)
    panel[panel.id_componente.isin(cids)].to_csv(out/'historico_ufrn.csv', index=False)
    actual = pd.read_csv(REPO/'data_ufrn/demanda/demanda-2019.2.csv', dtype={'id_componente': str}).set_index('id_componente')
    records = []
    for k, i in enumerate(selected):
        cid = str(instance.component_ids[i]); p = predictions[cid]
        records.append(dict(turma=instance.turma_ids[i], component=cid,
                            observed_pattern=int(instance.pattern_of_turma[i]), candidates='|'.join(map(str, model.options[k])),
                            predicted=p, z=float(model.z[k]), actual_enrollment=float(actual.loc[cid, 'matriculas']),
                            curricular_degree=int(degree[i])))
    pd.DataFrame(records).to_csv(out/'turmas_previsoes.csv', index=False)
    full_model = ConflictModel.from_instance(instance)
    for name, edges in [('curriculo', full_model.curriculum), ('docentes', full_model.teacher), ('comatricula', full_model.coenroll)]:
        r, c, w = edges; keep = np.isin(r, selected) | np.isin(c, selected)
        pd.DataFrame({'turma_a': [instance.turma_ids[i] for i in r[keep]],
                      'turma_b': [instance.turma_ids[i] for i in c[keep]], 'weight': w[keep]}).to_csv(out/f'arestas_{name}.csv', index=False)
    pd.DataFrame([{'pattern': i, 'slots': '|'.join(map(str, pattern))}
                  for i, pattern in enumerate(instance.patterns)]).to_csv(out/'padroes.csv', index=False)
    domain_rows = []
    for k, i in enumerate(selected):
        for v, pattern in enumerate(model.options[k]):
            domain_rows.append(dict(turma=instance.turma_ids[i], pattern=int(pattern),
                                   C_boundary=float(model.unary['C'][k][v, 0]),
                                   H_boundary=float(model.unary['H'][k][v, 0]),
                                   G_boundary=float(model.unary['G'][k][v, 0]),
                                   Gz_boundary=float(model.unary['G'][k][v, 1])))
    pd.DataFrame(domain_rows).to_csv(out/'dominios.csv', index=False)
    pd.DataFrame([dict(kind=name, turma_a=instance.turma_ids[selected[a]],
                       turma_b=instance.turma_ids[selected[b]], weight=float(w), zmean=float(z))
                  for name, (r,c,ww,zz) in model.edges.items() for a,b,w,z in zip(r,c,ww,zz)]).to_csv(out/'arestas_internas.csv', index=False)
    write_json(out/'parametros.json', PARAMS)
    input_files = demand_files + [REPO/'data_ufrn/demanda/demanda-2019.2.csv'] + [REPO/'data_ufrn/bruto'/n for n in
                 ['turmas-2019.2.csv','matricula-componente-20192.csv','curriculo-componente-graduacao.csv','componentes-curriculares-presenciais.csv']]
    manifest = dict(python=platform.python_version(), libraries={k: metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn']},
                    code={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__).resolve(), REPO/'uctp/ingest.py',REPO/'uctp/evaluate.py',REPO/'uctp/sigaa_horario.py']},
                    input_hashes={str(p.relative_to(ROOT)): digest(p) for p in input_files},
                    parameters=PARAMS, source='UFRN observed, not synthetic', train_rows=n_train,
                    full_turmas=instance.n_turmas, selected_turmas=len(selected), eligible_turmas=len(eligible),
                    eligible_before_boundary_check=pre_feasibility_count,
                    original_scores=model.score(model.original, 0, 0), boundary_missing_forecast_edges=model.boundary_missing_prediction,
                    boundary_teacher_lower_bound=sum(float(u[:,0].min()) for u in model.unary['H']),
                    z_min=float(model.z.min()), z_max=float(model.z.max()),
                    preparation_seconds=time.perf_counter()-started,
                    command='.venv/Scripts/python.exe output/ensaio_pg_pssr/piloto_ufrn.py ' + ' '.join(sys.argv[1:]))
    write_json(out/'manifesto.json', manifest)
    print(json.dumps({k: manifest[k] for k in ['full_turmas','selected_turmas','eligible_turmas','train_rows','original_scores','boundary_missing_forecast_edges','boundary_teacher_lower_bound','z_min','z_max','preparation_seconds']}), flush=True)
    if args.prepare_only:
        return
    results, solutions = [], []
    for arm in ARMS:
        for seed in PARAMS['seeds']:
            result, x = run_one(model, arm, seed, PARAMS['budget'], PARAMS['population'])
            results.append(result)
            for k, i in enumerate(selected):
                solutions.append(dict(arm=arm,seed=seed,turma=instance.turma_ids[i],pattern=int(model.options[k][x[k]])))
            print(f'{arm} {seed}: C={result["C_p"]} H={result["H"]} valid={result["valid"]} eval={result["evaluations"]}', flush=True)
        pd.DataFrame(results).to_csv(out/'resultados.csv', index=False)
        pd.DataFrame(solutions).to_csv(out/'solucoes.csv', index=False)
    summary = []
    frame = pd.DataFrame(results)
    for arm, group in frame.groupby('arm', sort=False):
        valid = group[group.valid]
        summary.append(dict(arm=arm, n=len(group), n_valid=len(valid),
                            median_C=float(valid.C_p.median()) if len(valid) else None,
                            median_coenroll=float(valid.coenroll_pairs.median()) if len(valid) else None,
                            hit_rate=float(group.hit.mean()), mean_restricted=float(group.restricted_evaluations.mean()),
                            median_seconds=float(group.seconds.median())))
    write_json(out/'resumo.json', dict(arms=summary, elapsed_seconds=time.perf_counter()-started))
    print(json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
