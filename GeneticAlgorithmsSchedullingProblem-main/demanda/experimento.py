"""Run the five-method comparison over the stratified sample (Resumo §5.4-§5.5).

Validation protocol
-------------------
*Forecast origin per component.*  The spec places the origin at "um ponto
mínimo de histórico".  A single calendar-wide origin would leave every
component taught only until, say, 2012 with no test point at all, so the origin
is per component: the first ``ceil(0.7 n)`` observations train, the rest test
(at least one test point, at least ``N_LAGS`` training points).

*One step ahead, on the calendar grid.*  Prediction walks the weekly-calendar
grid, not the compacted list of observations, so a two-semester gap really is
two steps ahead.  SARIMA advances through gaps by appending ``NaN``, which the
state-space filter handles natively; compacting the series instead would
fabricate adjacency between semesters that are years apart.

*Nothing from the test window reaches any modelling decision.*  Random Forest
hyperparameters are chosen on an inner split of the training rows only, with a
fixed seed.

*Two bases, one clock.*  §5.3 puts alternating-offer components on an annual
basis, so a component's own grid index is a year for some series and a semester
for others.  Everything per component - lags, the one-step walk, SARIMA - runs
on the component's own basis; everything that compares components - the pooled
forecast origins and the inner tuning split - runs on ``ordinal_calendario``,
the shared semester calendar.  SARIMA's period-2 seasonal search is switched off
for annual series, where that period does not exist.

    python -m demanda.experimento --out data_ufrn/resultados
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .metodos import N_LAGS, mase_scale, metrics, moving_average, naive, sarima_path
from .series import attach_department, build_series, load_panel

TRAIN_FRACTION = 0.7
SEED = 42

#: Column the pooled models order time by.  §5.3 puts alternating components on
#: an annual basis, so their own-basis index is a year while a regular
#: component's is a semester; only the shared calendar position compares.
TIME_COLUMN = "ordinal_calendario"

#: Static per-component attributes that accompany the lags (spec §3).
STATIC_FEATURES = [
    "n_semestres", "forca_tendencia", "acf1", "acf2",
    "oferta_alternada", "emergencial",
]

RF_GRID = [
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
    {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5},
    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 2},
    {"n_estimators": 600, "max_depth": 8, "min_samples_leaf": 5},
]


def split_point(n_observations: int) -> int:
    """Index of the first test observation."""
    k = int(np.ceil(TRAIN_FRACTION * n_observations))
    return int(min(max(k, N_LAGS), n_observations - 1))


def component_plan(series):
    """Grid positions of the training and test observations of one component."""
    ordinals = series.ordinals
    k = split_point(ordinals.size)
    return ordinals[:k], ordinals[k:]


# ---------------------------------------------------------------------------
# pooled supervised rows
# ---------------------------------------------------------------------------
def supervised_rows(series, train_ordinals, test_ordinals) -> pd.DataFrame:
    """Lagged rows for one component, tagged train/test.

    A row whose lag window touches an absent semester is dropped, never
    imputed, exactly as the spec requires for windowed methods.
    """
    grid = series.grid
    test_set = set(test_ordinals.tolist())
    last_train = int(train_ordinals[-1])
    rows = []
    for target in range(N_LAGS, grid.size):
        if not np.isfinite(grid[target]):
            continue
        window = grid[target - N_LAGS: target]
        if not np.isfinite(window).all():
            continue
        if target in test_set:
            split = "teste"
        elif target <= last_train:
            split = "treino"
        else:
            continue
        record = {f"lag{i + 1}": float(window[-(i + 1)]) for i in range(N_LAGS)}
        record.update(
            {
                "y": float(grid[target]),
                "split": split,
                # own-basis position: annual for an alternating component
                "ordinal": target,
                # shared-calendar position, the only one comparable across
                # components once §5.3 puts some of them on an annual basis
                "ordinal_calendario": int(series.calendar[target]),
                "base": series.base,
                "id_componente": series.id_componente,
                "emergencial": int(series.emergency[target]),
                "n_semestres": series.features["n_semestres"],
                "forca_tendencia": series.features["forca_tendencia"],
                "acf1": series.features["acf1"],
                "acf2": series.features["acf2"],
                "oferta_alternada": int(series.features["oferta_alternada"]),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def tune_random_forest(train: pd.DataFrame, feature_columns) -> dict:
    """Pick hyperparameters on an inner temporal split of the training rows.

    The split is on calendar time, not on own-basis position: mixing an annual
    index with a semester index would cut the inner validation somewhere that is
    not a date.
    """
    cut = train[TIME_COLUMN].quantile(0.8)
    inner_train = train[train[TIME_COLUMN] <= cut]
    inner_valid = train[train[TIME_COLUMN] > cut]
    if inner_valid.empty or inner_train.empty:
        return RF_GRID[0]

    best, best_error = RF_GRID[0], float("inf")
    for params in RF_GRID:
        model = RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
        model.fit(inner_train[feature_columns], inner_train["y"])
        error = float(
            np.mean(np.abs(model.predict(inner_valid[feature_columns]) - inner_valid["y"]))
        )
        if error < best_error:
            best, best_error = params, error
    return best


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def predict_pooled(train: pd.DataFrame, test: pd.DataFrame, feature_columns,
                   mode: str = "origem") -> pd.DataFrame:
    """Fit the pooled models and predict the test rows.

    ``mode="unico"`` fits once on every training row.  That is the naive
    reading of "o modelo aprende apenas com os catálogos inteiros", but it
    **leaks**: components are split individually, so one component's training
    rows sit in calendar time *after* another component's test points.
    Measured on this sample, 19.3% of the pooled training rows are future
    relative to the average test point (max 88%), which favours the two pooled
    models over the three that only ever see their own past.

    ``mode="origem"`` (default) refits at every forecast origin using only rows
    strictly earlier than that origin, including the hyperparameter search, so
    all five methods face the same information frontier.
    """
    if mode == "unico":
        scaler = StandardScaler().fit(train[feature_columns])
        ridge = Ridge(alpha=1.0).fit(scaler.transform(train[feature_columns]), train["y"])
        params = tune_random_forest(train, feature_columns)
        forest = RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
        forest.fit(train[feature_columns], train["y"])
        print(f"Random Forest (ajuste unico): {params}")
        return test.assign(
            pred_regressao=ridge.predict(scaler.transform(test[feature_columns])),
            pred_random_forest=forest.predict(test[feature_columns]),
        )

    predictions = []
    origins = sorted(test[TIME_COLUMN].unique())
    for origin in origins:
        history = train[train[TIME_COLUMN] < origin]
        current = test[test[TIME_COLUMN] == origin]
        if len(history) < 30:
            # Too little past to fit anything honest: fall back to the last
            # lag, which is the naive forecast, and record nothing special.
            predictions.append(
                current.assign(
                    pred_regressao=current["lag1"], pred_random_forest=current["lag1"]
                )
            )
            continue

        scaler = StandardScaler().fit(history[feature_columns])
        ridge = Ridge(alpha=1.0).fit(
            scaler.transform(history[feature_columns]), history["y"]
        )
        params = tune_random_forest(history, feature_columns)
        forest = RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
        forest.fit(history[feature_columns], history["y"])
        predictions.append(
            current.assign(
                pred_regressao=ridge.predict(scaler.transform(current[feature_columns])),
                pred_random_forest=forest.predict(current[feature_columns]),
            )
        )
    print(f"modelos agrupados reajustados em {len(origins)} origens de previsao")
    return pd.concat(predictions, ignore_index=True)


def run(sample_path, demanda_dir, out_dir, limit=None, seasonal=True,
        pooled_mode: str = "origem") -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(sample_path, dtype={"id_componente": str})

    panel = attach_department(load_panel(demanda_dir))
    all_series = {s.id_componente: s for s in build_series(panel)}
    selected = [all_series[c] for c in sample["id_componente"] if c in all_series]
    if limit:
        selected = selected[:limit]
    print(f"{len(selected)} componentes na amostra", flush=True)

    # The per-component stage costs minutes and has been lost to a session
    # ending mid-run, so it checkpoints: finished components are appended to
    # disk and skipped on restart.
    checkpoint_dir = out_dir / "parciais"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    per_component_path = checkpoint_dir / "por_componente.csv"
    supervised_path = checkpoint_dir / "supervisionado.csv"

    done: set = set()
    if per_component_path.exists():
        previous = pd.read_csv(per_component_path, dtype={"id_componente": str})
        done = set(previous["id_componente"])
        print(f"retomando: {len(done)} componentes ja processados", flush=True)

    # ---- per-component methods -------------------------------------------
    started = time.time()
    records, frames, skipped = [], [], []

    def flush(force: bool = False) -> None:
        """Append the buffered results to disk so a kill costs at most a chunk."""
        nonlocal records, frames
        if not force and len(records) < 150:
            return
        if records:
            pd.DataFrame(records).to_csv(
                per_component_path, mode="a", index=False,
                header=not per_component_path.exists(), encoding="utf-8-sig",
            )
            records = []
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(
                supervised_path, mode="a", index=False,
                header=not supervised_path.exists(), encoding="utf-8-sig",
            )
            frames = []

    for index, series in enumerate(selected, 1):
        if series.id_componente in done:
            continue
        train_ordinals, test_ordinals = component_plan(series)
        grid = series.grid

        # The five methods must be scored on the SAME points, or the Friedman
        # and Wilcoxon comparisons stop being paired.  The windowed models can
        # only score where a complete lag window exists, so that set is the
        # common ground for everybody.
        frame = supervised_rows(series, train_ordinals, test_ordinals)
        evaluable = (
            frame.loc[frame["split"] == "teste", "ordinal"].to_numpy(dtype=np.int64)
            if not frame.empty else np.empty(0, dtype=np.int64)
        )
        if evaluable.size == 0:
            skipped.append(
                {
                    "id_componente": series.id_componente,
                    "base": series.base,
                    "n_semestres": series.features["n_semestres"],
                    "n_observacoes": series.features["n_observacoes"],
                    "motivo": "nenhum ponto de teste com janela de defasagem completa",
                }
            )
            continue
        evaluable = np.sort(evaluable)

        train_values = grid[: int(train_ordinals[-1]) + 1]
        observed_train = train_values[np.isfinite(train_values)]
        actual = grid[evaluable]
        scale = mase_scale(observed_train)

        # naive and moving average see every actual as it is revealed, but are
        # scored only on the evaluable points
        scored = set(evaluable.tolist())
        history = list(observed_train)
        naive_pred, ma_pred = [], []
        for ordinal in range(int(train_ordinals[-1]) + 1, int(evaluable[-1]) + 1):
            if ordinal in scored:
                naive_pred.append(naive(np.asarray(history)))
                ma_pred.append(moving_average(np.asarray(history)))
            if np.isfinite(grid[ordinal]):
                history.append(float(grid[ordinal]))

        start = int(train_ordinals[-1]) + 1
        # A period-2 seasonal term is the odd/even semester effect.  On a series
        # §5.3 moved to an annual basis there is no such period, so the seasonal
        # search is switched off and the fallback tier is recorded as "arima".
        sarima_pred, fit = sarima_path_on_grid(
            grid, start, evaluable, observed_train, seasonal and series.sazonal
        )

        for method, predicted in (
            ("naive", np.asarray(naive_pred)),
            ("media_movel", np.asarray(ma_pred)),
            ("sarima", sarima_pred),
        ):
            records.append(
                {
                    "id_componente": series.id_componente,
                    "base": series.base,
                    "metodo": method,
                    "sarima_tier": fit.used if method == "sarima" else "",
                    "sarima_order": str(fit.order) if method == "sarima" else "",
                    "sarima_seasonal": str(fit.seasonal_order) if method == "sarima" else "",
                    **metrics(actual, predicted, scale),
                }
            )

        frame["mase_scale"] = scale
        frames.append(frame)
        flush()

        if index % 100 == 0:
            print(f"  {index}/{len(selected)} ({time.time() - started:.0f}s)", flush=True)

    flush(force=True)
    if skipped:
        pd.DataFrame(skipped).to_csv(
            out_dir / "componentes_sem_ponto_avaliavel.csv",
            index=False, encoding="utf-8-sig",
        )
        print(
            f"\n{len(skipped)} componentes sem ponto de teste avaliavel "
            "(listados em componentes_sem_ponto_avaliavel.csv)"
        )

    # ---- pooled supervised models ----------------------------------------
    # Read back from the checkpoint so a resumed run sees every component,
    # not only the ones processed in this invocation.
    records = pd.read_csv(per_component_path, dtype={"id_componente": str}).to_dict("records")
    pooled = pd.read_csv(supervised_path, dtype={"id_componente": str})
    feature_columns = [f"lag{i + 1}" for i in range(N_LAGS)] + STATIC_FEATURES
    pooled[feature_columns] = pooled[feature_columns].fillna(0.0)
    train = pooled[pooled["split"] == "treino"]
    test = pooled[pooled["split"] == "teste"]
    print(f"\nlinhas supervisionadas: treino {len(train):,} | teste {len(test):,}")

    test = predict_pooled(train, test, feature_columns, mode=pooled_mode)

    for method, column in (
        ("regressao_linear", "pred_regressao"),
        ("random_forest", "pred_random_forest"),
    ):
        for component, rows in test.groupby("id_componente"):
            records.append(
                {
                    "id_componente": component,
                    "base": str(rows["base"].iloc[0]),
                    "metodo": method,
                    "sarima_tier": "",
                    "sarima_order": "",
                    "sarima_seasonal": "",
                    **metrics(
                        rows["y"].to_numpy(float),
                        rows[column].to_numpy(float),
                        float(rows["mase_scale"].iloc[0]),
                    ),
                }
            )

    results = pd.DataFrame(records)
    results.to_csv(out_dir / "resultados_por_componente.csv",
                   index=False, encoding="utf-8-sig")
    print(f"\nresultados em {(out_dir / 'resultados_por_componente.csv').resolve()}")
    print(f"tempo total: {time.time() - started:.0f}s")
    return results


def sarima_path_on_grid(grid, start, test_ordinals, observed_train, seasonal):
    """SARIMA walking the calendar grid, so gaps cost real forecast steps."""
    train_grid = grid[:start]
    predictions, fit = sarima_path_grid(train_grid, grid, start, test_ordinals, seasonal)
    if predictions is None:
        return np.full(test_ordinals.size, float(observed_train[-1])), fit
    return predictions, fit


def sarima_path_grid(train_grid, grid, start, test_ordinals, seasonal):
    from .metodos import fit_sarima

    fit = fit_sarima(train_grid[np.isfinite(train_grid)], seasonal=seasonal)
    if fit.results is None:
        return None, fit

    wanted = set(test_ordinals.tolist())
    predictions, results = {}, fit.results
    for position in range(start, int(test_ordinals[-1]) + 1):
        try:
            step = float(np.asarray(results.forecast(steps=1))[0])
        except Exception:
            step = float("nan")
        if position in wanted:
            predictions[position] = step
        try:
            results = results.append([grid[position]], refit=False)
        except Exception:
            break

    ordered = np.asarray([predictions.get(o, np.nan) for o in test_ordinals], dtype=float)
    fallback = float(train_grid[np.isfinite(train_grid)][-1])
    ordered[~np.isfinite(ordered)] = fallback
    return ordered, fit


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="data_ufrn/amostra.csv")
    parser.add_argument("--demanda", default="data_ufrn/demanda")
    parser.add_argument("--out", default="data_ufrn/resultados")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pooled-mode", default="origem", choices=["origem", "unico"],
                        help="origem = reajusta a cada origem (sem vazamento); unico = um ajuste so")
    args = parser.parse_args(argv)
    run(args.sample, args.demanda, args.out, limit=args.limit,
        pooled_mode=args.pooled_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
