"""The five forecasting methods compared in the study (Resumo §5.2).

Factor A has five levels: naïve, moving average, Linear Regression, SARIMA and
Random Forest.  They split into two families, and the spec is explicit about
which is which:

*per-component* (§3)
    ARIMA/SARIMA "ajusta o modelo componente por componente", estimating the
    dependence between successive values of the same series.  The naïve and
    moving-average baselines are per-component by construction.

*pooled across the catalogue* (§3)
    Linear Regression and Random Forest treat every row as an independent
    example whose "três primeiras colunas são as defasagens e as seguintes são
    os atributos que são iguais em todas as linhas do componente"; the model
    "aprende apenas com os catálogos inteiros".  So they are **global** models
    fitted once over all components, not one model per series.

Every method produces a **one-step-ahead** forecast: when predicting the value
at index *t* it may use actual observations up to *t-1* and nothing after.  This
keeps the five comparable and matches the lag structure the spec defines.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    STATSMODELS = True
except ImportError:  # pragma: no cover
    STATSMODELS = False

#: Window of the moving-average baseline.
MA_WINDOW = 3
#: Lags used by the supervised models (spec §3: "as três primeiras colunas").
N_LAGS = 3


# ---------------------------------------------------------------------------
# per-component baselines
# ---------------------------------------------------------------------------
def naive(history: np.ndarray) -> float:
    """Last observed value."""
    return float(history[-1])


def moving_average(history: np.ndarray, window: int = MA_WINDOW) -> float:
    """Mean of the last ``window`` observations (fewer if history is shorter)."""
    return float(np.mean(history[-window:]))


# ---------------------------------------------------------------------------
# SARIMA
# ---------------------------------------------------------------------------
#: Non-seasonal orders searched, smallest first; the grid is deliberately tiny
#: because most series here have fewer than a dozen points.
ORDERS = [(1, 0, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 1, 0), (0, 1, 0)]
#: Seasonal part for the period-2 (odd/even semester) seasonality.
SEASONAL_ORDERS = [(1, 0, 0, 2), (0, 1, 1, 2), (1, 1, 0, 2)]


@dataclass
class SarimaFit:
    """A fitted SARIMA plus the audit trail the spec demands per component."""

    results: object | None
    order: tuple
    seasonal_order: tuple
    used: str  # "sarima" | "arima" | "falha"


def _try_fit(series: np.ndarray, order, seasonal_order):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            series, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
            initialization="approximate_diffuse",
        )
        return model.fit(disp=False)


def fit_sarima(series: np.ndarray, seasonal: bool = True) -> SarimaFit:
    """Fit the best small SARIMA by AIC, falling back as the spec prescribes.

    "Quando a ordem sazonal do SARIMA não é estimável por falta de observações,
    o ajuste cai para ARIMA não sazonal, e a substituição é registrada por
    componente."  The fallback chain is sarima -> arima -> falha, and which one
    happened is reported in ``SarimaFit.used`` so it can be tabulated.
    """
    if not STATSMODELS or series.size < 4:
        return SarimaFit(None, (), (), "falha")

    best = None
    # A period-2 seasonal term needs enough cycles to be identifiable at all.
    if seasonal and series.size >= 8:
        for order in ORDERS:
            for seasonal_order in SEASONAL_ORDERS:
                try:
                    fitted = _try_fit(series, order, seasonal_order)
                except Exception:
                    continue
                if np.isfinite(fitted.aic) and (best is None or fitted.aic < best[0]):
                    best = (fitted.aic, order, seasonal_order, fitted)
        if best is not None:
            return SarimaFit(best[3], best[1], best[2], "sarima")

    for order in ORDERS:
        try:
            fitted = _try_fit(series, order, (0, 0, 0, 0))
        except Exception:
            continue
        if np.isfinite(fitted.aic) and (best is None or fitted.aic < best[0]):
            best = (fitted.aic, order, (0, 0, 0, 0), fitted)
    if best is not None:
        return SarimaFit(best[3], best[1], best[2], "arima")
    return SarimaFit(None, (), (), "falha")


def sarima_path(train: np.ndarray, test: np.ndarray, seasonal: bool = True):
    """One-step-ahead forecasts over ``test``, and the fallback tier used.

    Parameters are estimated **once** on the training window; each actual is
    then appended with ``refit=False`` so the state advances without re-running
    the search.  That is what makes a rolling origin affordable over thousands
    of components, and it keeps every forecast strictly out-of-sample.
    """
    fit = fit_sarima(train, seasonal=seasonal)
    if fit.results is None:
        # Recorded as a failure, but the component is NOT discarded (§5.6);
        # the naïve value stands in so the Friedman row stays complete.
        return np.full(test.size, float(train[-1])), fit

    predictions = []
    results = fit.results
    for actual in test:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                step = float(np.asarray(results.forecast(steps=1))[0])
            if not np.isfinite(step):
                step = float(train[-1])
            predictions.append(step)
            results = results.append([actual], refit=False)
        except Exception:
            predictions.append(float(train[-1]))
    return np.asarray(predictions, dtype=float), fit


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def mase_scale(train: np.ndarray) -> float:
    """In-sample one-step naïve error, the MASE denominator."""
    if train.size < 2:
        return float("nan")
    scale = float(np.mean(np.abs(np.diff(train))))
    return scale if scale > 0 else float("nan")


def metrics(actual: np.ndarray, predicted: np.ndarray, scale: float) -> dict:
    """MAE, RMSE, MAPE and MASE for one component.

    MAPE is undefined wherever the actual is zero - and zero is a *meaningful*
    value here (turma offered, nobody enrolled), not missing data.  Those points
    are excluded from MAPE only, and how many were dropped is reported, which is
    the instability the spec asks to be recorded as a limitation.
    """
    error = predicted - actual
    absolute = np.abs(error)
    nonzero = actual != 0
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": (
            float(np.mean(absolute[nonzero] / np.abs(actual[nonzero])) * 100)
            if nonzero.any() else float("nan")
        ),
        "mape_pontos_descartados": int((~nonzero).sum()),
        "mase": float(np.mean(absolute) / scale) if np.isfinite(scale) else float("nan"),
        "n_teste": int(actual.size),
    }
