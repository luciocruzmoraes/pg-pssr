"""Panel of per-component demand series and the series characterisation.

Implements the data rules stated in the project spec (Resumo, §5.1-§5.3):

* inclusion: only components offered in **at least 4 semesters**;
* a semester with **no offer is absent, not zero** - zero means the turma was
  offered and nobody enrolled, and the two must never collapse into the same
  value.  Absence is encoded as a missing row on the university calendar grid;
* windowed methods (lags) **drop any row that would depend on an absent
  semester** rather than imputing it;
* components with **alternating offer** are resampled to an annual basis;
* each component gets: number of semesters with offer, trend strength, ACF1,
  ACF2 and the alternating-offer indicator.  These define the levels of factor
  B (short 4-10 vs long >10) and factor C (low vs high autocorrelation).

The calendar grid is the set of semesters the university actually ran, so a gap
in a component's series is a real gap in that component's offer, never an
artefact of a semester nobody taught.

Order of the rules
------------------
§5.3 runs **before** §5.2, not after it: the offer regime is classified on the
semester grid, and an alternating component is then placed on an annual grid,
so the ACF that defines factor C is measured on the basis the spec assigns to
that component.  Doing it the other way round - which is what this pipeline did
while ``to_annual`` sat unused - leaves every alternating series full of
one-semester holes, and ACF1 is then uncomputable for most of them: measured on
the UFRN panel, factor C was assignable for 51% of the included components
against 82% with the order below, and the stratified sample went from 1.717 to
4.300 components.

Each series therefore carries its own ``base`` ("semestral" or "anual") plus a
``calendar`` array mapping every slot of its own grid back to a position on the
shared semester calendar.  Own-basis positions drive the lags and the one-step
walk; calendar positions are what the pooled models must use to compare
forecast origins across components of different bases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

#: Factor B split (Resumo §5.2).
SHORT_RANGE = (4, 10)
#: Factor C split: |ACF1| above this counts as high autocorrelation.
ACF_HIGH = 0.5
MIN_SEMESTERS = 4


def load_panel(demand_dir) -> pd.DataFrame:
    """Concatenate the per-semester aggregates into one long panel."""
    demand_dir = Path(demand_dir)
    files = sorted(demand_dir.glob("demanda-*.csv"))
    if not files:
        raise FileNotFoundError(f"Nenhum agregado em {demand_dir}")
    # "2007.1" must stay a label: read as a number it becomes 2007.1 and both
    # the calendar grid and the annual resampling break.
    panel = pd.concat(
        (
            pd.read_csv(f, dtype={"id_componente": str, "semestre": str})
            for f in files
        ),
        ignore_index=True,
    )
    return panel.sort_values(["id_componente", "ano", "periodo"]).reset_index(drop=True)


def calendar_grid(panel: pd.DataFrame) -> dict:
    """``{semestre: ordinal}`` over the semesters the university actually ran."""
    labels = (
        panel[["ano", "periodo", "semestre"]]
        .drop_duplicates()
        .sort_values(["ano", "periodo"])["semestre"]
        .tolist()
    )
    return {label: index for index, label in enumerate(labels)}


def calendar_labels(grid_index: dict) -> list:
    """The semester labels of ``grid_index``, in calendar order."""
    return [label for label, _ in sorted(grid_index.items(), key=lambda kv: kv[1])]


def year_anchors(grid_index: dict) -> dict:
    """``{ano: ultimo ordinal daquele ano}``.

    An annual observation has to keep a position on the shared semester
    calendar, otherwise the pooled models would compare a year index against a
    semester index and the leakage control in ``predict_pooled`` would be
    meaningless.  The anchor is the last semester of the year the university
    actually ran.
    """
    anchors: dict = {}
    for label, ordinal in grid_index.items():
        year = int(str(label)[:4])
        anchors[year] = max(anchors.get(year, -1), ordinal)
    return anchors


#: Component catalogues (presencial / semi / EAD) carry ``unidade_responsavel``.
DEFAULT_CATALOGS = (
    "data_ufrn/catalogo/componentes-curriculares-presenciais.csv",
    "data_ufrn/catalogo/componentes-curriculares-semi-presenciais.csv",
    "data_ufrn/catalogo/componentes-curriculares-ead.csv",
)


def attach_department(panel: pd.DataFrame, catalogs=DEFAULT_CATALOGS) -> pd.DataFrame:
    """Add ``unidade_responsavel`` from the curricular component catalogues."""
    frames = []
    for path in catalogs:
        path = Path(path)
        if not path.exists():
            continue
        frame = pd.read_csv(
            path, sep=";", dtype=str, encoding="utf-8",
            usecols=lambda c: c.strip().lower() in {
                "id_componente", "codigo", "nome", "unidade_responsavel"
            },
        )
        frame.columns = [c.strip().lower() for c in frame.columns]
        frames.append(frame)
    if not frames:
        return panel

    catalog = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("id_componente")
        .set_index("id_componente")
    )
    joined = panel.join(
        catalog[["codigo", "nome", "unidade_responsavel"]], on="id_componente"
    )
    joined["unidade_responsavel"] = joined["unidade_responsavel"].fillna("(sem catalogo)")
    return joined


# ---------------------------------------------------------------------------
# characterisation
# ---------------------------------------------------------------------------
def _acf_with_gaps(values: np.ndarray, lag: int) -> float:
    """Autocorrelation at ``lag`` over a grid that may contain NaN.

    Pairs where either end is absent are skipped, so a gap costs observations
    but never fabricates a value.
    """
    if lag <= 0 or values.size <= lag:
        return float("nan")
    left, right = values[:-lag], values[lag:]
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 3:
        return float("nan")
    observed = values[np.isfinite(values)]
    mean = observed.mean()
    denominator = ((observed - mean) ** 2).sum()
    if denominator <= 0:
        return 0.0
    numerator = ((left[mask] - mean) * (right[mask] - mean)).sum()
    return float(numerator / denominator)


def _trend_strength(values: np.ndarray) -> tuple:
    """Strength of the trend, and which estimator produced it.

    STL needs more observations than a 4-point series has, so the linear R^2 is
    used as the fallback.  Which one was used is recorded per component, the
    same way the spec records the SARIMA -> ARIMA fallback.
    """
    finite = np.isfinite(values)
    y = values[finite]
    if y.size < 3:
        return float("nan"), "insuficiente"
    x = np.flatnonzero(finite).astype(float)
    if np.ptp(y) == 0:
        return 0.0, "constante"
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual = y - fitted
    total = ((y - y.mean()) ** 2).sum()
    if total <= 0:
        return 0.0, "constante"
    return float(max(0.0, 1.0 - (residual**2).sum() / total)), "r2_linear"


def _offer_regime(ordinals: np.ndarray, parities: np.ndarray) -> str:
    """Classify the offer pattern: regular, alternating or sporadic.

    "Oferta alternada" in the spec means *every other semester* - a component
    taught only in odd terms, say.  That is not the same as a component taught
    four times in twenty years, which is sporadic.  Only the alternating case
    justifies the annual resampling of §5.3; lumping the sporadic ones in with
    it would resample series that have no two-semester rhythm at all.
    """
    if ordinals.size < 3:
        return "regular"
    gaps = np.diff(np.sort(ordinals))
    median_gap = float(np.median(gaps))

    valid = parities[parities > 0]
    same_parity = valid.size >= 3 and np.unique(valid).size == 1

    if same_parity or abs(median_gap - 2.0) < 1e-9:
        return "alternada"
    if median_gap > 2.0:
        return "esporadica"
    return "regular"


def annual_resample(ordinals, values, emergencial, labels, anchors):
    """Place an alternating-offer component on an annual grid (spec §5.3).

    Returns the annual ``(grid, calendar, emergency, observed_positions,
    observed_values)``.  Offers inside the same year are **summed**, the way
    ``to_annual`` always said they should be; a year the component skipped stays
    NaN, so a real two-year hole still costs two forecast steps.
    """
    years = np.asarray([int(str(labels[o])[:4]) for o in ordinals], dtype=np.int64)
    first, last = int(years.min()), int(years.max())
    axis = np.arange(first, last + 1)

    grid = np.full(axis.size, np.nan)
    emergency = np.zeros(axis.size, dtype=np.int64)
    for year, value, flag in zip(years, values, emergencial):
        slot = int(year) - first
        grid[slot] = value if not np.isfinite(grid[slot]) else grid[slot] + value
        emergency[slot] = max(int(emergency[slot]), int(flag))

    # Years outside the calendar (should not happen) fall back to the previous
    # anchor so the mapping stays monotone.
    calendar, previous = [], -1
    for year in axis:
        previous = int(anchors.get(int(year), previous))
        calendar.append(previous)
    calendar = np.asarray(calendar, dtype=np.int64)

    observed = np.flatnonzero(np.isfinite(grid)).astype(np.int64)
    return grid, calendar, emergency, observed, grid[observed]


@dataclass
class ComponentSeries:
    """One component's demand series, on the basis §5.3 assigns to it.

    ``grid``/``ordinals``/``emergency`` live on the component's own basis
    (semester for regular offer, annual for alternating offer).  ``calendar``
    maps every slot of that grid to a position on the shared semester calendar,
    which is what cross-component comparisons must use.
    """

    id_componente: str
    codigo: str
    nome: str
    unidade: str
    nivel: str
    ordinals: np.ndarray
    values: np.ndarray
    grid: np.ndarray
    emergency: np.ndarray
    calendar: np.ndarray
    base: str = "semestral"
    features: dict = field(default_factory=dict)

    @property
    def n_observacoes(self) -> int:
        """Points on the component's own basis - the length factor B reads."""
        return int(self.ordinals.size)

    @property
    def sazonal(self) -> bool:
        """Whether a period-2 seasonal term means anything for this series."""
        return self.base == "semestral"

    @property
    def bloco(self) -> str:
        low, high = SHORT_RANGE
        return "curto" if low <= self.n_observacoes <= high else "longo"


def build_series(panel: pd.DataFrame, value_column: str = "matriculas",
                 min_semesters: int = MIN_SEMESTERS) -> list:
    """Turn the panel into per-component series, applying the inclusion rule."""
    grid_index = calendar_grid(panel)
    n_slots = len(grid_index)
    labels = calendar_labels(grid_index)
    anchors = year_anchors(grid_index)
    panel = panel.copy()
    panel["ordinal"] = panel["semestre"].map(grid_index)

    series_list = []
    for component, rows in panel.groupby("id_componente", sort=False):
        rows = rows.sort_values("ordinal")
        # §5.1 counts SEMESTERS of offer, so inclusion is decided before any
        # resampling - annual resampling must never let a component in or out.
        if len(rows) < min_semesters:
            continue

        ordinals = rows["ordinal"].to_numpy(dtype=np.int64)
        values = rows[value_column].to_numpy(dtype=float)
        emergencial = rows["emergencial"].to_numpy(dtype=np.int64)
        n_semestres = int(ordinals.size)

        # Place on the calendar grid: absent semesters stay NaN, never zero.
        grid = np.full(n_slots, np.nan)
        grid[ordinals] = values
        emergency = np.zeros(n_slots, dtype=np.int64)
        emergency[ordinals] = emergencial
        calendar = np.arange(n_slots, dtype=np.int64)

        # §5.3 comes first: classify the offer regime on the semester grid,
        # then move the alternating ones to their annual basis before §5.2
        # measures the autocorrelation that assigns factor C.
        regime_oferta = _offer_regime(ordinals, rows["paridade"].to_numpy(dtype=np.int64))
        base = "semestral"
        if regime_oferta == "alternada":
            base = "anual"
            grid, calendar, emergency, ordinals, values = annual_resample(
                ordinals, values, emergencial, labels, anchors
            )
            if ordinals.size == 0:  # defensive; a 4-semester series always has one
                continue

        span = grid[ordinals.min(): ordinals.max() + 1]
        acf1 = _acf_with_gaps(span, 1)
        acf2 = _acf_with_gaps(span, 2)
        strength, estimator = _trend_strength(span)

        first = rows.iloc[0]
        series_list.append(
            ComponentSeries(
                id_componente=str(component),
                codigo=str(first.get("codigo", "")),
                nome=str(first.get("nome", "")),
                unidade=str(first.get("unidade_responsavel", "")),
                nivel=str(first.get("nivel_ensino", "")),
                ordinals=ordinals,
                values=values,
                grid=grid,
                emergency=emergency,
                calendar=calendar,
                base=base,
                features={
                    "base": base,
                    # semesters of offer: the §5.1 inclusion count, comparable
                    # across bases and therefore the one the pooled models see
                    "n_semestres": n_semestres,
                    # points on the component's own basis: what factor B reads
                    "n_observacoes": int(ordinals.size),
                    "span": int(ordinals.max() - ordinals.min() + 1),
                    "lacunas": int(ordinals.max() - ordinals.min() + 1 - ordinals.size),
                    "media": float(np.nanmean(values)),
                    "desvio": float(np.nanstd(values)),
                    "zeros": int((values == 0).sum()),
                    "acf1": acf1,
                    "acf2": acf2,
                    "forca_tendencia": strength,
                    "estimador_tendencia": estimator,
                    "regime_oferta": regime_oferta,
                    "oferta_alternada": regime_oferta == "alternada",
                    "semestres_emergenciais": int(emergency.sum()),
                },
            )
        )
    return series_list


def features_frame(series_list) -> pd.DataFrame:
    """One row per component: identity, factor levels and series features."""
    rows = []
    for series in series_list:
        acf1 = series.features["acf1"]
        rows.append(
            {
                "id_componente": series.id_componente,
                "codigo": series.codigo,
                "nome": series.nome,
                "unidade_responsavel": series.unidade,
                "nivel_ensino": series.nivel,
                "bloco_historico": series.bloco,
                "regime_serie": (
                    "alta" if np.isfinite(acf1) and abs(acf1) >= ACF_HIGH else "baixa"
                ),
                **series.features,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# supervised framing (Regressão Linear / Random Forest)
# ---------------------------------------------------------------------------
def supervised_frame(series: ComponentSeries, lags: int = 3) -> pd.DataFrame:
    """Lagged design matrix for one component.

    Per the spec, the first columns are the lags and the rest are attributes
    constant within the component.  **Any row whose window touches an absent
    semester is dropped**, never imputed.
    """
    rows = []
    grid = series.grid
    for target in range(lags, grid.size):
        window = grid[target - lags: target]
        if not np.isfinite(grid[target]) or not np.isfinite(window).all():
            continue
        record = {f"lag{i + 1}": window[-(i + 1)] for i in range(lags)}
        record.update(
            {
                "y": grid[target],
                "ordinal": target,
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


# ``to_annual`` used to live here and was never called by anything in this
# package, which is exactly why §5.3 went unapplied.  The resampling is now part
# of ``build_series`` - see ``annual_resample`` above - so every consumer gets a
# series already on the basis the spec assigns to it, and there is no optional
# step left for a caller to forget.
