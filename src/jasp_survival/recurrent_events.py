"""Recurrent Event Analysis (ReliaGrowR-parity reliability growth & repairable systems modeling)."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    coerce_ci,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    col_to_float_array,
    col_to_str_list,
    emit_aligned_output_columns,
    format_time_label,
    resolve_time_unit_for_columns,
    safe_float,
    slug,
    unwrap_qml,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Labels (matching Classic jaspSurvival / ReliaGrowR 0.7)
# ---------------------------------------------------------------------------

_RELIAGROWR_CITATION = (
    "ReliaGrowR (0.7): Reliability Growth Analysis and Repairable Systems Modeling. "
    "https://doi.org/10.32614/CRAN.package.ReliaGrowR"
)
_DUNN_SMYTH_CITATION = (
    "Dunn, P. K., & Smyth, G. K. (1996). Randomized quantile residuals. "
    "Journal of Computational and Graphical Statistics, 5(3), 236-244. "
    "https://doi.org/10.1080/10618600.1996.10474708"
)

_MODEL_LABELS: dict[str, str] = {
    "duane": "Duane",
    "crowAmsaa": "Crow–AMSAA",
    "logLinear": "Log-linear NHPP",
    "piecewise": "Piecewise power-law NHPP",
}

_MEASURE_OPTIONS: list[tuple[str, str, str]] = [
    ("missionReliability", "predictionsOutcomeMissionReliability", "Mission Reliability"),
    ("survivalProbability", "predictionsOutcomeSurvivalProbability", "Survival Probability"),
    ("failureProbability", "predictionsOutcomeFailureProbability", "Failure Probability"),
    ("cumulativeEvents", "predictionsOutcomeCumulativeEvents", "Cumulative Events"),
    ("eventIntensity", "predictionsOutcomeEventIntensity", "Event Intensity"),
    (
        "cumulativeMeanTimeBetweenEvents",
        "predictionsOutcomeCumulativeMeanTimeBetweenEvents",
        "Cumulative Mean Time Between Events",
    ),
    (
        "instantaneousMeanTimeBetweenEvents",
        "predictionsOutcomeInstantaneousMeanTimeBetweenEvents",
        "Instantaneous Mean Time Between Events",
    ),
]
_MEASURE_LABELS: dict[str, str] = {m: lbl for m, _, lbl in _MEASURE_OPTIONS}

_RESIDUAL_LABELS: dict[str, str] = {
    "regression": "Regression Residuals",
    "response": "Response Residuals",
    "pearson": "Pearson Residuals",
    "deviance": "Deviance Residuals",
    "quantile": "Randomized Quantile Residuals",
}

_EXPORT_DEFINITIONS: list[tuple[str, str, str]] = [
    ("exportResidualsRegression", "regression", "RegressionResidual"),
    ("exportResidualsResponse", "response", "ResponseResidual"),
    ("exportResidualsPearson", "pearson", "PearsonResidual"),
    ("exportResidualsDeviance", "deviance", "DevianceResidual"),
    ("exportResidualsQuantile", "quantile", "QuantileResidual"),
    ("exportFittedValuesCumulativeEvents", "cumulative", "CumulativeEvents"),
    ("exportFittedValuesIntervalEvents", "interval", "IntervalEvents"),
]

_LEGEND_ORIENTS = {"bottom", "right", "left", "top"}


# ---------------------------------------------------------------------------
# Pydantic Options Model (1:1 match with all 5 RecurrentEvent*.qml files)
# ---------------------------------------------------------------------------


def _coerce_text_field(val: Any, default: str = "") -> str:
    val = unwrap_qml(val)
    if val is None:
        return default
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return default
        return _format_compact_number(float(val))
    return str(val)


def _coerce_bool_field(val: Any, default: bool = False) -> bool:
    val = unwrap_qml(val)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return bool(val)


class RecurrentEventOptions(BaseModel):
    """Typed options covering RecurrentEventAnalysis.qml and all 4 RecurrentEvent*.qml components."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Variables & model specification
    time: str = ""
    eventCount: str = ""
    subgroup: list[str] = Field(default_factory=list)
    model: str = "crowAmsaa"
    estimationMethod: str = "mle"
    timeType: str = "cumulative"

    # Statistics section
    modelSummary: bool = True
    dataSummary: bool = False
    coefficients: bool = True
    coefficientsConfidenceIntervals: bool = True
    coefficientsConfidenceIntervalsLevel: float = 0.95
    coefficientsCovarianceMatrix: bool = False
    piecewiseSegmentEstimates: bool = True
    piecewiseChangePoints: bool = True
    fittedModelEquation: bool = False
    fittedModelEquationDecimals: int = 3

    # Advanced section
    confidenceIntervalBounds: str = "twoSided"
    piecewiseStartingBreakpoints: bool = False
    piecewiseStartingBreakpointsValues: str = ""
    setSeed: bool = False
    seed: int = 1

    # Predictions (RecurrentEventPredictions.qml)
    predictionsOutcomeMissionReliability: bool = False
    predictionsOutcomeSurvivalProbability: bool = False
    predictionsOutcomeFailureProbability: bool = False
    predictionsOutcomeCumulativeEvents: bool = False
    predictionsOutcomeEventIntensity: bool = False
    predictionsOutcomeCumulativeMeanTimeBetweenEvents: bool = False
    predictionsOutcomeInstantaneousMeanTimeBetweenEvents: bool = False

    predictionsTimeGrid: str = "quantiles"
    predictionsTimeIntervals: int = 10
    predictionsTimeFrom: str = ""
    predictionsTimeStep: str = ""
    predictionsTimeTo: str = ""
    predictionsTimePercentages: str = "25, 50, 75"
    predictionsTimeValues: str = ""
    predictionsMissionDuration: float = 1.0

    predictionsOutputPlot: bool = True
    predictionsOutputTable: bool = False
    predictionsOutputTableFormat: str = "wide"
    predictionsYAxisScale: str = "none"
    predictionsXAxisTransformation: str = "none"
    predictionsDisplayConfidenceIntervals: bool = True
    predictionsDisplayConfidenceIntervalsLevel: float = 0.95
    plotLegend: str = "right"
    plotTheme: str = "jasp"
    predictionsDisplayObservedData: bool = True
    colorPalette: str = "colorblind"
    predictionsMergeSeriesAcrossSubgroups: bool = False
    predictionsMergeTablesAcrossMeasures: bool = False
    predictionsRoundTimeTableValues: bool = False

    # Diagnostics (RecurrentEventDiagnostics.qml)
    residualPlotResidualVsTime: bool = False
    residualPlotResidualVsPredicted: bool = False
    residualPlotResidualHistogram: bool = False
    residualPlotResidualType: str = "pearson"

    # Probability plot (RecurrentEventProbabilityPlot.qml)
    probabilityPlot: bool = False
    probabilityPlotCanvas: str = "normal"
    probabilityPlotEmpiricalPoints: bool = True
    probabilityPlotEmpiricalPointsCoordinates: bool = False
    probabilityPlotReferenceLine: bool = True
    probabilityPlotMergePlotsAcrossSubgroups: bool = False
    probabilityPlotReferenceEnvelope: bool = True
    probabilityPlotReferenceEnvelopeLevel: float = 0.90
    probabilityPlotGrid: bool = True
    probabilityPlotPlottingPosition: str = "median"
    probabilityPlotLegend: str = "right"
    probabilityPlotColorPalette: str = "colorblind"
    probabilityPlotTheme: str = "jasp"

    # Export (RecurrentEventExport.qml)
    exportColumnPrefix: str = "RecurrentEvents"
    exportResidualsRegression: bool = False
    exportResidualsResponse: bool = False
    exportResidualsPearson: bool = False
    exportResidualsDeviance: bool = False
    exportResidualsQuantile: bool = False
    exportFittedValuesCumulativeEvents: bool = False
    exportFittedValuesIntervalEvents: bool = False

    @field_validator("time", "eventCount", mode="before")
    @classmethod
    def _val_single_var(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("subgroup", mode="before")
    @classmethod
    def _val_subgroup(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "model",
        "estimationMethod",
        "timeType",
        "confidenceIntervalBounds",
        "predictionsTimeGrid",
        "predictionsOutputTableFormat",
        "predictionsYAxisScale",
        "predictionsXAxisTransformation",
        "plotLegend",
        "plotTheme",
        "colorPalette",
        "residualPlotResidualType",
        "probabilityPlotCanvas",
        "probabilityPlotPlottingPosition",
        "probabilityPlotLegend",
        "probabilityPlotColorPalette",
        "probabilityPlotTheme",
        mode="before",
    )
    @classmethod
    def _val_enum_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "piecewiseStartingBreakpointsValues",
        "predictionsTimeFrom",
        "predictionsTimeStep",
        "predictionsTimeTo",
        "predictionsTimePercentages",
        "predictionsTimeValues",
        "exportColumnPrefix",
        mode="before",
    )
    @classmethod
    def _val_text(cls, v: Any) -> str:
        return _coerce_text_field(v, "")

    @field_validator(
        "coefficientsConfidenceIntervalsLevel",
        "predictionsDisplayConfidenceIntervalsLevel",
        mode="before",
    )
    @classmethod
    def _val_ci95(cls, v: Any) -> float:
        return coerce_ci(v, 0.95)

    @field_validator("probabilityPlotReferenceEnvelopeLevel", mode="before")
    @classmethod
    def _val_ci90(cls, v: Any) -> float:
        return coerce_ci(v, 0.90)

    @field_validator("predictionsMissionDuration", mode="before")
    @classmethod
    def _val_mission_dur(cls, v: Any) -> float:
        return coerce_float(v, 1.0)

    @field_validator("fittedModelEquationDecimals", mode="before")
    @classmethod
    def _val_decimals(cls, v: Any) -> int:
        return max(0, min(15, coerce_int(v, 3)))

    @field_validator("predictionsTimeIntervals", mode="before")
    @classmethod
    def _val_intervals(cls, v: Any) -> int:
        return max(1, coerce_int(v, 10))

    @field_validator("seed", mode="before")
    @classmethod
    def _val_seed(cls, v: Any) -> int:
        return coerce_int(v, 1)


# ---------------------------------------------------------------------------
# Formatting, Math, & Utility Helpers
# ---------------------------------------------------------------------------


def _effective_method(opts: RecurrentEventOptions) -> str:
    if opts.model in ("duane", "piecewise"):
        return "LS"
    if opts.model == "logLinear":
        return "MLE"
    return "MLE" if opts.estimationMethod == "mle" else "LS"


def _format_compact_number(val: float) -> str:
    if not math.isfinite(val):
        return str(val)
    if val == int(val) and abs(val) < 1e15:
        return str(int(val))
    return f"{val:.12g}"


def _format_level_pct(level: float) -> str:
    pct = 100.0 * level
    if abs(pct - round(pct)) < 1e-9:
        return str(int(round(pct)))
    return f"{pct:.6g}"


def _bound_overtitle(level: float, direction: str) -> str:
    pct = _format_level_pct(level)
    if direction == "lower":
        return f"{pct}% Lower Bound"
    if direction == "upper":
        return f"{pct}% Upper Bound"
    return f"{pct}% CI"


def _format_equation_number(val: float, decimals: int) -> str:
    d = max(0, int(decimals))
    if math.isfinite(val) and val != 0.0 and round(val, d) == 0.0:
        return f"{val:.{max(1, d)}e}"
    return f"{val:.{d}f}"


def _parse_positive_numbers(
    text: str, message: str, empty: Sequence[float] | None = None
) -> np.ndarray:
    s = (text or "").strip()
    if not s:
        return np.array(list(empty) if empty is not None else [], dtype=np.float64)
    tokens = [tok for tok in re.split(r"[,;\s]+", s) if tok]
    if not tokens:
        return np.array(list(empty) if empty is not None else [], dtype=np.float64)
    vals: list[float] = []
    for tok in tokens:
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(message) from exc
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(message)
        vals.append(v)
    return np.array(vals, dtype=np.float64)


def _critical_value(level: float, df: float | None, direction: str) -> float:
    prob = (1.0 + level) / 2.0 if direction == "twoSided" else level
    prob = float(np.clip(prob, 1e-15, 1.0 - 1e-15))
    if df is not None and math.isfinite(df) and df > 0.0:
        return float(stats.t.ppf(prob, df))
    return float(stats.norm.ppf(prob))


def _bound_probabilities(level: float, direction: str) -> dict[str, float]:
    if direction == "twoSided":
        return {"lower": (1.0 - level) / 2.0, "upper": (1.0 + level) / 2.0}
    if direction == "lower":
        return {"lower": 1.0 - level}
    return {"upper": level}


def _plotting_positions(n: int, method: str) -> np.ndarray:
    rank = np.arange(1, n + 1, dtype=np.float64)
    if method == "benard":
        return (rank - 0.3) / (n + 0.4)
    if method == "hazen":
        return (rank - 0.5) / n
    if method == "mean":
        return rank / (n + 1.0)
    if method == "blom":
        return (rank - 0.375) / (n + 0.25)
    # Default: "median"
    return stats.beta.ppf(0.5, rank, n - rank + 1.0)


def _is_cov_pd(cov: np.ndarray) -> bool:
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        return False
    if not np.all(np.isfinite(cov)):
        return False
    sym = 0.5 * (cov + cov.T)
    try:
        eigvals = np.linalg.eigvalsh(sym)
    except np.linalg.LinAlgError:
        return False
    return bool(np.all(eigvals > 0.0))


def _log_int_exp(u0: np.ndarray, u1: np.ndarray, b: float) -> np.ndarray:
    """Compute log(int_{u0}^{u1} exp(b * u) du) accurately for all b in R."""
    du = u1 - u0
    z = b * du
    out = np.empty_like(du, dtype=np.float64)
    small = np.abs(z) < 1e-6
    if np.any(small):
        zs = z[small]
        # int_0^du exp(b*v) dv = du * (1 + z/2 + z^2/6 + z^3/24 + z^4/120)
        poly = 1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs * (1.0 / 24.0 + zs / 120.0)))
        out[small] = b * u0[small] + np.log(du[small]) + np.log(poly)
    big = ~small
    if np.any(big):
        if b > 0.0:
            out[big] = b * u1[big] + np.log(-np.expm1(-z[big])) - math.log(b)
        else:
            out[big] = b * u0[big] + np.log(-np.expm1(z[big])) - math.log(-b)
    return out


def _trunc_exp_mean_var(u0: np.ndarray, u1: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of U with density proportional to exp(b*u) on [u0, u1]."""
    du = u1 - u0
    z = b * du
    mean = np.empty_like(du, dtype=np.float64)
    var = np.empty_like(du, dtype=np.float64)
    small = np.abs(z) < 1e-4
    if np.any(small):
        dus = du[small]
        zs = z[small]
        # E[V]/du = 1/2 + z/12 - z^3/720 + z^5/30240
        mean_v = dus * (0.5 + zs / 12.0 - (zs ** 3) / 720.0 + (zs ** 5) / 30240.0)
        # Var(V)/du^2 = 1/12 - z^2/720 + z^4/30240
        var_v = (dus ** 2) * (1.0 / 12.0 - (zs ** 2) / 720.0 + (zs ** 4) / 30240.0)
        mean[small] = u0[small] + mean_v
        var[small] = var_v
    big = ~small
    if np.any(big):
        dub = du[big]
        zb = z[big]
        if b > 0.0:
            # e^z / (e^z - 1) = 1 / (1 - e^{-z}) = -1 / expm1(-z)
            neg_expm1 = -np.expm1(-zb)
            mean_v = dub / neg_expm1 - 1.0 / b
            ratio = np.exp(-0.5 * zb) / neg_expm1
            var_v = 1.0 / (b * b) - (dub * ratio) ** 2
        else:
            # e^z / (e^z - 1) = -e^z / (1 - e^z) = e^z / expm1(z)
            expm1_z = np.expm1(zb)  # negative
            mean_v = dub * np.exp(zb) / expm1_z - 1.0 / b
            ratio = np.exp(0.5 * zb) / (-expm1_z)
            var_v = 1.0 / (b * b) - (dub * ratio) ** 2
        mean[big] = u0[big] + mean_v
        var[big] = np.maximum(var_v, 0.0)
    return mean, var


def _poisson_deviance_residuals(observed: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Exact signed Poisson deviance residuals with Horner series stabilization near obs == mean."""
    obs = np.asarray(observed, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.where(
            obs > 0.0,
            2.0 * (obs * np.log(np.where(obs > 0.0, obs / mu, 1.0)) - (obs - mu)),
            2.0 * mu,
        )
    close = (obs > 0.0) & (np.abs(mu - obs) < 0.01 * obs)
    if np.any(close):
        ratio = (mu[close] - obs[close]) / obs[close]
        poly = np.full_like(ratio, 1.0 / 12.0)
        for power in range(11, 1, -1):
            poly = ((-1.0) ** power) / power + ratio * poly
        dev[close] = 2.0 * obs[close] * (ratio ** 2) * poly
    return np.sign(obs - mu) * np.sqrt(np.maximum(0.0, dev))


def _poisson_quantile_residuals(
    observed: np.ndarray, mean: np.ndarray, seed: int
) -> np.ndarray:
    """Dunn & Smyth (1996) randomized quantile residuals evaluated in log-tail space."""
    obs = np.asarray(observed, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=len(obs))

    log_mass = stats.poisson.logpmf(obs, mu)
    log_cdf_prev = stats.poisson.logcdf(obs - 1.0, mu)
    log_sf = stats.poisson.logsf(obs, mu)

    log_lower = np.logaddexp(log_cdf_prev, np.log(u) + log_mass)
    log_upper = np.logaddexp(log_sf, np.log1p(-u) + log_mass)

    left = log_lower <= log_upper
    residual = np.empty_like(obs, dtype=np.float64)
    if np.any(left):
        residual[left] = special.ndtri_exp(np.minimum(log_lower[left], 0.0))
    if np.any(~left):
        residual[~left] = -special.ndtri_exp(np.minimum(log_upper[~left], 0.0))
    if not np.all(np.isfinite(residual)):
        raise ValueError(
            "Finite randomized quantile residuals could not be calculated for this fitted count model."
        )
    return residual


# ---------------------------------------------------------------------------
# Model Fitting Engines (Exact ReliaGrowR 0.7 Parity)
# ---------------------------------------------------------------------------


def _ols_fit(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Exact OLS regression matching R `stats::lm`, `vcov`, `logLik`, `AIC`, `BIC`."""
    n, p = X.shape
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < p:
        raise ValueError("Design matrix is rank-deficient; the regression model cannot be fitted.")
    fitted = X @ coef
    resid = y - fitted
    rss = float(np.sum(resid ** 2))
    df_res = n - p
    if df_res <= 0:
        raise ValueError("Not enough observations to estimate regression residual variance.")
    s2 = rss / df_res
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        xtx_inv = np.full((p, p), np.nan, dtype=np.float64)
    vcov = s2 * xtx_inv
    # R stats::logLik.lm: -0.5 * n * (log(2*pi) + 1 + log(rss / n))
    if rss <= 0.0:
        ll = float("inf")
    else:
        ll = -0.5 * n * (math.log(2.0 * math.pi) + 1.0 + math.log(rss / n))
    df_ll = p + 1
    aic = -2.0 * ll + 2.0 * df_ll
    bic = -2.0 * ll + math.log(n) * df_ll
    return {
        "coef": coef,
        "vcov": vcov,
        "fitted": fitted,
        "resid": resid,
        "rss": rss,
        "df_res": float(df_res),
        "logLik": float(ll),
        "df_ll": int(df_ll),
        "aic": float(aic),
        "bic": float(bic),
    }


def _fit_duane(time: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    cum_counts = np.cumsum(counts)
    log_t = np.log(time)
    log_mtbf = np.log(time / cum_counts)
    X = np.column_stack([np.ones(len(time)), log_t])
    lm = _ols_fit(X, log_mtbf)

    beta0, alpha = float(lm["coef"][0]), float(lm["coef"][1])
    A = math.exp(beta0)
    J = np.diag([A, 1.0])
    cov = J @ lm["vcov"] @ J

    fitted_mtbf = np.exp(lm["fitted"])
    fitted_cum_events = time / fitted_mtbf
    return {
        "model": "duane",
        "method": "LS",
        "scale": 1.0,
        "param_keys": ["A", "alpha"],
        "estimates": [A, alpha],
        "positive": [True, False],
        "covariance": cov.tolist(),
        "lm_coef": lm["coef"].tolist(),
        "lm_vcov": lm["vcov"].tolist(),
        "df": lm["df_res"],
        "df_ll": lm["df_ll"],
        "logLik": lm["logLik"],
        "aic": lm["aic"],
        "bic": lm["bic"],
        "fitted_cum_events": fitted_cum_events.tolist(),
        "reg_fitted": lm["fitted"].tolist(),
        "reg_resid": lm["resid"].tolist(),
        "warnings": [],
    }


def _fit_crow_amsaa_ls(time: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    cum_counts = np.cumsum(counts)
    log_t = np.log(time)
    log_n = np.log(cum_counts)
    X = np.column_stack([np.ones(len(time)), log_t])
    lm = _ols_fit(X, log_n)

    beta0, beta = float(lm["coef"][0]), float(lm["coef"][1])
    lam = math.exp(beta0)
    J = np.diag([lam, 1.0])
    cov = J @ lm["vcov"] @ J

    fitted_cum_events = np.exp(lm["fitted"])
    return {
        "model": "crowAmsaa",
        "method": "LS",
        "scale": 1.0,
        "param_keys": ["lambda", "beta"],
        "estimates": [lam, beta],
        "positive": [True, False],
        "covariance": cov.tolist(),
        "lm_coef": lm["coef"].tolist(),
        "lm_vcov": lm["vcov"].tolist(),
        "df": lm["df_res"],
        "df_ll": lm["df_ll"],
        "logLik": lm["logLik"],
        "aic": lm["aic"],
        "bic": lm["bic"],
        "fitted_cum_events": fitted_cum_events.tolist(),
        "reg_fitted": lm["fitted"].tolist(),
        "reg_resid": lm["resid"].tolist(),
        "warnings": [],
    }


def _fit_crow_amsaa_mle(time: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    T = float(time[-1])
    s = time / T
    N = float(np.sum(counts))
    log_s = np.log(s)
    # Ratios s_{i-1}/s_i for i >= 1; log_r < 0 strictly
    log_r = np.log(s[:-1] / s[1:])
    c0 = float(counts[0])
    c_rest = counts[1:]

    def neg_prof(log_beta: float) -> float:
        beta = math.exp(log_beta)
        w = beta * log_r  # strictly negative
        # Guard underflow/overflow
        term0 = c0 * beta * float(log_s[0])
        log_1m = np.log(np.maximum(-np.expm1(w), 1e-300))
        val = term0 + float(np.sum(c_rest * (beta * log_s[1:] + log_1m)))
        return -val

    # Coarse grid to bracket global minimum safely (strictly convex in beta)
    grid = np.linspace(-18.0, 6.0, 241)
    vals = np.array([neg_prof(float(g)) for g in grid], dtype=np.float64)
    idx = int(np.argmin(vals))
    lo = float(grid[max(0, idx - 2)])
    hi = float(grid[min(len(grid) - 1, idx + 2)])
    if idx == 0:
        lo = -35.0
    if idx == len(grid) - 1:
        hi = 14.0

    res = optimize.minimize_scalar(
        neg_prof, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13}
    )
    beta = math.exp(float(res.x))

    # Newton polish on exact score d(ell)/d(beta) = 0
    for _ in range(15):
        w = beta * log_r
        neg_expm1 = -np.expm1(w)
        if np.any(neg_expm1 <= 0.0):
            break
        q = np.exp(w)
        # score = c0*log(s0) + sum_{i>=1} c_i*(log(s_i) - q_i*log_r_i / (1 - q_i))
        score = c0 * float(log_s[0]) + float(
            np.sum(c_rest * (log_s[1:] - (q / neg_expm1) * log_r))
        )
        # H_bb = sum_{i>=1} c_i * q_i * log_r_i^2 / (1 - q_i)^2
        hess = float(np.sum(c_rest * q * (log_r ** 2) / (neg_expm1 ** 2)))
        if not (math.isfinite(score) and math.isfinite(hess) and hess > 0.0):
            break
        step = score / hess
        cand = beta + step
        if cand <= 0.0:
            break
        beta = cand
        if abs(step) <= 1e-13 * max(1.0, beta):
            break

    lam_star = N

    # ReliaGrowR 0.7 bound check (reject pathological near-zero boundary solutions)
    if (
        not math.isfinite(beta)
        or not math.isfinite(lam_star)
        or beta <= 1e-6 * 1.01
        or lam_star <= 1e-10 * 1.01
    ):
        raise ValueError(
            "The power-law estimate reached a numerical bound. This fit cannot be reported reliably."
        )

    w = beta * log_r
    neg_expm1 = -np.expm1(w)
    q = np.exp(w)
    h_bb = float(np.sum(c_rest * q * (log_r ** 2) / (neg_expm1 ** 2)))

    # Expected interval counts without cancellation
    d_rest = (s[1:] ** beta) * neg_expm1
    d = np.concatenate(([float(s[0] ** beta)], d_rest))
    mu = lam_star * d
    fitted_cum_events = lam_star * (s ** beta)

    if not (np.all(np.isfinite(mu)) and np.all(mu > 0.0)):
        raise ValueError("The model returned non-finite estimates. The fit cannot be reported.")

    # Full grouped Poisson log-likelihood (including -sum(lgamma(c + 1)))
    ll = float(np.sum(stats.poisson.logpmf(counts, mu)))
    n = len(counts)
    aic = -2.0 * ll + 4.0
    bic = -2.0 * ll + 2.0 * math.log(n)

    # Covariance on dimensionless (beta, lambda*), then delta transform to (lambda, beta)
    var_beta = 1.0 / h_bb if (math.isfinite(h_bb) and h_bb > 0.0) else float("nan")
    var_lam_star = N
    cov_star = np.array([[var_beta, 0.0], [0.0, var_lam_star]], dtype=np.float64)

    lam = lam_star / (T ** beta)
    J = np.array(
        [[-lam * math.log(T), T ** (-beta)], [1.0, 0.0]],
        dtype=np.float64,
    )
    cov = J @ cov_star @ J.T

    return {
        "model": "crowAmsaa",
        "method": "MLE",
        "scale": T,
        "param_keys": ["lambda", "beta"],
        "estimates": [lam, beta],
        "positive": [True, True],
        "covariance": cov.tolist(),
        "df": None,  # Inf -> normal critical value
        "df_ll": 2,
        "logLik": ll,
        "aic": aic,
        "bic": bic,
        "fitted_cum_events": fitted_cum_events.tolist(),
        "warnings": [],
    }


def _fit_log_linear_mle(time: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    T = float(time[-1])
    s = time / T
    s_prev = np.concatenate(([0.0], s[:-1]))
    N = float(np.sum(counts))
    u0_tot = np.array([0.0], dtype=np.float64)
    u1_tot = np.array([1.0], dtype=np.float64)

    def neg_prof(b: float) -> float:
        log_I = _log_int_exp(s_prev, s, b)
        log_tot = float(_log_int_exp(u0_tot, u1_tot, b)[0])
        return -float(np.sum(counts * (log_I - log_tot)))

    grid = np.linspace(-40.0, 40.0, 321)
    vals = np.array([neg_prof(float(g)) for g in grid], dtype=np.float64)
    idx = int(np.argmin(vals))
    lo = float(grid[max(0, idx - 2)])
    hi = float(grid[min(len(grid) - 1, idx + 2)])
    res = optimize.minimize_scalar(
        neg_prof, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13}
    )
    b_star = float(res.x)

    # Newton polish on exact profile score: sum(c_i * E_i[U]) - N * E_[0,1][U] = 0
    for _ in range(15):
        m_i, v_i = _trunc_exp_mean_var(s_prev, s, b_star)
        m_tot, v_tot = _trunc_exp_mean_var(u0_tot, u1_tot, b_star)
        score = float(np.sum(counts * m_i) - N * m_tot[0])
        hess = float(N * v_tot[0] - np.sum(counts * v_i))
        if not (math.isfinite(score) and math.isfinite(hess) and hess > 0.0):
            break
        step = score / hess
        b_star += step
        if abs(step) <= 1e-13 * max(1.0, abs(b_star)):
            break

    log_tot = float(_log_int_exp(u0_tot, u1_tot, b_star)[0])
    a_star = math.log(N) - log_tot

    # ReliaGrowR 0.7 bound check (reject fits at |b*| >= 5 or |a*| >= 20)
    if (
        not math.isfinite(a_star)
        or not math.isfinite(b_star)
        or abs(b_star) >= 5.0 - 1e-4
        or abs(a_star) >= 20.0 - 1e-4
    ):
        raise ValueError(
            "The log-linear estimate reached a numerical bound. This fit cannot be reported reliably."
        )

    # Exact observed information matrix on dimensionless (a*, b*)
    m_i, v_i = _trunc_exp_mean_var(s_prev, s, b_star)
    m_tot, v_tot = _trunc_exp_mean_var(u0_tot, u1_tot, b_star)
    H_aa = N
    H_ab = N * float(m_tot[0])
    H_bb = N * (float(v_tot[0]) + float(m_tot[0]) ** 2) - float(np.sum(counts * v_i))
    H = np.array([[H_aa, H_ab], [H_ab, H_bb]], dtype=np.float64)
    try:
        cov_star = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov_star = np.full((2, 2), np.nan, dtype=np.float64)

    a_rep = a_star - math.log(T)
    b_rep = b_star / T
    J = np.diag([1.0, 1.0 / T])
    cov = J @ cov_star @ J

    log_I = _log_int_exp(s_prev, s, b_star)
    mu = np.exp(a_star + log_I)
    fitted_cum_events = np.cumsum(mu)

    if not (np.all(np.isfinite(mu)) and np.all(mu > 0.0)):
        raise ValueError("The model returned non-finite estimates. The fit cannot be reported.")

    ll = float(np.sum(stats.poisson.logpmf(counts, mu)))
    n = len(counts)
    aic = -2.0 * ll + 4.0
    bic = -2.0 * ll + 2.0 * math.log(n)

    return {
        "model": "logLinear",
        "method": "MLE",
        "scale": T,
        "param_keys": ["a", "b"],
        "estimates": [a_rep, b_rep],
        "positive": [False, False],
        "covariance": cov.tolist(),
        "df": None,  # Inf -> normal critical value
        "df_ll": 2,
        "logLik": ll,
        "aic": aic,
        "bic": bic,
        "fitted_cum_events": fitted_cum_events.tolist(),
        "warnings": [],
    }


def _piecewise_profile_eval(
    x: np.ndarray, y: np.ndarray, psi: np.ndarray, *, min_seg_obs: int = 1
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Evaluate continuous piecewise linear profile RSS at sorted log-time breakpoints `psi`."""
    psi_s = np.sort(np.asarray(psi, dtype=np.float64))
    if len(psi_s) == 0 or not np.all(np.isfinite(psi_s)):
        return float("inf"), None, None
    if psi_s[0] <= x[0] or psi_s[-1] >= x[-1]:
        return float("inf"), None, None
    if len(psi_s) > 1 and np.any(np.diff(psi_s) <= 1e-12):
        return float("inf"), None, None

    # Enforce minimum observations in each segment
    edges = np.concatenate(([x[0] - 1.0], psi_s, [x[-1] + 1.0]))
    for seg in range(len(edges) - 1):
        cnt = int(np.sum((x > edges[seg]) & (x <= edges[seg + 1])))
        req = 2 if (seg == 0 or seg == len(edges) - 2) and min_seg_obs >= 2 else min_seg_obs
        if cnt < req:
            return float("inf"), None, None

    hinges = np.maximum(x[:, None] - psi_s[None, :], 0.0)
    X = np.column_stack([np.ones(len(x)), x, hinges])
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        return float("inf"), None, None
    resid = y - X @ coef
    return float(np.sum(resid ** 2)), coef, resid


def _muggeo_optimize(
    x: np.ndarray,
    y: np.ndarray,
    psi_init: np.ndarray,
    *,
    min_seg_obs: int = 2,
    max_iter: int = 60,
) -> tuple[np.ndarray, float]:
    """Muggeo (2003) iterative linearization with step-halving for continuous segmented regression."""
    psi = np.sort(np.asarray(psi_init, dtype=np.float64).copy())
    k = len(psi)
    best_rss, _, _ = _piecewise_profile_eval(x, y, psi, min_seg_obs=min_seg_obs)
    best_psi = psi.copy()

    for _ in range(max_iter):
        U = np.maximum(x[:, None] - psi[None, :], 0.0)
        V = -(x[:, None] > psi[None, :]).astype(np.float64)
        X = np.column_stack([np.ones(len(x)), x, U, V])
        coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < X.shape[1]:
            break
        delta = coef[2 : 2 + k]
        gamma = coef[2 + k :]
        if np.any(np.abs(delta) < 1e-12):
            break
        step = gamma / delta
        if not np.all(np.isfinite(step)):
            break
        cur_rss, _, _ = _piecewise_profile_eval(x, y, psi, min_seg_obs=min_seg_obs)
        h = 1.0
        accepted = False
        while h >= 1e-5:
            cand = np.sort(psi + h * step)
            cand_rss, _, _ = _piecewise_profile_eval(x, y, cand, min_seg_obs=min_seg_obs)
            if cand_rss <= cur_rss + 1e-12:
                psi = cand
                accepted = True
                if cand_rss < best_rss:
                    best_rss = cand_rss
                    best_psi = cand.copy()
                break
            h *= 0.5
        if not accepted or float(np.max(np.abs(h * step))) < 1e-10:
            break

    # Local derivative-free polish on profile RSS
    if math.isfinite(best_rss):
        if k == 1:
            # Find the adjacent x bracket around best_psi[0] and polish locally
            eps = max(1e-9, 1e-6 * (x[-1] - x[0]))
            lo = max(float(x[1]) + eps if min_seg_obs >= 2 else float(x[0]) + eps, best_psi[0] - 0.15 * (x[-1] - x[0]))
            hi = min(float(x[-2]) - eps if min_seg_obs >= 2 else float(x[-1]) - eps, best_psi[0] + 0.15 * (x[-1] - x[0]))
            if lo < hi:
                res = optimize.minimize_scalar(
                    lambda p: _piecewise_profile_eval(x, y, np.array([p]), min_seg_obs=min_seg_obs)[0],
                    bounds=(lo, hi),
                    method="bounded",
                    options={"xatol": 1e-11},
                )
                if math.isfinite(float(res.fun)) and float(res.fun) < best_rss:
                    best_rss = float(res.fun)
                    best_psi = np.array([float(res.x)], dtype=np.float64)
        else:
            res = optimize.minimize(
                lambda p: _piecewise_profile_eval(x, y, p, min_seg_obs=min_seg_obs)[0],
                best_psi,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 400},
            )
            cand = np.sort(np.asarray(res.x, dtype=np.float64))
            cand_rss, _, _ = _piecewise_profile_eval(x, y, cand, min_seg_obs=min_seg_obs)
            if math.isfinite(cand_rss) and cand_rss < best_rss:
                best_rss = cand_rss
                best_psi = cand

    return best_psi, best_rss


def _fit_piecewise_nhpp(
    time: np.ndarray,
    counts: np.ndarray,
    use_starting_breaks: bool,
    starting_breaks_str: str,
    seed: int,
) -> dict[str, Any]:
    cum_counts = np.cumsum(counts)
    x = np.log(time)
    y = np.log(cum_counts)
    n = len(time)

    if use_starting_breaks:
        breaks = _parse_positive_numbers(
            starting_breaks_str,
            "Enter positive starting change-point times separated by commas.",
        )
        if (
            len(breaks) == 0
            or np.any(breaks <= float(np.min(time)))
            or np.any(breaks >= float(np.max(time)))
            or len(np.unique(breaks)) != len(breaks)
        ):
            raise ValueError(
                "Starting change points must be distinct and lie strictly between the first and last observed endpoints."
            )
        psi_starts = [np.log(np.sort(breaks))]
        k = len(breaks)
    else:
        k = 1
        # Automatic 1-breakpoint initialization (mirrors segmented::segmented(..., npsi = 1))
        if n < 5:
            raise ValueError(
                "At least five observation intervals are required to fit a piecewise power-law model with one change point."
            )
        eps = 1e-7 * (x[-1] - x[0])
        lo_x = float(x[1]) + eps
        hi_x = float(x[-2]) - eps
        grid = np.linspace(lo_x, hi_x, min(60, max(15, 3 * n)))
        mids = 0.5 * (x[1:-2] + x[2:-1])
        cands = np.unique(np.concatenate([grid, mids]))
        cands = cands[(cands > lo_x) & (cands < hi_x)]
        cand_rss = np.array(
            [_piecewise_profile_eval(x, y, np.array([c]), min_seg_obs=2)[0] for c in cands],
            dtype=np.float64,
        )
        order = np.argsort(cand_rss)
        psi_starts = [np.array([float(cands[i])], dtype=np.float64) for i in order[:5] if math.isfinite(cand_rss[i])]
        if not psi_starts:
            psi_starts = [np.array([0.5 * (x[0] + x[-1])], dtype=np.float64)]

    p_total = 2 + 2 * k
    if n <= p_total:
        raise ValueError(
            "Not enough observations to estimate the requested number of change points."
        )

    best_psi: np.ndarray | None = None
    best_rss = float("inf")
    min_seg = 2 if n >= 2 * (k + 1) else 1

    # Primary starts + deterministic seeded restarts (for multi-breakpoint robustness)
    starts_to_try = list(psi_starts)
    if use_starting_breaks:
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        span = float(x[-1] - x[0])
        for _ in range(4):
            jitter = rng.normal(0.0, 0.04 * span, size=k)
            cand = np.sort(psi_starts[0] + jitter)
            if cand[0] > x[0] and cand[-1] < x[-1]:
                starts_to_try.append(cand)

    for start in starts_to_try:
        psi_hat, rss_hat = _muggeo_optimize(x, y, start, min_seg_obs=min_seg)
        if math.isfinite(rss_hat) and rss_hat < best_rss:
            best_rss = rss_hat
            best_psi = psi_hat

    # Fallback with min_seg_obs = 1 if strict min_seg_obs = 2 found nothing
    if best_psi is None or not math.isfinite(best_rss):
        for start in starts_to_try:
            psi_hat, rss_hat = _muggeo_optimize(x, y, start, min_seg_obs=1)
            if math.isfinite(rss_hat) and rss_hat < best_rss:
                best_rss = rss_hat
                best_psi = psi_hat

    if best_psi is None or not math.isfinite(best_rss):
        raise ValueError("The piecewise power-law model failed to converge to valid change points.")

    rss, coef_cont, resid = _piecewise_profile_eval(x, y, best_psi, min_seg_obs=1)
    assert coef_cont is not None and resid is not None

    beta0 = float(coef_cont[0])
    beta1 = float(coef_cont[1])
    deltas = coef_cont[2:]
    fitted_log = y - resid
    fitted_cum_events = np.exp(fitted_log)

    # Full Gauss-Newton / Muggeo (2003) covariance for (Intercept, log_times, U1..Uk, psi1..psik)
    df_res = float(n - p_total)
    s2 = rss / df_res
    hinges = np.maximum(x[:, None] - best_psi[None, :], 0.0)
    Z = np.column_stack(
        [
            np.ones(n),
            x,
            hinges,
            -(x[:, None] > best_psi[None, :]).astype(np.float64) * deltas[None, :],
        ]
    )
    try:
        cov = s2 * np.linalg.inv(Z.T @ Z)
    except np.linalg.LinAlgError:
        cov = np.full((p_total, p_total), np.nan, dtype=np.float64)

    # Parameter keys matching R segmented::segmented.lm + .sareParameters
    param_keys = (
        ["(Intercept)", "log_times"]
        + [f"U{i + 1}.log_times" for i in range(k)]
        + [f"psi{i + 1}.log_times" for i in range(k)]
    )
    estimates = [beta0, beta1] + [float(d) for d in deltas] + [float(p) for p in best_psi]

    # Segment-level quantities matching ReliaGrowR::rga
    seg_slopes: list[float] = []
    seg_slopes_se: list[float] = []
    seg_growth_rates: list[float] = []
    seg_scales: list[float] = []
    for seg_idx in range(k + 1):
        slope_val = beta1 + float(np.sum(deltas[:seg_idx]))
        # Linear contrast vector on (Intercept, log_times, U1..Uk, psi1..psik)
        c_vec = np.zeros(p_total, dtype=np.float64)
        c_vec[1] = 1.0
        for m in range(seg_idx):
            c_vec[2 + m] = 1.0
        v_slope = float(c_vec @ cov @ c_vec) if np.all(np.isfinite(cov)) else float("nan")
        se_slope = math.sqrt(v_slope) if (math.isfinite(v_slope) and v_slope >= 0.0) else float("nan")

        intercept_seg = beta0 - float(np.sum(deltas[:seg_idx] * best_psi[:seg_idx]))
        scale_val = math.exp(intercept_seg)

        seg_slopes.append(slope_val)
        seg_slopes_se.append(se_slope)
        seg_growth_rates.append(1.0 - slope_val)
        seg_scales.append(scale_val)

    psi_se = (
        [math.sqrt(max(float(cov[2 + k + i, 2 + k + i]), 0.0)) for i in range(k)]
        if np.all(np.isfinite(cov))
        else [float("nan")] * k
    )

    ll = (
        float("inf")
        if rss <= 0.0
        else -0.5 * n * (math.log(2.0 * math.pi) + 1.0 + math.log(rss / n))
    )
    df_ll = p_total + 1
    aic = -2.0 * ll + 2.0 * df_ll
    bic = -2.0 * ll + math.log(n) * df_ll

    return {
        "model": "piecewise",
        "method": "LS",
        "scale": 1.0,
        "param_keys": param_keys,
        "estimates": estimates,
        "positive": [False] * p_total,
        "covariance": cov.tolist(),
        "df": df_res,
        "df_ll": int(df_ll),
        "logLik": float(ll),
        "aic": float(aic),
        "bic": float(bic),
        "fitted_cum_events": fitted_cum_events.tolist(),
        "reg_fitted": fitted_log.tolist(),
        "reg_resid": resid.tolist(),
        "psi": best_psi.tolist(),
        "psi_se": psi_se,
        "breaks": [math.exp(float(p)) for p in best_psi],
        "seg_slopes": seg_slopes,
        "seg_slopes_se": seg_slopes_se,
        "seg_growth_rates": seg_growth_rates,
        "seg_scales": seg_scales,
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# Cached @jasp.step Compute Functions (Loop OUTSIDE Step per Subgroup!)
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _fit_subgroup_step(
    time_vals: tuple[float, ...],
    count_vals: tuple[float, ...],
    time_type: str,
    model: str,
    method: str,
    use_starting_breaks: bool,
    starting_breaks_str: str,
    seed: int,
) -> dict[str, Any]:
    """Fit one subgroup's recurrent-event model and validate estimates & covariance."""
    raw_time = np.array(time_vals, dtype=np.float64)
    counts = np.array(count_vals, dtype=np.float64)

    if len(raw_time) < 3:
        return {"error": "At least three observation intervals are required in each subgroup."}

    time = np.cumsum(raw_time) if time_type == "interval" else raw_time.copy()
    if np.any(np.diff(time) <= 0.0):
        return {
            "error": (
                "Cumulative interval endpoints must be strictly increasing within each subgroup. "
                "Order the rows by time or choose Interval durations."
            )
        }

    try:
        if model == "duane":
            rec = _fit_duane(time, counts)
        elif model == "piecewise":
            rec = _fit_piecewise_nhpp(time, counts, use_starting_breaks, starting_breaks_str, seed)
        elif model == "logLinear":
            rec = _fit_log_linear_mle(time, counts)
        elif model == "crowAmsaa":
            rec = _fit_crow_amsaa_mle(time, counts) if method == "MLE" else _fit_crow_amsaa_ls(time, counts)
        else:
            return {"error": f"Unknown recurrent-event model: {model!r}."}
    except Exception as exc:
        return {"error": str(exc)}

    estimates = np.asarray(rec["estimates"], dtype=np.float64)
    fitted = np.asarray(rec["fitted_cum_events"], dtype=np.float64)
    if not (np.all(np.isfinite(estimates)) and np.all(np.isfinite(fitted))):
        return {"error": "The model returned non-finite estimates. The fit cannot be reported."}

    cov = np.asarray(rec["covariance"], dtype=np.float64)
    inference_available = _is_cov_pd(cov)
    warnings = list(rec.get("warnings") or [])
    if not inference_available:
        warnings.append(
            "The covariance matrix is singular or not positive definite. "
            "Standard errors and confidence intervals are unavailable."
        )

    rec["time"] = time.tolist()
    rec["counts"] = counts.tolist()
    rec["cumulative_counts"] = np.cumsum(counts).tolist()
    rec["inference_available"] = inference_available
    rec["warnings"] = list(dict.fromkeys(warnings))
    rec["error"] = None
    return rec


@jasp.step(cache="auto")
def _quantile_residuals_step(
    counts: tuple[float, ...],
    interval_means: tuple[float, ...],
    seed: int,
) -> dict[str, Any]:
    """Deterministic cached Dunn-Smyth randomized quantile residuals shared across plots & exports."""
    obs = np.array(counts, dtype=np.float64)
    mu = np.array(interval_means, dtype=np.float64)
    if not (np.all(np.isfinite(mu)) and np.all(mu > 0.0)):
        return {
            "error": (
                "The fitted curve does not give finite positive expected counts in every interval. "
                "Count residuals and probability diagnostics require a valid increasing NHPP cumulative mean."
            ),
            "values": None,
        }
    try:
        vals = _poisson_quantile_residuals(obs, mu, seed)
    except Exception as exc:
        return {"error": str(exc), "values": None}
    return {"error": None, "values": vals.tolist()}


# ---------------------------------------------------------------------------
# Fit Inspection & Residual Helpers
# ---------------------------------------------------------------------------


def _coefficient_labels(fit: dict[str, Any]) -> list[str]:
    keys: list[str] = list(fit["param_keys"])
    if fit["model"] != "piecewise":
        return keys
    out: list[str] = []
    for k in keys:
        if k == "(Intercept)":
            out.append("Intercept")
        elif k == "log_times":
            out.append("Slope (segment 1)")
        else:
            m_u = re.match(r"^U([0-9]+)\.log_times$", k)
            if m_u:
                out.append(f"Slope change (change point {m_u.group(1)})")
                continue
            m_p = re.match(r"^psi([0-9]+)\.log_times$", k)
            if m_p:
                out.append(f"Change point {m_p.group(1)} (log time)")
                continue
            out.append(k)
    return out


def _fit_breakpoints(fit: dict[str, Any]) -> np.ndarray:
    if fit["model"] != "piecewise":
        return np.array([], dtype=np.float64)
    return np.array(fit.get("breaks") or [], dtype=np.float64)


def _interval_means(fit: dict[str, Any]) -> np.ndarray:
    fitted = np.asarray(fit["fitted_cum_events"], dtype=np.float64)
    means = np.diff(np.concatenate(([0.0], fitted)))
    if not (np.all(np.isfinite(means)) and np.all(means > 0.0)):
        raise ValueError(
            "The fitted curve does not give finite positive expected counts in every interval. "
            "Count residuals and probability diagnostics require a valid increasing NHPP cumulative mean."
        )
    return means


def _compute_residual(
    fit: dict[str, Any], res_type: str, quantile_res: dict[str, Any] | None = None
) -> np.ndarray:
    if res_type == "quantile":
        if quantile_res is None or quantile_res.get("error"):
            raise ValueError(
                quantile_res["error"]
                if quantile_res and quantile_res.get("error")
                else "Randomized quantile residuals are unavailable."
            )
        return np.asarray(quantile_res["values"], dtype=np.float64)

    if res_type == "regression":
        if fit["method"] != "LS":
            raise ValueError(
                "Regression residuals are available only for least-squares fits. Choose another residual type."
            )
        return np.asarray(fit["reg_resid"], dtype=np.float64)

    mu = _interval_means(fit)
    obs = np.asarray(fit["counts"], dtype=np.float64)
    diff = obs - mu
    if res_type == "response":
        return diff
    if res_type == "pearson":
        return diff / np.sqrt(mu)
    if res_type == "deviance":
        return _poisson_deviance_residuals(obs, mu)
    raise ValueError(f"Unknown residual type: {res_type!r}.")


# ---------------------------------------------------------------------------
# Prediction Math (Exact Parity with recurrentevents-predictions.R)
# ---------------------------------------------------------------------------


def _build_prediction_times(
    fit: dict[str, Any], opts: RecurrentEventOptions, *, for_plot: bool = False
) -> np.ndarray:
    msg = "Prediction times must be positive finite numbers. Enter numbers separated by commas."
    time_obs = np.asarray(fit["time"], dtype=np.float64)
    t_min = float(np.min(time_obs))
    t_max = float(np.max(time_obs))
    grid = opts.predictionsTimeGrid

    if grid == "customAbsolute":
        times = np.unique(
            _parse_positive_numbers(
                opts.predictionsTimeValues,
                msg,
                empty=[t_max * 0.25, t_max * 0.5, t_max * 0.75],
            )
        )
    elif grid == "customRelative":
        pct_msg = "Enter positive percentages of maximum follow-up, separated by commas."
        pcts = _parse_positive_numbers(opts.predictionsTimePercentages, pct_msg)
        if len(pcts) == 0:
            raise ValueError(pct_msg)
        times = np.unique(t_max * pcts / 100.0)
    elif grid == "quantiles":
        intervals = int(opts.predictionsTimeIntervals)
        if intervals > 10000:
            raise ValueError("Specify no more than 10,001 prediction times.")
        times = np.linspace(t_min, t_max, intervals + 1)
    elif grid == "sequence":
        from_arr = _parse_positive_numbers(opts.predictionsTimeFrom, msg, empty=[t_min])
        to_arr = _parse_positive_numbers(opts.predictionsTimeTo, msg, empty=[t_max])
        if len(from_arr) != 1 or len(to_arr) != 1 or from_arr[0] > to_arr[0]:
            raise ValueError(
                "From and To must each contain one positive time, with From less than or equal to To."
            )
        t_from, t_to = float(from_arr[0]), float(to_arr[0])
        default_step = t_from if t_from == t_to else (t_to - t_from) / 10.0
        step_arr = _parse_positive_numbers(
            opts.predictionsTimeStep,
            "Step must contain one positive finite number.",
            empty=[default_step],
        )
        if len(step_arr) != 1 or (t_to - t_from) / float(step_arr[0]) > 10000.0:
            raise ValueError(
                "Specify one positive step producing no more than 10,001 prediction times."
            )
        step = float(step_arr[0])
        n_steps = int(math.floor((t_to - t_from) / step + 1e-10))
        times = t_from + np.arange(n_steps + 1, dtype=np.float64) * step
        times = times[times <= t_to + 1e-9 * max(1.0, step)]
    else:
        times = np.linspace(t_min, t_max, 11)

    if (
        not for_plot
        and grid in ("quantiles", "sequence")
        and opts.predictionsRoundTimeTableValues
    ):
        times = np.unique(np.round(times))
        if np.any(times <= 0.0):
            raise ValueError(
                "Rounding produces a non-positive evaluation time. "
                "Disable Round time table values to retain the original times."
            )

    if len(times) > 10001:
        raise ValueError("Specify no more than 10,001 prediction times.")

    if for_plot and len(times) > 1:
        lo_t, hi_t = float(np.min(times)), float(np.max(times))
        if opts.predictionsXAxisTransformation == "log":
            dense = np.exp(np.linspace(math.log(lo_t), math.log(hi_t), 250))
        else:
            dense = np.linspace(lo_t, hi_t, 250)
        brks = _fit_breakpoints(fit)
        times = np.unique(np.concatenate([times, dense, brks]))
        times = times[(times >= lo_t) & (times <= hi_t)]

    return np.unique(times)


def _cumulative_gradient(fit: dict[str, Any], times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (log_M(t), grad_M(t) w.r.t. reported parameter vector) matching `.sareCumulativeGradient`."""
    est = np.asarray(fit["estimates"], dtype=np.float64)
    log_t = np.log(times)
    model = fit["model"]

    if model == "piecewise":
        psi = np.asarray(fit["psi"], dtype=np.float64)
        k = len(psi)
        changes = est[2 : 2 + k]
        hinges = np.maximum(log_t[:, None] - psi[None, :], 0.0)
        log_mean = est[0] + est[1] * log_t + hinges @ changes
        ind = (log_t[:, None] > psi[None, :]).astype(np.float64)
        grad_log = np.column_stack([np.ones(len(times)), log_t, hinges, -ind * changes[None, :]])
        return log_mean, np.exp(log_mean)[:, None] * grad_log

    if model == "logLinear":
        a, b = float(est[0]), float(est[1])
        zeros = np.zeros_like(times, dtype=np.float64)
        log_mean = a + _log_int_exp(zeros, times, b)
        mean_u, _ = _trunc_exp_mean_var(zeros, times, b)
        mean = np.exp(log_mean)
        return log_mean, mean[:, None] * np.column_stack([np.ones(len(times)), mean_u])

    if model == "duane":
        A, alpha = float(est[0]), float(est[1])
        log_mean = (1.0 - alpha) * log_t - math.log(A)
        grad_log = np.column_stack([np.full(len(times), -1.0 / A), -log_t])
        return log_mean, np.exp(log_mean)[:, None] * grad_log

    # crowAmsaa (MLE or LS)
    lam, beta = float(est[0]), float(est[1])
    log_mean = math.log(lam) + beta * log_t
    grad_log = np.column_stack([np.full(len(times), 1.0 / lam), log_t])
    return log_mean, np.exp(log_mean)[:, None] * grad_log


def _predict_mission_reliability(
    fit: dict[str, Any],
    times: np.ndarray,
    duration: float,
    level: float,
    direction: str,
) -> dict[str, Any]:
    if not (math.isfinite(duration) and duration > 0.0):
        raise ValueError("Mission duration must be a positive finite number.")
    end = times + duration
    if np.any(~np.isfinite(end) | (end <= times)):
        raise ValueError(
            "The mission endpoints cannot be represented at these times. "
            "Adjust the duration or prediction range."
        )

    if fit["model"] == "piecewise":
        brks = _fit_breakpoints(fit)
        slopes = fit["seg_slopes"]
        for i, slope in enumerate(slopes):
            seg_from = 0.0 if i == 0 else float(brks[i - 1])
            seg_to = float("inf") if i >= len(brks) else float(brks[i])
            if slope <= 0.0 and np.any((times < seg_to) & (end > seg_from)):
                raise ValueError(
                    "Mission reliability requires a positive event rate throughout each mission. "
                    "Choose another model or prediction range."
                )

    if fit["model"] == "logLinear":
        a, b = float(fit["estimates"][0]), float(fit["estimates"][1])
        log_inc = a + _log_int_exp(times, end, b)
        with np.errstate(over="ignore", invalid="ignore"):
            increment = np.exp(log_inc)
        mean_u, _ = _trunc_exp_mean_var(times, end, b)
        grad_log_inc = np.column_stack([np.ones(len(times)), mean_u])
    else:
        start_log, start_grad = _cumulative_gradient(fit, times)
        end_log, end_grad = _cumulative_gradient(fit, end)
        with np.errstate(over="ignore", invalid="ignore"):
            increment = np.exp(start_log) * np.expm1(end_log - start_log)
        grad_log_inc = (end_grad - start_grad) / np.where(increment > 0.0, increment, 1.0)[:, None]

    if np.any(~np.isfinite(increment) | (increment <= 0.0)):
        raise ValueError(
            "The model cannot provide finite positive expected event counts over these missions. "
            "Adjust the duration or prediction range."
        )

    estimate = np.exp(-increment)
    lower = np.full(len(times), np.nan, dtype=np.float64)
    upper = np.full(len(times), np.nan, dtype=np.float64)

    if fit["inference_available"]:
        cov = np.asarray(fit["covariance"], dtype=np.float64)
        var = np.sum((grad_log_inc @ cov) * grad_log_inc, axis=1)
        crit = _critical_value(level, fit["df"], direction)
        half = crit * np.sqrt(np.maximum(var, 0.0))
        with np.errstate(over="ignore"):
            lower = np.exp(-np.exp(np.log(increment) + half))
            upper = np.exp(-np.exp(np.log(increment) - half))

    if direction == "lower":
        upper[:] = np.nan
    elif direction == "upper":
        lower[:] = np.nan

    max_obs = float(np.max(fit["time"]))
    return {
        "time": times,
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "subgroup": fit["label"],
        "forecast": end > max_obs,
    }


def _predict_measure(
    fit: dict[str, Any],
    times: np.ndarray,
    measure: str,
    level: float,
    direction: str,
    mission_duration: float = 1.0,
) -> dict[str, Any]:
    if measure == "missionReliability":
        return _predict_mission_reliability(fit, times, mission_duration, level, direction)

    if measure in ("survivalProbability", "failureProbability"):
        if measure == "survivalProbability":
            mean_dir = {"twoSided": "twoSided", "lower": "upper", "upper": "lower"}.get(
                direction, "twoSided"
            )
        else:
            mean_dir = direction
        base = _predict_measure(fit, times, "cumulativeEvents", level, mean_dir, mission_duration)
        if measure == "survivalProbability":
            est = np.exp(-base["estimate"])
            lo = np.exp(-base["upper"])
            hi = np.exp(-base["lower"])
        else:
            est = -np.expm1(-base["estimate"])
            lo = -np.expm1(-base["lower"])
            hi = -np.expm1(-base["upper"])
        return {
            "time": base["time"],
            "estimate": est,
            "lower": lo,
            "upper": hi,
            "subgroup": base["subgroup"],
            "forecast": base["forecast"],
        }

    # Evaluate M(t) and its log-scale SE directly (avoids exp overflow on gradient)
    log_mean, grad_M = _cumulative_gradient(fit, times)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.exp(log_mean)
    cov = np.asarray(fit["covariance"], dtype=np.float64)
    crit = _critical_value(level, fit["df"], direction)

    if fit["inference_available"]:
        if fit["model"] in ("duane", "crowAmsaa") and fit["method"] == "LS":
            # Exact OLS log-scale SE matches predict.lm(..., interval = "confidence")
            lm_vcov = np.asarray(fit["lm_vcov"], dtype=np.float64)
            X_new = np.column_stack([np.ones(len(times)), np.log(times)])
            var_log_m = np.sum((X_new @ lm_vcov) * X_new, axis=1)
        elif fit["model"] == "logLinear":
            b_val = float(fit["estimates"][1])
            mean_u, _ = _trunc_exp_mean_var(np.zeros_like(times), times, b_val)
            grad_log_m = np.column_stack([np.ones(len(times)), mean_u])
            var_log_m = np.sum((grad_log_m @ cov) * grad_log_m, axis=1)
        elif fit["model"] == "crowAmsaa":
            lam_val = float(fit["estimates"][0])
            grad_log_m = np.column_stack([np.full(len(times), 1.0 / lam_val), np.log(times)])
            var_log_m = np.sum((grad_log_m @ cov) * grad_log_m, axis=1)
        else:
            # piecewise: grad_M = mean * grad_log_m
            psi = np.asarray(fit["psi"], dtype=np.float64)
            k = len(psi)
            changes = np.asarray(fit["estimates"][2 : 2 + k], dtype=np.float64)
            log_t = np.log(times)
            hinges = np.maximum(log_t[:, None] - psi[None, :], 0.0)
            ind = (log_t[:, None] > psi[None, :]).astype(np.float64)
            grad_log_m = np.column_stack([np.ones(len(times)), log_t, hinges, -ind * changes[None, :]])
            var_log_m = np.sum((grad_log_m @ cov) * grad_log_m, axis=1)
        half_m = crit * np.sqrt(np.maximum(var_log_m, 0.0))
        with np.errstate(over="ignore"):
            m_lower = np.exp(log_mean - half_m)
            m_upper = np.exp(log_mean + half_m)
    else:
        m_lower = np.full(len(times), np.nan, dtype=np.float64)
        m_upper = np.full(len(times), np.nan, dtype=np.float64)

    if measure == "cumulativeEvents":
        estimate = mean
        lower = m_lower
        upper = m_upper
    elif measure == "cumulativeMeanTimeBetweenEvents":
        estimate = times / mean
        lower = times / m_upper
        upper = times / m_lower
    else:
        # eventIntensity or instantaneousMeanTimeBetweenEvents
        est_params = np.asarray(fit["estimates"], dtype=np.float64)
        model = fit["model"]
        log_t = np.log(times)
        gradient: np.ndarray | None
        if model == "logLinear":
            with np.errstate(over="ignore"):
                intensity = np.exp(est_params[0] + est_params[1] * times)
            gradient = np.column_stack([np.ones(len(times)), times])
        elif model == "piecewise":
            brks = _fit_breakpoints(fit)
            slopes = np.asarray(fit["seg_slopes"], dtype=np.float64)
            seg_idx = np.searchsorted(np.log(brks), log_t, side="right")
            seg_idx = np.clip(seg_idx, 0, len(slopes) - 1)
            intensity = mean * slopes[seg_idx] / times
            gradient = None
        elif model == "duane":
            A, alpha = float(est_params[0]), float(est_params[1])
            intensity = mean * (1.0 - alpha) / times
            gradient = (
                np.column_stack(
                    [np.full(len(times), -1.0 / A), -1.0 / (1.0 - alpha) - log_t]
                )
                if abs(1.0 - alpha) > 1e-15
                else None
            )
        else:
            lam, beta = float(est_params[0]), float(est_params[1])
            intensity = mean * beta / times
            gradient = (
                np.column_stack([np.full(len(times), 1.0 / lam), 1.0 / beta + log_t])
                if abs(beta) > 1e-15
                else None
            )

        estimate = intensity if measure == "eventIntensity" else 1.0 / intensity
        lower = np.full(len(times), np.nan, dtype=np.float64)
        upper = np.full(len(times), np.nan, dtype=np.float64)

        if gradient is not None and fit["inference_available"]:
            var_log_i = np.sum((gradient @ cov) * gradient, axis=1)
            half_i = crit * np.sqrt(np.maximum(var_log_i, 0.0))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                log_est = np.log(np.where(estimate > 0.0, estimate, np.nan))
                lower = np.exp(log_est - half_i)
                upper = np.exp(log_est + half_i)

    if direction == "lower":
        upper[:] = np.nan
    elif direction == "upper":
        lower[:] = np.nan

    if np.any(~np.isfinite(estimate) | (estimate <= 0.0)):
        raise ValueError(
            "The model cannot provide finite positive predictions at these times. "
            "Reduce the prediction range or choose another model."
        )

    max_obs = float(np.max(fit["time"]))
    return {
        "time": times,
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "subgroup": fit["label"],
        "forecast": times > max_obs,
    }


# ---------------------------------------------------------------------------
# Subgroup Extraction (Preserving Exact jasp.factor_levels Order)
# ---------------------------------------------------------------------------


def _extract_subgroups(
    df: pl.DataFrame, subgroup_cols: Sequence[str]
) -> tuple[bool, list[tuple[str, list[int]]]]:
    """Split row indices by subgroup combination preserving Arrow Dictionary factor levels."""
    n = df.height
    cols = [c for c in subgroup_cols if c]
    if not cols:
        return False, [("Full dataset", list(range(n)))]

    per_col_levels: list[list[str]] = []
    per_col_vals: list[list[str | None]] = []
    per_col_rank: list[dict[str, int]] = []
    for c in cols:
        series = df[c]
        levels = jasp.factor_levels(series)
        vals = col_to_str_list(series)
        if not levels:
            seen: dict[str, int] = {}
            for v in vals:
                if v is not None and v not in seen:
                    seen[v] = len(seen)
            levels = list(seen.keys())
        rank_map = {lv: i for i, lv in enumerate(levels)}
        per_col_levels.append(levels)
        per_col_vals.append(vals)
        per_col_rank.append(rank_map)

    groups_by_key: dict[tuple[int, ...], list[int]] = {}
    key_labels: dict[tuple[int, ...], str] = {}
    for row_idx in range(n):
        key_parts: list[int] = []
        label_parts: list[str] = []
        for col_i in range(len(cols)):
            v = per_col_vals[col_i][row_idx]
            assert v is not None
            key_parts.append(per_col_rank[col_i].get(v, len(per_col_rank[col_i])))
            label_parts.append(jasp.decode(v))
        key = tuple(key_parts)
        if key not in groups_by_key:
            groups_by_key[key] = []
            key_labels[key] = " / ".join(label_parts)
        groups_by_key[key].append(row_idx)

    ordered_keys = sorted(groups_by_key.keys())
    used_labels: dict[str, int] = {}
    result: list[tuple[str, list[int]]] = []
    for key in ordered_keys:
        raw_lbl = key_labels[key]
        if raw_lbl in used_labels:
            used_labels[raw_lbl] += 1
            lbl = f"{raw_lbl}.{used_labels[raw_lbl]}"
        else:
            used_labels[raw_lbl] = 0
            lbl = raw_lbl
        result.append((lbl, groups_by_key[key]))

    return True, result


# ---------------------------------------------------------------------------
# Plot Builders (Theme-Free Vega-Lite v6 via Altair & jasp-graphs)
# ---------------------------------------------------------------------------


def _palette_for_groups(palette_name: str, n_groups: int) -> list[str] | None:
    pal = jg.resolve_palette(palette_name)
    if not pal or n_groups <= 0:
        return None
    if len(pal) >= n_groups:
        return pal[:n_groups]
    return [pal[i % len(pal)] for i in range(n_groups)]


def _legend_spec(orient: str, title: str) -> alt.Legend | None:
    if orient == "none":
        return None
    eff = orient if orient in _LEGEND_ORIENTS else "right"
    return alt.Legend(title=title, orient=eff)


def _new_sub_report() -> jasp.Report:
    sub = jasp.Report()
    sub._emit_partial = lambda: None  # type: ignore[method-assign]
    return sub


def _build_prediction_chart(
    fits: Sequence[dict[str, Any]],
    preds: Sequence[dict[str, Any]],
    measure: str,
    opts: RecurrentEventOptions,
) -> alt.Chart | alt.LayerChart:
    x_log = opts.predictionsXAxisTransformation == "log"
    y_log = opts.predictionsYAxisScale == "log"
    is_prob = measure in ("survivalProbability", "failureProbability", "missionReliability")
    tu = fits[0].get("time_unit") if fits else None
    x_title = format_time_label("Mission start time" if measure == "missionReliability" else "Time", tu)
    y_title = _MEASURE_LABELS[measure]
    if measure in ("cumulativeMeanTimeBetweenEvents", "instantaneousMeanTimeBetweenEvents") and tu:
        y_title = format_time_label(y_title, tu)
    group_order = [f["label"] for f in fits]
    multi = len(group_order) > 1

    # Assemble curve and singleton rows
    curve_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    any_forecast = False
    all_times: list[float] = []

    for pred in preds:
        t_arr = np.asarray(pred["time"], dtype=np.float64)
        e_arr = np.asarray(pred["estimate"], dtype=np.float64)
        lo_arr = np.asarray(pred["lower"], dtype=np.float64)
        hi_arr = np.asarray(pred["upper"], dtype=np.float64)
        fc_arr = np.asarray(pred["forecast"], dtype=bool)
        if np.any(fc_arr):
            any_forecast = True
        is_singleton = len(np.unique(t_arr)) == 1
        target = single_rows if is_singleton else curve_rows
        for t_v, e_v, lo_v, hi_v in zip(t_arr, e_arr, lo_arr, hi_arr):
            if not (math.isfinite(t_v) and math.isfinite(e_v)):
                continue
            if x_log and t_v <= 0.0:
                continue
            if y_log and e_v <= 0.0:
                continue
            lo_clean = float(lo_v) if (math.isfinite(lo_v) and (not y_log or lo_v > 0.0)) else None
            hi_clean = float(hi_v) if (math.isfinite(hi_v) and (not y_log or hi_v > 0.0)) else None
            target.append(
                {
                    "time": float(t_v),
                    "estimate": float(e_v),
                    "lower": lo_clean,
                    "upper": hi_clean,
                    "subgroup": pred["subgroup"],
                }
            )
            all_times.append(float(t_v))

    if not curve_rows and not single_rows:
        raise ValueError(
            "No finite predictions remain after the selected axis transformations. "
            "Choose a different scale or evaluation range."
        )

    x_scale = alt.Scale(type="log") if x_log else alt.Scale(zero=False)
    if y_log:
        y_scale = alt.Scale(type="log")
    elif is_prob:
        y_scale = alt.Scale(domain=[0.0, 1.0])
    else:
        y_scale = alt.Scale(zero=False)

    x_enc = alt.X("time:Q", title=x_title, scale=x_scale)
    y_est_enc = alt.Y("estimate:Q", title=y_title, scale=y_scale)

    palette = _palette_for_groups(opts.colorPalette, len(group_order)) if multi else None
    color_scale = (
        alt.Scale(domain=group_order, range=palette)
        if palette is not None
        else alt.Scale(domain=group_order)
    )
    legend_obj = _legend_spec(opts.plotLegend, "Subgroup") if multi else None

    def _color_enc(*, show_legend: bool = True) -> dict[str, Any]:
        if not multi:
            return {}
        # Keep identical legend spec across all layers sharing the color scale so
        # Vega-Lite v6 resolve_legend(color="shared") merges without disable conflict.
        return {
            "color": alt.Color(
                "subgroup:N",
                title="Subgroup",
                scale=color_scale,
                legend=legend_obj,
            )
        }

    layers: list[alt.Chart] = []
    direction = opts.confidenceIntervalBounds

    # 1. Confidence intervals for curves
    if opts.predictionsDisplayConfidenceIntervals and curve_rows:
        if direction == "twoSided":
            rib_rows = [r for r in curve_rows if r["lower"] is not None and r["upper"] is not None]
            if rib_rows:
                rib_df = pl.DataFrame(rib_rows)
                layers.append(
                    alt.Chart(rib_df)
                    .mark_area(opacity=0.18, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y("lower:Q", title=y_title, scale=y_scale),
                        y2="upper:Q",
                        **_color_enc(show_legend=False),
                    )
                )
        else:
            bound_col = "lower" if direction == "lower" else "upper"
            bnd_rows = [r for r in curve_rows if r[bound_col] is not None]
            if bnd_rows:
                bnd_df = pl.DataFrame(bnd_rows)
                layers.append(
                    alt.Chart(bnd_df)
                    .mark_line(strokeDash=[5, 4], opacity=0.72, strokeWidth=1.4, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y(f"{bound_col}:Q", title=y_title, scale=y_scale),
                        **_color_enc(show_legend=False),
                    )
                )

    # 2. Confidence intervals for singletons
    if opts.predictionsDisplayConfidenceIntervals and single_rows:
        if direction == "twoSided":
            s_rib = [r for r in single_rows if r["lower"] is not None and r["upper"] is not None]
            if s_rib:
                layers.append(
                    alt.Chart(pl.DataFrame(s_rib))
                    .mark_rule(strokeWidth=1.6, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y("lower:Q", title=y_title, scale=y_scale),
                        y2="upper:Q",
                        **_color_enc(show_legend=False),
                    )
                )
        else:
            bound_col = "lower" if direction == "lower" else "upper"
            s_bnd = [r for r in single_rows if r[bound_col] is not None]
            if s_bnd:
                s_df = pl.DataFrame(s_bnd)
                layers.append(
                    alt.Chart(s_df)
                    .mark_rule(strokeDash=[5, 4], strokeWidth=1.4, clip=True)
                    .encode(
                        x=x_enc,
                        y=y_est_enc,
                        y2=f"{bound_col}:Q",
                        **_color_enc(show_legend=False),
                    )
                )
                layers.append(
                    alt.Chart(s_df)
                    .mark_tick(thickness=2.0, size=14, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y(f"{bound_col}:Q", title=y_title, scale=y_scale),
                        **_color_enc(show_legend=False),
                    )
                )

    # 3. Main curve & singleton point estimates
    tt_base: list[alt.Tooltip] = [
        alt.Tooltip("time:Q", format=".4g", title=x_title),
        alt.Tooltip("estimate:Q", format=".4g", title=y_title),
    ]
    if multi:
        tt_base.insert(0, alt.Tooltip("subgroup:N", title="Subgroup"))

    if curve_rows:
        curve_df = pl.DataFrame(curve_rows)
        layers.append(
            alt.Chart(curve_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=x_enc,
                y=y_est_enc,
                tooltip=tt_base,
                **_color_enc(show_legend=True),
            )
        )
    if single_rows:
        single_df = pl.DataFrame(single_rows)
        layers.append(
            alt.Chart(single_df)
            .mark_point(filled=True, size=65, clip=True)
            .encode(
                x=x_enc,
                y=y_est_enc,
                tooltip=tt_base,
                **_color_enc(show_legend=not bool(curve_rows)),
            )
        )

    # 4. Observed data overlay (cumulative events & cumulative MTBF)
    if opts.predictionsDisplayObservedData and measure in (
        "cumulativeEvents",
        "cumulativeMeanTimeBetweenEvents",
    ):
        obs_rows: list[dict[str, Any]] = []
        for fit in fits:
            t_obs = np.asarray(fit["time"], dtype=np.float64)
            n_obs = np.asarray(fit["cumulative_counts"], dtype=np.float64)
            y_obs = n_obs if measure == "cumulativeEvents" else t_obs / n_obs
            for tv, yv in zip(t_obs, y_obs):
                if math.isfinite(tv) and math.isfinite(yv) and (not x_log or tv > 0.0) and (not y_log or yv > 0.0):
                    obs_rows.append({"time": float(tv), "estimate": float(yv), "subgroup": fit["label"]})
        if obs_rows:
            layers.append(
                alt.Chart(pl.DataFrame(obs_rows))
                .mark_circle(size=45, opacity=0.85, clip=True)
                .encode(
                    x=x_enc,
                    y=y_est_enc,
                    tooltip=tt_base,
                    **_color_enc(show_legend=False),
                )
            )

    # 5. Piecewise breakpoints vertical dotted lines
    all_breaks: list[float] = []
    for fit in fits:
        for b in _fit_breakpoints(fit):
            if math.isfinite(b) and (not x_log or b > 0.0):
                all_breaks.append(float(b))
    if all_breaks:
        layers.append(
            alt.Chart(pl.DataFrame({"time": all_breaks}))
            .mark_rule(strokeDash=[2, 3], opacity=0.6, strokeWidth=1.2, clip=True)
            .encode(x=x_enc)
        )

    # 6. Forecast boundary vertical dashed lines
    if any_forecast and all_times:
        t_lo_all, t_hi_all = min(all_times), max(all_times)
        fc_rows: list[dict[str, Any]] = []
        for fit in fits:
            boundary = float(np.max(fit["time"])) - (
                opts.predictionsMissionDuration if measure == "missionReliability" else 0.0
            )
            if x_log and boundary <= 0.0:
                continue
            if measure == "missionReliability" and not (t_lo_all <= boundary <= t_hi_all):
                continue
            fc_rows.append({"time": boundary, "subgroup": fit["label"]})
        if fc_rows:
            layers.append(
                alt.Chart(pl.DataFrame(fc_rows))
                .mark_rule(strokeDash=[6, 4], opacity=0.7, strokeWidth=1.2, clip=True)
                .encode(x=x_enc, **_color_enc(show_legend=False))
            )

    long_lbl = measure in (
        "cumulativeMeanTimeBetweenEvents",
        "instantaneousMeanTimeBetweenEvents",
    )
    width = 560 if (long_lbl or multi) else 480
    height = 360 if long_lbl else 320

    if len(layers) == 1:
        return layers[0].properties(width=width, height=height)
    chart = alt.layer(*layers)
    if multi:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=width, height=height)


def _build_probability_chart(
    fits: Sequence[dict[str, Any]],
    quantiles_list: Sequence[dict[str, Any]],
    opts: RecurrentEventOptions,
) -> alt.Chart | alt.LayerChart:
    uniform = opts.probabilityPlotCanvas == "uniform"
    x_title = "Theoretical Probability" if uniform else "Theoretical Normal Quantile"
    y_title = "Observed Probability" if uniform else "Observed Quantile Residual"
    x_scale = alt.Scale(domain=[0.0, 1.0]) if uniform else alt.Scale(zero=False)
    y_scale = alt.Scale(domain=[0.0, 1.0]) if uniform else alt.Scale(zero=False)

    group_order = [f["label"] for f in fits]
    multi = len(group_order) > 1
    probs_map = _bound_probabilities(
        opts.probabilityPlotReferenceEnvelopeLevel, opts.confidenceIntervalBounds
    )

    rows: list[dict[str, Any]] = []
    all_vals: list[float] = []
    for fit, qres in zip(fits, quantiles_list):
        if qres.get("error"):
            raise ValueError(str(qres["error"]))
        q_vals = np.asarray(qres["values"], dtype=np.float64)
        n = len(q_vals)
        rank = np.arange(1, n + 1, dtype=np.float64)
        p_pos = _plotting_positions(n, opts.probabilityPlotPlottingPosition)
        theo = p_pos if uniform else stats.norm.ppf(p_pos)
        obs = np.sort(stats.norm.cdf(q_vals)) if uniform else np.sort(q_vals)

        lo_arr = np.full(n, np.nan, dtype=np.float64)
        hi_arr = np.full(n, np.nan, dtype=np.float64)
        if "lower" in probs_map:
            b_lo = stats.beta.ppf(probs_map["lower"], rank, n - rank + 1.0)
            lo_arr = b_lo if uniform else stats.norm.ppf(b_lo)
        if "upper" in probs_map:
            b_hi = stats.beta.ppf(probs_map["upper"], rank, n - rank + 1.0)
            hi_arr = b_hi if uniform else stats.norm.ppf(b_hi)

        for tv, ov, lv, hv in zip(theo, obs, lo_arr, hi_arr):
            if not (math.isfinite(tv) and math.isfinite(ov)):
                continue
            rows.append(
                {
                    "theoretical": float(tv),
                    "observed": float(ov),
                    "lower": float(lv) if math.isfinite(lv) else None,
                    "upper": float(hv) if math.isfinite(hv) else None,
                    "coord": f"({tv:.3f}, {ov:.3f})",
                    "subgroup": fit["label"],
                }
            )
            all_vals.extend([float(tv), float(ov)])

    if not rows:
        raise ValueError("No finite quantile residuals are available for the probability plot.")

    df_plot = pl.DataFrame(rows)
    axis_kw = alt.Axis(grid=bool(opts.probabilityPlotGrid))
    x_enc = alt.X("theoretical:Q", title=x_title, scale=x_scale, axis=axis_kw)
    y_enc = alt.Y("observed:Q", title=y_title, scale=y_scale, axis=axis_kw)

    palette = _palette_for_groups(opts.probabilityPlotColorPalette, len(group_order)) if multi else None
    color_scale = (
        alt.Scale(domain=group_order, range=palette)
        if palette is not None
        else alt.Scale(domain=group_order)
    )
    legend_obj = _legend_spec(opts.probabilityPlotLegend, "Subgroup") if multi else None

    def _color_enc(*, show_legend: bool = True) -> dict[str, Any]:
        if not multi:
            return {}
        # Keep identical legend spec across all layers sharing the color scale so
        # Vega-Lite v6 resolve_legend(color="shared") merges without disable conflict.
        return {
            "color": alt.Color(
                "subgroup:N",
                title="Subgroup",
                scale=color_scale,
                legend=legend_obj,
            )
        }

    layers: list[alt.Chart] = []
    direction = opts.confidenceIntervalBounds
    show_env_legend = not opts.probabilityPlotEmpiricalPoints

    if opts.probabilityPlotReferenceEnvelope:
        if direction == "twoSided":
            rib = [r for r in rows if r["lower"] is not None and r["upper"] is not None]
            if rib:
                layers.append(
                    alt.Chart(pl.DataFrame(rib))
                    .mark_area(opacity=0.15, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y("lower:Q", title=y_title, scale=y_scale, axis=axis_kw),
                        y2="upper:Q",
                        **_color_enc(show_legend=show_env_legend),
                    )
                )
        else:
            bcol = "lower" if direction == "lower" else "upper"
            bnd = [r for r in rows if r[bcol] is not None]
            if bnd:
                layers.append(
                    alt.Chart(pl.DataFrame(bnd))
                    .mark_line(strokeDash=[5, 4], opacity=0.7, strokeWidth=1.4, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y(f"{bcol}:Q", title=y_title, scale=y_scale, axis=axis_kw),
                        **_color_enc(show_legend=show_env_legend),
                    )
                )

    if opts.probabilityPlotReferenceLine:
        lo_ref, hi_ref = (0.0, 1.0) if uniform else (min(all_vals), max(all_vals))
        if hi_ref <= lo_ref:
            lo_ref -= 0.5
            hi_ref += 0.5
        ref_df = pl.DataFrame({"theoretical": [lo_ref, hi_ref], "observed": [lo_ref, hi_ref]})
        layers.append(
            alt.Chart(ref_df)
            .mark_line(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, clip=True)
            .encode(x=x_enc, y=y_enc)
        )

    if opts.probabilityPlotEmpiricalPoints:
        tt = [
            alt.Tooltip("theoretical:Q", format=".3f", title=x_title),
            alt.Tooltip("observed:Q", format=".3f", title=y_title),
        ]
        if multi:
            tt.insert(0, alt.Tooltip("subgroup:N", title="Subgroup"))
        layers.append(
            alt.Chart(df_plot)
            .mark_point(filled=True, size=55, clip=True)
            .encode(x=x_enc, y=y_enc, tooltip=tt, **_color_enc(show_legend=True))
        )
        if opts.probabilityPlotEmpiricalPointsCoordinates:
            layers.append(
                alt.Chart(df_plot)
                .mark_text(dy=-8, fontSize=9, clip=True)
                .encode(x=x_enc, y=y_enc, text="coord:N", **_color_enc(show_legend=False))
            )

    if not layers:
        layers.append(
            alt.Chart(df_plot)
            .mark_point(opacity=0.0, clip=True)
            .encode(x=x_enc, y=y_enc)
        )

    width = 620 if multi else 500
    height = 380
    if len(layers) == 1:
        return layers[0].properties(width=width, height=height)
    chart = alt.layer(*layers)
    if multi:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=width, height=height)


# ---------------------------------------------------------------------------
# Report Section Builders (Statistics, Predictions, Diagnostics, Exports)
# ---------------------------------------------------------------------------


def _emit_statistics_tables(
    report: jasp.Report,
    all_fits: Sequence[dict[str, Any]],
    valid_fits: Sequence[dict[str, Any]],
    has_subgroups: bool,
    opts: RecurrentEventOptions,
    method: str,
) -> None:
    fit_issues = any(bool(f.get("error")) or bool(f.get("warnings")) for f in all_fits)
    tu = all_fits[0].get("time_unit") if all_fits else None

    # 1. Data Summary
    if opts.dataSummary:
        cols: list[jasp.TableColumn] = []
        if has_subgroups:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        cols.extend(
            [
                jasp.TableColumn(key="intervals", label="Intervals", type="int"),
                jasp.TableColumn(key="events", label="Events", type="int"),
                jasp.TableColumn(key="time", label=format_time_label("Follow-up Time", tu), type="number"),
                jasp.TableColumn(
                    key="cumulativeMeanTimeBetweenEvents",
                    label=format_time_label("Cumulative Mean Time Between Events", tu),
                    type="number",
                ),
            ]
        )
        rows: list[dict[str, Any]] = []
        for f in all_fits:
            row: dict[str, Any] = {
                "intervals": int(f["summary_intervals"]),
                "events": int(f["summary_events"]),
                "time": safe_float(f["summary_follow_up"]),
                "cumulativeMeanTimeBetweenEvents": safe_float(
                    f["summary_follow_up"] / f["summary_events"]
                    if f["summary_events"] > 0
                    else None
                ),
            }
            if has_subgroups:
                row["subgroup"] = f["label"]
            rows.append(row)
        report.table("dataSummaryTable", "Data Summary", columns=cols, rows=rows)

    # 2. Model Summary
    if opts.modelSummary or fit_issues:
        cols = []
        if has_subgroups:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        cols.extend(
            [
                jasp.TableColumn(key="logLik", label="Log Lik.", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="aic", label="AIC", type="number"),
                jasp.TableColumn(key="bic", label="BIC", type="number"),
            ]
        )
        rows = []
        footnotes: list[jasp.Footnote] = [
            jasp.Footnote(id="fn_reliagrowr", text=_RELIAGROWR_CITATION)
        ]
        if method == "LS":
            footnotes.append(
                jasp.Footnote(
                    id="fn_ls_ll",
                    text=(
                        "Log-likelihood, AIC and BIC refer to log-scale regression of cumulative "
                        "quantities and cannot be compared with grouped-count maximum-likelihood values."
                    ),
                )
            )

        msg_idx = 0
        for f in all_fits:
            if f.get("error"):
                row = {"logLik": None, "df": None, "aic": None, "bic": None}
            else:
                row = {
                    "logLik": safe_float(f["logLik"]),
                    "df": int(f["df_ll"]),
                    "aic": safe_float(f["aic"]),
                    "bic": safe_float(f["bic"]),
                }
            if has_subgroups:
                row["subgroup"] = f["label"]
            rows.append(row)

            seen_msgs: list[str] = []
            if f.get("error"):
                seen_msgs.append(str(f["error"]))
            for w in f.get("warnings") or []:
                if str(w) not in seen_msgs:
                    seen_msgs.append(str(w))
            for m in seen_msgs:
                msg_idx += 1
                txt = f"{f['label']}: {m}" if has_subgroups else m
                footnotes.append(jasp.Footnote(id=slug(f"fn_fit_msg_{msg_idx}"), text=txt))

        report.table("summaryTable", "Model Summary", columns=cols, rows=rows, footnotes=footnotes)

    # 3. Coefficients Summary
    if opts.coefficients:
        level = opts.coefficientsConfidenceIntervalsLevel
        direction = opts.confidenceIntervalBounds
        cols = []
        if has_subgroups:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        cols.extend(
            [
                jasp.TableColumn(key="parameter", label="", type="string"),
                jasp.TableColumn(key="estimate", label="Estimate", type="number"),
                jasp.TableColumn(key="se", label="Standard Error", type="number"),
            ]
        )
        if opts.coefficientsConfidenceIntervals:
            ot = _bound_overtitle(level, direction)
            if direction != "upper":
                cols.append(jasp.TableColumn(key="lower", label="Lower", overtitle=ot, type="number"))
            if direction != "lower":
                cols.append(jasp.TableColumn(key="upper", label="Upper", overtitle=ot, type="number"))

        rows = []
        for f in valid_fits:
            est = np.asarray(f["estimates"], dtype=np.float64)
            pos_flags = list(f["positive"])
            cov = np.asarray(f["covariance"], dtype=np.float64)
            labels = _coefficient_labels(f)
            if f["inference_available"]:
                se = np.sqrt(np.maximum(np.diag(cov), 0.0))
                crit = _critical_value(level, f["df"], direction)
                half = crit * se
                lower = est - half
                upper = est + half
                for j, is_pos in enumerate(pos_flags):
                    if is_pos and est[j] > 0.0:
                        lower[j] = math.exp(math.log(est[j]) - half[j] / est[j])
                        upper[j] = math.exp(math.log(est[j]) + half[j] / est[j])
            else:
                se = np.full(len(est), np.nan, dtype=np.float64)
                lower = np.full(len(est), np.nan, dtype=np.float64)
                upper = np.full(len(est), np.nan, dtype=np.float64)

            for j, plbl in enumerate(labels):
                row = {
                    "parameter": plbl,
                    "estimate": safe_float(est[j]),
                    "se": safe_float(se[j]),
                }
                if has_subgroups:
                    row["subgroup"] = f["label"] if j == 0 else None
                if opts.coefficientsConfidenceIntervals:
                    if direction != "upper":
                        row["lower"] = safe_float(lower[j])
                    if direction != "lower":
                        row["upper"] = safe_float(upper[j])
                rows.append(row)

        footnotes = []
        if opts.model == "piecewise":
            footnotes.append(
                jasp.Footnote(
                    id="fn_pw_coef",
                    text=(
                        "Coefficients describe the segmented regression of log cumulative events on "
                        "log time. Change-point coefficients are reported as log times."
                    ),
                )
            )
        if method == "MLE":
            footnotes.append(
                jasp.Footnote(
                    id="fn_mle_ci",
                    text="Confidence intervals are based on normal approximation.",
                )
            )
        else:
            footnotes.append(
                jasp.Footnote(
                    id="fn_ls_ci",
                    text=(
                        "Standard errors and confidence intervals use native regression approximations "
                        "that do not account for dependence between cumulative observations."
                    ),
                )
            )
        report.table(
            "coefficientsTable",
            "Coefficients Summary",
            columns=cols,
            rows=rows,
            footnotes=footnotes,
        )

    # 4. Coefficients Covariance Matrix
    if opts.coefficientsCovarianceMatrix:
        if len(valid_fits) == 0:
            report.table(
                "covarianceMatrices",
                "Coefficients Covariance Matrix",
                columns=[jasp.TableColumn(key="parameter", label="", type="string")],
                rows=[],
            )
        elif len(valid_fits) == 1:
            _emit_single_cov_table(
                report,
                node_id="covarianceMatrices",
                title="Coefficients Covariance Matrix",
                fit=valid_fits[0],
                include_subgroup_fn=has_subgroups,
            )
        else:
            sub = _new_sub_report()
            for idx, f in enumerate(valid_fits, start=1):
                _emit_single_cov_table(
                    sub,
                    node_id=slug(f"covarianceMatrices_group_{idx}"),
                    title=f["label"],
                    fit=f,
                    include_subgroup_fn=False,
                )
            report.section(
                "covarianceMatrices",
                "Coefficients Covariance Matrix",
                sub.to_document().nodes,
            )

    # 5 & 6. Piecewise Segment Estimates & Change Points
    if opts.model == "piecewise":
        if opts.piecewiseSegmentEstimates:
            cols = []
            if has_subgroups:
                cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
            cols.extend(
                [
                    jasp.TableColumn(key="segment", label="Segment", type="int"),
                    jasp.TableColumn(key="slope", label="Estimate", overtitle="Slope (β)", type="number"),
                    jasp.TableColumn(
                        key="slopeSe", label="Standard Error", overtitle="Slope (β)", type="number"
                    ),
                    jasp.TableColumn(key="growthRate", label="Growth Rate", type="number"),
                    jasp.TableColumn(key="scale", label="Scale (λ)", type="number"),
                ]
            )
            rows = []
            for f in valid_fits:
                slopes = f["seg_slopes"]
                ses = f["seg_slopes_se"]
                grs = f["seg_growth_rates"]
                scales = f["seg_scales"]
                for i in range(len(slopes)):
                    row = {
                        "segment": i + 1,
                        "slope": safe_float(slopes[i]),
                        "slopeSe": safe_float(ses[i]) if f["inference_available"] else None,
                        "growthRate": safe_float(grs[i]),
                        "scale": safe_float(scales[i]),
                    }
                    if has_subgroups:
                        row["subgroup"] = f["label"] if i == 0 else None
                    rows.append(row)
            report.table("segmentEstimatesTable", "Segment Estimates", columns=cols, rows=rows)

        if opts.piecewiseChangePoints:
            cols = []
            if has_subgroups:
                cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
            cols.extend(
                [
                    jasp.TableColumn(key="changePoint", label="Change Point", type="int"),
                    jasp.TableColumn(key="time", label=format_time_label("Time", tu), type="number"),
                    jasp.TableColumn(
                        key="logTimeSe", label="Standard Error (Log Time)", type="number"
                    ),
                ]
            )
            rows = []
            for f in valid_fits:
                brks = f["breaks"]
                psi_ses = f["psi_se"]
                for i in range(len(brks)):
                    row = {
                        "changePoint": i + 1,
                        "time": safe_float(brks[i]),
                        "logTimeSe": safe_float(psi_ses[i]) if f["inference_available"] else None,
                    }
                    if has_subgroups:
                        row["subgroup"] = f["label"] if i == 0 else None
                    rows.append(row)
            report.table("changePointsTable", "Change Points", columns=cols, rows=rows)

    # 7. Fitted Model Equations
    if opts.fittedModelEquation:
        cols = []
        if has_subgroups:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        cols.extend(
            [
                jasp.TableColumn(key="model", label="Model", type="string"),
                jasp.TableColumn(key="equation", label="Equation", type="string"),
            ]
        )
        dec = opts.fittedModelEquationDecimals
        rows = []
        for f in valid_fits:
            eqs = _format_equations(f, dec)
            mlbl = _MODEL_LABELS.get(f["model"], f["model"])
            for i, eq in enumerate(eqs):
                row = {
                    "model": mlbl if i == 0 else None,
                    "equation": eq,
                }
                if has_subgroups:
                    row["subgroup"] = f["label"] if i == 0 else None
                rows.append(row)
        report.table(
            "modelEquations",
            "Fitted Model Equations",
            columns=cols,
            rows=rows,
            footnotes=[
                jasp.Footnote(
                    id="fn_eq_legend",
                    text=(
                        "M(t) is expected cumulative events, m(t) is instantaneous event intensity, "
                        "and t / M(t) is cumulative mean time between events."
                    ),
                )
            ],
        )


def _emit_single_cov_table(
    target_report: jasp.Report,
    *,
    node_id: str,
    title: str,
    fit: dict[str, Any],
    include_subgroup_fn: bool,
) -> None:
    if not fit["inference_available"]:
        target_report.callout(
            node_id,
            "A reliable covariance matrix is unavailable.",
            level="warning",
            title=title,
        )
        return
    params = _coefficient_labels(fit)
    cov = np.asarray(fit["covariance"], dtype=np.float64)
    cols: list[jasp.TableColumn] = [jasp.TableColumn(key="parameter", label="", type="string")]
    for j, plbl in enumerate(params, start=1):
        cols.append(jasp.TableColumn(key=f"p{j}", label=plbl, type="number"))
    rows: list[dict[str, Any]] = []
    for i, plbl in enumerate(params):
        row: dict[str, Any] = {"parameter": plbl}
        for j in range(len(params)):
            row[f"p{j + 1}"] = safe_float(cov[i, j])
        rows.append(row)
    fns: list[jasp.Footnote] = []
    if include_subgroup_fn:
        fns.append(jasp.Footnote(id=slug(f"{node_id}_sub"), text=f"Subgroup: {fit['label']}"))
    fns.append(
        jasp.Footnote(
            id=slug(f"{node_id}_scale"),
            text="The covariance matrix uses the same reported parameter scale as the coefficient estimates.",
        )
    )
    target_report.table(node_id, title, columns=cols, rows=rows, footnotes=fns)


def _format_equations(fit: dict[str, Any], decimals: int) -> list[str]:
    est = [float(v) for v in fit["estimates"]]
    fmt = lambda v: _format_equation_number(v, decimals)
    model = fit["model"]
    if model == "duane":
        return [f"t / M(t) = {fmt(est[0])} * t^({fmt(est[1])})"]
    if model == "crowAmsaa":
        return [f"M(t) = {fmt(est[0])} * t^({fmt(est[1])})"]
    if model == "logLinear":
        return [f"m(t) = exp({fmt(est[0])} + ({fmt(est[1])}) * t)"]
    # piecewise
    slopes = fit["seg_slopes"]
    scales = fit["seg_scales"]
    brks = fit["breaks"]
    out: list[str] = []
    for i in range(len(slopes)):
        lo_str = "0" if i == 0 else fmt(brks[i - 1])
        hi_str = "Inf" if i >= len(brks) else fmt(brks[i])
        out.append(
            f"Segment {i + 1}: M(t) = {fmt(scales[i])} * t^({fmt(slopes[i])}); {lo_str} < t <= {hi_str}"
        )
    return out


def _emit_predictions(
    report: jasp.Report,
    valid_fits: Sequence[dict[str, Any]],
    has_subgroups: bool,
    opts: RecurrentEventOptions,
    method: str,
) -> None:
    if not opts.predictionsOutputPlot and not opts.predictionsOutputTable:
        return
    measures = [m for m, attr, _ in _MEASURE_OPTIONS if getattr(opts, attr, False)]
    if not measures or not valid_fits:
        return

    level = opts.predictionsDisplayConfidenceIntervalsLevel
    direction = opts.confidenceIntervalBounds

    # Compute table & plot predictions per measure and subgroup
    pred_store: dict[str, list[dict[str, Any]]] = {}
    for measure in measures:
        entries: list[dict[str, Any]] = []
        for f in valid_fits:
            entry: dict[str, Any] = {"label": f["label"], "table": None, "table_err": None, "plot": None, "plot_err": None}
            if opts.predictionsOutputTable:
                try:
                    t_tbl = _build_prediction_times(f, opts, for_plot=False)
                    entry["table"] = _predict_measure(
                        f, t_tbl, measure, level, direction, opts.predictionsMissionDuration
                    )
                except Exception as exc:
                    entry["table_err"] = str(exc)
            if opts.predictionsOutputPlot:
                try:
                    t_plt = _build_prediction_times(f, opts, for_plot=True)
                    entry["plot"] = _predict_measure(
                        f, t_plt, measure, level, direction, opts.predictionsMissionDuration
                    )
                except Exception as exc:
                    entry["plot_err"] = str(exc)
            entries.append(entry)
        pred_store[measure] = entries

    # 1. Prediction Plots
    if opts.predictionsOutputPlot:
        for measure in measures:
            entries = pred_store[measure]
            groups = (
                [list(range(len(valid_fits)))]
                if opts.predictionsMergeSeriesAcrossSubgroups
                else [[i] for i in range(len(valid_fits))]
            )
            sub = _new_sub_report()
            for g_i, idxs in enumerate(groups, start=1):
                plot_id = slug(f"{measure}Plot_plot{g_i}")
                plot_title = valid_fits[idxs[0]]["label"] if (has_subgroups and len(idxs) == 1) else _MEASURE_LABELS[measure]
                errs = [
                    f"{entries[j]['label']}: {entries[j]['plot_err']}"
                    for j in idxs
                    if entries[j]["plot_err"]
                ]
                if errs:
                    sub.callout(plot_id, "\n".join(errs), level="error", title=plot_title)
                    continue
                try:
                    chart = _build_prediction_chart(
                        [valid_fits[j] for j in idxs],
                        [entries[j]["plot"] for j in idxs],
                        measure,
                        opts,
                    )
                    w = int(getattr(chart, "width", 480) or 480)
                    h = int(getattr(chart, "height", 320) or 320)
                    sub.plot(plot_id, plot_title, chart, width=w, height=h)
                except Exception as exc:
                    sub.callout(plot_id, str(exc), level="error", title=plot_title)
            report.section(
                f"{measure}Plot",
                _MEASURE_LABELS[measure],
                sub.to_document().nodes,
            )

    # 2. Prediction Tables
    if opts.predictionsOutputTable:
        if opts.predictionsMergeTablesAcrossMeasures and len(measures) > 1:
            _emit_prediction_table(report, valid_fits, has_subgroups, measures, pred_store, opts, method)
        else:
            for measure in measures:
                _emit_prediction_table(report, valid_fits, has_subgroups, [measure], pred_store, opts, method)


def _emit_prediction_table(
    report: jasp.Report,
    valid_fits: Sequence[dict[str, Any]],
    has_subgroups: bool,
    measures: Sequence[str],
    pred_store: dict[str, list[dict[str, Any]]],
    opts: RecurrentEventOptions,
    method: str,
) -> None:
    merged = len(measures) > 1
    node_id = "predictionsTable" if merged else f"{measures[0]}Table"
    title = "Predictions" if merged else _MEASURE_LABELS[measures[0]]
    wide = opts.predictionsOutputTableFormat == "wide"
    show_ci = opts.predictionsDisplayConfidenceIntervals
    level = opts.predictionsDisplayConfidenceIntervalsLevel
    level_pct = _format_level_pct(level)
    direction = opts.confidenceIntervalBounds

    errors: list[str] = []
    any_forecast = False
    # Map (subgroup_label, time) -> {measure: (est, lo, hi)}
    cell_map: dict[tuple[str, float], dict[str, tuple[float | None, float | None, float | None]]] = {}
    all_times_set: set[float] = set()
    group_order = [f["label"] for f in valid_fits]
    present_groups: set[str] = set()

    for measure in measures:
        for entry in pred_store[measure]:
            if entry["table_err"]:
                errors.append(f"{entry['label']}: {entry['table_err']}")
                continue
            pred = entry["table"]
            if pred is None:
                continue
            if np.any(pred["forecast"]):
                any_forecast = True
            lbl = pred["subgroup"]
            present_groups.add(lbl)
            for tv, ev, lv, hv in zip(pred["time"], pred["estimate"], pred["lower"], pred["upper"]):
                tf = float(tv)
                all_times_set.add(tf)
                cell_map.setdefault((lbl, tf), {})[measure] = (
                    safe_float(ev),
                    safe_float(lv),
                    safe_float(hv),
                )

    if errors and not cell_map:
        report.callout(node_id, "\n".join(dict.fromkeys(errors)), level="error", title=title)
        return

    sorted_times = sorted(all_times_set)
    ordered_groups = [g for g in group_order if g in present_groups]

    cols: list[jasp.TableColumn] = []
    if has_subgroups:
        cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))

    def _add_measure_cols(prefix: str, overtitle: str) -> None:
        cols.append(
            jasp.TableColumn(key=f"{prefix}estimate", label="Estimate", overtitle=overtitle, type="number")
        )
        if show_ci:
            if direction != "upper":
                cols.append(
                    jasp.TableColumn(
                        key=f"{prefix}lower1",
                        label=f"Lower {level_pct}%",
                        overtitle=overtitle,
                        type="number",
                    )
                )
            if direction != "lower":
                cols.append(
                    jasp.TableColumn(
                        key=f"{prefix}upper1",
                        label=f"Upper {level_pct}%",
                        overtitle=overtitle,
                        type="number",
                    )
                )

    rows: list[dict[str, Any]] = []
    tu_pt = valid_fits[0].get("time_unit") if valid_fits else None
    if not wide:
        time_lbl = format_time_label(
            "Mission Start Time" if list(measures) == ["missionReliability"] else "Time",
            tu_pt,
        )
        cols.append(jasp.TableColumn(key="time", label=time_lbl, type="number"))
        for m in measures:
            prefix = f"{m}." if merged else ""
            _add_measure_cols(prefix, _MEASURE_LABELS[m])

        for lbl in ordered_groups:
            lbl_times = sorted(tf for (g, tf) in cell_map if g == lbl)
            for tf in lbl_times:
                row: dict[str, Any] = {"time": tf}
                if has_subgroups:
                    row["subgroup"] = lbl
                rec = cell_map[(lbl, tf)]
                for m in measures:
                    prefix = f"{m}." if merged else ""
                    est_v, lo_v, hi_v = rec.get(m, (None, None, None))
                    row[f"{prefix}estimate"] = est_v
                    if show_ci:
                        if direction != "upper":
                            row[f"{prefix}lower1"] = lo_v
                        if direction != "lower":
                            row[f"{prefix}upper1"] = hi_v
                rows.append(row)
    else:
        for m in measures:
            m_prefix = f"{m}." if merged else ""
            m_title = _MEASURE_LABELS[m]
            for i, tf in enumerate(sorted_times, start=1):
                ot = f"{m_title} (Time: {_format_compact_number(tf)})"
                _add_measure_cols(f"{m_prefix}at{i}.", ot)

        for lbl in ordered_groups:
            row = {}
            if has_subgroups:
                row["subgroup"] = lbl
            for m in measures:
                m_prefix = f"{m}." if merged else ""
                for i, tf in enumerate(sorted_times, start=1):
                    est_v, lo_v, hi_v = cell_map.get((lbl, tf), {}).get(m, (None, None, None))
                    p = f"{m_prefix}at{i}."
                    row[f"{p}estimate"] = est_v
                    if show_ci:
                        if direction != "upper":
                            row[f"{p}lower1"] = lo_v
                        if direction != "lower":
                            row[f"{p}upper1"] = hi_v
            rows.append(row)

    footnotes: list[jasp.Footnote] = []
    for idx, err in enumerate(dict.fromkeys(errors), start=1):
        footnotes.append(jasp.Footnote(id=slug(f"{node_id}_err_{idx}"), text=err))
    if "missionReliability" in measures:
        dur_str = _format_compact_number(opts.predictionsMissionDuration)
        footnotes.append(
            jasp.Footnote(
                id=slug(f"{node_id}_mission"),
                text=(
                    f"Mission reliability is the probability of no events during a mission of "
                    f"duration {dur_str} starting at each listed time, assuming an NHPP."
                ),
            )
        )
    if any(m in ("survivalProbability", "failureProbability") for m in measures):
        footnotes.append(
            jasp.Footnote(
                id=slug(f"{node_id}_prob"),
                text="Probabilities assume an NHPP: survival is no events and failure is at least one event since time zero.",
            )
        )
    if opts.model == "duane" and any(
        m in ("survivalProbability", "failureProbability", "missionReliability") for m in measures
    ):
        footnotes.append(
            jasp.Footnote(
                id=slug(f"{node_id}_duane_prob"),
                text="Duane probabilities assume its fitted growth curve is the cumulative mean of an NHPP.",
            )
        )
    if show_ci:
        if "missionReliability" in measures:
            footnotes.append(
                jasp.Footnote(
                    id=slug(f"{node_id}_mission_ci"),
                    text=(
                        "Mission-reliability confidence intervals use a delta-method approximation "
                        "accounting for covariance between the cumulative means at mission start and end."
                    ),
                )
            )
        if method == "LS":
            footnotes.append(
                jasp.Footnote(
                    id=slug(f"{node_id}_ls_ci"),
                    text=(
                        "Confidence intervals use native regression approximations that do not "
                        "account for dependence between cumulative observations."
                    ),
                )
            )
        if opts.model == "piecewise" and any(
            m in ("eventIntensity", "instantaneousMeanTimeBetweenEvents") for m in measures
        ):
            footnotes.append(
                jasp.Footnote(
                    id=slug(f"{node_id}_pw_rate_ci"),
                    text="Confidence intervals for rate-based measures are unavailable for piecewise models.",
                )
            )
    if any_forecast:
        footnotes.append(
            jasp.Footnote(
                id=slug(f"{node_id}_forecast"),
                text="Predictions beyond observed follow-up extrapolate the fitted trend.",
            )
        )

    report.table(node_id, title, columns=cols, rows=rows, footnotes=footnotes)


def _emit_diagnostics(
    report: jasp.Report,
    valid_fits: Sequence[dict[str, Any]],
    quantiles_list: Sequence[dict[str, Any]] | None,
    has_subgroups: bool,
    opts: RecurrentEventOptions,
) -> None:
    req_kinds = [
        kind
        for kind, flag in (
            ("time", opts.residualPlotResidualVsTime),
            ("predicted", opts.residualPlotResidualVsPredicted),
            ("histogram", opts.residualPlotResidualHistogram),
        )
        if flag
    ]
    if not req_kinds and not opts.probabilityPlot:
        return
    if not valid_fits:
        return

    res_type = opts.residualPlotResidualType
    res_label = _RESIDUAL_LABELS.get(res_type, res_type)

    kind_meta = {
        "time": ("residualsVsTimePlot", "Residuals vs. Time"),
        "predicted": ("residualVsPredictedPlot", "Residuals vs. Predicted"),
        "histogram": ("residualHistogram", "Residual Histogram"),
    }

    for kind in req_kinds:
        base_id, base_title = kind_meta[kind]
        if len(valid_fits) == 1:
            fit = valid_fits[0]
            qres = quantiles_list[0] if quantiles_list is not None else None
            plot_title = f"{base_title}: {fit['label']}" if has_subgroups else base_title
            _emit_single_residual_plot(report, base_id, plot_title, kind, fit, res_type, res_label, qres)
        else:
            sub = _new_sub_report()
            for idx, fit in enumerate(valid_fits, start=1):
                qres = quantiles_list[idx - 1] if quantiles_list is not None else None
                _emit_single_residual_plot(
                    sub,
                    slug(f"{base_id}_plot{idx}"),
                    fit["label"],
                    kind,
                    fit,
                    res_type,
                    res_label,
                    qres,
                )
            report.section(base_id, base_title, sub.to_document().nodes)

    if opts.probabilityPlot:
        assert quantiles_list is not None
        merged = opts.probabilityPlotMergePlotsAcrossSubgroups
        groups = [list(range(len(valid_fits)))] if merged else [[i] for i in range(len(valid_fits))]
        if len(groups) == 1:
            idxs = groups[0]
            p_title = (
                f"Probability Plot: {valid_fits[idxs[0]]['label']}"
                if (has_subgroups and len(idxs) == 1)
                else "Probability Plot"
            )
            try:
                chart = _build_probability_chart(
                    [valid_fits[j] for j in idxs],
                    [quantiles_list[j] for j in idxs],
                    opts,
                )
                w = int(getattr(chart, "width", 500) or 500)
                h = int(getattr(chart, "height", 380) or 380)
                report.plot(
                    "probabilityPlot",
                    p_title,
                    chart,
                    caption=_DUNN_SMYTH_CITATION,
                    width=w,
                    height=h,
                )
            except Exception as exc:
                report.callout("probabilityPlot", str(exc), level="error", title=p_title)
        else:
            sub = _new_sub_report()
            for g_i, idxs in enumerate(groups, start=1):
                p_id = slug(f"probabilityPlot_plot{g_i}")
                p_title = valid_fits[idxs[0]]["label"]
                try:
                    chart = _build_probability_chart(
                        [valid_fits[j] for j in idxs],
                        [quantiles_list[j] for j in idxs],
                        opts,
                    )
                    w = int(getattr(chart, "width", 500) or 500)
                    h = int(getattr(chart, "height", 380) or 380)
                    sub.plot(p_id, p_title, chart, caption=_DUNN_SMYTH_CITATION, width=w, height=h)
                except Exception as exc:
                    sub.callout(p_id, str(exc), level="error", title=p_title)
            report.section("probabilityPlot", "Probability Plot", sub.to_document().nodes)


def _emit_single_residual_plot(
    target_report: jasp.Report,
    node_id: str,
    title: str,
    kind: str,
    fit: dict[str, Any],
    res_type: str,
    res_label: str,
    qres: dict[str, Any] | None,
) -> None:
    try:
        residual = _compute_residual(fit, res_type, qres)
        if kind == "histogram":
            chart = jg.histogram(residual, x_label=res_label, width=440, height=320)
        else:
            if kind == "time":
                x_vals = np.asarray(fit["time"], dtype=np.float64)
                x_lbl = format_time_label("Time", fit.get("time_unit"))
            elif res_type == "regression":
                x_vals = np.asarray(fit["reg_fitted"], dtype=np.float64)
                x_lbl = (
                    "Fitted Log Cumulative Mean Time Between Events"
                    if fit["model"] == "duane"
                    else "Fitted Log Cumulative Events"
                )
            else:
                x_vals = _interval_means(fit)
                x_lbl = "Fitted Interval Events"
            chart = jg.residuals_plot(
                fitted=x_vals,
                residuals=residual,
                row_ids=fit["raw_row_ids"],
                x_label=x_lbl,
                y_label=res_label,
                add_smooth=False,
                zero_line=True,
                selectable=True,
                width=440,
                height=320,
            )
        target_report.plot(node_id, title, chart, width=440, height=320)
    except Exception as exc:
        target_report.callout(node_id, str(exc), level="error", title=title)


def _emit_exports(
    report: jasp.Report,
    data: jasp.Dataset,
    raw_row_ids: Sequence[int],
    valid_fits: Sequence[dict[str, Any]],
    quantiles_list: Sequence[dict[str, Any]] | None,
    opts: RecurrentEventOptions,
    method: str,
) -> None:
    selected = [
        (opt_name, res_type, suffix)
        for opt_name, res_type, suffix in _EXPORT_DEFINITIONS
        if getattr(opts, opt_name, False) and (res_type != "regression" or method == "LS")
    ]
    if not selected or not valid_fits:
        return

    prefix = opts.exportColumnPrefix.strip()
    if not prefix:
        report.callout(
            "export_error",
            "Enter a non-empty prefix for exported columns.",
            level="error",
            title="Export",
        )
        return

    n_orig = len(raw_row_ids)
    export_cols: list[dict[str, Any]] = []
    messages: list[str] = []

    for _, kind, suffix in selected:
        col_vals: list[float | None] = [None] * n_orig
        for i, fit in enumerate(valid_fits):
            try:
                if kind == "cumulative":
                    vals = np.asarray(fit["fitted_cum_events"], dtype=np.float64)
                elif kind == "interval":
                    vals = _interval_means(fit)
                else:
                    qres = quantiles_list[i] if quantiles_list is not None else None
                    vals = _compute_residual(fit, kind, qres)
            except Exception as exc:
                messages.append(f"{fit['label']}, {suffix}: {exc}")
                continue

            had_nonfinite = False
            for pos, orig_idx in enumerate(fit["rows"]):
                fv = float(vals[pos])
                if math.isfinite(fv):
                    col_vals[orig_idx] = fv
                else:
                    col_vals[orig_idx] = None
                    had_nonfinite = True
            if had_nonfinite:
                messages.append(
                    f"{fit['label']}, {suffix}: non-finite values were exported as missing."
                )

        export_cols.append(
            {
                "name": f"{prefix}_{suffix}",
                "values": col_vals,
                "type": "scale",
            }
        )

    emit_msgs = emit_aligned_output_columns(
        report,
        target_dataset=data,
        raw_row_ids=raw_row_ids,
        kept_indices=list(range(n_orig)),
        columns=export_cols,
    )
    all_msgs = list(dict.fromkeys([*messages, *emit_msgs]))
    if all_msgs:
        report.callout(
            "export_messages",
            "\n".join(all_msgs),
            level="warning",
            title="Export",
        )


# ---------------------------------------------------------------------------
# Main NEO JASP Analysis Entrypoint
# ---------------------------------------------------------------------------


@jasp.analysis("RecurrentEventAnalysis", options_model=RecurrentEventOptions)
def recurrent_event_analysis(data: jasp.Dataset, opts: RecurrentEventOptions) -> jasp.Report:
    """Port of Classic jaspSurvival RecurrentEventAnalysis (ReliaGrowR 0.7 parity)."""
    report = jasp.Report()
    if not opts.time:
        return report

    # Project ONLY the required columns for optimal CAS caching
    needed_cols: list[str] = [opts.time]
    if opts.eventCount and opts.eventCount not in needed_cols:
        needed_cols.append(opts.eventCount)
    for sc in opts.subgroup:
        if sc and sc not in needed_cols:
            needed_cols.append(sc)

    df = data.select(needed_cols).to_polars(include_row_id=True)
    n_rows = df.height
    if n_rows == 0:
        report.callout(
            "validation_error",
            "No observations are available.",
            level="error",
            title="Recurrent Event Analysis",
        )
        return report

    raw_row_ids = [int(r) for r in df["__row_id"].to_list()]
    time_unit = resolve_time_unit_for_columns(data, df, opts.time)
    time_arr = col_to_float_array(df[opts.time], duration_unit=time_unit)
    has_missing = bool(df[opts.time].null_count() > 0 or np.any(np.isnan(time_arr)))

    counts_arr: np.ndarray | None = None
    if opts.eventCount:
        counts_arr = col_to_float_array(df[opts.eventCount])
        if df[opts.eventCount].null_count() > 0 or np.any(np.isnan(counts_arr)):
            has_missing = True

    for sc in opts.subgroup:
        if sc:
            if any(v is None for v in col_to_str_list(df[sc])):
                has_missing = True

    if has_missing:
        report.callout(
            "validation_error",
            (
                "Time, event counts and subgroup variables cannot contain missing values. "
                "Complete the interval records rather than omitting them."
            ),
            level="error",
            title="Recurrent Event Analysis",
        )
        return report

    if np.any(~np.isfinite(time_arr) | (time_arr <= 0.0)):
        report.callout(
            "validation_error",
            "All times must be finite and greater than zero.",
            level="error",
            title="Recurrent Event Analysis",
        )
        return report

    if counts_arr is not None:
        if np.any(~np.isfinite(counts_arr) | (counts_arr < 0.0) | (np.abs(counts_arr - np.round(counts_arr)) > 1e-8)):
            report.callout(
                "validation_error",
                "Event counts must be finite, non-negative integers.",
                level="error",
                title="Recurrent Event Analysis",
            )
            return report
        if np.any(counts_arr == 0.0):
            report.callout(
                "validation_error",
                (
                    "ReliaGrowR currently requires a positive event count in every interval. "
                    "Zero-count intervals cannot be removed because they contain exposure information."
                ),
                level="error",
                title="Recurrent Event Analysis",
            )
            return report

    has_subgroups, groups = _extract_subgroups(df, opts.subgroup)
    method = _effective_method(opts)
    effective_seed = int(opts.seed) if opts.setSeed else 1
    fit_seed = effective_seed if opts.model == "piecewise" else 0
    use_breaks = bool(opts.piecewiseStartingBreakpoints) if opts.model == "piecewise" else False
    breaks_str = opts.piecewiseStartingBreakpointsValues if use_breaks else ""

    # Fit each subgroup independently OUTSIDE @jasp.step so subgroup CAS keys are isolated
    all_fits: list[dict[str, Any]] = []
    for label, row_idxs in groups:
        sub_time = tuple(float(time_arr[i]) for i in row_idxs)
        sub_counts = (
            tuple(float(counts_arr[i]) for i in row_idxs)
            if counts_arr is not None
            else tuple(1.0 for _ in row_idxs)
        )
        fit_rec = dict(
            _fit_subgroup_step(
                sub_time,
                sub_counts,
                opts.timeType,
                opts.model,
                method,
                use_breaks,
                breaks_str,
                fit_seed,
            )
        )
        fit_rec["label"] = label
        fit_rec["rows"] = row_idxs
        fit_rec["raw_row_ids"] = [raw_row_ids[i] for i in row_idxs]
        fit_rec["time_unit"] = time_unit
        fit_rec["summary_intervals"] = len(row_idxs)
        fit_rec["summary_events"] = int(round(sum(sub_counts)))
        fit_rec["summary_follow_up"] = (
            float(sum(sub_time)) if opts.timeType == "interval" else float(max(sub_time))
        )
        all_fits.append(fit_rec)

    valid_fits = [f for f in all_fits if not f.get("error")]

    # Determine whether cached Dunn-Smyth randomized quantile residuals are needed
    need_residual_plots = (
        opts.residualPlotResidualVsTime
        or opts.residualPlotResidualVsPredicted
        or opts.residualPlotResidualHistogram
    )
    need_quantiles = bool(valid_fits) and (
        opts.probabilityPlot
        or opts.exportResidualsQuantile
        or (need_residual_plots and opts.residualPlotResidualType == "quantile")
    )

    quantiles_list: list[dict[str, Any]] | None = None
    if need_quantiles:
        quantiles_list = []
        for idx, fit in enumerate(valid_fits):
            fitted = np.asarray(fit["fitted_cum_events"], dtype=np.float64)
            interval_means = np.diff(np.concatenate(([0.0], fitted)))
            # Distinct deterministic per-subgroup seed derived from effective_seed + subgroup index
            sub_seed = int(np.random.SeedSequence([abs(effective_seed), idx]).generate_state(1)[0])
            qres = _quantile_residuals_step(
                tuple(float(v) for v in fit["counts"]),
                tuple(float(v) for v in interval_means),
                sub_seed,
            )
            quantiles_list.append(qres)

    # Emit report sections in exact Classic jaspSurvival order:
    # 1xx statistics, 2xx prediction plots, 3xx prediction tables, 4xx diagnostics, 5xx exports
    _emit_statistics_tables(report, all_fits, valid_fits, has_subgroups, opts, method)
    _emit_predictions(report, valid_fits, has_subgroups, opts, method)
    _emit_diagnostics(report, valid_fits, quantiles_list, has_subgroups, opts)
    _emit_exports(report, data, raw_row_ids, valid_fits, quantiles_list, opts, method)

    return report
