"""Semi-Parametric Survival Analysis (Cox PH, Counting Process, Cluster Robust SE, Frailty, Schoenfeld PH Test, Exports)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import linalg, special, stats

import jasp
import jasp_graphs as jg
import jasp_stats

from ._common import (
    censoring_summary_rows,
    coerce_ci,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    col_to_float_array,
    col_to_str_list,
    decode_col,
    emit_aligned_output_columns,
    format_time_label,
    is_whole_number,
    kaplan_meier_fit,
    recode_event_indicator,
    resolve_time_unit_for_columns,
    safe_float,
    slug,
    unwrap_qml,
)
from .nonparametric import (
    _build_strata_groups,
    build_survival_plot,
    resolve_event_indicator,
    survival_plot_title,
)


INTERACTION_SYMBOL = " \u273b "


# ---------------------------------------------------------------------------
# Options Model (100% parity with SemiParametricSurvivalAnalysis.qml + Plot + Export)
# ---------------------------------------------------------------------------


class SemiParametricSurvivalOptions(BaseModel):
    """Typed QML options for `SemiParametricSurvivalAnalysis`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    censoring_type: str = Field(default="right", alias="censoringType")
    time_to_event: str = Field(default="", alias="timeToEvent")
    interval_start: str = Field(default="", alias="intervalStart")
    interval_end: str = Field(default="", alias="intervalEnd")
    event_status: str = Field(default="", alias="eventStatus")
    event_indicator: str = Field(default="", alias="eventIndicator")

    covariates: list[str] = Field(default_factory=list, alias="covariates")
    factors: list[str] = Field(default_factory=list, alias="factors")
    weights: str = Field(default="", alias="weights")

    censoring_summary: bool = Field(default=False, alias="censoringSummary")
    method: str = Field(default="efron", alias="method")

    strata: list[str] = Field(default_factory=list, alias="strata")
    id: str = Field(default="", alias="id")
    cluster: str = Field(default="", alias="cluster")
    frailty: str = Field(default="", alias="frailty")
    frailty_distribution: str = Field(default="gamma", alias="frailtyDistribution")
    frailty_method: str = Field(default="em", alias="frailtyMethod")
    frailty_method_t_df: float = Field(default=5.0, alias="frailtyMethodTDf")
    frailty_method_fixed: str = Field(default="theta", alias="frailtyMethodFixed")
    frailty_method_fixed_theta: float = Field(default=0.0, alias="frailtyMethodFixedTheta")
    frailty_method_fixed_df: float = Field(default=0.0, alias="frailtyMethodFixedDf")

    model_terms: list[dict[str, Any]] | None = Field(default=None, alias="modelTerms")

    model_fit: bool = Field(default=False, alias="modelFit")
    tests_likelihood_ratio: bool = Field(default=False, alias="testsLikelihoodRatio")
    tests_wald: bool = Field(default=False, alias="testsWald")
    tests_score: bool = Field(default=False, alias="testsScore")

    coefficient_estimate: bool = Field(default=True, alias="coefficientEstimate")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    coefficient_hazard_ratio_estimates: bool = Field(
        default=True, alias="coefficientHazardRatioEstimates"
    )
    coefficient_hazard_ratio_estimates_include_frailty: bool = Field(
        default=False, alias="coefficientHazardRatioEstimatesIncludeFrailty"
    )
    coefficients_confidence_intervals: bool = Field(
        default=True, alias="coefficientsConfidenceIntervals"
    )
    coefficients_confidence_intervals_level: float = Field(
        default=0.95, alias="coefficientsConfidenceIntervalsLevel"
    )

    proportional_hazards_table: bool = Field(default=False, alias="proportionalHazardsTable")
    proportional_hazards_plot: bool = Field(default=False, alias="proportionalHazardsPlot")
    proportional_hazards_transformation: str = Field(
        default="km", alias="proportionalHazardsTransformation"
    )
    proportional_hazards_test_terms: bool = Field(default=False, alias="proportionalHazardsTestTerms")

    residual_plot_vs_time: bool = Field(default=False, alias="residualPlotResidualVsTime")
    residual_plot_vs_predictors: bool = Field(
        default=False, alias="residualPlotResidualVsPredictors"
    )
    residual_plot_vs_predicted: bool = Field(
        default=False, alias="residualPlotResidualVsPredicted"
    )
    residual_plot_histogram: bool = Field(default=False, alias="residualPlotResidualHistogram")
    residual_plot_type: str = Field(default="martingale", alias="residualPlotResidualType")

    # SurvivalPlot.qml options
    plot: bool = Field(default=False, alias="plot")
    plot_type: str = Field(default="survival", alias="plotType")
    plot_ci: bool = Field(default=True, alias="plotCi")
    plot_risk_table: bool = Field(default=False, alias="plotRiskTable")
    plot_risk_table_number_at_risk: bool = Field(default=True, alias="plotRiskTableNumberAtRisk")
    plot_risk_table_cum_events: bool = Field(
        default=True, alias="plotRiskTableCumulativeNumberOfObservedEvents"
    )
    plot_risk_table_cum_censored: bool = Field(
        default=False, alias="plotRiskTableCumulativeNumberOfCensoredObservations"
    )
    plot_risk_table_interval_events: bool = Field(
        default=False, alias="plotRiskTableNumberOfEventsInTimeInterval"
    )
    plot_risk_table_interval_censored: bool = Field(
        default=False, alias="plotRiskTableNumberOfCensoredObservationsInTimeInterval"
    )
    plot_risk_table_single_line: bool = Field(
        default=False, alias="plotRiskTableAsASingleLine"
    )
    plot_add_quantile: bool = Field(default=False, alias="plotAddQuantile")
    plot_add_quantile_value: float = Field(default=0.5, alias="plotAddQuantileValue")
    plot_legend: str = Field(default="bottom", alias="plotLegend")
    color_palette: str = Field(default="colorblind", alias="colorPalette")
    plot_theme: str = Field(default="jasp", alias="plotTheme")
    plot_width: int = Field(default=480, alias="plotWidth")
    plot_height: int = Field(default=320, alias="plotHeight")

    # SurvivalExport.qml options
    export_column_prefix: str = Field(default="", alias="exportColumnPrefix")
    export_residuals_martingale: bool = Field(default=False, alias="exportResidualsMartingale")
    export_residuals_deviance: bool = Field(default=False, alias="exportResidualsDeviance")
    export_residuals_response: bool = Field(default=False, alias="exportResidualsResponse")
    export_residuals_cox_snell: bool = Field(default=False, alias="exportResidualsCoxSnell")
    export_fitted_values_relative_risk: bool = Field(
        default=False, alias="exportFittedValuesRelativeRisk"
    )
    export_fitted_values_linear_predictor: bool = Field(
        default=False, alias="exportFittedValuesLinearPredictor"
    )
    export_fitted_values_mean_survival_time: bool = Field(
        default=False, alias="exportFittedValuesMeanSurvivalTime"
    )
    export_fitted_values_median_survival_time: bool = Field(
        default=False, alias="exportFittedValuesMedianSurvivalTime"
    )
    export_mixture_probabilities: bool = Field(
        default=False, alias="exportMixtureClassificationComponentProbabilities"
    )
    export_mixture_index: bool = Field(
        default=False, alias="exportMixtureClassificationComponentIndex"
    )

    @field_validator(
        "censoring_type",
        "time_to_event",
        "interval_start",
        "interval_end",
        "event_status",
        "event_indicator",
        "weights",
        "method",
        "id",
        "cluster",
        "frailty",
        "frailty_distribution",
        "frailty_method",
        "frailty_method_fixed",
        "proportional_hazards_transformation",
        "residual_plot_type",
        "plot_type",
        "plot_legend",
        "color_palette",
        "plot_theme",
        "export_column_prefix",
        mode="before",
    )
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("covariates", "factors", "strata", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("model_terms", mode="before")
    @classmethod
    def _coerce_model_terms(cls, v: Any) -> list[dict[str, Any]] | None:
        if v is None:
            return None
        val = unwrap_qml(v)
        if val is None:
            return None
        if not isinstance(val, list):
            return []
        out: list[dict[str, Any]] = []
        for item in val:
            item = unwrap_qml(item)
            if isinstance(item, dict):
                comps = coerce_str_list(item.get("components", []))
                is_nuis = bool(unwrap_qml(item.get("isNuisance", False)))
                if comps:
                    out.append({"components": comps, "isNuisance": is_nuis})
            elif isinstance(item, str) and item.strip():
                out.append({"components": [item.strip()], "isNuisance": False})
            elif isinstance(item, list):
                comps = coerce_str_list(item)
                if comps:
                    out.append({"components": comps, "isNuisance": False})
        return out

    @field_validator(
        "frailty_method_t_df",
        "frailty_method_fixed_theta",
        "frailty_method_fixed_df",
        "plot_add_quantile_value",
        mode="before",
    )
    @classmethod
    def _coerce_num(cls, v: Any) -> float:
        return coerce_float(v, 0.0)

    @field_validator("coefficients_confidence_intervals_level", mode="before")
    @classmethod
    def _coerce_ci_level(cls, v: Any) -> float:
        return coerce_ci(v, 0.95)

    @field_validator("plot_width", "plot_height", mode="before")
    @classmethod
    def _coerce_i(cls, v: Any) -> int:
        return coerce_int(v, 0)

    @field_validator(
        "censoring_summary",
        "model_fit",
        "tests_likelihood_ratio",
        "tests_wald",
        "tests_score",
        "coefficient_estimate",
        "vovk_sellke",
        "coefficient_hazard_ratio_estimates",
        "coefficient_hazard_ratio_estimates_include_frailty",
        "coefficients_confidence_intervals",
        "proportional_hazards_table",
        "proportional_hazards_plot",
        "proportional_hazards_test_terms",
        "residual_plot_vs_time",
        "residual_plot_vs_predictors",
        "residual_plot_vs_predicted",
        "residual_plot_histogram",
        "plot",
        "plot_ci",
        "plot_risk_table",
        "plot_risk_table_number_at_risk",
        "plot_risk_table_cum_events",
        "plot_risk_table_cum_censored",
        "plot_risk_table_interval_events",
        "plot_risk_table_interval_censored",
        "plot_risk_table_single_line",
        "plot_add_quantile",
        "export_residuals_martingale",
        "export_residuals_deviance",
        "export_residuals_response",
        "export_residuals_cox_snell",
        "export_fitted_values_relative_risk",
        "export_fitted_values_linear_predictor",
        "export_fitted_values_mean_survival_time",
        "export_fitted_values_median_survival_time",
        "export_mixture_probabilities",
        "export_mixture_index",
        mode="before",
    )
    @classmethod
    def _coerce_bool(cls, v: Any) -> bool:
        return bool(unwrap_qml(v))


# ---------------------------------------------------------------------------
# Design Matrix Builder (Factor Levels Order, Treatment Contrasts, Interactions)
# ---------------------------------------------------------------------------


def _effective_model_terms(opts: SemiParametricSurvivalOptions) -> list[dict[str, Any]]:
    """Return effective model terms (defaulting to main effects if `modelTerms` was omitted)."""
    if opts.model_terms is not None:
        return opts.model_terms
    return [
        {"components": [v], "isNuisance": False}
        for v in [*opts.covariates, *opts.factors]
        if v
    ]


def _build_design_matrix(
    df: pl.DataFrame,
    terms: Sequence[dict[str, Any]],
    covariates: Sequence[str],
    factors: Sequence[str],
    strata_cols: Sequence[str],
    display_map: dict[str, str],
) -> dict[str, Any]:
    """Build Cox regression design matrix `X` matching R `model.matrix` treatment contrasts & hierarchy."""
    n = df.height
    cov_set = set(covariates)
    fac_set = set(factors)
    strat_set = set(strata_cols)

    # Active terms (skip standalone strata main effects)
    active_terms: list[list[str]] = []
    for t in terms:
        comps = [c for c in t.get("components", []) if c]
        if not comps:
            continue
        if len(comps) == 1 and comps[0] in strat_set:
            continue
        if all(c in strat_set for c in comps):
            continue
        if comps not in active_terms:
            active_terms.append(comps)

    if not active_terms:
        return {
            "X": np.zeros((n, 0), dtype=np.float64),
            "col_names": [],
            "term_names": [],
            "assign": [],
            "is_factor_col": [],
        }

    # Precompute ordered factor levels (preserving `jasp.factor_levels`) and numeric arrays
    factor_levels_map: dict[str, list[str]] = {}
    factor_vals_map: dict[str, list[str]] = {}
    num_map: dict[str, np.ndarray] = {}

    referenced = set(c for comps in active_terms for c in comps)
    for col in referenced:
        if col in fac_set or col in strat_set:
            lvls = jasp.factor_levels(df[col])
            raw = ["" if v is None else str(v) for v in col_to_str_list(df[col])]
            present = set(raw)
            ordered = [lv for lv in lvls if lv in present]
            for v in raw:
                if v not in ordered:
                    ordered.append(v)
            factor_levels_map[col] = ordered
            factor_vals_map[col] = raw
        else:
            num_map[col] = col_to_float_array(df[col])

    # Determine subsets present in active_terms for marginality (treatment vs full dummy in interactions)
    term_sets = [frozenset(comps) for comps in active_terms]

    def _var_basis(var: str, full_levels: bool) -> list[tuple[str, np.ndarray, bool]]:
        disp = display_map.get(var, var)
        if var in fac_set or var in strat_set:
            lvls = factor_levels_map[var]
            raw = factor_vals_map[var]
            use_lvls = lvls if full_levels else lvls[1:]
            prefix = f"strata({disp})" if var in strat_set else disp
            out: list[tuple[str, np.ndarray, bool]] = []
            for lv in use_lvls:
                arr = np.array([1.0 if v == lv else 0.0 for v in raw], dtype=np.float64)
                out.append((f"{prefix} ({lv})", arr, True))
            return out
        return [(disp, num_map[var], False)]

    cols_list: list[np.ndarray] = []
    col_names: list[str] = []
    term_names: list[str] = []
    assign: list[list[int]] = []
    is_factor_col: list[bool] = []

    for comps in active_terms:
        start_idx = len(cols_list)
        t_set = frozenset(comps)

        # Build column-wise Kronecker product matching R's terms/model.matrix rule
        part_bases: list[list[tuple[str, np.ndarray, bool]]] = []
        for idx_c, var in enumerate(comps):
            if var in fac_set or var in strat_set:
                # Full levels if the subset without `var` is NOT in model (except standalone factor)
                if len(comps) == 1:
                    full = False
                else:
                    other = t_set - {var}
                    full = other not in term_sets and (var in strat_set or frozenset([var]) not in term_sets)
                    # If var is a strata var and all non-strata comps ARE present, use treatment coding
                    if var in strat_set and other in term_sets:
                        full = False
                part_bases.append(_var_basis(var, full_levels=full))
            else:
                part_bases.append(_var_basis(var, full_levels=False))

        # Combine bases across interaction components
        combos: list[tuple[str, np.ndarray, bool]] = part_bases[0]
        for next_basis in part_bases[1:]:
            merged: list[tuple[str, np.ndarray, bool]] = []
            for nm1, a1, f1 in combos:
                for nm2, a2, f2 in next_basis:
                    merged.append((f"{nm1}{INTERACTION_SYMBOL}{nm2}", a1 * a2, f1 and f2))
            combos = merged

        for nm, arr, is_f in combos:
            cols_list.append(arr)
            col_names.append(nm)
            is_factor_col.append(is_f)

        end_idx = len(cols_list)
        if end_idx > start_idx:
            t_disp = INTERACTION_SYMBOL.join(
                f"strata({display_map.get(c, c)})" if c in strat_set else display_map.get(c, c)
                for c in comps
            )
            term_names.append(t_disp)
            assign.append(list(range(start_idx, end_idx)))

    X = np.column_stack(cols_list) if cols_list else np.zeros((n, 0), dtype=np.float64)
    return {
        "X": X,
        "col_names": col_names,
        "term_names": term_names,
        "assign": assign,
        "is_factor_col": is_factor_col,
    }


# ---------------------------------------------------------------------------
# Cox Partial Likelihood Core (Efron, Breslow, Exact; Right & Counting)
# ---------------------------------------------------------------------------


def _precompute_strata_data(
    t_start: np.ndarray,
    t_end: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray,
    strata_idx: np.ndarray,
    is_counting: bool,
) -> list[dict[str, Any]]:
    """Precompute per-stratum sorted event/risk structures for fast Newton-Raphson & residuals."""
    n_strata = int(np.max(strata_idx)) + 1 if len(strata_idx) > 0 else 1
    ev_bool = event.astype(bool)
    out: list[dict[str, Any]] = []

    for s in range(n_strata):
        s_idx = np.where(strata_idx == s)[0]
        if len(s_idx) == 0:
            continue
        # Sort by (t_end, -event) within stratum
        order_local = np.lexsort((-ev_bool[s_idx].astype(np.int8), t_end[s_idx]))
        idx_ord = s_idx[order_local]
        ts_ord = t_start[idx_ord]
        te_ord = t_end[idx_ord]
        ev_ord = ev_bool[idx_ord]
        w_ord = weights[idx_ord]

        ev_positions = np.where(ev_ord)[0]
        ev_times = np.unique(te_ord[ev_positions])
        ev_times.sort()

        groups: list[dict[str, Any]] = []
        for tk in ev_times:
            d_local = np.where((te_ord == tk) & ev_ord)[0]
            if not is_counting:
                first_risk = int(np.searchsorted(te_ord, tk, side="left"))
                risk_local = None
            else:
                first_risk = -1
                risk_local = np.where((ts_ord < tk) & (te_ord >= tk))[0]
            groups.append(
                {
                    "time": float(tk),
                    "d_local": d_local,
                    "first_risk": first_risk,
                    "risk_local": risk_local,
                    "m_k": len(d_local),
                    "w_d": float(np.sum(w_ord[d_local])),
                }
            )

        out.append(
            {
                "stratum": s,
                "idx_ord": idx_ord,
                "ts_ord": ts_ord,
                "te_ord": te_ord,
                "ev_ord": ev_ord,
                "w_ord": w_ord,
                "groups": groups,
            }
        )
    return out


def _exact_dp_group(
    r_risk: np.ndarray,
    x_risk: np.ndarray,
    m: int,
    compute_derivs: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Cox (1972) / Gail-Lublin-Rubinstein (1981) scaled DP for log(B(n,m)), mean X, Cov X."""
    n_r, p = x_risk.shape
    if m <= 0 or n_r < m:
        return 0.0, np.zeros(p, dtype=np.float64), np.zeros((p, p), dtype=np.float64)

    # Shift log-risks by max for overflow safety: B_m(exp(eta)) = exp(m * max_eta) * B_m(exp(eta - max_eta))
    # Here we receive r_risk = exp(eta); scale by max(r_risk)
    r_max = float(np.max(r_risk))
    if r_max <= 0.0:
        r_max = 1.0
    rs = r_risk / r_max
    log_scale = m * math.log(r_max)

    B = np.zeros(m + 1, dtype=np.float64)
    B[0] = 1.0
    Bp = np.zeros((m + 1, p), dtype=np.float64) if compute_derivs and p > 0 else None
    Bpp = np.zeros((m + 1, p, p), dtype=np.float64) if compute_derivs and p > 0 else None

    for i in range(n_r):
        ri = float(rs[i])
        xi = x_risk[i]
        top = min(i + 1, m)
        if compute_derivs and p > 0:
            assert Bp is not None and Bpp is not None
            x_outer = np.outer(xi, xi)
            for j in range(top, 0, -1):
                b_prev = B[j - 1]
                bp_prev = Bp[j - 1]
                B[j] += ri * b_prev
                Bp[j] += ri * (bp_prev + b_prev * xi)
                Bpp[j] += ri * (
                    Bpp[j - 1] + np.outer(xi, bp_prev) + np.outer(bp_prev, xi) + b_prev * x_outer
                )
        else:
            for j in range(top, 0, -1):
                B[j] += ri * B[j - 1]

        # Periodic normalization to keep B in [1e-100, 1e100]
        cur_max = float(np.max(B[: top + 1]))
        if cur_max > 1e50 or (cur_max > 0.0 and cur_max < 1e-50):
            inv_s = 1.0 / cur_max
            B[: top + 1] *= inv_s
            if Bp is not None:
                Bp[: top + 1] *= inv_s
            if Bpp is not None:
                Bpp[: top + 1] *= inv_s
            log_scale += math.log(cur_max)

    bm = max(float(B[m]), 1e-300)
    log_bm = math.log(bm) + log_scale
    if not compute_derivs or p == 0:
        return log_bm, np.zeros(p, dtype=np.float64), np.zeros((p, p), dtype=np.float64)
    assert Bp is not None and Bpp is not None
    xbar = Bp[m] / bm
    cov = Bpp[m] / bm - np.outer(xbar, xbar)
    return log_bm, xbar, cov


def _cox_eval(
    Xc: np.ndarray,
    eta: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
    compute_derivs: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate Cox partial log-likelihood, score vector U, and Fisher information matrix I."""
    p = Xc.shape[1]
    ll = 0.0
    U = np.zeros(p, dtype=np.float64)
    I = np.zeros((p, p), dtype=np.float64)

    eta_clipped = np.clip(eta, -500.0, 500.0)
    risk_all = np.exp(eta_clipped)

    for st in strata_data:
        groups = st["groups"]
        if not groups:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        eta_s = eta_clipped[idx_ord]
        r_s = risk_all[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]

        if not is_counting and method != "exact":
            # O(n) exact additive reverse cumsum!
            S0_rev = np.cumsum(wr_s[::-1])[::-1]
            if compute_derivs and p > 0:
                S1_rev = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1]
                x_outer_all = wr_s[:, None, None] * (x_s[:, :, None] * x_s[:, None, :])
                S2_rev = np.cumsum(x_outer_all[::-1], axis=0)[::-1]
            else:
                S1_rev = None
                S2_rev = None
        else:
            S0_rev = S1_rev = S2_rev = None

        for grp in groups:
            d_loc = grp["d_local"]
            m_k = grp["m_k"]
            w_d = grp["w_d"]

            # Numerator contribution from events at t_k
            wd_vec = w_ord[d_loc]
            ll += float(np.sum(wd_vec * eta_s[d_loc]))
            if compute_derivs and p > 0:
                U += np.sum(wd_vec[:, None] * x_s[d_loc], axis=0)

            if method == "exact" and m_k > 1:
                if not is_counting:
                    r_slice = slice(grp["first_risk"], None)
                    r_risk = r_s[r_slice]
                    x_risk = x_s[r_slice]
                else:
                    rl = grp["risk_local"]
                    r_risk = r_s[rl]
                    x_risk = x_s[rl]
                log_bm, xbar, cov = _exact_dp_group(r_risk, x_risk, m_k, compute_derivs=compute_derivs)
                ll -= log_bm
                if compute_derivs and p > 0:
                    U -= xbar
                    I += cov
                continue

            # Risk-set sums S0, S1, S2
            if not is_counting and S0_rev is not None:
                fr = grp["first_risk"]
                S0 = float(S0_rev[fr])
                if compute_derivs and p > 0:
                    assert S1_rev is not None and S2_rev is not None
                    S1 = S1_rev[fr]
                    S2 = S2_rev[fr]
                else:
                    S1 = S2 = None
            else:
                if not is_counting:
                    r_slice = slice(grp["first_risk"], None)
                    wr_r = wr_s[r_slice]
                    x_r = x_s[r_slice]
                else:
                    rl = grp["risk_local"]
                    wr_r = wr_s[rl]
                    x_r = x_s[rl]
                S0 = float(np.sum(wr_r))
                if compute_derivs and p > 0:
                    S1 = wr_r @ x_r
                    S2 = (x_r * wr_r[:, None]).T @ x_r
                else:
                    S1 = S2 = None

            if method == "efron" and m_k > 1:
                wr_d = wr_s[d_loc]
                D0 = float(np.sum(wr_d))
                if compute_derivs and p > 0:
                    x_d = x_s[d_loc]
                    D1 = wr_d @ x_d
                    D2 = (x_d * wr_d[:, None]).T @ x_d
                else:
                    D1 = D2 = None
                w_step = w_d / m_k
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    ll -= w_step * math.log(A0)
                    if compute_derivs and p > 0:
                        assert S1 is not None and S2 is not None and D1 is not None and D2 is not None
                        A1 = S1 - frac * D1
                        A2 = S2 - frac * D2
                        xb = A1 / A0
                        U -= w_step * xb
                        I += w_step * (A2 / A0 - np.outer(xb, xb))
            else:
                A0 = max(S0, 1e-300)
                ll -= w_d * math.log(A0)
                if compute_derivs and p > 0:
                    assert S1 is not None and S2 is not None
                    xb = S1 / A0
                    U -= w_d * xb
                    I += w_d * (S2 / A0 - np.outer(xb, xb))

    return ll, U, I


def _cox_eval_sparse_frailty(
    Xc: np.ndarray,
    frail_idx: np.ndarray,
    n_frail: int,
    eta: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
    compute_derivs: bool = True,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Cox partial log-likelihood & sparse-frailty derivatives (`u_f, u_x, diag_Iff, Ifx, Ixx`)."""
    p = Xc.shape[1]
    ll = 0.0
    u_f = np.zeros(n_frail, dtype=np.float64)
    u_x = np.zeros(p, dtype=np.float64)
    diag_Iff = np.zeros(n_frail, dtype=np.float64)
    Ifx = np.zeros((n_frail, p), dtype=np.float64)
    Ixx = np.zeros((p, p), dtype=np.float64)

    eta_clipped = np.clip(eta, -500.0, 500.0)
    risk_all = np.exp(eta_clipped)

    for st in strata_data:
        groups = st["groups"]
        if not groups:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        eta_s = eta_clipped[idx_ord]
        r_s = risk_all[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]
        f_s = frail_idx[idx_ord]

        for grp in groups:
            d_loc = grp["d_local"]
            m_k = grp["m_k"]
            w_d = grp["w_d"]

            wd_vec = w_ord[d_loc]
            ll += float(np.sum(wd_vec * eta_s[d_loc]))
            if compute_derivs:
                np.add.at(u_f, f_s[d_loc], wd_vec)
                if p > 0:
                    u_x += np.sum(wd_vec[:, None] * x_s[d_loc], axis=0)

            if not is_counting:
                r_slice = slice(grp["first_risk"], None)
                wr_r = wr_s[r_slice]
                x_r = x_s[r_slice]
                f_r = f_s[r_slice]
            else:
                rl = grp["risk_local"]
                wr_r = wr_s[rl]
                x_r = x_s[rl]
                f_r = f_s[rl]

            S0 = float(np.sum(wr_r))
            if compute_derivs:
                Sf = np.bincount(f_r, weights=wr_r, minlength=n_frail).astype(np.float64)
                if p > 0:
                    S1 = wr_r @ x_r
                    S2 = (x_r * wr_r[:, None]).T @ x_r
                    Sfx = np.zeros((n_frail, p), dtype=np.float64)
                    np.add.at(Sfx, f_r, wr_r[:, None] * x_r)
                else:
                    S1 = S2 = Sfx = None
            else:
                Sf = S1 = S2 = Sfx = None

            if method == "efron" and m_k > 1:
                wr_d = wr_s[d_loc]
                D0 = float(np.sum(wr_d))
                if compute_derivs:
                    f_d = f_s[d_loc]
                    Df = np.bincount(f_d, weights=wr_d, minlength=n_frail).astype(np.float64)
                    if p > 0:
                        x_d = x_s[d_loc]
                        D1 = wr_d @ x_d
                        D2 = (x_d * wr_d[:, None]).T @ x_d
                        Dfx = np.zeros((n_frail, p), dtype=np.float64)
                        np.add.at(Dfx, f_d, wr_d[:, None] * x_d)
                    else:
                        D1 = D2 = Dfx = None
                else:
                    Df = D1 = D2 = Dfx = None

                w_step = w_d / m_k
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    ll -= w_step * math.log(A0)
                    if compute_derivs:
                        assert Sf is not None and Df is not None
                        Af = Sf - frac * Df
                        pf = Af / A0
                        u_f -= w_step * pf
                        diag_Iff += w_step * pf * (1.0 - pf)
                        if p > 0:
                            assert S1 is not None and S2 is not None and Sfx is not None
                            assert D1 is not None and D2 is not None and Dfx is not None
                            A1 = S1 - frac * D1
                            A2 = S2 - frac * D2
                            Afx = Sfx - frac * Dfx
                            xb = A1 / A0
                            u_x -= w_step * xb
                            Ixx += w_step * (A2 / A0 - np.outer(xb, xb))
                            Ifx += w_step * (Afx / A0 - np.outer(pf, xb))
            else:
                A0 = max(S0, 1e-300)
                ll -= w_d * math.log(A0)
                if compute_derivs:
                    assert Sf is not None
                    pf = Sf / A0
                    u_f -= w_d * pf
                    diag_Iff += w_d * pf * (1.0 - pf)
                    if p > 0:
                        assert S1 is not None and S2 is not None and Sfx is not None
                        xb = S1 / A0
                        u_x -= w_d * xb
                        Ixx += w_d * (S2 / A0 - np.outer(xb, xb))
                        Ifx += w_d * (Sfx / A0 - np.outer(pf, xb))

    return ll, u_f, u_x, diag_Iff, Ifx, Ixx


def _solve_pd_safe(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric PSD system with Cholesky/LU and pinv fallback."""
    if mat.shape[0] == 0:
        return np.zeros_like(rhs)
    try:
        return np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(mat) @ rhs


def _invert_pd_safe(mat: np.ndarray) -> np.ndarray:
    if mat.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    try:
        return np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(mat)


def _compute_cox_means(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact R `survival::coxph` `means` (`nocenter = c(-1, 0, 1)`)."""
    p = X.shape[1]
    means = np.zeros(p, dtype=np.float64)
    for j in range(p):
        col = X[:, j]
        # R coxph default nocenter = c(-1, 0, 1) leaves binary/indicator columns uncentered
        if np.all(np.isin(col, (-1.0, 0.0, 1.0))):
            means[j] = 0.0
        else:
            means[j] = float(np.average(col, weights=weights))
    return means


def _rank_active_cols(Xc: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Identify linearly independent columns of `Xc` (preserving column order like R's QR)."""
    n, p = Xc.shape
    if p == 0:
        return np.array([], dtype=bool)
    keep = np.zeros(p, dtype=bool)
    basis: list[np.ndarray] = []
    for j in range(p):
        col = Xc[:, j].copy()
        norm0 = float(np.linalg.norm(col))
        if norm0 < tol:
            continue
        for b in basis:
            col -= float(np.dot(col, b)) * b
        norm1 = float(np.linalg.norm(col))
        if norm1 > tol * max(1.0, norm0):
            basis.append(col / norm1)
            keep[j] = True
    return keep


def _fit_cox_unpenalized(
    X: np.ndarray,
    t_start: np.ndarray,
    t_end: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray,
    strata_idx: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
    cluster_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fit unpenalized Cox proportional hazards model with exact R `survival::coxph` parity."""
    n, p_full = X.shape
    nevent = int(round(float(np.sum(weights[event.astype(bool)]))))

    if p_full == 0:
        eta0 = np.zeros(n, dtype=np.float64)
        ll0, _, _ = _cox_eval(np.zeros((n, 0)), eta0, strata_data, method, is_counting, compute_derivs=False)
        mart = _compute_martingale_residuals(eta0, strata_data, method, is_counting, n, event)
        return {
            "coef": np.array([], dtype=np.float64),
            "naive_var": np.zeros((0, 0), dtype=np.float64),
            "var": np.zeros((0, 0), dtype=np.float64),
            "used_robust": False,
            "loglik": (ll0, ll0),
            "score_test": (0.0, 0, 1.0),
            "wald_test": (0.0, 0, 1.0),
            "lr_test": (0.0, 0, 1.0),
            "df_total": 0.0,
            "df_terms": None,
            "means": np.array([], dtype=np.float64),
            "linear_predictors": eta0,
            "residuals_martingale": mart,
            "concordance": (0.5, 0.0),
            "n": n,
            "nevent": nevent,
            "has_frailty": False,
            "active_mask": np.array([], dtype=bool),
        }

    means_full = _compute_cox_means(X, weights)
    Xc_full = X - means_full[None, :]
    active_mask = _rank_active_cols(Xc_full)
    Xc = Xc_full[:, active_mask]
    p = Xc.shape[1]

    if p == 0:
        eta0 = np.zeros(n, dtype=np.float64)
        ll0, _, _ = _cox_eval(np.zeros((n, 0)), eta0, strata_data, method, is_counting, compute_derivs=False)
        mart = _compute_martingale_residuals(eta0, strata_data, method, is_counting, n, event)
        return {
            "coef": np.full(p_full, np.nan, dtype=np.float64),
            "naive_var": np.zeros((p_full, p_full), dtype=np.float64),
            "var": np.zeros((p_full, p_full), dtype=np.float64),
            "used_robust": False,
            "loglik": (ll0, ll0),
            "score_test": (0.0, 0, 1.0),
            "wald_test": (0.0, 0, 1.0),
            "lr_test": (0.0, 0, 1.0),
            "df_total": 0.0,
            "df_terms": None,
            "means": means_full,
            "linear_predictors": eta0,
            "residuals_martingale": mart,
            "concordance": (0.5, 0.0),
            "n": n,
            "nevent": nevent,
            "has_frailty": False,
            "active_mask": active_mask,
        }

    # Evaluate at beta = 0 for null log-likelihood & Score test
    beta = np.zeros(p, dtype=np.float64)
    ll0, u0, i0 = _cox_eval(Xc, np.zeros(n, dtype=np.float64), strata_data, method, is_counting, compute_derivs=True)
    score_chi = max(0.0, float(u0 @ _solve_pd_safe(i0, u0)))
    score_p = float(stats.chi2.sf(score_chi, p))

    # Newton-Raphson with backtracking step-halving (exact R coxph tolerance 1e-9)
    ll_cur = ll0
    u_cur, i_cur = u0, i0
    for _ in range(60):
        step = _solve_pd_safe(i_cur, u_cur)
        # Guard wild initial step
        max_step = float(np.max(np.abs(step)))
        if not math.isfinite(max_step):
            break
        if max_step > 10.0:
            step = step * (10.0 / max_step)

        scale = 1.0
        accepted = False
        for _ in range(25):
            cand = beta + scale * step
            eta_cand = Xc @ cand
            ll_cand, _, _ = _cox_eval(Xc, eta_cand, strata_data, method, is_counting, compute_derivs=False)
            if math.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12 * max(1.0, abs(ll_cur)):
                beta = cand
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break

        ll_new, u_new, i_new = _cox_eval(Xc, Xc @ beta, strata_data, method, is_counting, compute_derivs=True)
        rel_diff = abs(ll_new - ll_cur) / max(1.0, abs(ll_new))
        ll_cur, u_cur, i_cur = ll_new, u_new, i_new
        if rel_diff <= 1e-11 and float(np.max(np.abs(scale * step))) <= 1e-9:
            break

    naive_var_act = _invert_pd_safe(i_cur)
    eta_hat = Xc @ beta

    # Expand back to full p_full (setting dropped collinear columns to NaN)
    coef_full = np.full(p_full, np.nan, dtype=np.float64)
    coef_full[active_mask] = beta
    naive_var_full = np.zeros((p_full, p_full), dtype=np.float64)
    act_idx = np.where(active_mask)[0]
    naive_var_full[np.ix_(act_idx, act_idx)] = naive_var_act

    used_robust = bool(cluster_ids is not None and len(cluster_ids) == n and method != "exact")
    if used_robust:
        assert cluster_ids is not None
        score_res_act = _compute_score_residuals(Xc, eta_hat, strata_data, method, is_counting, n)
        dfbeta = (weights[:, None] * score_res_act) @ naive_var_act
        # Collapse by cluster
        uniq_cl: dict[str, int] = {}
        cl_idx = np.empty(n, dtype=np.int64)
        for i_r, cid in enumerate(cluster_ids):
            if cid not in uniq_cl:
                uniq_cl[cid] = len(uniq_cl)
            cl_idx[i_r] = uniq_cl[cid]
        D_c = np.zeros((len(uniq_cl), p), dtype=np.float64)
        np.add.at(D_c, cl_idx, dfbeta)
        var_act = D_c.T @ D_c
    else:
        var_act = naive_var_act

    var_full = np.zeros((p_full, p_full), dtype=np.float64)
    var_full[np.ix_(act_idx, act_idx)] = var_act

    wald_chi = max(0.0, float(beta @ _solve_pd_safe(var_act, beta)))
    wald_p = float(stats.chi2.sf(wald_chi, p))
    lr_chi = max(0.0, 2.0 * (ll_cur - ll0))
    lr_p = float(stats.chi2.sf(lr_chi, p))

    mart = _compute_martingale_residuals(eta_hat, strata_data, method, is_counting, n, event)
    conc, conc_se = _compute_concordance(
        t_start, t_end, event, eta_hat, weights, strata_idx, is_counting, cluster_ids=cluster_ids if used_robust else None
    )

    return {
        "coef": coef_full,
        "naive_var": naive_var_full,
        "var": var_full,
        "used_robust": used_robust,
        "loglik": (ll0, ll_cur),
        "score_test": (score_chi, p, score_p),
        "wald_test": (wald_chi, p, wald_p),
        "lr_test": (lr_chi, p, lr_p),
        "df_total": float(p),
        "df_terms": None,
        "means": means_full,
        "linear_predictors": eta_hat,
        "residuals_martingale": mart,
        "concordance": (conc, conc_se),
        "n": n,
        "nevent": nevent,
        "has_frailty": False,
        "active_mask": active_mask,
    }


# ---------------------------------------------------------------------------
# Penalized Frailty Engine (Gamma / Gaussian / t; EM / REML / AIC / Fixed / Df)
# ---------------------------------------------------------------------------


def _frailty_penalty(
    dist: str, coef: np.ndarray, theta: float, tdf: float = 5.0
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Exact R `survival::frailty.{gamma,gaussian,t}` penalty function.

    Returns `(recenter, first, second, penalty)`.
    """
    if theta <= 0.0:
        z = np.zeros_like(coef)
        return 0.0, z, z, 0.0

    if dist == "gamma":
        c_clip = np.clip(coef, -50.0, 50.0)
        recenter = float(math.log(max(float(np.mean(np.exp(c_clip))), 1e-300)))
        c = np.clip(coef - recenter, -50.0, 50.0)
        nu = 1.0 / theta
        ec = np.exp(c)
        return recenter, (ec - 1.0) * nu, ec * nu, float(-np.sum(c) * nu)

    if dist == "gaussian":
        recenter = float(np.mean(coef))
        c = coef - recenter
        inv_th = 1.0 / theta
        pen = 0.5 * float(np.sum((c ** 2) * inv_th + math.log(2.0 * math.pi * theta)))
        return recenter, c * inv_th, np.full_like(c, inv_th), pen

    # Student-t frailty
    if tdf <= 2.0:
        raise ValueError("Cannot have df <= 2 for the t-frailty distribution.")
    sig = theta * (tdf - 2.0) / tdf
    temp = 1.0 + (coef ** 2) / (tdf * sig)
    temp1 = coef / temp
    temp2 = 1.0 / temp - (2.0 / (tdf * sig)) * (coef ** 2) / (temp ** 2)
    denom = float(np.sum(temp2))
    recenter = float(np.sum(temp1) / denom) if abs(denom) > 1e-12 else float(np.mean(coef))
    c = coef - recenter
    const = (tdf + 1.0) / (tdf * sig)
    temp = 1.0 + (c ** 2) / (tdf * sig)
    first = const * c / temp
    second = const * (1.0 / temp - (2.0 / (tdf * sig)) * (c ** 2) / (temp ** 2))
    pen = float(
        np.sum(
            0.5 * math.log(math.pi * tdf * sig)
            + 0.5 * (tdf + 1.0) * np.log(temp)
            + special.gammaln(0.5 * tdf)
            - special.gammaln(0.5 * (tdf + 1.0))
        )
    )
    return recenter, first, second, pen


def _frailty_gammacon(d: np.ndarray, nu: float) -> float:
    """Exact R `survival:::frailty.gammacon(d, nu)` integrated log-likelihood correction."""
    d_arr = np.asarray(d, dtype=np.float64)
    maxd = int(np.max(d_arr)) if len(d_arr) > 0 else 0
    if maxd == 0:
        return 0.0
    if nu > 1e7 * maxd:
        term1 = float(np.sum(d_arr * d_arr) / nu)
    else:
        term1 = float(np.sum(d_arr + nu * np.log(nu / (nu + d_arr))))

    # term2 = sum_g (lgamma(nu + d_g) - lgamma(nu) - d_g * log(nu + d_g))
    # Verify algebraic identity with R's table-based loop:
    # sum_{k=0}^{d_g-1} log(nu + k) - d_g * log(nu + d_g) = lgamma(nu + d_g) - lgamma(nu) - d_g * log(nu + d_g)
    pos = d_arr > 0
    dp = d_arr[pos]
    term2 = float(np.sum(special.gammaln(nu + dp) - special.gammaln(nu) - dp * np.log(nu + dp)))
    return term1 + term2


def _frailty_brent(
    x: np.ndarray,
    y: np.ndarray,
    lower: float | None = 0.0,
    upper: float | None = None,
) -> float:
    """Exact R `survival:::frailty.brent(x, y, lower, upper)` parabolic maximization step."""
    n = len(x)
    if n < 3:
        return float(np.mean(x))
    ord_i = np.argsort(x)
    xx = x[ord_i]
    yy = y[ord_i]
    best = int(np.argmax(yy))
    if best == 0:
        new = float(xx[0] - 3.0 * (xx[1] - xx[0]))
        if lower is not None and new < lower:
            gt = xx[xx > lower]
            new = float(lower + (gt[0] - lower) / 10.0) if len(gt) > 0 else float(lower)
        return new
    if best == n - 1:
        new = float(xx[-1] + 3.0 * (xx[-1] - xx[-2]))
        if upper is not None and new > upper:
            lt = xx[xx < upper]
            new = float(upper + (lt[-1] - upper) / 10.0) if len(lt) > 0 else float(upper)
        return new

    x3 = xx[best - 1 : best + 2]
    y3 = yy[best - 1 : best + 2]
    temp1 = (x3[1] - x3[0]) ** 2 * (y3[1] - y3[2]) - (x3[1] - x3[2]) ** 2 * (y3[1] - y3[0])
    temp2 = (x3[1] - x3[0]) * (y3[1] - y3[2]) - (x3[1] - x3[2]) * (y3[1] - y3[0])
    if abs(temp2) < 1e-15:
        new = float(x3[1])
    else:
        new = float(x3[1] - 0.5 * temp1 / temp2)
    if new < x3[0] or new > x3[2] or (n > 4 and (new - x[-1]) > 0.5 * abs(x[-2] - x[-3])):
        if (x3[1] - x3[0]) > (x3[2] - x3[1]):
            return float(x3[1] - 0.38 * (x3[1] - x3[0]))
        return float(x3[1] + 0.32 * (x3[2] - x3[1]))
    return new


def _solve_frailty_inner(
    Xc: np.ndarray,
    frail_idx: np.ndarray,
    n_frail: int,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
    dist: str,
    theta: float,
    tdf: float,
    sparse: bool,
    assign_act: Sequence[Sequence[int]],
    beta_init: np.ndarray | None = None,
    gamma_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Inner penalized Newton-Raphson loop at fixed `theta` (exact R `coxpenal.fit` semantics)."""
    n, p = Xc.shape
    beta = np.zeros(p, dtype=np.float64) if beta_init is None else beta_init.copy()
    gamma = np.zeros(n_frail, dtype=np.float64) if gamma_init is None else gamma_init.copy()

    if theta <= 0.0:
        # Degenerate zero frailty variance -> standard unpenalized fit on Xc
        gamma[:] = 0.0
        if p == 0:
            ll_cox, _, _ = _cox_eval(Xc, np.zeros(n), strata_data, method, is_counting, compute_derivs=False)
            return {
                "beta": beta,
                "gamma": gamma,
                "ll_cox": ll_cox,
                "ll_pen": ll_cox,
                "penalty": 0.0,
                "var": np.zeros((0, 0)),
                "var2": np.zeros((0, 0)),
                "fvar": np.zeros(n_frail),
                "fvar_mat": np.zeros((n_frail, n_frail)),
                "df_fixed": [],
                "df_frail": 0.0,
                "trH": 0.0,
                "h_pen": np.zeros(n_frail),
            }
        ll_cur, u_cur, i_cur = _cox_eval(Xc, Xc @ beta, strata_data, method, is_counting, compute_derivs=True)
        for _ in range(30):
            step = _solve_pd_safe(i_cur, u_cur)
            scale = 1.0
            for _ in range(20):
                cand = beta + scale * step
                ll_c, _, _ = _cox_eval(Xc, Xc @ cand, strata_data, method, is_counting, compute_derivs=False)
                if math.isfinite(ll_c) and ll_c >= ll_cur - 1e-12:
                    beta = cand
                    break
                scale *= 0.5
            ll_new, u_cur, i_cur = _cox_eval(Xc, Xc @ beta, strata_data, method, is_counting, compute_derivs=True)
            if abs(ll_new - ll_cur) <= 1e-10 * (1.0 + abs(ll_new)):
                ll_cur = ll_new
                break
            ll_cur = ll_new
        V = _invert_pd_safe(i_cur)
        return {
            "beta": beta,
            "gamma": gamma,
            "ll_cox": ll_cur,
            "ll_pen": ll_cur,
            "penalty": 0.0,
            "var": V,
            "var2": V,
            "fvar": np.zeros(n_frail),
            "fvar_mat": np.zeros((n_frail, n_frail)),
            "df_fixed": [float(len(a)) for a in assign_act],
            "df_frail": 0.0,
            "trH": 0.0,
            "h_pen": np.zeros(n_frail),
        }

    # Build dense augmented matrix when sparse == False
    Z = np.zeros((n, n_frail), dtype=np.float64)
    Z[np.arange(n), frail_idx] = 1.0
    X_aug = np.hstack([Z, Xc]) if not sparse else None

    def _eval_obj(b_v: np.ndarray, g_v: np.ndarray) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
        rec, g_p, h_p, pen = _frailty_penalty(dist, g_v, theta, tdf=tdf)
        g_rec = g_v - rec
        eta_v = g_rec[frail_idx] + (Xc @ b_v if p > 0 else 0.0)
        ll_c, _, _ = _cox_eval(np.zeros((n, 0)), eta_v, strata_data, method, is_counting, compute_derivs=False)
        return ll_c - pen, ll_c, pen, rec, g_p, h_p

    # R's coxpenal.fit default inner maxiter = 20
    obj_cur, ll_cox, pen_cur, rec, g_pen, h_pen = _eval_obj(beta, gamma)
    gamma = gamma - rec

    for _ in range(25):
        eta_cur = gamma[frail_idx] + (Xc @ beta if p > 0 else 0.0)
        rec, g_pen, h_pen, pen_cur = _frailty_penalty(dist, gamma, theta, tdf=tdf)
        gamma = gamma - rec
        eta_cur = gamma[frail_idx] + (Xc @ beta if p > 0 else 0.0)

        if sparse:
            ll_cox, u_f, u_x, diag_Iff, Ifx, Ixx = _cox_eval_sparse_frailty(
                Xc, frail_idx, n_frail, eta_cur, strata_data, method, is_counting, compute_derivs=True
            )
            obj_cur = ll_cox - pen_cur
            uf_p = u_f - g_pen
            d_eff = np.maximum(diag_Iff + h_pen, 1e-10)
            inv_d = 1.0 / d_eff
            if p > 0:
                S = Ixx - Ifx.T @ (inv_d[:, None] * Ifx)
                rhs_x = u_x - Ifx.T @ (inv_d * uf_p)
                step_b = _solve_pd_safe(S, rhs_x)
                step_g = inv_d * (uf_p - Ifx @ step_b)
            else:
                step_b = np.zeros(0, dtype=np.float64)
                step_g = inv_d * uf_p
        else:
            assert X_aug is not None
            ll_cox, U_all, I_all = _cox_eval(X_aug, eta_cur, strata_data, method, is_counting, compute_derivs=True)
            obj_cur = ll_cox - pen_cur
            U_pen = U_all.copy()
            U_pen[:n_frail] -= g_pen
            H_all = I_all.copy()
            H_all[np.arange(n_frail), np.arange(n_frail)] += h_pen
            # Ensure positive curvature for t-distribution
            step_all = _solve_pd_safe(H_all, U_pen)
            step_g = step_all[:n_frail]
            step_b = step_all[n_frail:]

        max_s = max(
            float(np.max(np.abs(step_g))) if len(step_g) else 0.0,
            float(np.max(np.abs(step_b))) if len(step_b) else 0.0,
        )
        if not math.isfinite(max_s):
            break
        if max_s > 5.0:
            fac = 5.0 / max_s
            step_g = step_g * fac
            step_b = step_b * fac

        scale = 1.0
        accepted = False
        for _ in range(20):
            gb = gamma + scale * step_g
            bb = beta + scale * step_b
            obj_cand, ll_c, pen_c, rec_c, _, _ = _eval_obj(bb, gb)
            if math.isfinite(obj_cand) and obj_cand >= obj_cur - 1e-10 * max(1.0, abs(obj_cur)):
                gamma = gb - rec_c
                beta = bb
                accepted = True
                rel_d = abs(obj_cand - obj_cur) / max(1.0, abs(obj_cand))
                obj_cur, ll_cox, pen_cur = obj_cand, ll_c, pen_c
                break
            scale *= 0.5

        if not accepted:
            break
        if rel_d <= 1e-9 and max_s * scale <= 1e-8:
            break

    # Final derivatives & covariance / effective degrees of freedom (exact `coxpenal.df`!)
    rec, g_pen, h_pen, pen_cur = _frailty_penalty(dist, gamma, theta, tdf=tdf)
    gamma = gamma - rec
    eta_fin = gamma[frail_idx] + (Xc @ beta if p > 0 else 0.0)

    if sparse:
        ll_cox, _, _, diag_Iff, Ifx, Ixx = _cox_eval_sparse_frailty(
            Xc, frail_idx, n_frail, eta_fin, strata_data, method, is_counting, compute_derivs=True
        )
        d_eff = np.maximum(diag_Iff + h_pen, 1e-10)
        inv_d = 1.0 / d_eff
        if p == 0:
            A_diag = inv_d
            C = np.zeros((0, 0), dtype=np.float64)
            var2 = np.zeros((0, 0), dtype=np.float64)
            df_frail = float(np.sum((d_eff - h_pen) * A_diag))
            df_fixed: list[float] = []
        else:
            S = Ixx - Ifx.T @ (inv_d[:, None] * Ifx)
            C = _invert_pd_safe(S)
            # B = -diag(inv_d) @ Ifx @ C  (G x p)
            Dinv_Ifx = inv_d[:, None] * Ifx
            B = -Dinv_Ifx @ C
            # Exact coxpenal.df line 342: A.diag = d1 + diag(Dinv_Ifx @ C @ Dinv_Ifx.T)
            A_diag = inv_d + np.sum((Dinv_Ifx @ C) * Dinv_Ifx, axis=1)
            # Exact coxpenal.df line 345: var2 = C - B^T diag(pen1) B
            var2 = C - B.T @ (h_pen[:, None] * B)
            df_frail = float(n_frail - np.sum(A_diag * h_pen))
            df_fixed = []
            for cols_j in assign_act:
                jj = list(cols_j)
                sub_c = C[np.ix_(jj, jj)]
                sub_v2 = var2[np.ix_(jj, jj)]
                df_fixed.append(float(np.trace(_solve_pd_safe(sub_c, sub_v2))))
        fvar_mat = np.diag(A_diag)
        trH = float(np.sum(A_diag))
    else:
        assert X_aug is not None
        ll_cox, _, I_all = _cox_eval(X_aug, eta_fin, strata_data, method, is_counting, compute_derivs=True)
        H_all = I_all.copy()
        H_all[np.arange(n_frail), np.arange(n_frail)] += h_pen
        H_inv = _invert_pd_safe(H_all)
        V2_all = H_inv @ I_all @ H_inv
        fvar_mat = H_inv[:n_frail, :n_frail]
        A_diag = np.diag(fvar_mat).copy()
        C = H_inv[n_frail:, n_frail:]
        var2 = V2_all[n_frail:, n_frail:]
        trH = float(np.sum(A_diag))
        df_frail = float(np.trace(_solve_pd_safe(fvar_mat, V2_all[:n_frail, :n_frail])))
        df_fixed = []
        for cols_j in assign_act:
            jj = list(cols_j)
            sub_c = C[np.ix_(jj, jj)]
            sub_v2 = var2[np.ix_(jj, jj)]
            df_fixed.append(float(np.trace(_solve_pd_safe(sub_c, sub_v2))))

    return {
        "beta": beta,
        "gamma": gamma,
        "ll_cox": ll_cox,
        "ll_pen": ll_cox - pen_cur,
        "penalty": pen_cur,
        "var": C,
        "var2": var2,
        "fvar": A_diag,
        "fvar_mat": fvar_mat,
        "df_fixed": df_fixed,
        "df_frail": max(0.0, df_frail),
        "trH": trH,
        "h_pen": h_pen,
    }


def _fit_cox_frailty(
    X: np.ndarray,
    t_start: np.ndarray,
    t_end: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray,
    strata_idx: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    frail_idx: np.ndarray,
    frail_levels: Sequence[str],
    assign_full: Sequence[Sequence[int]],
    method: str,
    is_counting: bool,
    frailty_dist: str,
    frailty_method: str,
    frailty_t_df: float,
    frailty_fixed_mode: str,
    frailty_fixed_theta: float,
    frailty_fixed_df: float,
) -> dict[str, Any]:
    """Fit Cox PH model with penalized frailty (exact Therneau-Grambsch outer/inner loop)."""
    n, p_full = X.shape
    n_frail = len(frail_levels)
    sparse = n_frail > 5
    nevent = int(round(float(np.sum(weights[event.astype(bool)]))))

    if p_full > 0:
        means_full = np.average(X, axis=0, weights=weights)
        Xc_full = X - means_full[None, :]
        active_mask = _rank_active_cols(Xc_full)
        Xc = Xc_full[:, active_mask]
    else:
        means_full = np.array([], dtype=np.float64)
        active_mask = np.array([], dtype=bool)
        Xc = np.zeros((n, 0), dtype=np.float64)
    p = Xc.shape[1]

    # Map assign_full to active column indices
    old_to_new = {old: new for new, old in enumerate(np.where(active_mask)[0].tolist())}
    assign_act = [[old_to_new[c] for c in grp if c in old_to_new] for grp in assign_full]
    assign_act = [g for g in assign_act if g]

    # Null loglik (beta=0, gamma=0)
    ll0, _, _ = _cox_eval(np.zeros((n, 0)), np.zeros(n), strata_data, method, is_counting, compute_derivs=False)

    # Event counts per frailty group (needed by gamma EM gammacon)
    d_per_group = np.bincount(frail_idx, weights=weights * event.astype(np.float64), minlength=n_frail)

    # Map JASP QML frailtyMethod to R's method:
    # gamma: em / aic / fixed(theta|df)
    # gaussian: reml / aic / fixed(theta|df)
    # t: aic / fixed(theta|df)
    eff_method = frailty_method
    if eff_method == "fixed":
        eff_method = "fixed" if frailty_fixed_mode == "theta" else "df"
    elif frailty_dist == "gaussian" and eff_method == "em":
        eff_method = "reml"
    elif frailty_dist == "t" and eff_method in ("em", "reml"):
        eff_method = "aic"

    eps = 1e-5
    max_outer = 10
    theta_cur = 0.0
    fit_cur: dict[str, Any] | None = None
    beta_warm: np.ndarray | None = None
    gamma_warm: np.ndarray | None = None

    if eff_method == "fixed":
        theta_cur = max(0.0, float(frailty_fixed_theta))
        fit_cur = _solve_frailty_inner(
            Xc, frail_idx, n_frail, strata_data, method, is_counting,
            frailty_dist, theta_cur, frailty_t_df, sparse, assign_act,
        )
    elif eff_method == "em":
        # Exact R `frailty.controlgam`
        hist_th: list[float] = []
        hist_cll: list[float] = []
        theta_next = 0.0
        for it in range(1, max_outer + 1):
            theta_cur = max(0.0, theta_next)
            fit_cur = _solve_frailty_inner(
                Xc, frail_idx, n_frail, strata_data, method, is_counting,
                frailty_dist, theta_cur, frailty_t_df, sparse, assign_act,
                beta_init=beta_warm, gamma_init=gamma_warm,
            )
            beta_warm, gamma_warm = fit_cur["beta"], fit_cur["gamma"]
            corr = 0.0 if theta_cur == 0.0 else _frailty_gammacon(d_per_group, 1.0 / theta_cur)
            cll = fit_cur["ll_pen"] + corr
            hist_th.append(theta_cur)
            hist_cll.append(cll)
            if it == 1:
                theta_next = 1.0
            elif it == 2:
                theta_next = float(np.mean(hist_th)) if hist_cll[1] < hist_cll[0] + 1.0 else 2.0 * hist_th[1]
            else:
                denom = hist_cll[-2] if abs(hist_cll[-2]) > 1e-12 else 1.0
                if abs(1.0 - hist_cll[-1] / denom) < eps:
                    break
                x_arr = np.array(hist_th, dtype=np.float64)
                y_arr = np.array(hist_cll, dtype=np.float64)
                if y_arr[-1] == float(np.max(y_arr)) and x_arr[-1] == float(np.max(x_arr)):
                    theta_next = 2.0 * float(np.max(x_arr))
                else:
                    theta_next = _frailty_brent(np.sqrt(np.maximum(x_arr, 0.0)), y_arr, lower=0.0) ** 2
    elif eff_method == "reml":
        # Exact R `frailty.controlgauss`
        hist_th = []
        hist_res: list[float] = []
        theta_next = 1.0
        for it in range(1, max_outer + 1):
            theta_cur = max(1e-8, theta_next)
            fit_cur = _solve_frailty_inner(
                Xc, frail_idx, n_frail, strata_data, method, is_counting,
                frailty_dist, theta_cur, frailty_t_df, sparse, assign_act,
                beta_init=beta_warm, gamma_init=gamma_warm,
            )
            beta_warm, gamma_warm = fit_cur["beta"], fit_cur["gamma"]
            fsum = float(np.sum(fit_cur["gamma"] ** 2))
            denom = max(n_frail - fit_cur["trH"] / theta_cur, 1e-12)
            resid = fsum / denom - theta_cur
            hist_th.append(theta_cur)
            hist_res.append(resid)
            if it == 1:
                theta_next = theta_cur * 3.0 if resid > 0.0 else theta_cur / 3.0
            elif it == 2:
                if all(r > 0.0 for r in hist_res):
                    theta_next = hist_th[1] * 2.0
                elif all(r < 0.0 for r in hist_res):
                    theta_next = hist_th[1] / 2.0
                else:
                    theta_next = float(np.mean(hist_th))
            else:
                if abs(resid) < eps:
                    break
                ord_i = np.argsort(hist_th)
                tx = np.array(hist_th, dtype=np.float64)[ord_i]
                ty = np.array(hist_res, dtype=np.float64)[ord_i]
                if np.all(ty > 0.0):
                    theta_next = 2.0 * float(tx[-1])
                elif np.all(ty < 0.0):
                    theta_next = 0.5 * float(tx[0])
                else:
                    b1 = int(np.where(ord_i == it - 1)[0][0])
                    b1 = max(1, min(it - 2, b1))
                    try:
                        R_v = ty[b1] / ty[b1 + 1]
                        S_v = ty[b1] / ty[b1 - 1]
                        U_v = R_v / S_v
                        P_v = S_v * (U_v * (R_v - U_v) * (tx[b1 + 1] - tx[b1]) - (1.0 - R_v) * (tx[b1] - tx[b1 - 1]))
                        Q_v = (U_v - 1.0) * (R_v - 1.0) * (S_v - 1.0)
                        new_t = float(tx[b1] + P_v / Q_v) if abs(Q_v) > 1e-15 else float(0.5 * (tx[b1] + tx[b1 + 1]))
                    except ZeroDivisionError:
                        new_t = float(0.5 * (tx[b1] + tx[b1 + 1]))
                    if new_t > tx[b1 + 1]:
                        new_t = float(0.5 * (tx[b1] + tx[b1 + 1]))
                    if new_t < tx[b1 - 1]:
                        new_t = float(0.5 * (tx[b1 - 1] + tx[b1]))
                    theta_next = max(1e-8, new_t)
    elif eff_method == "aic":
        # Exact R `frailty.controlaic` (maximizing unpenalized ll_cox - df_frail)
        hist_th = []
        hist_aic: list[float] = []
        theta_next = 0.1
        for it in range(1, max_outer + 1):
            theta_cur = max(0.0, theta_next)
            fit_cur = _solve_frailty_inner(
                Xc, frail_idx, n_frail, strata_data, method, is_counting,
                frailty_dist, theta_cur, frailty_t_df, sparse, assign_act,
                beta_init=beta_warm, gamma_init=gamma_warm,
            )
            beta_warm, gamma_warm = fit_cur["beta"], fit_cur["gamma"]
            aic_val = fit_cur["ll_cox"] - fit_cur["df_frail"]
            hist_th.append(theta_cur)
            hist_aic.append(aic_val)
            if it == 1:
                theta_next = 1.0
            elif it == 2:
                theta_next = float(np.mean(hist_th))
            else:
                denom = hist_aic[-2] if abs(hist_aic[-2]) > 1e-12 else 1.0
                if abs(1.0 - hist_aic[-1] / denom) < eps:
                    break
                x_arr = np.array(hist_th, dtype=np.float64)
                y_arr = np.array(hist_aic, dtype=np.float64)
                if y_arr[-1] == float(np.max(y_arr)) and x_arr[-1] == float(np.max(x_arr)):
                    theta_next = 2.0 * float(np.max(x_arr))
                else:
                    theta_next = max(0.0, _frailty_brent(x_arr, y_arr, lower=0.0))
    else:
        # Fixed df (`frailty.controldf` root finder on df_frail(theta) = target_df)
        target_df = float(frailty_fixed_df)
        lo_t, hi_t = 0.0, max(1.0, 3.0 * target_df / max(1, n_frail))
        # Expand upper bracket until df(hi_t) >= target_df
        for _ in range(15):
            fit_cur = _solve_frailty_inner(
                Xc, frail_idx, n_frail, strata_data, method, is_counting,
                frailty_dist, hi_t, frailty_t_df, sparse, assign_act,
            )
            if fit_cur["df_frail"] >= target_df or hi_t > 1e5:
                break
            lo_t = hi_t
            hi_t *= 3.0
        theta_cur = hi_t
        for _ in range(25):
            mid = 0.5 * (lo_t + hi_t)
            fit_cur = _solve_frailty_inner(
                Xc, frail_idx, n_frail, strata_data, method, is_counting,
                frailty_dist, mid, frailty_t_df, sparse, assign_act,
                beta_init=beta_warm, gamma_init=gamma_warm,
            )
            beta_warm, gamma_warm = fit_cur["beta"], fit_cur["gamma"]
            theta_cur = mid
            if abs(fit_cur["df_frail"] - target_df) < 0.05:
                break
            if fit_cur["df_frail"] < target_df:
                lo_t = mid
            else:
                hi_t = mid

    assert fit_cur is not None
    beta = fit_cur["beta"]
    gamma = fit_cur["gamma"]
    ll_cox = fit_cur["ll_cox"]
    V_act = fit_cur["var"]
    fvar = fit_cur["fvar"]
    fvar_mat = fit_cur["fvar_mat"]
    df_fixed = fit_cur["df_fixed"]
    df_frail = fit_cur["df_frail"]
    df_total = float(sum(df_fixed) + df_frail)

    # Frailty Wald test matching R's printfun
    if sparse:
        frail_chisq = float(np.sum((gamma ** 2) / np.maximum(fvar, 1e-300))) if theta_cur > 0 else 0.0
    else:
        frail_chisq = float(gamma @ _solve_pd_safe(fvar_mat, gamma)) if theta_cur > 0 else 0.0
    frail_p = float(stats.chi2.sf(max(0.0, frail_chisq), max(df_frail, 0.5)))

    # Expand fixed effects to full p_full
    coef_full = np.full(p_full, np.nan, dtype=np.float64)
    if p > 0:
        coef_full[active_mask] = beta
    var_full = np.zeros((p_full, p_full), dtype=np.float64)
    if p > 0:
        act_idx = np.where(active_mask)[0]
        var_full[np.ix_(act_idx, act_idx)] = V_act

    eta_hat = gamma[frail_idx] + (Xc @ beta if p > 0 else 0.0)
    mart = _compute_martingale_residuals(eta_hat, strata_data, method, is_counting, n, event)
    conc, conc_se = _compute_concordance(
        t_start, t_end, event, eta_hat, weights, strata_idx, is_counting
    )

    lr_chi = max(0.0, 2.0 * (ll_cox - ll0))
    lr_p = float(stats.chi2.sf(lr_chi, max(df_total, 1e-9))) if df_total > 0 else 1.0

    # For dense frailty (nclass <= 5), prepare frailty HR labels matching R (`(frailty) gamma:<lvl>`)
    dist_short = {"gamma": "gamma", "gaussian": "gauss", "t": "t"}.get(frailty_dist, frailty_dist)
    frail_hr_rows: list[dict[str, Any]] = []
    if not sparse:
        for lv, g_est, g_v in zip(frail_levels, gamma, fvar):
            frail_hr_rows.append(
                {
                    "param": f"(frailty) {dist_short}:{lv}",
                    "coef": float(g_est),
                    "se": math.sqrt(max(0.0, float(g_v))),
                }
            )

    return {
        "coef": coef_full,
        "naive_var": var_full,
        "var": var_full,
        "used_robust": False,
        "loglik": (ll0, ll_cox),
        "score_test": (0.0, 0.0, 1.0),
        "wald_test": (0.0, 0.0, 1.0),
        "lr_test": (lr_chi, df_total, lr_p),
        "df_total": df_total,
        "df_terms": df_fixed,
        "df_frail": df_frail,
        "means": means_full,
        "linear_predictors": eta_hat,
        "residuals_martingale": mart,
        "concordance": (conc, conc_se),
        "n": n,
        "nevent": nevent,
        "has_frailty": True,
        "frailty_variance": theta_cur,
        "frailty_chisq": frail_chisq,
        "frailty_df": df_frail,
        "frailty_p": frail_p,
        "frailty_sparse": sparse,
        "frailty_hr_rows": frail_hr_rows,
        "active_mask": active_mask,
    }


# ---------------------------------------------------------------------------
# Residuals, Concordance (Exact Harrell C + IJ SE), Schoenfeld PH Test, Survfit
# ---------------------------------------------------------------------------


def _compute_martingale_residuals(
    eta: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
    n: int,
    event: np.ndarray,
) -> np.ndarray:
    """Exact R `coxph` Martingale residuals (Breslow & Efron tie-adjusted, right & counting)."""
    risk = np.exp(np.clip(eta, -500.0, 500.0))
    expected = np.zeros(n, dtype=np.float64)

    for st in strata_data:
        groups = st["groups"]
        if not groups:
            continue
        idx_ord = st["idx_ord"]
        ts_ord = st["ts_ord"]
        te_ord = st["te_ord"]
        ev_ord = st["ev_ord"]
        w_ord = st["w_ord"]
        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        n_s = len(idx_ord)

        ev_t = np.array([g["time"] for g in groups], dtype=np.float64)
        dh_surv = np.zeros(len(groups), dtype=np.float64)
        dh_dead = np.zeros(len(groups), dtype=np.float64)

        if not is_counting:
            S0_rev = np.cumsum(wr_s[::-1])[::-1]
        else:
            S0_rev = None

        for k, grp in enumerate(groups):
            d_loc = grp["d_local"]
            m_k = grp["m_k"]
            w_d = grp["w_d"]
            if not is_counting:
                assert S0_rev is not None
                S0 = float(S0_rev[grp["first_risk"]])
            else:
                S0 = float(np.sum(wr_s[grp["risk_local"]]))

            if method == "efron" and m_k > 1:
                D0 = float(np.sum(wr_s[d_loc]))
                w_step = w_d / m_k
                h_s = 0.0
                h_d = 0.0
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    h_s += w_step / A0
                    h_d += w_step * (1.0 - frac) / A0
                dh_surv[k] = h_s
                dh_dead[k] = h_d
            else:
                val = w_d / max(S0, 1e-300)
                dh_surv[k] = val
                dh_dead[k] = val

        cum_h = np.concatenate([[0.0], np.cumsum(dh_surv)])
        pos_end = np.searchsorted(ev_t, te_ord, side="right")
        if not is_counting:
            h_i = cum_h[pos_end]
        else:
            pos_start = np.searchsorted(ev_t, ts_ord, side="right")
            h_i = cum_h[pos_end] - cum_h[pos_start]

        # Efron tie adjustment for observations failing at tied event times
        if method == "efron":
            for k, grp in enumerate(groups):
                if grp["m_k"] > 1:
                    diff = dh_dead[k] - dh_surv[k]
                    h_i[grp["d_local"]] += diff

        expected[idx_ord] = r_s * h_i

    return event.astype(np.float64) - expected


def _compute_deviance_residuals(martingale: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Exact R `residuals.coxph(type = 'deviance')`."""
    ev = event.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(ev > 0.0, ev * np.log(np.maximum(ev - martingale, 1e-300)), 0.0)
        inside = np.maximum(-2.0 * (martingale + term), 0.0)
    return np.sign(martingale) * np.sqrt(inside)


def _compute_score_residuals(
    Xc: np.ndarray,
    eta: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
    n: int,
) -> np.ndarray:
    """Exact R `residuals.coxph(type = 'score')` (Therneau-Grambsch-Fleming 1990)."""
    p = Xc.shape[1]
    L = np.zeros((n, p), dtype=np.float64)
    if p == 0:
        return L

    risk = np.exp(np.clip(eta, -500.0, 500.0))

    for st in strata_data:
        groups = st["groups"]
        if not groups:
            continue
        idx_ord = st["idx_ord"]
        ts_ord = st["ts_ord"]
        te_ord = st["te_ord"]
        w_ord = st["w_ord"]
        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]
        n_s = len(idx_ord)
        L_s = np.zeros((n_s, p), dtype=np.float64)

        ev_t = np.array([g["time"] for g in groups], dtype=np.float64)
        n_g = len(groups)
        dh_surv = np.zeros(n_g, dtype=np.float64)
        dh_xbar_surv = np.zeros((n_g, p), dtype=np.float64)

        if not is_counting:
            S0_rev = np.cumsum(wr_s[::-1])[::-1]
            S1_rev = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1]
        else:
            S0_rev = S1_rev = None

        for k, grp in enumerate(groups):
            d_loc = grp["d_local"]
            m_k = grp["m_k"]
            w_d = grp["w_d"]

            if not is_counting:
                assert S0_rev is not None and S1_rev is not None
                S0 = float(S0_rev[grp["first_risk"]])
                S1 = S1_rev[grp["first_risk"]]
            else:
                rl = grp["risk_local"]
                S0 = float(np.sum(wr_s[rl]))
                S1 = wr_s[rl] @ x_s[rl]

            if method == "efron" and m_k > 1:
                wr_d = wr_s[d_loc]
                D0 = float(np.sum(wr_d))
                D1 = wr_d @ x_s[d_loc]
                w_step = w_d / m_k
                xbar_avg = np.zeros(p, dtype=np.float64)
                h_s = 0.0
                hx_s = np.zeros(p, dtype=np.float64)
                h_d = 0.0
                hx_d = np.zeros(p, dtype=np.float64)
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    xb = (S1 - frac * D1) / A0
                    xbar_avg += xb / m_k
                    h_s += w_step / A0
                    hx_s += (w_step / A0) * xb
                    h_d += w_step * (1.0 - frac) / A0
                    hx_d += (w_step * (1.0 - frac) / A0) * xb
                dh_surv[k] = h_s
                dh_xbar_surv[k] = hx_s
                # Direct event term + Efron tie adjustment to compensator on dying obs
                L_s[d_loc] += x_s[d_loc] - xbar_avg[None, :]
                L_s[d_loc] -= r_s[d_loc, None] * (
                    (h_d - h_s) * x_s[d_loc] - (hx_d - hx_s)[None, :]
                )
            else:
                A0 = max(S0, 1e-300)
                xb = S1 / A0
                h_s = w_d / A0
                dh_surv[k] = h_s
                dh_xbar_surv[k] = h_s * xb
                L_s[d_loc] += x_s[d_loc] - xb[None, :]

        # Compensator: -r_i * sum_{t_k in (t_start, t_end]} dh_k * (x_i - xbar_k)
        cum_h = np.concatenate([[0.0], np.cumsum(dh_surv)])
        cum_hx = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(dh_xbar_surv, axis=0)])
        pos_end = np.searchsorted(ev_t, te_ord, side="right")
        if not is_counting:
            H_i = cum_h[pos_end]
            HX_i = cum_hx[pos_end]
        else:
            pos_start = np.searchsorted(ev_t, ts_ord, side="right")
            H_i = cum_h[pos_end] - cum_h[pos_start]
            HX_i = cum_hx[pos_end] - cum_hx[pos_start]

        L_s -= r_s[:, None] * (H_i[:, None] * x_s - HX_i)
        L[idx_ord] = L_s

    return L


def _compute_schoenfeld_residuals(
    Xc: np.ndarray,
    eta: np.ndarray,
    strata_data: Sequence[dict[str, Any]],
    method: str,
    is_counting: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact R `residuals.coxph(type = 'schoenfeld')` in stratum/event-time order.

    Returns `(resid_mat, event_times, orig_indices)`.
    """
    p = Xc.shape[1]
    risk = np.exp(np.clip(eta, -500.0, 500.0))
    rows: list[np.ndarray] = []
    times: list[float] = []
    orig_idx: list[int] = []

    for st in strata_data:
        groups = st["groups"]
        if not groups:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]

        if not is_counting:
            S0_rev = np.cumsum(wr_s[::-1])[::-1]
            S1_rev = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1]
        else:
            S0_rev = S1_rev = None

        for grp in groups:
            d_loc = grp["d_local"]
            m_k = grp["m_k"]
            if not is_counting:
                assert S0_rev is not None and S1_rev is not None
                S0 = float(S0_rev[grp["first_risk"]])
                S1 = S1_rev[grp["first_risk"]]
            else:
                rl = grp["risk_local"]
                S0 = float(np.sum(wr_s[rl]))
                S1 = wr_s[rl] @ x_s[rl]

            if method == "efron" and m_k > 1:
                wr_d = wr_s[d_loc]
                D0 = float(np.sum(wr_d))
                D1 = wr_d @ x_s[d_loc]
                xb = np.zeros(p, dtype=np.float64)
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    xb += ((S1 - frac * D1) / A0) / m_k
            else:
                xb = S1 / max(S0, 1e-300)

            for loc in d_loc:
                rows.append(x_s[loc] - xb)
                times.append(grp["time"])
                orig_idx.append(int(idx_ord[loc]))

    if not rows:
        return np.zeros((0, p), dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.int64)
    return np.vstack(rows), np.array(times, dtype=np.float64), np.array(orig_idx, dtype=np.int64)


def _compute_concordance(
    t_start: np.ndarray,
    t_end: np.ndarray,
    event: np.ndarray,
    eta: np.ndarray,
    weights: np.ndarray,
    strata_idx: np.ndarray,
    is_counting: bool,
    cluster_ids: Sequence[str] | None = None,
) -> tuple[float, float]:
    """Exact Harrell's C-index & Infinitesimal Jackknife SE matching R `survival::concordancefit`."""
    n = len(t_end)
    if n < 2 or not np.any(event.astype(bool)):
        return 0.5, 0.0
    if float(np.ptp(eta)) < 1e-14:
        return 0.5, 0.0

    # Influence per obs: [conc, disc, tied_x] (divided by w_k)
    inf = np.zeros((n, 3), dtype=np.float64)
    tot_c = 0.0
    tot_d = 0.0
    tot_tx = 0.0
    ev_bool = event.astype(bool)

    for s in np.unique(strata_idx):
        s_idx = np.where(strata_idx == s)[0]
        if len(s_idx) < 2:
            continue
        ts_s = t_start[s_idx]
        te_s = t_end[s_idx]
        ev_s = ev_bool[s_idx]
        eta_s = eta[s_idx]
        w_s = weights[s_idx]

        ev_local = np.where(ev_s)[0]
        if len(ev_local) == 0:
            continue

        # Compress risk scores to ranks 1..M for O(n log n) Fenwick tree if large, else exact vectorized
        if len(s_idx) <= 4000:
            for i in ev_local:
                ti = te_s[i]
                ei = eta_s[i]
                wi = w_s[i]
                # Comparable j: survives strictly past ti (te_j > ti) OR censored at ti (te_j == ti & !ev_j)
                if not is_counting:
                    comp = (te_s > ti) | ((te_s == ti) & (~ev_s))
                else:
                    comp = (ts_s < ti) & ((te_s > ti) | ((te_s == ti) & (~ev_s)))
                if not np.any(comp):
                    continue
                j_idx = np.where(comp)[0]
                ej = eta_s[j_idx]
                wj = w_s[j_idx]
                c_mask = ei > ej
                d_mask = ei < ej
                t_mask = ei == ej

                wc = float(np.sum(wj[c_mask]))
                wd = float(np.sum(wj[d_mask]))
                wt = float(np.sum(wj[t_mask]))

                tot_c += wi * wc
                tot_d += wi * wd
                tot_tx += wi * wt

                gi = s_idx[i]
                inf[gi, 0] += wc
                inf[gi, 1] += wd
                inf[gi, 2] += wt

                gj = s_idx[j_idx]
                if np.any(c_mask):
                    inf[gj[c_mask], 0] += wi
                if np.any(d_mask):
                    inf[gj[d_mask], 1] += wi
                if np.any(t_mask):
                    inf[gj[t_mask], 2] += wi
        else:
            # Fast O(n log n) Fenwick-tree concordance for large datasets
            uniq_eta, ranks = np.unique(eta_s, return_inverse=True)
            m = len(uniq_eta)
            ranks1 = ranks + 1  # 1..m

            class _BIT:
                def __init__(self, sz: int) -> None:
                    self.sz = sz
                    self.tree = np.zeros(sz + 2, dtype=np.float64)

                def add(self, idx: int, val: float) -> None:
                    while idx <= self.sz:
                        self.tree[idx] += val
                        idx += idx & -idx

                def prefix(self, idx: int) -> float:
                    s_v = 0.0
                    while idx > 0:
                        s_v += self.tree[idx]
                        idx -= idx & -idx
                    return s_v

            # Right-censored exact sweep from largest time down to smallest time
            order = np.lexsort((ev_s.astype(np.int8), -te_s))
            bit_w = _BIT(m)
            # Also track dual BIT for comparator influence via second forward pass
            total_w_in = 0.0
            i_ptr = 0
            while i_ptr < len(order):
                t_val = te_s[order[i_ptr]]
                j_ptr = i_ptr
                while j_ptr < len(order) and te_s[order[j_ptr]] == t_val:
                    j_ptr += 1
                block = order[i_ptr:j_ptr]
                # First add censored at t_val (comparable to events at t_val!)
                cens_b = block[~ev_s[block]]
                ev_b = block[ev_s[block]]
                for loc in cens_b:
                    bit_w.add(int(ranks1[loc]), float(w_s[loc]))
                    total_w_in += float(w_s[loc])
                for loc in ev_b:
                    r = int(ranks1[loc])
                    wi = float(w_s[loc])
                    lt = bit_w.prefix(r - 1)
                    le = bit_w.prefix(r)
                    eq = le - lt
                    gt = total_w_in - le
                    tot_c += wi * lt
                    tot_d += wi * gt
                    tot_tx += wi * eq
                    gi = s_idx[loc]
                    inf[gi, 0] += lt
                    inf[gi, 1] += gt
                    inf[gi, 2] += eq
                for loc in ev_b:
                    bit_w.add(int(ranks1[loc]), float(w_s[loc]))
                    total_w_in += float(w_s[loc])
                i_ptr = j_ptr

            # Forward sweep from smallest time up to accumulate comparator influence
            bit_ev = _BIT(m)
            tot_ev_w = 0.0
            order_f = np.lexsort((-ev_s.astype(np.int8), te_s))
            i_ptr = 0
            while i_ptr < len(order_f):
                t_val = te_s[order_f[i_ptr]]
                j_ptr = i_ptr
                while j_ptr < len(order_f) and te_s[order_f[j_ptr]] == t_val:
                    j_ptr += 1
                block = order_f[i_ptr:j_ptr]
                ev_b = block[ev_s[block]]
                cens_b = block[~ev_s[block]]
                # Events strictly before t_val are comparable to events at t_val
                for loc in ev_b:
                    r = int(ranks1[loc])
                    lt = bit_ev.prefix(r - 1)
                    le = bit_ev.prefix(r)
                    eq = le - lt
                    gt = tot_ev_w - le
                    gj = s_idx[loc]
                    inf[gj, 0] += gt  # event had higher risk than j
                    inf[gj, 1] += lt
                    inf[gj, 2] += eq
                # Add events at t_val before querying censored at t_val
                for loc in ev_b:
                    bit_ev.add(int(ranks1[loc]), float(w_s[loc]))
                    tot_ev_w += float(w_s[loc])
                for loc in cens_b:
                    r = int(ranks1[loc])
                    lt = bit_ev.prefix(r - 1)
                    le = bit_ev.prefix(r)
                    eq = le - lt
                    gt = tot_ev_w - le
                    gj = s_idx[loc]
                    inf[gj, 0] += gt
                    inf[gj, 1] += lt
                    inf[gj, 2] += eq
                i_ptr = j_ptr

    npair = tot_c + tot_d + tot_tx
    if npair <= 0.0:
        return 0.5, 0.0
    somer = (tot_c - tot_d) / npair
    conc = 0.5 * (somer + 1.0)

    dfbeta = ((inf[:, 0] - inf[:, 1]) - np.sum(inf, axis=1) * somer) * weights / (2.0 * npair)
    if cluster_ids is not None and len(cluster_ids) == n:
        uniq_cl: dict[str, int] = {}
        cl_i = np.empty(n, dtype=np.int64)
        for idx_r, cid in enumerate(cluster_ids):
            if cid not in uniq_cl:
                uniq_cl[cid] = len(uniq_cl)
            cl_i[idx_r] = uniq_cl[cid]
        cl_dfb = np.zeros(len(uniq_cl), dtype=np.float64)
        np.add.at(cl_dfb, cl_i, dfbeta)
        cvar = float(np.sum(cl_dfb ** 2))
    else:
        cvar = float(np.sum(dfbeta ** 2))
    return float(conc), math.sqrt(max(0.0, cvar))


def _natural_cubic_spline_basis(x: np.ndarray, df: int = 4) -> np.ndarray:
    """R `splines::ns(x, df = df, intercept = TRUE)` natural cubic spline basis."""
    x_arr = np.asarray(x, dtype=np.float64)
    lo, hi = float(np.min(x_arr)), float(np.max(x_arr))
    if hi <= lo:
        return np.ones((len(x_arr), 1), dtype=np.float64)
    n_int = max(0, df - 2)
    if n_int == 0:
        return np.column_stack([np.ones_like(x_arr), (x_arr - lo) / (hi - lo)])
    probs = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
    knots = np.quantile(x_arr, probs)
    all_knots = np.concatenate([[lo], knots, [hi]])
    k_last = all_knots[-1]
    k_prev = all_knots[-2]
    denom_end = max(k_last - k_prev, 1e-12)

    def _d_func(u: np.ndarray, kj: float) -> np.ndarray:
        t1 = np.maximum(u - kj, 0.0) ** 3
        t2 = np.maximum(u - k_last, 0.0) ** 3
        return (t1 - t2) / max(k_last - kj, 1e-12)

    d_last = _d_func(x_arr, k_prev)
    cols = [np.ones_like(x_arr), x_arr]
    for kj in all_knots[:-2]:
        cols.append(_d_func(x_arr, float(kj)) - d_last)
    return np.column_stack(cols)


def _compute_cox_zph(
    X_full: np.ndarray,
    fit: dict[str, Any],
    strata_data: Sequence[dict[str, Any]],
    t_start: np.ndarray,
    t_end: np.ndarray,
    event: np.ndarray,
    method: str,
    is_counting: bool,
    transform: str,
    test_terms: bool,
    col_names: Sequence[str],
    term_names: Sequence[str],
    assign_full: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Exact Therneau (survival >= 3.0) `cox.zph` score test & scaled Schoenfeld residuals."""
    active_mask = fit["active_mask"]
    n, p_full = X_full.shape
    if p_full == 0 or not np.any(active_mask):
        raise ValueError("No predictors available for proportional hazards testing.")

    act_idx = np.where(active_mask)[0]
    X = X_full[:, act_idx]
    p = X.shape[1]
    fcoef = fit["coef"][act_idx]
    eta = fit["linear_predictors"] - float(np.mean(fit["linear_predictors"]))
    ev_bool = event.astype(bool)

    # Map term assignments to active columns
    old_to_new = {int(old): new for new, old in enumerate(act_idx)}
    if not test_terms:
        asgn = [[i] for i in range(p)]
        t_labels = [col_names[int(i)] for i in act_idx]
    else:
        asgn = []
        t_labels = []
        for tname, cols in zip(term_names, assign_full):
            mapped = [old_to_new[c] for c in cols if c in old_to_new]
            if mapped:
                asgn.append(mapped)
                t_labels.append(tname)

    # Compute transformed time `ttimes` matching R `cox.zph`
    if transform == "identity":
        ttimes = t_end.copy()
    elif transform == "rank":
        ttimes = stats.rankdata(t_end, method="average")
    elif transform == "log":
        if np.any(t_end <= 0.0):
            raise ValueError("Log time transformation requires strictly positive times.")
        ttimes = np.log(t_end)
    else:  # default "km"
        km_all = kaplan_meier_fit(
            t_end,
            event,
            weights=None,
            entry=t_start if is_counting else None,
            ci_level=0.95,
        )
        km_t = km_all["time"]
        km_s = np.concatenate([[1.0], km_all["surv"]])
        # R: findInterval(times, temp$time, left.open = TRUE)
        indx = np.searchsorted(km_t, t_end, side="left")
        ttimes = 1.0 - km_s[indx]

    gtime = ttimes - float(np.mean(ttimes[ev_bool]))
    risk = np.exp(np.clip(eta, -500.0, 500.0))

    # Build 2p x 2p score vector u and Fisher information imatr + per-event Schoenfeld residuals
    u_theta = np.zeros(p, dtype=np.float64)
    imat_bb = np.zeros((p, p), dtype=np.float64)
    imat_bt = np.zeros((p, p), dtype=np.float64)
    imat_tt = np.zeros((p, p), dtype=np.float64)

    schoen_rows: list[np.ndarray] = []
    ev_x_vals: list[float] = []
    ev_times_out: list[float] = []
    used_rows: list[np.ndarray] = []
    ev_group_counts: list[int] = []

    use_efron = method == "efron"

    for st in strata_data:
        groups = st["groups"]
        if not groups:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        x_s = X[idx_ord]
        g_s = gtime[idx_ord]
        tt_s = ttimes[idx_ord]

        if not is_counting:
            S0_rev = np.cumsum(wr_s[::-1])[::-1]
            S1_rev = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1]
            S2_rev = np.cumsum((wr_s[:, None, None] * (x_s[:, :, None] * x_s[:, None, :]))[::-1], axis=0)[::-1]
        else:
            S0_rev = S1_rev = S2_rev = None

        s_used = np.zeros(p, dtype=np.float64)
        s_n_ev = 0

        for grp in groups:
            d_loc = grp["d_local"]
            m_k = grp["m_k"]
            w_d = grp["w_d"]
            gk = float(g_s[d_loc[0]])
            ttk = float(tt_s[d_loc[0]])

            if not is_counting:
                assert S0_rev is not None and S1_rev is not None and S2_rev is not None
                fr = grp["first_risk"]
                S0 = float(S0_rev[fr])
                S1 = S1_rev[fr]
                S2 = S2_rev[fr]
            else:
                rl = grp["risk_local"]
                wr_r = wr_s[rl]
                x_r = x_s[rl]
                S0 = float(np.sum(wr_r))
                S1 = wr_r @ x_r
                S2 = (x_r * wr_r[:, None]).T @ x_r

            if use_efron and m_k > 1:
                wr_d = wr_s[d_loc]
                x_d = x_s[d_loc]
                D0 = float(np.sum(wr_d))
                D1 = wr_d @ x_d
                D2 = (x_d * wr_d[:, None]).T @ x_d
                xb_avg = np.zeros(p, dtype=np.float64)
                V_avg = np.zeros((p, p), dtype=np.float64)
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    A1 = S1 - frac * D1
                    A2 = S2 - frac * D2
                    xb = A1 / A0
                    xb_avg += xb / m_k
                    V_avg += (A2 / A0 - np.outer(xb, xb)) / m_k
            else:
                A0 = max(S0, 1e-300)
                xb_avg = S1 / A0
                V_avg = S2 / A0 - np.outer(xb_avg, xb_avg)

            for loc in d_loc:
                sr = x_s[loc] - xb_avg
                schoen_rows.append(sr)
                ev_x_vals.append(ttk)
                ev_times_out.append(grp["time"])
                u_theta += w_ord[loc] * gk * sr
                s_n_ev += 1

            imat_bb += w_d * V_avg
            imat_bt += w_d * gk * V_avg
            imat_tt += w_d * (gk ** 2) * V_avg
            s_used += np.where(np.diag(V_avg) > 1e-14, w_d, 0.0)

        used_rows.append(s_used)
        ev_group_counts.append(s_n_ev)

    imatr = np.block([[imat_bb, imat_bt], [imat_bt.T, imat_tt]])
    u0 = np.zeros(p, dtype=np.float64)

    table_rows: list[dict[str, Any]] = []
    df_terms_fit = fit.get("df_terms")

    for ii, (tname, jj) in enumerate(zip(t_labels, asgn)):
        kk = list(range(p)) + [p + j for j in jj]
        sub_i = imatr[np.ix_(kk, kk)]
        sub_u = np.concatenate([u0, u_theta[jj]])
        chi_val = max(0.0, float(sub_u @ _solve_pd_safe(sub_i, sub_u)))
        if df_terms_fit is not None and ii < len(df_terms_fit):
            df_val: float | int = float(df_terms_fit[ii])
        else:
            df_val = len(jj)
        p_val = float(stats.chi2.sf(chi_val, max(float(df_val), 1e-9)))
        table_rows.append({"param": tname, "chisq": chi_val, "df": df_val, "p": p_val})

    # Global test
    u_glob = np.concatenate([u0, u_theta])
    chi_glob = max(0.0, float(u_glob @ _solve_pd_safe(imatr, u_glob)))
    df_glob: float | int = float(fit["df_total"]) if fit.get("has_frailty") else p
    p_glob = float(stats.chi2.sf(chi_glob, max(float(df_glob), 1e-9)))
    table_rows.append({"param": "Global", "chisq": chi_glob, "df": df_glob, "p": p_glob})

    # Compute scaled Schoenfeld trajectories y for `plot.cox.zph` (lines 434-477 of R cox.zph)
    used_mat = np.vstack(used_rows) if used_rows else np.ones((1, p), dtype=np.float64)
    wtmat = np.zeros((p, p), dtype=np.float64)
    for row_u in used_mat:
        wtmat += np.minimum.outer(row_u, row_u)
    vmean = imat_bb / np.where(wtmat == 0.0, 1.0, wtmat)

    sresid = np.vstack(schoen_rows) if schoen_rows else np.zeros((0, p), dtype=np.float64)
    n_term = len(asgn)
    if test_terms and any(len(jj) > 1 for jj in asgn):
        T_mat = np.zeros((p, n_term), dtype=np.float64)
        for ii, jj in enumerate(asgn):
            if len(jj) == 1:
                T_mat[jj[0], ii] = 1.0
            else:
                T_mat[jj, ii] = fcoef[jj]
        sresid = sresid @ T_mat
        vmean = T_mat.T @ vmean @ T_mat
        used_mat = used_mat[:, [jj[0] for jj in asgn]]

    # Scale per stratum active columns
    scaled = np.full_like(sresid, np.nan)
    cursor = 0
    for s_i, cnt in enumerate(ev_group_counts):
        if cnt == 0:
            continue
        k_act = np.where(used_mat[s_i] > 0.0)[0]
        if len(k_act) > 0:
            sub_v = vmean[np.ix_(k_act, k_act)]
            sub_sr = sresid[cursor : cursor + cnt, k_act]
            scaled[cursor : cursor + cnt, k_act] = _solve_pd_safe(sub_v, sub_sr.T).T
        cursor += cnt

    for ii, jj in enumerate(asgn):
        offset = float(fcoef[jj[0]]) if len(jj) == 1 else 1.0
        scaled[:, ii] += offset

    zph_var = _invert_pd_safe(vmean)

    # Fit smooth natural spline curve & +-2 SE band for each term/column
    plot_items: list[dict[str, Any]] = []
    xx = np.array(ev_x_vals, dtype=np.float64)
    tt_ev = np.array(ev_times_out, dtype=np.float64)

    for ii, tname in enumerate(t_labels):
        yy = scaled[:, ii]
        keep = np.isfinite(yy) & np.isfinite(xx)
        xk = xx[keep]
        yk = yy[keep]
        tk = tt_ev[keep]
        item: dict[str, Any] = {"name": tname, "x": xk, "time": tk, "y": yk, "transform": transform}
        if len(xk) >= 5 and float(np.ptp(xk)) > 1e-12:
            nsmo = 40
            pred_x = np.linspace(float(np.min(xk)), float(np.max(xk)), nsmo)
            df_sp = min(4, max(2, len(np.unique(xk)) - 1))
            full_basis = _natural_cubic_spline_basis(np.concatenate([pred_x, xk]), df=df_sp)
            pmat = full_basis[:nsmo]
            xmat = full_basis[nsmo:]
            try:
                coef_sp, _, rank_sp, _ = np.linalg.lstsq(xmat, yk, rcond=None)
                yhat = pmat @ coef_sp
                xtx_inv = _invert_pd_safe(xmat.T @ xmat)
                seval = np.maximum(np.sum((pmat @ xtx_inv) * pmat, axis=1), 0.0)
                band = 2.0 * np.sqrt(max(float(zph_var[ii, ii]), 0.0) * seval)
                item["pred_x"] = pred_x
                item["yhat"] = yhat
                item["ylow"] = yhat - band
                item["yup"] = yhat + band
            except Exception:
                pass
        plot_items.append(item)

    return {"table_rows": table_rows, "plot_items": plot_items, "transform": transform}


def _compute_cox_survfit(
    Xc: np.ndarray,
    fit: dict[str, Any],
    strata_data: Sequence[dict[str, Any]],
    strata_labels: Sequence[str],
    method: str,
    is_counting: bool,
) -> list[dict[str, Any]]:
    """Exact `survival::survfit(coxph_fit)` adjusted baseline survival curve(s) at mean covariates."""
    eta = fit["linear_predictors"]
    risk = np.exp(np.clip(eta, -500.0, 500.0))
    active_mask = fit["active_mask"]
    X_act = Xc[:, active_mask] if Xc.shape[1] > 0 and np.any(active_mask) else np.zeros((len(eta), 0))
    V_act = fit["var"][np.ix_(np.where(active_mask)[0], np.where(active_mask)[0])] if X_act.shape[1] > 0 else np.zeros((0, 0))
    p = X_act.shape[1]
    z = float(stats.norm.ppf(0.975))

    curves: list[dict[str, Any]] = []
    has_strata = len(strata_labels) > 0

    for st in strata_data:
        idx_ord = st["idx_ord"]
        ts_ord = st["ts_ord"]
        te_ord = st["te_ord"]
        ev_ord = st["ev_ord"]
        w_ord = st["w_ord"]
        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        x_s = X_act[idx_ord]

        uniq_t = np.unique(te_ord)
        uniq_t.sort()
        n_t = len(uniq_t)
        n_risk = np.zeros(n_t, dtype=np.float64)
        n_event = np.zeros(n_t, dtype=np.float64)
        n_censor = np.zeros(n_t, dtype=np.float64)
        haz = np.zeros(n_t, dtype=np.float64)
        var_haz_base = np.zeros(n_t, dtype=np.float64)
        xbar_haz = np.zeros((n_t, p), dtype=np.float64)

        for i_t, tk in enumerate(uniq_t):
            if not is_counting:
                at_risk = te_ord >= tk
            else:
                at_risk = (ts_ord < tk) & (te_ord >= tk)
            n_risk[i_t] = float(np.sum(w_ord[at_risk]))
            at_tk = te_ord == tk
            d_mask = at_tk & ev_ord
            c_mask = at_tk & (~ev_ord)
            w_d = float(np.sum(w_ord[d_mask]))
            n_event[i_t] = w_d
            n_censor[i_t] = float(np.sum(w_ord[c_mask]))
            if w_d <= 0.0:
                continue

            S0 = float(np.sum(wr_s[at_risk]))
            S1 = (wr_s[at_risk] @ x_s[at_risk]) if p > 0 else np.zeros(0)
            m_k = int(np.sum(d_mask))
            if method == "efron" and m_k > 1:
                wr_d = wr_s[d_mask]
                D0 = float(np.sum(wr_d))
                D1 = (wr_d @ x_s[d_mask]) if p > 0 else np.zeros(0)
                w_step = w_d / m_k
                h_k = 0.0
                v_k = 0.0
                xh_k = np.zeros(p, dtype=np.float64)
                for j in range(m_k):
                    frac = j / m_k
                    A0 = max(S0 - frac * D0, 1e-300)
                    h_k += w_step / A0
                    v_k += w_step / (A0 * A0)
                    if p > 0:
                        xh_k += (w_step / A0) * ((S1 - frac * D1) / A0)
                haz[i_t] = h_k
                var_haz_base[i_t] = v_k
                xbar_haz[i_t] = xh_k
            else:
                A0 = max(S0, 1e-300)
                haz[i_t] = w_d / A0
                var_haz_base[i_t] = w_d / (A0 * A0)
                if p > 0:
                    xbar_haz[i_t] = (w_d / A0) * (S1 / A0)

        cumhaz = np.cumsum(haz)
        surv = np.exp(-cumhaz)
        var_base = np.cumsum(var_haz_base)
        if p > 0:
            cum_xbar = np.cumsum(xbar_haz, axis=0)
            var_beta = np.sum((cum_xbar @ V_act) * cum_xbar, axis=1)
        else:
            var_beta = np.zeros(n_t, dtype=np.float64)
        se_cumhaz = np.sqrt(np.maximum(var_base + var_beta, 0.0))
        lower = np.where(surv > 0.0, np.exp(np.clip(-cumhaz - z * se_cumhaz, -500.0, 0.0)), np.nan)
        upper = np.where(surv > 0.0, np.exp(np.clip(-cumhaz + z * se_cumhaz, -500.0, 0.0)), np.nan)

        s_id = st["stratum"]
        lbl = strata_labels[s_id] if has_strata and s_id < len(strata_labels) else None
        curves.append(
            {
                "label": lbl,
                "time": uniq_t,
                "surv": surv,
                "lower": lower,
                "upper": upper,
                "cumhaz": cumhaz,
                "n_risk": n_risk,
                "n_event": n_event,
                "n_censor": n_censor,
                "n_total": int(round(float(np.sum(w_ord)))),
            }
        )
    return curves


# ---------------------------------------------------------------------------
# Cached Analysis Steps (`@jasp.step(cache="auto")`)
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _fit_cox_models_step(
    view: jasp.DatasetView,
    censoring_type: str,
    time_col: str,
    start_col: str,
    end_col: str,
    event_col: str,
    event_indicator: str,
    covariates: tuple[str, ...],
    factors: tuple[str, ...],
    strata_cols: tuple[str, ...],
    weights_col: str,
    cluster_col: str,
    frailty_col: str,
    frailty_dist: str,
    frailty_method: str,
    frailty_t_df: float,
    frailty_fixed_mode: str,
    frailty_fixed_theta: float,
    frailty_fixed_df: float,
    model_terms: tuple[tuple[tuple[str, ...], bool], ...],
    method: str,
    display_items: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """Validate dataset, build design matrices, and fit both H0 and H1 Cox PH models."""
    display_map = dict(display_items)
    df_raw = view.to_polars(include_row_id=True)
    raw_row_ids = [int(r) for r in df_raw["__row_id"].to_list()]
    n_orig = len(raw_row_ids)
    is_counting = censoring_type == "counting"

    # Build complete-cases mask across all active variables
    req_cols = [
        c
        for c in (
            ([start_col, end_col] if is_counting else [time_col])
            + [event_col]
            + list(covariates)
            + list(factors)
            + list(strata_cols)
            + ([weights_col] if weights_col else [])
            + ([cluster_col] if cluster_col else [])
            + ([frailty_col] if frailty_col else [])
        )
        if c
    ]
    req_cols = list(dict.fromkeys(req_cols))

    keep_mask = np.ones(n_orig, dtype=bool)
    for col in req_cols:
        s = df_raw[col]
        null_m = s.is_null().to_numpy().astype(bool)
        keep_mask &= ~null_m
        if s.dtype in (pl.Float64, pl.Float32):
            nan_m = s.is_nan().fill_null(False).to_numpy().astype(bool)
            keep_mask &= ~nan_m

    # Also check string-encoded numbers / missing in numeric columns
    time_cols = [start_col, end_col] if is_counting else [time_col]
    time_unit = resolve_time_unit_for_columns(view, df_raw, *time_cols)
    time_col_set = set(c for c in time_cols if c)
    num_cols = time_cols + list(covariates) + (
        [weights_col] if weights_col else []
    )
    for col in dict.fromkeys(num_cols):
        if col:
            arr = col_to_float_array(df_raw[col], duration_unit=time_unit if col in time_col_set else None)
            keep_mask &= ~np.isnan(arr)

    ind_resolved = resolve_event_indicator(df_raw[event_col], event_indicator)
    ev_raw = recode_event_indicator(df_raw[event_col], ind_resolved)
    keep_mask &= ~np.isnan(ev_raw)

    kept_indices = np.where(keep_mask)[0].tolist()
    n_missing = n_orig - len(kept_indices)
    if len(kept_indices) == 0:
        raise ValueError("No observations remain after excluding missing values.")

    df = df_raw[kept_indices]
    kept_row_ids = [raw_row_ids[i] for i in kept_indices]
    n = len(kept_indices)

    if is_counting:
        t_start = col_to_float_array(df[start_col], duration_unit=time_unit)
        t_end = col_to_float_array(df[end_col], duration_unit=time_unit)
        if not (bool(np.all(np.isfinite(t_start))) and bool(np.all(np.isfinite(t_end)))):
            raise ValueError("Interval start and end times must be finite.")
        if bool(np.any(t_start < 0.0)) or bool(np.any(t_end < 0.0)):
            raise ValueError("Interval start and end times must be non-negative.")
        if bool(np.any(t_start >= t_end)):
            raise ValueError("The end time must be larger than the start time.")
    else:
        t_end = col_to_float_array(df[time_col], duration_unit=time_unit)
        t_start = np.full(n, -np.inf, dtype=np.float64)
        if not bool(np.all(np.isfinite(t_end))) or bool(np.any(t_end < 0.0)):
            raise ValueError("Time to event must contain only finite non-negative values.")

    event = ev_raw[kept_indices]

    if weights_col:
        weights = col_to_float_array(df[weights_col])
        if not bool(np.all(np.isfinite(weights))):
            raise ValueError("The weights variable must not contain infinite or missing values.")
        if not is_whole_number(weights):
            raise ValueError("The weights variable must be an integer.")
        if bool(np.any(weights < 1.0)):
            raise ValueError("The weights variable must be positive.")
    else:
        weights = np.ones(n, dtype=np.float64)

    for cov in covariates:
        c_arr = col_to_float_array(df[cov])
        if not bool(np.all(np.isfinite(c_arr))):
            raise ValueError(f"Covariate '{display_map.get(cov, cov)}' contains infinite values.")
        if n >= 2 and float(np.std(c_arr)) == 0.0:
            raise ValueError(f"Covariate '{display_map.get(cov, cov)}' has zero variance.")

    strata_display = [display_map.get(c, c) for c in strata_cols]
    strata_idx, strata_labels = _build_strata_groups(df, strata_cols, strata_display)
    strata_data = _precompute_strata_data(t_start, t_end, event, weights, strata_idx, is_counting)

    cluster_ids: list[str] | None = None
    if cluster_col and not frailty_col:
        cluster_ids = ["" if v is None else str(v) for v in col_to_str_list(df[cluster_col])]

    has_frailty = bool(frailty_col)
    if has_frailty:
        f_lvls_all = jasp.factor_levels(df[frailty_col])
        f_raw = ["" if v is None else str(v) for v in col_to_str_list(df[frailty_col])]
        present = set(f_raw)
        frail_levels = [lv for lv in f_lvls_all if lv in present]
        for v in f_raw:
            if v not in frail_levels:
                frail_levels.append(v)
        f_map = {lv: i for i, lv in enumerate(frail_levels)}
        frail_idx = np.array([f_map[v] for v in f_raw], dtype=np.int64)
        if len(frail_levels) < 2:
            raise ValueError("Frailty variable must have at least 2 levels.")
    else:
        frail_levels = []
        frail_idx = np.zeros(n, dtype=np.int64)

    # Reconstruct term dicts for H1 and H0
    terms_h1 = [{"components": list(comps), "isNuisance": nuis} for comps, nuis in model_terms]
    terms_h0 = [t for t in terms_h1 if t["isNuisance"]]
    dm_h1 = _build_design_matrix(df, terms_h1, covariates, factors, strata_cols, display_map)
    dm_h0 = _build_design_matrix(df, terms_h0, covariates, factors, strata_cols, display_map)

    if has_frailty:
        fit_h1 = _fit_cox_frailty(
            dm_h1["X"], t_start, t_end, event, weights, strata_idx, strata_data,
            frail_idx, frail_levels, dm_h1["assign"], method, is_counting,
            frailty_dist, frailty_method, frailty_t_df, frailty_fixed_mode,
            frailty_fixed_theta, frailty_fixed_df,
        )
        fit_h0 = _fit_cox_frailty(
            dm_h0["X"], t_start, t_end, event, weights, strata_idx, strata_data,
            frail_idx, frail_levels, dm_h0["assign"], method, is_counting,
            frailty_dist, frailty_method, frailty_t_df, frailty_fixed_mode,
            frailty_fixed_theta, frailty_fixed_df,
        )
    else:
        fit_h1 = _fit_cox_unpenalized(
            dm_h1["X"], t_start, t_end, event, weights, strata_idx, strata_data,
            method, is_counting, cluster_ids=cluster_ids,
        )
        fit_h0 = _fit_cox_unpenalized(
            dm_h0["X"], t_start, t_end, event, weights, strata_idx, strata_data,
            method, is_counting, cluster_ids=cluster_ids,
        )

    # Stratum-centered lp / risk matching `predict.coxph(..., type="lp"|"risk", reference="strata")`
    X_h1 = dm_h1["X"]
    if X_h1.shape[1] > 0:
        beta_safe = np.where(np.isfinite(fit_h1["coef"]), fit_h1["coef"], 0.0)
        if len(strata_cols) > 0:
            X_cent = np.empty_like(X_h1)
            for s in np.unique(strata_idx):
                sm = strata_idx == s
                sm_mean = np.average(X_h1[sm], axis=0, weights=weights[sm])
                X_cent[sm] = X_h1[sm] - sm_mean[None, :]
            lp_pred = X_cent @ beta_safe
        else:
            lp_pred = (X_h1 - fit_h1["means"][None, :]) @ beta_safe
        if has_frailty:
            lp_pred = fit_h1["linear_predictors"]
    else:
        lp_pred = fit_h1["linear_predictors"]
    risk_pred = np.exp(np.clip(lp_pred, -500.0, 500.0))

    # Build Cox adjusted survival curves for SurvivalPlot.qml
    Xc_h1 = X_h1 - fit_h1["means"][None, :] if X_h1.shape[1] > 0 else X_h1
    surv_curves = _compute_cox_survfit(Xc_h1, fit_h1, strata_data, strata_labels, method, is_counting)

    cens_rows = censoring_summary_rows(
        "counting" if is_counting else "right",
        event=event,
        weights=weights,
    )

    nuisance_display = [
        INTERACTION_SYMBOL.join(display_map.get(c, c) for c in t["components"])
        for t in terms_h0
    ]

    return {
        "n": n,
        "n_missing": n_missing,
        "raw_row_ids": raw_row_ids,
        "kept_indices": kept_indices,
        "kept_row_ids": kept_row_ids,
        "t_start": t_start,
        "t_end": t_end,
        "event": event,
        "weights": weights,
        "strata_idx": strata_idx,
        "strata_labels": strata_labels,
        "strata_data": strata_data,
        "is_counting": is_counting,
        "method": method,
        "dm_h1": dm_h1,
        "dm_h0": dm_h0,
        "fit_h1": fit_h1,
        "fit_h0": fit_h0,
        "lp_pred": lp_pred,
        "risk_pred": risk_pred,
        "surv_curves": surv_curves,
        "censoring_rows": cens_rows,
        "nuisance_display": nuisance_display,
        "time_unit": time_unit,
    }


@jasp.step(cache="auto")
def _cox_zph_step(
    cox_res: dict[str, Any],
    transform: str,
    test_terms: bool,
) -> dict[str, Any]:
    """Cached Grambsch-Therneau / Therneau `cox.zph` proportional hazards test step."""
    dm = cox_res["dm_h1"]
    return _compute_cox_zph(
        dm["X"],
        cox_res["fit_h1"],
        cox_res["strata_data"],
        cox_res["t_start"],
        cox_res["t_end"],
        cox_res["event"],
        cox_res["method"],
        cox_res["is_counting"],
        transform,
        test_terms,
        dm["col_names"],
        dm["term_names"],
        dm["assign"],
    )


@jasp.step(cache="auto")
def _cox_residuals_step(cox_res: dict[str, Any], residual_type: str) -> dict[str, Any]:
    """Cached Cox residual calculation (all 8 R `residuals.coxph` types)."""
    fit = cox_res["fit_h1"]
    dm = cox_res["dm_h1"]
    X = dm["X"]
    n = cox_res["n"]
    event = cox_res["event"]
    method = cox_res["method"]
    is_counting = cox_res["is_counting"]
    strata_data = cox_res["strata_data"]

    rtype = residual_type
    if rtype == "scaledSchoenfeld":
        rtype = "scaledsch"

    mart = fit["residuals_martingale"]
    if rtype == "martingale":
        return {"values": mart, "is_matrix": False, "row_indices": np.arange(n, dtype=np.int64)}
    if rtype == "deviance":
        return {
            "values": _compute_deviance_residuals(mart, event),
            "is_matrix": False,
            "row_indices": np.arange(n, dtype=np.int64),
        }

    if method == "exact" and rtype in ("score", "schoenfeld", "scaledsch", "dfbeta", "dfbetas"):
        raise ValueError(f"{residual_type} residuals are not available for the exact method.")

    act_mask = fit["active_mask"]
    if X.shape[1] == 0 or not np.any(act_mask):
        raise ValueError("No predictors in the model for coefficient-level residuals.")

    Xc_full = X - fit["means"][None, :]
    Xc = Xc_full[:, act_mask]
    act_idx = np.where(act_mask)[0]
    V_naive = fit["naive_var"][np.ix_(act_idx, act_idx)]
    eta = fit["linear_predictors"]

    if rtype in ("score", "dfbeta", "dfbetas"):
        L = _compute_score_residuals(Xc, eta, strata_data, method, is_counting, n)
        if rtype == "dfbeta":
            mat = (cox_res["weights"][:, None] * L) @ V_naive
        elif rtype == "dfbetas":
            dfb = (cox_res["weights"][:, None] * L) @ V_naive
            mat = dfb / np.sqrt(np.maximum(np.diag(V_naive), 1e-300))[None, :]
        else:
            mat = L
        return {
            "values": mat if mat.shape[1] > 1 else mat[:, 0],
            "is_matrix": mat.shape[1] > 1,
            "row_indices": np.arange(n, dtype=np.int64),
        }

    if rtype in ("schoenfeld", "scaledsch"):
        sr, ev_t, orig_idx = _compute_schoenfeld_residuals(Xc, eta, strata_data, method, is_counting)
        if rtype == "scaledsch":
            ndead = sr.shape[0]
            beta_act = fit["coef"][act_idx]
            sr = (sr @ V_naive) * ndead + beta_act[None, :]
        return {
            "values": sr if sr.shape[1] > 1 else sr[:, 0],
            "is_matrix": sr.shape[1] > 1,
            "row_indices": orig_idx,
            "event_times": ev_t,
        }

    if rtype == "partial":
        beta_act = fit["coef"][act_idx]
        part = mart[:, None] + Xc * beta_act[None, :]
        return {
            "values": part if part.shape[1] > 1 else part[:, 0],
            "is_matrix": part.shape[1] > 1,
            "row_indices": np.arange(n, dtype=np.int64),
        }

    raise ValueError(f"Unsupported residual type: {residual_type}")


# ---------------------------------------------------------------------------
# Plot Builders (Theme-Free Vega-Lite v6, `_row_id` Brushing, `clip=True`)
# ---------------------------------------------------------------------------


def _build_zph_plot(item: dict[str, Any], *, time_unit: str | None = None) -> alt.LayerChart | alt.Chart:
    """Build Grambsch-Therneau `Beta(t)` proportional hazards diagnostic plot."""
    x_pts = item["x"]
    y_pts = item["y"]
    t_pts = item["time"]
    transform = item["transform"]
    x_title = format_time_label("Time (log scale)" if transform == "log" else "Time", time_unit)
    time_tt = format_time_label("Time", time_unit)
    y_title = "Beta(t)"

    # For log transform, display exp(x) on log axis matching R `plot.cox.zph`
    if transform == "log":
        x_disp = np.exp(x_pts)
        pred_x = np.exp(item["pred_x"]) if "pred_x" in item else None
        x_scale = alt.Scale(type="log")
    else:
        x_disp = x_pts
        pred_x = item.get("pred_x")
        x_scale = alt.Scale()

    layers: list[alt.Chart] = []

    if pred_x is not None and "yhat" in item and len(pred_x) > 0:
        df_band = pl.DataFrame(
            {
                "x": [float(v) for v in pred_x],
                "yhat": [float(v) for v in item["yhat"]],
                "ylow": [float(v) for v in item["ylow"]],
                "yup": [float(v) for v in item["yup"]],
            }
        )
        layers.append(
            alt.Chart(df_band)
            .mark_area(opacity=0.22, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale),
                y=alt.Y("ylow:Q", title=y_title),
                y2=alt.Y2("yup:Q"),
            )
        )
        layers.append(
            alt.Chart(df_band)
            .mark_line(strokeWidth=2, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale),
                y=alt.Y("yhat:Q", title=y_title),
            )
        )

    df_pts = pl.DataFrame(
        {
            "x": [float(v) for v in x_disp],
            "y": [float(v) for v in y_pts],
            "time": [float(v) for v in t_pts],
        }
    )
    layers.append(
        alt.Chart(df_pts)
        .mark_circle(size=45, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title),
            tooltip=[
                alt.Tooltip("time:Q", title=time_tt, format=".3f"),
                alt.Tooltip("y:Q", title="Beta(t)", format=".4f"),
            ],
        )
    )

    return alt.layer(*layers).properties(width=450, height=320)


def _build_residual_scatter(
    x: np.ndarray,
    y: np.ndarray,
    row_ids: Sequence[int],
    x_label: str,
    y_label: str,
    is_discrete: bool = False,
) -> alt.Chart:
    """Theme-free Vega-Lite v6 residual scatter plot with `_row_id` point brushing."""
    fin = np.isfinite(x) & np.isfinite(y)
    xf = x[fin]
    yf = y[fin]
    rids = [int(row_ids[i]) for i in np.where(fin)[0]]

    if len(xf) == 0:
        return (
            alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0]}))
            .mark_point(opacity=0.0, clip=True)
            .encode(x=alt.X("x:Q", title=x_label), y=alt.Y("y:Q", title=y_label))
            .properties(width=450, height=320)
        )

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)

    if is_discrete:
        # Deterministic jitter around discrete level values (matching R `position_jitter(seed=1)`)
        rng = np.random.default_rng(1)
        xj = xf + rng.uniform(-0.1, 0.1, size=len(xf))
        df_p = pl.DataFrame(
            {
                "x": xj.tolist(),
                "x_raw": xf.tolist(),
                "y": yf.tolist(),
                "_row_id": rids,
            }
        )
        return (
            alt.Chart(df_p)
            .mark_circle(size=45, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label),
                y=alt.Y("y:Q", title=y_label),
                opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
                tooltip=[
                    alt.Tooltip("x_raw:Q", title=x_label, format=".3f"),
                    alt.Tooltip("y:Q", title=y_label, format=".4f"),
                ],
            )
            .add_params(sel)
            .properties(width=450, height=320)
        )

    df_p = pl.DataFrame({"x": xf.tolist(), "y": yf.tolist(), "_row_id": rids})
    return (
        alt.Chart(df_p)
        .mark_circle(size=45, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label),
            y=alt.Y("y:Q", title=y_label),
            opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
            tooltip=[
                alt.Tooltip("x:Q", title=x_label, format=".3f"),
                alt.Tooltip("y:Q", title=y_label, format=".4f"),
            ],
        )
        .add_params(sel)
        .properties(width=450, height=320)
    )


def _residual_display_name(residual_type: str) -> str:
    return {
        "martingale": "Martingale Residuals",
        "deviance": "Deviance Residuals",
        "score": "Score Residuals",
        "schoenfeld": "Schoenfeld Residuals",
        "scaledSchoenfeld": "Scaled Schoenfeld Residuals",
        "scaledsch": "Scaled Schoenfeld Residuals",
        "dfbeta": "DFBETA Residuals",
        "dfbetas": "DFBETAS Residuals",
        "partial": "Partial Residuals",
    }.get(residual_type, "Residuals")


# ---------------------------------------------------------------------------
# Formatting Helpers (Estimates, Hazard Ratios, AIC/BIC)
# ---------------------------------------------------------------------------


def _cox_aic_bic(fit: dict[str, Any]) -> tuple[float, float]:
    """Exact R `AIC(coxph)` & `BIC(coxph)` (where `nobs.coxph == nevent`)."""
    ll = float(fit["loglik"][1])
    df = float(fit["df_total"])
    nevent = max(1, int(fit["nevent"]))
    aic = -2.0 * ll + 2.0 * df
    bic = -2.0 * ll + math.log(nevent) * df
    return aic, bic


def _build_estimate_rows(
    fit: dict[str, Any],
    col_names: Sequence[str],
    model_label: str,
    ci_level: float,
    include_ci: bool,
    include_vsmpr: bool,
    hr: bool = False,
    include_frailty_hr: bool = False,
) -> list[dict[str, Any]]:
    """Build coefficient or hazard ratio table rows for H0 or H1."""
    z_crit = float(stats.norm.ppf(0.5 + ci_level / 2.0))
    coef = fit["coef"]
    naive_var = fit["naive_var"]
    var = fit["var"]
    used_robust = bool(fit["used_robust"])
    rows: list[dict[str, Any]] = []

    for i, pname in enumerate(col_names):
        est = float(coef[i]) if i < len(coef) else float("nan")
        se_naive = math.sqrt(max(0.0, float(naive_var[i, i]))) if math.isfinite(est) else float("nan")
        se_eff = math.sqrt(max(0.0, float(var[i, i]))) if math.isfinite(est) else float("nan")

        if hr:
            def _exp_safe(x: float) -> float:
                if x > 709.0:
                    return float("inf")
                if x < -745.0:
                    return 0.0
                return math.exp(x)

            row: dict[str, Any] = {
                "model": model_label if len(rows) == 0 else "",
                "param": pname,
                "est": safe_float(_exp_safe(est)) if math.isfinite(est) else None,
            }
            if include_ci:
                if math.isfinite(est) and math.isfinite(se_eff):
                    row["lower"] = safe_float(_exp_safe(est - z_crit * se_eff))
                    row["upper"] = safe_float(_exp_safe(est + z_crit * se_eff))
                else:
                    row["lower"] = None
                    row["upper"] = None
            rows.append(row)
        else:
            zval = est / se_eff if (math.isfinite(est) and se_eff > 0.0) else float("nan")
            pval = float(2.0 * stats.norm.sf(abs(zval))) if math.isfinite(zval) else float("nan")
            row = {
                "model": model_label if len(rows) == 0 else "",
                "param": pname,
                "est": safe_float(est),
                "se": safe_float(se_naive),
            }
            if used_robust:
                row["rse"] = safe_float(se_eff)
            if include_ci:
                if math.isfinite(est) and math.isfinite(se_eff):
                    row["lower"] = safe_float(est - z_crit * se_eff)
                    row["upper"] = safe_float(est + z_crit * se_eff)
                else:
                    row["lower"] = None
                    row["upper"] = None
            row["zval"] = safe_float(zval)
            row["pval"] = safe_float(pval)
            if include_vsmpr:
                row["vsmpr"] = (
                    safe_float(jasp_stats.vovk_sellke_mpr(pval)) if math.isfinite(pval) else None
                )
            rows.append(row)

    if hr and include_frailty_hr and fit.get("has_frailty"):
        for fr in fit.get("frailty_hr_rows", []):
            est_f = fr["coef"]
            se_f = fr["se"]
            row = {
                "model": model_label if len(rows) == 0 else "",
                "param": fr["param"],
                "est": safe_float(math.exp(est_f)),
            }
            if include_ci:
                row["lower"] = safe_float(math.exp(est_f - z_crit * se_f))
                row["upper"] = safe_float(math.exp(est_f + z_crit * se_f))
            rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("SemiParametricSurvivalAnalysis", options_model=SemiParametricSurvivalOptions)
def semi_parametric_survival_analysis(
    data: jasp.Dataset, opts: SemiParametricSurvivalOptions
) -> jasp.Report:
    """NEO JASP Semi-Parametric Survival Analysis (Cox Proportional Hazards)."""
    report = jasp.Report()

    is_counting = opts.censoring_type == "counting"
    has_frailty = bool(opts.frailty)
    has_strata = len(opts.strata) > 0
    cluster_col = opts.cluster or opts.id
    if has_frailty or opts.method == "exact":
        cluster_col = ""

    waiting_for_frailty = (
        has_frailty
        and opts.frailty_method == "fixed"
        and (
            (opts.frailty_method_fixed == "theta" and opts.frailty_method_fixed_theta <= 0.0)
            or (opts.frailty_method_fixed == "df" and opts.frailty_method_fixed_df <= 0.0)
        )
    )

    ready_inputs = (
        bool(opts.event_status) and bool(opts.interval_start) and bool(opts.interval_end)
        if is_counting
        else bool(opts.event_status) and bool(opts.time_to_event)
    )
    ready = ready_inputs and not waiting_for_frailty

    df_col_type: str = "number" if has_frailty else "int"

    # Waiting / empty placeholder tables
    if not ready:
        if opts.censoring_summary:
            report.table(
                "censoring_summary",
                "Censoring Summary",
                columns=[
                    jasp.TableColumn(key="type", label="", type="string"),
                    jasp.TableColumn(key="count", label="Count", type="int"),
                ],
                rows=[],
            )
        fn_wait = (
            [
                jasp.Footnote(
                    id="fn_wait_frailty",
                    text="Either 'theta' or 'df' must be set to a value larger than zero when using 'Fixed' frailty method.",
                )
            ]
            if waiting_for_frailty
            else []
        )
        report.table(
            "summary_table",
            "Cox Proportional Hazards Summary Table",
            columns=[
                jasp.TableColumn(key="mod", label="Model", type="string"),
                jasp.TableColumn(key="loglik", label="Log Lik.", type="number"),
                jasp.TableColumn(key="df", label="df", type=df_col_type),  # type: ignore[arg-type]
                jasp.TableColumn(key="aic", label="AIC", type="number"),
                jasp.TableColumn(key="bic", label="BIC", type="number"),
            ],
            rows=[],
            footnotes=fn_wait,
        )
        return report

    # Select ONLY needed columns so edits to unrelated columns hit CAS
    eff_terms = _effective_model_terms(opts)
    term_vars = [c for t in eff_terms for c in t.get("components", []) if c]
    selected_cols = list(
        dict.fromkeys(
            ([opts.interval_start, opts.interval_end] if is_counting else [opts.time_to_event])
            + [opts.event_status]
            + list(opts.covariates)
            + list(opts.factors)
            + list(opts.strata)
            + term_vars
            + ([opts.weights] if opts.weights else [])
            + ([cluster_col] if cluster_col else [])
            + ([opts.frailty] if has_frailty else [])
        )
    )
    view = data.select(selected_cols)
    display_items = tuple((col, decode_col(data, col)) for col in selected_cols)
    display_map = dict(display_items)
    terms_key = tuple((tuple(t["components"]), bool(t.get("isNuisance", False))) for t in eff_terms)

    try:
        cox_res = _fit_cox_models_step(
            view,
            opts.censoring_type,
            opts.time_to_event,
            opts.interval_start,
            opts.interval_end,
            opts.event_status,
            opts.event_indicator,
            tuple(opts.covariates),
            tuple(opts.factors),
            tuple(opts.strata),
            opts.weights,
            cluster_col,
            opts.frailty,
            opts.frailty_distribution,
            opts.frailty_method,
            float(opts.frailty_method_t_df),
            opts.frailty_method_fixed,
            float(opts.frailty_method_fixed_theta),
            float(opts.frailty_method_fixed_df),
            terms_key,
            opts.method,
            display_items,
        )
    except Exception as exc:
        report.callout("cox_error", str(exc), level="error", title="Cox Model Error")
        return report

    fit_h1 = cox_res["fit_h1"]
    fit_h0 = cox_res["fit_h0"]
    dm_h1 = cox_res["dm_h1"]
    dm_h0 = cox_res["dm_h0"]
    has_predictors = len(dm_h1["col_names"]) > 0

    # 1. Censoring Summary Table
    if opts.censoring_summary:
        report.table(
            "censoring_summary",
            "Censoring Summary",
            columns=[
                jasp.TableColumn(key="type", label="", type="string"),
                jasp.TableColumn(key="count", label="Count", type="int"),
            ],
            rows=cox_res["censoring_rows"],
        )

    # 2. Cox Proportional Hazards Summary Table (H0 & H1)
    aic0, bic0 = _cox_aic_bic(fit_h0)
    aic1, bic1 = _cox_aic_bic(fit_h1)
    df0: float | int = float(fit_h0["df_total"]) if has_frailty else int(round(fit_h0["df_total"]))
    df1: float | int = float(fit_h1["df_total"]) if has_frailty else int(round(fit_h1["df_total"]))
    summary_footnotes: list[jasp.Footnote] = [
        jasp.Footnote(
            id="fn_obs_events",
            text=f"{fit_h1['n']} observations with {fit_h1['nevent']} events.",
        )
    ]
    if cox_res["n_missing"] > 0:
        summary_footnotes.append(
            jasp.Footnote(
                id="fn_missing",
                text=f"{cox_res['n_missing']} observations omitted due to missing values.",
            )
        )
    if cox_res["nuisance_display"]:
        summary_footnotes.append(
            jasp.Footnote(
                id="fn_nuisance",
                text=f"Null model contains nuisance parameters: {', '.join(cox_res['nuisance_display'])}",
            )
        )
    if has_strata:
        s_names = ", ".join(display_map.get(c, c) for c in opts.strata)
        summary_footnotes.append(
            jasp.Footnote(id="fn_strata", text=f"Both models are stratified via: {s_names}.")
        )
    if cluster_col:
        summary_footnotes.append(
            jasp.Footnote(
                id="fn_cluster",
                text=f"Robust variance estimation based on {display_map.get(cluster_col, cluster_col)}.",
            )
        )
    if has_frailty:
        summary_footnotes.append(
            jasp.Footnote(
                id="fn_frailty",
                text=f"Frailty based on {display_map.get(opts.frailty, opts.frailty)}.",
            )
        )

    report.table(
        "summary_table",
        "Cox Proportional Hazards Summary Table",
        columns=[
            jasp.TableColumn(key="mod", label="Model", type="string"),
            jasp.TableColumn(key="loglik", label="Log Lik.", type="number"),
            jasp.TableColumn(key="df", label="df", type=df_col_type),  # type: ignore[arg-type]
            jasp.TableColumn(key="aic", label="AIC", type="number"),
            jasp.TableColumn(key="bic", label="BIC", type="number"),
        ],
        rows=[
            {"mod": "H\u2080", "loglik": float(fit_h0["loglik"][1]), "df": df0, "aic": aic0, "bic": bic0},
            {"mod": "H\u2081", "loglik": float(fit_h1["loglik"][1]), "df": df1, "aic": aic1, "bic": bic1},
        ],
        footnotes=summary_footnotes,
    )

    # 3. Frailty Summary Table
    if has_frailty:
        report.table(
            "frailty_table",
            "Frailty Summary Table",
            columns=[
                jasp.TableColumn(key="param", label="", type="string"),
                jasp.TableColumn(key="variance", label="Variance", type="number"),
                jasp.TableColumn(key="chisq", label="Chi Square", type="number"),
                jasp.TableColumn(key="df", label="df", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=[
                {
                    "param": display_map.get(opts.frailty, opts.frailty),
                    "variance": float(fit_h1["frailty_variance"]),
                    "chisq": float(fit_h1["frailty_chisq"]),
                    "df": float(fit_h1["frailty_df"]),
                    "p": float(fit_h1["frailty_p"]),
                }
            ],
        )

    # 4. Model Tests Table (LR, Wald / Robust Wald, Score)
    if opts.tests_likelihood_ratio or opts.tests_wald or opts.tests_score:
        test_rows: list[dict[str, Any]] = []
        test_fn: list[jasp.Footnote] = []
        if not has_predictors:
            test_fn.append(
                jasp.Footnote(
                    id="fn_no_pred",
                    text="At least one factor or covariate needs to be specified.",
                )
            )
        else:
            if opts.tests_likelihood_ratio:
                chi, df_v, pv = fit_h1["lr_test"]
                test_rows.append(
                    {
                        "test": "Likelihood ratio",
                        "chiSqr": float(chi),
                        "df": float(df_v) if has_frailty else int(round(df_v)),
                        "p": float(pv),
                    }
                )
            if opts.tests_wald and not has_frailty:
                chi, df_v, pv = fit_h1["wald_test"]
                test_rows.append(
                    {
                        "test": "Robust Wald" if fit_h1["used_robust"] else "Wald",
                        "chiSqr": float(chi),
                        "df": int(round(df_v)),
                        "p": float(pv),
                    }
                )
            if opts.tests_score and not has_frailty:
                chi, df_v, pv = fit_h1["score_test"]
                test_rows.append(
                    {
                        "test": "Score",
                        "chiSqr": float(chi),
                        "df": int(round(df_v)),
                        "p": float(pv),
                    }
                )
            if fit_h1["used_robust"] and (opts.tests_likelihood_ratio or opts.tests_score):
                test_fn.append(
                    jasp.Footnote(
                        id="fn_robust_note",
                        text="The likelihood-ratio and score tests assume independent observations and do not account for clustering. The robust Wald test accounts for clustering.",
                    )
                )
            test_fn.append(jasp.Footnote(id="fn_h1_tests", text="Tests are based on the H\u2081 model."))

        report.table(
            "tests_table",
            "Model Tests Table",
            columns=[
                jasp.TableColumn(key="test", label="Test", type="string"),
                jasp.TableColumn(key="chiSqr", label="Chi Square", type="number"),
                jasp.TableColumn(key="df", label="df", type=df_col_type),  # type: ignore[arg-type]
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=test_rows,
            footnotes=test_fn,
        )

    # 5. Model Fit Summary Table (Concordance)
    if opts.model_fit:
        c0, se0 = fit_h0["concordance"]
        c1, se1 = fit_h1["concordance"]
        report.table(
            "model_fit_table",
            "Model Fit Summary Table",
            columns=[
                jasp.TableColumn(key="mod", label="Model", type="string"),
                jasp.TableColumn(
                    key="concordanceEstimate", label="Estimate", type="number", overtitle="Concordance"
                ),
                jasp.TableColumn(
                    key="concordanceSe", label="Standard Error", type="number", overtitle="Concordance"
                ),
            ],
            rows=[
                {"mod": "H\u2080", "concordanceEstimate": float(c0), "concordanceSe": float(se0)},
                {"mod": "H\u2081", "concordanceEstimate": float(c1), "concordanceSe": float(se1)},
            ],
        )

    ci_pct = int(round(100.0 * opts.coefficients_confidence_intervals_level))
    ci_overtitle = f"{ci_pct}% CI"

    # 6. Estimates Table
    if opts.coefficient_estimate:
        est_cols = [
            jasp.TableColumn(key="model", label="Model", type="string"),
            jasp.TableColumn(key="param", label="", type="string"),
            jasp.TableColumn(key="est", label="Estimate", type="number"),
            jasp.TableColumn(key="se", label="Standard Error", type="number"),
        ]
        if fit_h1["used_robust"]:
            est_cols.append(jasp.TableColumn(key="rse", label="Robust Standard Error", type="number"))
        if opts.coefficients_confidence_intervals:
            est_cols.extend(
                [
                    jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ci_overtitle),
                    jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ci_overtitle),
                ]
            )
        est_cols.extend(
            [
                jasp.TableColumn(key="zval", label="z", type="number"),
                jasp.TableColumn(key="pval", label="p", type="pvalue"),
            ]
        )
        est_fn: list[jasp.Footnote] = []
        if opts.vovk_sellke:
            est_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR\u002A", type="number"))
            est_fn.append(
                jasp.Footnote(
                    id="fn_vsmpr",
                    text="Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H\u2081 over H\u2080 equals 1/(-e p log(p)) for p \u2264 .37 (Sellke, Bayarri, & Berger, 2001).",
                )
            )
        if has_strata:
            s_names = ", ".join(display_map.get(c, c) for c in opts.strata)
            est_fn.append(jasp.Footnote(id="fn_est_strata", text=f"Results are stratified via: {s_names}."))
        if cox_res["nuisance_display"]:
            est_fn.append(
                jasp.Footnote(
                    id="fn_est_nuisance",
                    text=f"Null model contains nuisance parameters: {', '.join(cox_res['nuisance_display'])}",
                )
            )

        est_rows = _build_estimate_rows(
            fit_h0,
            dm_h0["col_names"],
            "H\u2080",
            opts.coefficients_confidence_intervals_level,
            opts.coefficients_confidence_intervals,
            opts.vovk_sellke,
            hr=False,
        ) + _build_estimate_rows(
            fit_h1,
            dm_h1["col_names"],
            "H\u2081",
            opts.coefficients_confidence_intervals_level,
            opts.coefficients_confidence_intervals,
            opts.vovk_sellke,
            hr=False,
        )
        report.table(
            "estimates_table",
            "Cox Proportional Hazards Estimates Table",
            columns=est_cols,
            rows=est_rows,
            footnotes=est_fn,
        )

    # 7. Hazard Ratios Table
    if opts.coefficient_hazard_ratio_estimates:
        hr_cols = [
            jasp.TableColumn(key="model", label="Model", type="string"),
            jasp.TableColumn(key="param", label="", type="string"),
            jasp.TableColumn(key="est", label="Hazard Ratio", type="number"),
        ]
        if opts.coefficients_confidence_intervals:
            hr_cols.extend(
                [
                    jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ci_overtitle),
                    jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ci_overtitle),
                ]
            )
        hr_fn: list[jasp.Footnote] = []
        if cox_res["nuisance_display"]:
            hr_fn.append(
                jasp.Footnote(
                    id="fn_hr_nuisance",
                    text=f"Null model contains nuisance parameters: {', '.join(cox_res['nuisance_display'])}",
                )
            )
        hr_rows = _build_estimate_rows(
            fit_h0,
            dm_h0["col_names"],
            "H\u2080",
            opts.coefficients_confidence_intervals_level,
            opts.coefficients_confidence_intervals,
            False,
            hr=True,
            include_frailty_hr=opts.coefficient_hazard_ratio_estimates_include_frailty,
        ) + _build_estimate_rows(
            fit_h1,
            dm_h1["col_names"],
            "H\u2081",
            opts.coefficients_confidence_intervals_level,
            opts.coefficients_confidence_intervals,
            False,
            hr=True,
            include_frailty_hr=opts.coefficient_hazard_ratio_estimates_include_frailty,
        )
        report.table(
            "hazard_ratio_table",
            "Hazard Ratios Estimates Table",
            columns=hr_cols,
            rows=hr_rows,
            footnotes=hr_fn,
        )

    # 8. Adjusted Survival Plot (`SurvivalPlot.qml`)
    if opts.plot:
        strata_title = ", ".join(display_map.get(c, c) for c in opts.strata) if has_strata else "Strata"
        chart = build_survival_plot(
            cox_res["surv_curves"],
            plot_type=opts.plot_type,
            plot_ci=opts.plot_ci,
            plot_risk_table=opts.plot_risk_table,
            risk_number_at_risk=opts.plot_risk_table_number_at_risk,
            risk_cum_events=opts.plot_risk_table_cum_events,
            risk_cum_censored=opts.plot_risk_table_cum_censored,
            risk_interval_events=opts.plot_risk_table_interval_events,
            risk_interval_censored=opts.plot_risk_table_interval_censored,
            risk_single_line=opts.plot_risk_table_single_line,
            plot_add_quantile=opts.plot_add_quantile,
            plot_add_quantile_value=opts.plot_add_quantile_value,
            plot_legend=opts.plot_legend,
            color_palette=opts.color_palette,
            strata_title=strata_title,
            show_censor_marks=False,
            time_unit=cox_res.get("time_unit"),
        )
        report.plot(
            "survival_plot",
            survival_plot_title(opts.plot_type),
            chart,
            width=max(320, opts.plot_width or 480),
            height=max(240, opts.plot_height or 320),
        )

    # 9. Proportional Hazards Assumption Test (Schoenfeld / `cox.zph`)
    if has_predictors and (opts.proportional_hazards_table or opts.proportional_hazards_plot):
        try:
            zph = _cox_zph_step(
                cox_res,
                opts.proportional_hazards_transformation,
                opts.proportional_hazards_test_terms,
            )
            if opts.proportional_hazards_table:
                report.table(
                    "proportional_hazards_table",
                    "Proportional Hazards Assumption Test Table",
                    columns=[
                        jasp.TableColumn(key="param", label="", type="string"),
                        jasp.TableColumn(key="chisq", label="Chi Square", type="number"),
                        jasp.TableColumn(key="df", label="df", type=df_col_type),  # type: ignore[arg-type]
                        jasp.TableColumn(key="p", label="p", type="pvalue"),
                    ],
                    rows=zph["table_rows"],
                    footnotes=[
                        jasp.Footnote(
                            id="fn_zph_transform",
                            text=f"Tests are performed using the {opts.proportional_hazards_transformation} survival times transformation.",
                        )
                    ],
                )
            if opts.proportional_hazards_plot and zph["plot_items"]:
                sub_zph = jasp.Report()
                for idx_p, p_item in enumerate(zph["plot_items"], start=1):
                    sub_zph.plot(
                        slug(f"ph_plot_{idx_p}"),
                        str(p_item["name"]),
                        _build_zph_plot(p_item, time_unit=cox_res.get("time_unit")),
                        width=450,
                        height=320,
                    )
                report.section(
                    "proportional_hazards_plots",
                    "Proportional Hazards Assumption Test Plots",
                    sub_zph.to_document().nodes,
                )
        except Exception as exc:
            report.callout("zph_error", str(exc), level="error", title="Proportional Hazards Test Error")

    # 10. Residual Diagnostic Plots
    want_resid_plots = (
        opts.residual_plot_vs_time
        or opts.residual_plot_vs_predictors
        or opts.residual_plot_vs_predicted
        or opts.residual_plot_histogram
    )
    if want_resid_plots:
        rtype = opts.residual_plot_type
        is_mart_dev = rtype in ("martingale", "deviance")
        resid_label = _residual_display_name(rtype)
        sub_res = jasp.Report()

        try:
            res_obj = _cox_residuals_step(cox_res, rtype)
            vals = res_obj["values"]
            row_idx = res_obj["row_indices"]
            kept_rids = cox_res["kept_row_ids"]
            plot_rids = [kept_rids[int(i)] for i in row_idx]

            if is_mart_dev and opts.residual_plot_vs_time:
                x_time = cox_res["t_end"][row_idx]
                sub_res.plot(
                    "residual_vs_time",
                    "Residuals vs. Time",
                    _build_residual_scatter(
                        x_time,
                        vals,
                        plot_rids,
                        format_time_label("Time", cox_res.get("time_unit")),
                        resid_label,
                    ),
                    width=450,
                    height=320,
                )

            if opts.residual_plot_vs_predictors and has_predictors:
                X_mat = dm_h1["X"]
                act_idx = np.where(fit_h1["active_mask"])[0]
                is_mat = bool(res_obj["is_matrix"])
                for col_pos, orig_c in enumerate(act_idx):
                    pname = dm_h1["col_names"][int(orig_c)]
                    x_pred = X_mat[row_idx, int(orig_c)]
                    y_res = vals[:, col_pos] if is_mat else vals
                    sub_res.plot(
                        slug(f"residual_vs_predictor_{col_pos + 1}"),
                        f"Residuals vs. {pname}",
                        _build_residual_scatter(
                            x_pred,
                            y_res,
                            plot_rids,
                            pname,
                            resid_label,
                            is_discrete=bool(dm_h1["is_factor_col"][int(orig_c)]),
                        ),
                        width=450,
                        height=320,
                    )

            if is_mart_dev and opts.residual_plot_vs_predicted:
                # Classic R: y = exp(-predict(fit, type="expected")), x = residuals
                expected_ev = cox_res["event"][row_idx] - fit_h1["residuals_martingale"][row_idx]
                pred_surv = np.exp(-np.maximum(expected_ev, 0.0))
                sub_res.plot(
                    "residual_vs_predicted",
                    "Residuals vs. Predicted",
                    _build_residual_scatter(vals, pred_surv, plot_rids, resid_label, "Predicted Survival"),
                    width=450,
                    height=320,
                )

            if is_mart_dev and opts.residual_plot_histogram:
                hist_vals = vals[np.isfinite(vals)]
                if len(hist_vals) > 0:
                    sub_res.plot(
                        "residual_histogram",
                        "Residuals Histogram",
                        jg.histogram(hist_vals, x_label=resid_label, width=450, height=320),
                        width=450,
                        height=320,
                    )

            children = sub_res.to_document().nodes
            if children:
                report.section("residuals_plots", "Residual Plots", children)
        except Exception as exc:
            report.callout("residuals_error", str(exc), level="error", title="Residual Plots Error")

    # 11. NEO `report.output_column(...)` Export (`SurvivalExport.qml`)
    want_export = (
        opts.export_residuals_martingale
        or opts.export_residuals_deviance
        or opts.export_residuals_cox_snell
        or opts.export_fitted_values_relative_risk
        or opts.export_fitted_values_linear_predictor
    )
    if want_export:
        pfx_raw = opts.export_column_prefix.strip()
        prefix = f"{pfx_raw}: " if pfx_raw else ""
        mart = fit_h1["residuals_martingale"]
        export_specs: list[dict[str, Any]] = []

        if opts.export_residuals_martingale:
            export_specs.append({"name": f"{prefix}Martingale residual", "values": mart.tolist(), "type": "scale"})
        if opts.export_residuals_deviance:
            dev = _compute_deviance_residuals(mart, cox_res["event"])
            export_specs.append({"name": f"{prefix}Deviance residual", "values": dev.tolist(), "type": "scale"})
        if opts.export_residuals_cox_snell:
            cs = cox_res["event"].astype(np.float64) - mart
            export_specs.append({"name": f"{prefix}Cox-Snell residual", "values": cs.tolist(), "type": "scale"})
        if opts.export_fitted_values_relative_risk:
            export_specs.append(
                {"name": f"{prefix}Fitted relative risk", "values": cox_res["risk_pred"].tolist(), "type": "scale"}
            )
        if opts.export_fitted_values_linear_predictor:
            export_specs.append(
                {"name": f"{prefix}Fitted linear predictor", "values": cox_res["lp_pred"].tolist(), "type": "scale"}
            )

        export_msgs = emit_aligned_output_columns(
            report,
            data,
            cox_res["raw_row_ids"],
            cox_res["kept_indices"],
            export_specs,
        )
        if export_msgs:
            report.table(
                "export_messages",
                "Export",
                columns=[jasp.TableColumn(key="message", label="Message", type="string")],
                rows=[{"message": m} for m in dict.fromkeys(export_msgs)],
            )

    return report
