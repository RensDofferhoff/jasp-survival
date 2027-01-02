"""Semi-Parametric Survival Analysis (Cox PH, Counting Process, Cluster Robust SE, Frailty, Schoenfeld PH Test, Exports)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import linalg, special, stats

import jasp
import jasp_graphs as jg
import jasp_stats

from ._common import (
    censoring_summary_rows,
    col_to_float_array,
    col_to_str_list,
    decode_col,
    emit_aligned_output_columns,
    factor_codes_and_levels,
    format_time_label,
    is_whole_number,
    kaplan_meier_fit,
    nice_log_domain_and_ticks,
    plot_estimate_range,
    recode_event_indicator,
    resolve_time_unit_for_columns,
    safe_float,
    slug,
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


class SemiParametricSurvivalOptions(jasp.OptionsModel):
    """Typed QML options for `SemiParametricSurvivalAnalysis`."""

    censoring_type: jasp.QmlStr = "right"
    time_to_event: jasp.QmlVar = ""
    interval_start: jasp.QmlVar = ""
    interval_end: jasp.QmlVar = ""
    event_status: jasp.QmlVar = ""
    event_indicator: jasp.QmlStr = ""

    covariates: jasp.QmlVars = Field(default_factory=list)
    factors: jasp.QmlVars = Field(default_factory=list)
    weights: jasp.QmlVar = ""

    censoring_summary: jasp.QmlBool = False
    method: jasp.QmlStr = "efron"

    strata: jasp.QmlVars = Field(default_factory=list)
    id: jasp.QmlVar = ""
    cluster: jasp.QmlVar = ""
    frailty: jasp.QmlVar = ""
    frailty_distribution: jasp.QmlStr = "gamma"
    frailty_method: jasp.QmlStr = "em"
    frailty_method_t_df: jasp.QmlFloat = 5.0
    frailty_method_fixed: jasp.QmlStr = "theta"
    frailty_method_fixed_theta: jasp.QmlFloat = 0.0
    frailty_method_fixed_df: jasp.QmlFloat = 0.0

    model_terms: list[dict[str, Any]] | None = None

    model_fit: jasp.QmlBool = False
    tests_likelihood_ratio: jasp.QmlBool = False
    tests_wald: jasp.QmlBool = False
    tests_score: jasp.QmlBool = False

    coefficient_estimate: jasp.QmlBool = True
    vovk_sellke: jasp.QmlBool = False
    coefficient_hazard_ratio_estimates: jasp.QmlBool = True
    coefficient_hazard_ratio_estimates_include_frailty: jasp.QmlBool = False
    coefficients_confidence_intervals: jasp.QmlBool = True
    coefficients_confidence_intervals_level: jasp.QmlCI = 0.95

    proportional_hazards_table: jasp.QmlBool = False
    proportional_hazards_plot: jasp.QmlBool = False
    proportional_hazards_transformation: jasp.QmlStr = "km"
    proportional_hazards_test_terms: jasp.QmlBool = False

    residual_plot_vs_time: jasp.QmlBool = Field(default=False, alias="residualPlotResidualVsTime")
    residual_plot_vs_predictors: jasp.QmlBool = Field(
        default=False, alias="residualPlotResidualVsPredictors"
    )
    residual_plot_vs_predicted: jasp.QmlBool = Field(
        default=False, alias="residualPlotResidualVsPredicted"
    )
    residual_plot_histogram: jasp.QmlBool = Field(
        default=False, alias="residualPlotResidualHistogram"
    )
    residual_plot_type: jasp.QmlStr = Field(default="martingale", alias="residualPlotResidualType")

    # SurvivalPlot.qml options
    plot: jasp.QmlBool = False
    plot_type: jasp.QmlStr = "survival"
    plot_ci: jasp.QmlBool = True
    plot_risk_table: jasp.QmlBool = False
    plot_risk_table_number_at_risk: jasp.QmlBool = True
    plot_risk_table_cum_events: jasp.QmlBool = Field(
        default=True, alias="plotRiskTableCumulativeNumberOfObservedEvents"
    )
    plot_risk_table_cum_censored: jasp.QmlBool = Field(
        default=False, alias="plotRiskTableCumulativeNumberOfCensoredObservations"
    )
    plot_risk_table_interval_events: jasp.QmlBool = Field(
        default=False, alias="plotRiskTableNumberOfEventsInTimeInterval"
    )
    plot_risk_table_interval_censored: jasp.QmlBool = Field(
        default=False, alias="plotRiskTableNumberOfCensoredObservationsInTimeInterval"
    )
    plot_risk_table_single_line: jasp.QmlBool = Field(
        default=False, alias="plotRiskTableAsASingleLine"
    )
    plot_add_quantile: jasp.QmlBool = False
    plot_add_quantile_value: jasp.QmlFloat = 0.5
    plot_legend: jasp.QmlStr = "bottom"
    color_palette: jasp.QmlStr = "colorblind"
    plot_theme: jasp.QmlStr = "jasp"
    plot_width: jasp.QmlInt = 480
    plot_height: jasp.QmlInt = 320

    # SurvivalExport.qml options
    export_column_prefix: jasp.QmlStr = ""
    export_residuals_martingale: jasp.QmlBool = False
    export_residuals_deviance: jasp.QmlBool = False
    export_residuals_response: jasp.QmlBool = False
    export_residuals_cox_snell: jasp.QmlBool = False
    export_fitted_values_relative_risk: jasp.QmlBool = False
    export_fitted_values_linear_predictor: jasp.QmlBool = False
    export_fitted_values_mean_survival_time: jasp.QmlBool = False
    export_fitted_values_median_survival_time: jasp.QmlBool = False
    export_mixture_probabilities: jasp.QmlBool = Field(
        default=False, alias="exportMixtureClassificationComponentProbabilities"
    )
    export_mixture_index: jasp.QmlBool = Field(
        default=False, alias="exportMixtureClassificationComponentIndex"
    )

    @field_validator("model_terms", mode="before")
    @classmethod
    def _coerce_model_terms(cls, v: Any) -> list[dict[str, Any]] | None:
        if v is None:
            return None
        val = jasp.qml.unwrap_qml(v)
        if val is None:
            return None
        if not isinstance(val, list):
            return []
        out: list[dict[str, Any]] = []
        for item in val:
            item = jasp.qml.unwrap_qml(item)
            if isinstance(item, dict):
                comps = jasp.qml.coerce_str_list(item.get("components", []))
                is_nuis = jasp.qml.coerce_bool(item.get("isNuisance", False))
                if comps:
                    out.append({"components": comps, "isNuisance": is_nuis})
            elif isinstance(item, str) and item.strip():
                out.append({"components": [item.strip()], "isNuisance": False})
            elif isinstance(item, list):
                comps = jasp.qml.coerce_str_list(item)
                if comps:
                    out.append({"components": comps, "isNuisance": False})
        return out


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
    factor_codes_map: dict[str, np.ndarray] = {}
    num_map: dict[str, np.ndarray] = {}

    referenced = set(c for comps in active_terms for c in comps)
    for col in referenced:
        if col in fac_set or col in strat_set:
            codes, ordered = factor_codes_and_levels(df[col])
            factor_levels_map[col] = ordered
            factor_codes_map[col] = codes
        else:
            num_map[col] = col_to_float_array(df[col])

    # Determine subsets present in active_terms for marginality (treatment vs full dummy in interactions)
    term_sets = [frozenset(comps) for comps in active_terms]

    def _var_basis(var: str, full_levels: bool) -> list[tuple[str, np.ndarray, bool]]:
        disp = display_map.get(var, var)
        if var in fac_set or var in strat_set:
            lvls = factor_levels_map[var]
            codes = factor_codes_map[var]
            if not lvls:
                return []
            cmat = jasp_stats.contrast_matrix(
                len(lvls),
                scheme="cell_means" if full_levels else "treatment",
                ref=0,
            )
            use_lvls = lvls if full_levels else lvls[1:]
            encoded = cmat[codes]
            prefix = f"strata({disp})" if var in strat_set else disp
            return [(f"{prefix} ({lv})", encoded[:, j], True) for j, lv in enumerate(use_lvls)]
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
    """Precompute O(N log N) vectorized per-stratum sorted event/risk structures."""
    n_strata = int(np.max(strata_idx)) + 1 if len(strata_idx) > 0 else 1
    ev_bool = event.astype(bool)
    out: list[dict[str, Any]] = []

    for s in range(n_strata):
        s_idx = np.flatnonzero(strata_idx == s)
        if len(s_idx) == 0:
            continue
        # Sort by (t_end, -event) within stratum:
        # All events at each unique time tk form a contiguous slice [d_start[k], d_end[k]),
        # and for right-censored data first_risk[k] == d_start[k] identically.
        order_local = np.lexsort((-ev_bool[s_idx].astype(np.int8), t_end[s_idx]))
        idx_ord = s_idx[order_local]
        ts_ord = t_start[idx_ord]
        te_ord = t_end[idx_ord]
        ev_ord = ev_bool[idx_ord]
        w_ord = weights[idx_ord]

        ev_pos = np.flatnonzero(ev_ord)
        if len(ev_pos) > 0:
            ev_te = te_ord[ev_pos]
            is_new = np.empty(len(ev_te), dtype=bool)
            is_new[0] = True
            is_new[1:] = ev_te[1:] != ev_te[:-1]
            grp_in_ev = np.flatnonzero(is_new)
            ev_times = ev_te[grp_in_ev]
            d_start = ev_pos[grp_in_ev]
            m_k = np.diff(np.append(grp_in_ev, len(ev_pos)))
            d_end = d_start + m_k
            w_d = np.add.reduceat(w_ord[ev_pos], grp_in_ev).astype(np.float64, copy=False)
            tied_idx = np.flatnonzero(m_k > 1)
            if is_counting:
                enter_k: np.ndarray | None = np.searchsorted(ev_times, ts_ord, side="right")
                exit_k: np.ndarray | None = np.searchsorted(ev_times, te_ord, side="right")
            else:
                enter_k = None
                exit_k = None
        else:
            ev_times = np.empty(0, dtype=np.float64)
            d_start = np.empty(0, dtype=np.int64)
            d_end = np.empty(0, dtype=np.int64)
            m_k = np.empty(0, dtype=np.int64)
            w_d = np.empty(0, dtype=np.float64)
            tied_idx = np.empty(0, dtype=np.int64)
            enter_k = None
            exit_k = None

        out.append(
            {
                "stratum": s,
                "idx_ord": idx_ord,
                "ts_ord": ts_ord,
                "te_ord": te_ord,
                "ev_ord": ev_ord,
                "w_ord": w_ord,
                "ev_pos": ev_pos,
                "ev_times": ev_times,
                "d_start": d_start,
                "d_end": d_end,
                "m_k": m_k,
                "w_d": w_d,
                "tied_idx": tied_idx,
                "enter_k": enter_k,
                "exit_k": exit_k,
            }
        )
    return out


def _counting_risk_sums(
    enter_k: np.ndarray,
    exit_k: np.ndarray,
    n_k: int,
    wr_s: np.ndarray,
    x_s: np.ndarray | None,
    need_s2: bool,
    ts_ord: np.ndarray,
    te_ord: np.ndarray,
    ev_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute counting-process risk-set sums `(S0, S1, S2)` at `ev_times` in O(N log K + K*p^2)."""
    p = 0 if x_s is None else x_s.shape[1]
    if n_k == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, p), dtype=np.float64) if x_s is not None else None,
            np.empty((0, p, p), dtype=np.float64) if (need_s2 and x_s is not None) else None,
        )

    valid = enter_k < exit_k
    if not np.any(valid):
        return (
            np.zeros(n_k, dtype=np.float64),
            np.zeros((n_k, p), dtype=np.float64) if x_s is not None else None,
            np.zeros((n_k, p, p), dtype=np.float64) if (need_s2 and x_s is not None) else None,
        )

    w_v = wr_s[valid]
    w_min = float(np.min(w_v))
    w_max = float(np.max(w_v))
    # Avoid float64 cancellation on extreme risk dynamic ranges for modest problem sizes
    use_diff = (w_max <= 1e6 * max(w_min, 1e-300)) or (n_k * len(wr_s) > 5_000_000)

    if use_diff:
        e_in = enter_k[valid]
        e_out = exit_k[valid]
        S0 = np.cumsum(np.bincount(e_in, weights=w_v, minlength=n_k + 1)[:n_k]) - np.cumsum(
            np.bincount(e_out, weights=w_v, minlength=n_k + 1)[:n_k]
        )
        S0 = np.maximum(S0, 0.0)
        if x_s is not None and p > 0:
            xv = x_s[valid]
            S1 = np.empty((n_k, p), dtype=np.float64)
            for j in range(p):
                wxj = w_v * xv[:, j]
                S1[:, j] = np.cumsum(np.bincount(e_in, weights=wxj, minlength=n_k + 1)[:n_k]) - np.cumsum(
                    np.bincount(e_out, weights=wxj, minlength=n_k + 1)[:n_k]
                )
            if need_s2:
                S2 = np.empty((n_k, p, p), dtype=np.float64)
                for a in range(p):
                    for b in range(a, p):
                        wxx = w_v * xv[:, a] * xv[:, b]
                        val = np.cumsum(np.bincount(e_in, weights=wxx, minlength=n_k + 1)[:n_k]) - np.cumsum(
                            np.bincount(e_out, weights=wxx, minlength=n_k + 1)[:n_k]
                        )
                        S2[:, a, b] = val
                        if a != b:
                            S2[:, b, a] = val
            else:
                S2 = None
        else:
            S1 = np.zeros((n_k, 0), dtype=np.float64) if x_s is not None else None
            S2 = np.zeros((n_k, 0, 0), dtype=np.float64) if (need_s2 and x_s is not None) else None
        return S0, S1, S2

    # Direct additive fallback when risk ratios exceed 1e6 and problem size is modest
    S0 = np.zeros(n_k, dtype=np.float64)
    S1 = np.zeros((n_k, p), dtype=np.float64) if x_s is not None else None
    S2 = np.zeros((n_k, p, p), dtype=np.float64) if (need_s2 and x_s is not None) else None
    for k in range(n_k):
        tk = ev_times[k]
        rl = (ts_ord < tk) & (te_ord >= tk)
        wr_r = wr_s[rl]
        S0[k] = float(np.sum(wr_r))
        if x_s is not None and p > 0:
            x_r = x_s[rl]
            assert S1 is not None
            S1[k] = wr_r @ x_r
            if need_s2:
                assert S2 is not None
                S2[k] = (x_r * wr_r[:, None]).T @ x_r
    return S0, S1, S2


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
    """Vectorized O(N) Cox partial log-likelihood, score vector U, and Fisher information matrix I."""
    p = Xc.shape[1]
    ll = 0.0
    U = np.zeros(p, dtype=np.float64)
    I = np.zeros((p, p), dtype=np.float64)
    need_d = compute_derivs and p > 0

    eta_clipped = np.clip(eta, -500.0, 500.0)
    risk_all = np.exp(eta_clipped)

    for st in strata_data:
        ev_times = st["ev_times"]
        n_k = len(ev_times)
        if n_k == 0:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        ev_pos = st["ev_pos"]
        d_start = st["d_start"]
        d_end = st["d_end"]
        m_k = st["m_k"]
        w_d = st["w_d"]
        tied_idx = st["tied_idx"]

        n_s = len(idx_ord)
        eta_s = eta_clipped[idx_ord]
        r_s = risk_all[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]

        # Vectorized numerator across all events in stratum
        w_ev = w_ord[ev_pos]
        ll += float(w_ev @ eta_s[ev_pos])
        if need_d:
            U += w_ev @ x_s[ev_pos]

        # Risk-set sums S0 (and S1/S2 when needed)
        if not is_counting:
            S0_k = np.cumsum(wr_s[::-1])[::-1][d_start]
            S1_k = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1][d_start] if need_d else None
            S2_k = None
        else:
            assert st["enter_k"] is not None and st["exit_k"] is not None
            S0_k, S1_k, S2_k = _counting_risk_sums(
                st["enter_k"],
                st["exit_k"],
                n_k,
                wr_s,
                x_s if need_d else None,
                need_s2=need_d,
                ts_ord=st["ts_ord"],
                te_ord=st["te_ord"],
                ev_times=ev_times,
            )

        has_ties = len(tied_idx) > 0 and method in ("efron", "exact")
        if not has_ties:
            # All event groups use the exact single-event / Breslow denominator
            A0 = np.maximum(S0_k, 1e-300)
            ll -= float(w_d @ np.log(A0))
            if need_d:
                assert S1_k is not None
                xb = S1_k / A0[:, None]
                U -= w_d @ xb
                if not is_counting:
                    # Exact identity: sum_k (w_d[k]/A0[k]) * S2_k == X_s^T diag(C_obs * wr_s) X_s
                    c_obs = np.zeros(n_s, dtype=np.float64)
                    c_obs[d_start] = w_d / A0
                    C_obs = np.cumsum(c_obs)
                    I += (x_s * (C_obs * wr_s)[:, None]).T @ x_s - (xb * w_d[:, None]).T @ xb
                else:
                    assert S2_k is not None
                    I += np.tensordot(w_d / A0, S2_k, axes=([0], [0])) - (xb * w_d[:, None]).T @ xb
            continue

        # Handle untied groups (m_k == 1) vectorized, then tied groups (m_k > 1)
        untied = m_k == 1
        c_obs = np.zeros(n_s, dtype=np.float64) if (need_d and not is_counting) else None
        c_d_sub = np.zeros(n_s, dtype=np.float64) if (need_d and not is_counting and method == "efron") else None

        if np.any(untied):
            A0_u = np.maximum(S0_k[untied], 1e-300)
            w_du = w_d[untied]
            ll -= float(w_du @ np.log(A0_u))
            if need_d:
                assert S1_k is not None
                xb_u = S1_k[untied] / A0_u[:, None]
                U -= w_du @ xb_u
                I -= (xb_u * w_du[:, None]).T @ xb_u
                if not is_counting:
                    assert c_obs is not None
                    c_obs[d_start[untied]] = w_du / A0_u
                else:
                    assert S2_k is not None
                    I += np.tensordot(w_du / A0_u, S2_k[untied], axes=([0], [0]))

        if method == "efron":
            for k in tied_idx:
                ds_k = int(d_start[k])
                de_k = int(d_end[k])
                mk = int(m_k[k])
                wr_d = wr_s[ds_k:de_k]
                D0 = float(np.sum(wr_d))
                fracs = np.arange(mk, dtype=np.float64) / mk
                A0_j = np.maximum(S0_k[k] - fracs * D0, 1e-300)
                w_step = float(w_d[k]) / mk
                ll -= float(w_step * np.sum(np.log(A0_j)))
                if need_d:
                    assert S1_k is not None
                    x_d = x_s[ds_k:de_k]
                    D1 = wr_d @ x_d
                    xb_j = (S1_k[k][None, :] - fracs[:, None] * D1[None, :]) / A0_j[:, None]
                    U -= w_step * np.sum(xb_j, axis=0)
                    I -= w_step * (xb_j.T @ xb_j)
                    inv_A0 = w_step / A0_j
                    if not is_counting:
                        assert c_obs is not None and c_d_sub is not None
                        c_obs[ds_k] += float(np.sum(inv_A0))
                        c_d_sub[ds_k:de_k] += float(np.sum(inv_A0 * fracs))
                    else:
                        assert S2_k is not None
                        D2 = (x_d * wr_d[:, None]).T @ x_d
                        I += float(np.sum(inv_A0)) * S2_k[k] - float(np.sum(inv_A0 * fracs)) * D2
        else:
            # method == "exact" for tied groups
            ts_ord = st["ts_ord"]
            te_ord = st["te_ord"]
            for k in tied_idx:
                mk = int(m_k[k])
                if not is_counting:
                    ds_k = int(d_start[k])
                    r_risk = r_s[ds_k:]
                    x_risk = x_s[ds_k:]
                else:
                    tk = ev_times[k]
                    rl = (ts_ord < tk) & (te_ord >= tk)
                    r_risk = r_s[rl]
                    x_risk = x_s[rl]
                log_bm, xbar, cov = _exact_dp_group(r_risk, x_risk, mk, compute_derivs=compute_derivs)
                ll -= log_bm
                if need_d:
                    U -= xbar
                    I += cov

        if need_d and not is_counting:
            assert c_obs is not None
            C_obs = np.cumsum(c_obs)
            if c_d_sub is not None:
                C_obs -= c_d_sub
            I += (x_s * (C_obs * wr_s)[:, None]).T @ x_s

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
        ev_times = st["ev_times"]
        n_k = len(ev_times)
        if n_k == 0:
            continue
        idx_ord = st["idx_ord"]
        ts_ord = st["ts_ord"]
        te_ord = st["te_ord"]
        w_ord = st["w_ord"]
        ev_pos = st["ev_pos"]
        d_start = st["d_start"]
        d_end = st["d_end"]
        m_k = st["m_k"]
        w_d = st["w_d"]

        eta_s = eta_clipped[idx_ord]
        r_s = risk_all[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]
        f_s = frail_idx[idx_ord]
        n_s = len(idx_ord)

        # Vectorized numerator across all events in stratum
        w_ev = w_ord[ev_pos]
        ll += float(w_ev @ eta_s[ev_pos])
        if compute_derivs:
            np.add.at(u_f, f_s[ev_pos], w_ev)
            if p > 0:
                u_x += w_ev @ x_s[ev_pos]

        # For right-censored data, walk event groups backwards in O(N + K*G*p) (additive, no O(N^2) slicing)
        if not is_counting:
            S0 = 0.0
            Sf = np.zeros(n_frail, dtype=np.float64) if compute_derivs else None
            S1 = np.zeros(p, dtype=np.float64) if (compute_derivs and p > 0) else None
            S2 = np.zeros((p, p), dtype=np.float64) if (compute_derivs and p > 0) else None
            Sfx = np.zeros((n_frail, p), dtype=np.float64) if (compute_derivs and p > 0) else None
            cur_pos = n_s

            for k in range(n_k - 1, -1, -1):
                ds_k = int(d_start[k])
                de_k = int(d_end[k])
                mk = int(m_k[k])
                wdk = float(w_d[k])

                wr_new = wr_s[ds_k:cur_pos]
                S0 += float(np.sum(wr_new))
                if compute_derivs:
                    assert Sf is not None
                    f_new = f_s[ds_k:cur_pos]
                    np.add.at(Sf, f_new, wr_new)
                    if p > 0:
                        assert S1 is not None and S2 is not None and Sfx is not None
                        x_new = x_s[ds_k:cur_pos]
                        wrx_new = wr_new[:, None] * x_new
                        S1 += np.sum(wrx_new, axis=0)
                        S2 += wrx_new.T @ x_new
                        np.add.at(Sfx, f_new, wrx_new)
                cur_pos = ds_k

                if method == "efron" and mk > 1:
                    wr_d = wr_s[ds_k:de_k]
                    D0 = float(np.sum(wr_d))
                    if compute_derivs:
                        f_d = f_s[ds_k:de_k]
                        Df = np.bincount(f_d, weights=wr_d, minlength=n_frail).astype(np.float64)
                        if p > 0:
                            x_d = x_s[ds_k:de_k]
                            D1 = wr_d @ x_d
                            D2 = (x_d * wr_d[:, None]).T @ x_d
                            Dfx = np.zeros((n_frail, p), dtype=np.float64)
                            np.add.at(Dfx, f_d, wr_d[:, None] * x_d)
                        else:
                            D1 = D2 = Dfx = None
                    else:
                        Df = D1 = D2 = Dfx = None

                    w_step = wdk / mk
                    for j in range(mk):
                        frac = j / mk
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
                    ll -= wdk * math.log(A0)
                    if compute_derivs:
                        assert Sf is not None
                        pf = Sf / A0
                        u_f -= wdk * pf
                        diag_Iff += wdk * pf * (1.0 - pf)
                        if p > 0:
                            assert S1 is not None and S2 is not None and Sfx is not None
                            xb = S1 / A0
                            u_x -= wdk * xb
                            Ixx += wdk * (S2 / A0 - np.outer(xb, xb))
                            Ifx += wdk * (Sfx / A0 - np.outer(pf, xb))
            continue

        # Counting-process sparse frailty
        for k in range(n_k):
            tk = ev_times[k]
            ds_k = int(d_start[k])
            de_k = int(d_end[k])
            mk = int(m_k[k])
            wdk = float(w_d[k])
            rl = (ts_ord < tk) & (te_ord >= tk)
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

            if method == "efron" and mk > 1:
                wr_d = wr_s[ds_k:de_k]
                D0 = float(np.sum(wr_d))
                if compute_derivs:
                    f_d = f_s[ds_k:de_k]
                    Df = np.bincount(f_d, weights=wr_d, minlength=n_frail).astype(np.float64)
                    if p > 0:
                        x_d = x_s[ds_k:de_k]
                        D1 = wr_d @ x_d
                        D2 = (x_d * wr_d[:, None]).T @ x_d
                        Dfx = np.zeros((n_frail, p), dtype=np.float64)
                        np.add.at(Dfx, f_d, wr_d[:, None] * x_d)
                    else:
                        D1 = D2 = Dfx = None
                else:
                    Df = D1 = D2 = Dfx = None

                w_step = wdk / mk
                for j in range(mk):
                    frac = j / mk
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
                ll -= wdk * math.log(A0)
                if compute_derivs:
                    assert Sf is not None
                    pf = Sf / A0
                    u_f -= wdk * pf
                    diag_Iff += wdk * pf * (1.0 - pf)
                    if p > 0:
                        assert S1 is not None and S2 is not None and Sfx is not None
                        xb = S1 / A0
                        u_x -= wdk * xb
                        Ixx += wdk * (S2 / A0 - np.outer(xb, xb))
                        Ifx += wdk * (Sfx / A0 - np.outer(pf, xb))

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
        if np.all((col == -1.0) | (col == 0.0) | (col == 1.0)):
            means[j] = 0.0
        else:
            means[j] = float(np.average(col, weights=weights))
    return means


def _rank_active_cols(Xc: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Identify linearly independent columns of `Xc` via `jasp_stats.qr_independent_cols`."""
    p = Xc.shape[1]
    keep = np.zeros(p, dtype=bool)
    if p > 0:
        keep[jasp_stats.qr_independent_cols(Xc, tol=tol)] = True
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
        ev_times = st["ev_times"]
        n_k = len(ev_times)
        if n_k == 0:
            continue
        idx_ord = st["idx_ord"]
        ts_ord = st["ts_ord"]
        te_ord = st["te_ord"]
        w_ord = st["w_ord"]
        d_start = st["d_start"]
        d_end = st["d_end"]
        m_k = st["m_k"]
        w_d = st["w_d"]
        tied_idx = st["tied_idx"]

        r_s = risk[idx_ord]
        wr_s = w_ord * r_s

        if not is_counting:
            S0_k = np.cumsum(wr_s[::-1])[::-1][d_start]
        else:
            assert st["enter_k"] is not None and st["exit_k"] is not None
            S0_k, _, _ = _counting_risk_sums(
                st["enter_k"],
                st["exit_k"],
                n_k,
                wr_s,
                None,
                need_s2=False,
                ts_ord=ts_ord,
                te_ord=te_ord,
                ev_times=ev_times,
            )

        dh_surv = w_d / np.maximum(S0_k, 1e-300)
        dh_dead = dh_surv.copy()

        if method == "efron" and len(tied_idx) > 0:
            for k in tied_idx:
                ds_k = int(d_start[k])
                de_k = int(d_end[k])
                mk = int(m_k[k])
                D0 = float(np.sum(wr_s[ds_k:de_k]))
                fracs = np.arange(mk, dtype=np.float64) / mk
                A0_j = np.maximum(S0_k[k] - fracs * D0, 1e-300)
                w_step = float(w_d[k]) / mk
                dh_surv[k] = float(np.sum(w_step / A0_j))
                dh_dead[k] = float(np.sum(w_step * (1.0 - fracs) / A0_j))

        cum_h = np.concatenate([[0.0], np.cumsum(dh_surv)])
        pos_end = np.searchsorted(ev_times, te_ord, side="right")
        if not is_counting:
            h_i = cum_h[pos_end]
        else:
            pos_start = np.searchsorted(ev_times, ts_ord, side="right")
            h_i = cum_h[pos_end] - cum_h[pos_start]

        # Efron tie adjustment for observations failing at tied event times
        if method == "efron" and len(tied_idx) > 0:
            for k in tied_idx:
                h_i[int(d_start[k]) : int(d_end[k])] += dh_dead[k] - dh_surv[k]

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
        ev_times = st["ev_times"]
        n_k = len(ev_times)
        if n_k == 0:
            continue
        idx_ord = st["idx_ord"]
        ts_ord = st["ts_ord"]
        te_ord = st["te_ord"]
        w_ord = st["w_ord"]
        ev_pos = st["ev_pos"]
        d_start = st["d_start"]
        d_end = st["d_end"]
        m_k = st["m_k"]
        w_d = st["w_d"]
        tied_idx = st["tied_idx"]

        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]
        n_s = len(idx_ord)
        L_s = np.zeros((n_s, p), dtype=np.float64)

        if not is_counting:
            S0_k = np.cumsum(wr_s[::-1])[::-1][d_start]
            S1_k = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1][d_start]
        else:
            assert st["enter_k"] is not None and st["exit_k"] is not None
            S0_k, S1_k, _ = _counting_risk_sums(
                st["enter_k"],
                st["exit_k"],
                n_k,
                wr_s,
                x_s,
                need_s2=False,
                ts_ord=ts_ord,
                te_ord=te_ord,
                ev_times=ev_times,
            )
            assert S1_k is not None

        A0 = np.maximum(S0_k, 1e-300)
        xb_k = S1_k / A0[:, None]
        dh_surv = w_d / A0
        dh_xbar_surv = dh_surv[:, None] * xb_k

        if method == "efron" and len(tied_idx) > 0:
            for k in tied_idx:
                ds_k = int(d_start[k])
                de_k = int(d_end[k])
                mk = int(m_k[k])
                wr_d = wr_s[ds_k:de_k]
                x_d = x_s[ds_k:de_k]
                D0 = float(np.sum(wr_d))
                D1 = wr_d @ x_d
                fracs = np.arange(mk, dtype=np.float64) / mk
                A0_j = np.maximum(S0_k[k] - fracs * D0, 1e-300)
                xb_j = (S1_k[k][None, :] - fracs[:, None] * D1[None, :]) / A0_j[:, None]
                w_step = float(w_d[k]) / mk
                h_s_vec = w_step / A0_j
                h_d_vec = w_step * (1.0 - fracs) / A0_j
                h_s = float(np.sum(h_s_vec))
                hx_s = h_s_vec @ xb_j
                h_d = float(np.sum(h_d_vec))
                hx_d = h_d_vec @ xb_j
                dh_surv[k] = h_s
                dh_xbar_surv[k] = hx_s
                xb_k[k] = np.mean(xb_j, axis=0)
                # Efron tie adjustment to compensator on dying obs
                L_s[ds_k:de_k] -= r_s[ds_k:de_k, None] * (
                    (h_d - h_s) * x_d - (hx_d - hx_s)[None, :]
                )

        # Direct event term across all events in stratum
        L_s[ev_pos] += x_s[ev_pos] - np.repeat(xb_k, m_k, axis=0)

        # Compensator: -r_i * sum_{t_k in (t_start, t_end]} dh_k * (x_i - xbar_k)
        cum_h = np.concatenate([[0.0], np.cumsum(dh_surv)])
        cum_hx = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(dh_xbar_surv, axis=0)])
        pos_end = np.searchsorted(ev_times, te_ord, side="right")
        if not is_counting:
            H_i = cum_h[pos_end]
            HX_i = cum_hx[pos_end]
        else:
            pos_start = np.searchsorted(ev_times, ts_ord, side="right")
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
    row_blocks: list[np.ndarray] = []
    time_blocks: list[np.ndarray] = []
    orig_blocks: list[np.ndarray] = []

    for st in strata_data:
        ev_times = st["ev_times"]
        n_k = len(ev_times)
        if n_k == 0:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        ev_pos = st["ev_pos"]
        d_start = st["d_start"]
        d_end = st["d_end"]
        m_k = st["m_k"]
        tied_idx = st["tied_idx"]

        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        x_s = Xc[idx_ord]

        if not is_counting:
            S0_k = np.cumsum(wr_s[::-1])[::-1][d_start]
            S1_k = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1][d_start]
        else:
            assert st["enter_k"] is not None and st["exit_k"] is not None
            S0_k, S1_k, _ = _counting_risk_sums(
                st["enter_k"],
                st["exit_k"],
                n_k,
                wr_s,
                x_s,
                need_s2=False,
                ts_ord=st["ts_ord"],
                te_ord=st["te_ord"],
                ev_times=ev_times,
            )
            assert S1_k is not None

        xb_k = S1_k / np.maximum(S0_k, 1e-300)[:, None]
        if method == "efron" and len(tied_idx) > 0:
            for k in tied_idx:
                ds_k = int(d_start[k])
                de_k = int(d_end[k])
                mk = int(m_k[k])
                wr_d = wr_s[ds_k:de_k]
                D0 = float(np.sum(wr_d))
                D1 = wr_d @ x_s[ds_k:de_k]
                fracs = np.arange(mk, dtype=np.float64) / mk
                A0_j = np.maximum(S0_k[k] - fracs * D0, 1e-300)
                xb_k[k] = np.mean((S1_k[k][None, :] - fracs[:, None] * D1[None, :]) / A0_j[:, None], axis=0)

        row_blocks.append(x_s[ev_pos] - np.repeat(xb_k, m_k, axis=0))
        time_blocks.append(np.repeat(ev_times, m_k))
        orig_blocks.append(idx_ord[ev_pos])

    if not row_blocks:
        return np.zeros((0, p), dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.int64)
    return np.vstack(row_blocks), np.concatenate(time_blocks), np.concatenate(orig_blocks).astype(np.int64, copy=False)


def _concordance_stratum_right_censored(
    te_s: np.ndarray,
    ev_s: np.ndarray,
    eta_s: np.ndarray,
    w_s: np.ndarray,
    s_idx: np.ndarray,
    inf: np.ndarray,
) -> tuple[float, float, float]:
    """Exact O(N log N) vectorized merge-sort Harrell C + IJ influence for a right-censored stratum."""
    n = len(te_s)
    order = np.lexsort((ev_s.astype(np.int8), -te_s))
    te = te_s[order]
    ev_orig = ev_s[order]
    ev = ev_orig.copy()
    eta = eta_s[order].copy()
    w = w_s[order].copy()
    orig = s_idx[order].copy()

    same_ev_tie = ev_orig[1:] & ev_orig[:-1] & (te[1:] == te[:-1])
    if np.any(same_ev_tie):
        idx_arr = np.arange(n, dtype=np.int64)
        change = np.ones(n, dtype=bool)
        change[1:] = ~same_ev_tie
        run_start: np.ndarray | None = np.maximum.accumulate(np.where(change, idx_arr, 0))
        ends_flag = np.ones(n, dtype=bool)
        ends_flag[:-1] = ~same_ev_tie
        run_end: np.ndarray | None = np.minimum.accumulate(np.where(ends_flag, idx_arr + 1, n)[::-1])[::-1]
        has_ties = True
    else:
        run_start = None
        run_end = None
        has_ties = False

    totals = [0.0, 0.0, 0.0]
    leaf = 96

    def _solve(lo: int, hi: int) -> None:
        m = hi - lo
        if m <= 1:
            return
        if has_ties and ev_orig[lo]:
            assert run_end is not None
            if int(run_end[lo]) >= hi:
                p_ord = np.argsort(eta[lo:hi], kind="mergesort")
                eta[lo:hi] = eta[lo:hi][p_ord]
                w[lo:hi] = w[lo:hi][p_ord]
                orig[lo:hi] = orig[lo:hi][p_ord]
                ev[lo:hi] = ev[lo:hi][p_ord]
                return

        if m <= leaf:
            sl_te = te[lo:hi]
            sl_ev = ev[lo:hi]
            sl_eta = eta[lo:hi]
            sl_w = w[lo:hi]
            sl_orig = orig[lo:hi]
            ev_loc = np.flatnonzero(sl_ev)
            if len(ev_loc) > 0:
                comp = np.arange(m)[None, :] < ev_loc[:, None]
                if has_ties:
                    comp &= ~(sl_ev[None, :] & (sl_te[None, :] == sl_te[ev_loc, None]))
                eb = sl_eta[ev_loc, None]
                ea = sl_eta[None, :]
                wb = sl_w[ev_loc]
                wa = sl_w[None, :]
                c_m = comp & (eb > ea)
                d_m = comp & (eb < ea)
                t_m = comp & (eb == ea)
                wc_b = (c_m * wa).sum(axis=1)
                wd_b = (d_m * wa).sum(axis=1)
                wt_b = (t_m * wa).sum(axis=1)
                totals[0] += float(wb @ wc_b)
                totals[1] += float(wb @ wd_b)
                totals[2] += float(wb @ wt_b)
                b_orig = sl_orig[ev_loc]
                inf[b_orig, 0] += wc_b
                inf[b_orig, 1] += wd_b
                inf[b_orig, 2] += wt_b
                inf[sl_orig, 0] += wb @ c_m
                inf[sl_orig, 1] += wb @ d_m
                inf[sl_orig, 2] += wb @ t_m
            p_ord = np.argsort(sl_eta, kind="mergesort")
            eta[lo:hi] = sl_eta[p_ord]
            w[lo:hi] = sl_w[p_ord]
            orig[lo:hi] = sl_orig[p_ord]
            ev[lo:hi] = sl_ev[p_ord]
            return

        mid = (lo + hi) >> 1
        if has_ties and ev_orig[mid - 1] and ev_orig[mid] and te[mid - 1] == te[mid]:
            assert run_start is not None and run_end is not None
            rs = int(run_start[mid])
            re = int(run_end[mid])
            if rs > lo and re < hi:
                mid = rs if (mid - rs) <= (re - mid) else re
            elif rs > lo:
                mid = rs
            else:
                mid = re

        _solve(lo, mid)
        _solve(mid, hi)

        r_ev_local = np.flatnonzero(ev[mid:hi])
        if len(r_ev_local) > 0:
            r_ev_pos = mid + r_ev_local
            L_eta = eta[lo:mid]
            L_w = w[lo:mid]
            L_orig = orig[lo:mid]
            Re_eta = eta[r_ev_pos]
            Re_w = w[r_ev_pos]
            Re_orig = orig[r_ev_pos]

            L_pref = np.empty(len(L_w) + 1, dtype=np.float64)
            L_pref[0] = 0.0
            np.cumsum(L_w, out=L_pref[1:])
            L_tot = L_pref[-1]

            p_lo = np.searchsorted(L_eta, Re_eta, side="left")
            p_hi = np.searchsorted(L_eta, Re_eta, side="right")
            w_lt = L_pref[p_lo]
            w_le = L_pref[p_hi]
            w_eq = w_le - w_lt
            w_gt = L_tot - w_le

            totals[0] += float(Re_w @ w_lt)
            totals[1] += float(Re_w @ w_gt)
            totals[2] += float(Re_w @ w_eq)

            inf[Re_orig, 0] += w_lt
            inf[Re_orig, 1] += w_gt
            inf[Re_orig, 2] += w_eq

            Re_pref = np.empty(len(Re_w) + 1, dtype=np.float64)
            Re_pref[0] = 0.0
            np.cumsum(Re_w, out=Re_pref[1:])
            Re_tot = Re_pref[-1]

            q_lo = np.searchsorted(Re_eta, L_eta, side="left")
            q_hi = np.searchsorted(Re_eta, L_eta, side="right")
            ew_lt = Re_pref[q_lo]
            ew_le = Re_pref[q_hi]
            ew_eq = ew_le - ew_lt
            ew_gt = Re_tot - ew_le

            inf[L_orig, 0] += ew_gt
            inf[L_orig, 1] += ew_lt
            inf[L_orig, 2] += ew_eq

        p_ord = np.argsort(eta[lo:hi], kind="stable")
        eta[lo:hi] = eta[lo:hi][p_ord]
        w[lo:hi] = w[lo:hi][p_ord]
        orig[lo:hi] = orig[lo:hi][p_ord]
        ev[lo:hi] = ev[lo:hi][p_ord]

    _solve(0, n)
    return totals[0], totals[1], totals[2]


def _concordance_stratum_counting(
    ts_s: np.ndarray,
    te_s: np.ndarray,
    ev_s: np.ndarray,
    eta_s: np.ndarray,
    w_s: np.ndarray,
    s_idx: np.ndarray,
    inf: np.ndarray,
) -> tuple[float, float, float]:
    """Exact O(N log N) Fenwick-tree sweep Harrell C + IJ influence for a counting-process stratum."""
    n = len(te_s)
    uniq_eta, ranks = np.unique(eta_s, return_inverse=True)
    m = len(uniq_eta)
    ranks1 = (ranks + 1).tolist()
    w_list = w_s.tolist()
    ts_list = ts_s.tolist()
    te_list = te_s.tolist()
    ev_list = ev_s.tolist()
    orig_list = s_idx.tolist()
    valid_comp = ts_s < te_s
    valid_list = valid_comp.tolist()

    tree = [0.0] * (m + 2)

    def _bit_add(idx_b: int, val: float) -> None:
        while idx_b <= m:
            tree[idx_b] += val
            idx_b += idx_b & -idx_b

    def _bit_prefix(idx_b: int) -> float:
        s_v = 0.0
        while idx_b > 0:
            s_v += tree[idx_b]
            idx_b -= idx_b & -idx_b
        return s_v

    # Pass 1 (descending time): event influence & global concordant/discordant/tied totals
    end_ord = np.lexsort((ev_s.astype(np.int8), -te_s)).tolist()
    start_ord = np.argsort(-ts_s, kind="mergesort").tolist()
    tot_c = tot_d = tot_tx = 0.0
    total_w_in = 0.0
    added = [False] * n
    p_end = 0
    p_start = 0

    while p_end < n:
        t_val = te_list[end_ord[p_end]]
        while p_start < n and ts_list[start_ord[p_start]] >= t_val:
            j = start_ord[p_start]
            if added[j]:
                wj = w_list[j]
                _bit_add(ranks1[j], -wj)
                total_w_in -= wj
                added[j] = False
            p_start += 1

        p2 = p_end
        while p2 < n and te_list[end_ord[p2]] == t_val:
            p2 += 1

        ev_start = p_end
        while ev_start < p2 and not ev_list[end_ord[ev_start]]:
            j = end_ord[ev_start]
            if valid_list[j] and ts_list[j] < t_val:
                wj = w_list[j]
                _bit_add(ranks1[j], wj)
                total_w_in += wj
                added[j] = True
            ev_start += 1

        for k in range(ev_start, p2):
            i = end_ord[k]
            r = ranks1[i]
            wi = w_list[i]
            lt = _bit_prefix(r - 1)
            le = _bit_prefix(r)
            eq = le - lt
            gt = total_w_in - le
            tot_c += wi * lt
            tot_d += wi * gt
            tot_tx += wi * eq
            gi = orig_list[i]
            inf[gi, 0] += lt
            inf[gi, 1] += gt
            inf[gi, 2] += eq

        for k in range(ev_start, p2):
            j = end_ord[k]
            if valid_list[j] and ts_list[j] < t_val:
                wj = w_list[j]
                _bit_add(ranks1[j], wj)
                total_w_in += wj
                added[j] = True

        p_end = p2

    # Pass 2 (ascending time): comparator influence inf[j]
    tree = [0.0] * (m + 2)
    tot_ev_w = 0.0
    ev_pos_asc = np.flatnonzero(ev_s)
    ev_ord_asc = ev_pos_asc[np.argsort(te_s[ev_pos_asc], kind="mergesort")].tolist()
    n_ev = len(ev_ord_asc)

    v_idx = np.flatnonzero(valid_comp)
    v_ev = v_idx[ev_s[v_idx]]
    v_ce = v_idx[~ev_s[v_idx]]
    q_ev_end = v_ev[np.argsort(te_s[v_ev], kind="mergesort")].tolist()
    q_ce_end = v_ce[np.argsort(te_s[v_ce], kind="mergesort")].tolist()
    q_start = v_idx[np.argsort(ts_s[v_idx], kind="mergesort")].tolist()

    pe = p_qe = p_qc = p_qs = 0
    len_qe, len_qc, len_qs = len(q_ev_end), len(q_ce_end), len(q_start)

    def _query(j: int, sign: float) -> None:
        r = ranks1[j]
        lt = _bit_prefix(r - 1)
        le = _bit_prefix(r)
        eq = le - lt
        gt = tot_ev_w - le
        gj = orig_list[j]
        inf[gj, 0] += sign * gt
        inf[gj, 1] += sign * lt
        inf[gj, 2] += sign * eq

    while pe < n_ev or p_qe < len_qe or p_qc < len_qc or p_qs < len_qs:
        t_cur = float("inf")
        if pe < n_ev:
            t_cur = min(t_cur, te_list[ev_ord_asc[pe]])
        if p_qe < len_qe:
            t_cur = min(t_cur, te_list[q_ev_end[p_qe]])
        if p_qc < len_qc:
            t_cur = min(t_cur, te_list[q_ce_end[p_qc]])
        if p_qs < len_qs:
            t_cur = min(t_cur, ts_list[q_start[p_qs]])

        while p_qe < len_qe and te_list[q_ev_end[p_qe]] == t_cur:
            _query(q_ev_end[p_qe], 1.0)
            p_qe += 1
        while pe < n_ev and te_list[ev_ord_asc[pe]] == t_cur:
            i = ev_ord_asc[pe]
            wi = w_list[i]
            _bit_add(ranks1[i], wi)
            tot_ev_w += wi
            pe += 1
        while p_qc < len_qc and te_list[q_ce_end[p_qc]] == t_cur:
            _query(q_ce_end[p_qc], 1.0)
            p_qc += 1
        while p_qs < len_qs and ts_list[q_start[p_qs]] == t_cur:
            _query(q_start[p_qs], -1.0)
            p_qs += 1

    return tot_c, tot_d, tot_tx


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
        s_idx = np.flatnonzero(strata_idx == s)
        if len(s_idx) < 2:
            continue
        ev_s = ev_bool[s_idx]
        if not np.any(ev_s):
            continue
        te_s = t_end[s_idx]
        eta_s = eta[s_idx]
        w_s = weights[s_idx]

        if not is_counting:
            sc, sd, stx = _concordance_stratum_right_censored(te_s, ev_s, eta_s, w_s, s_idx, inf)
        else:
            ts_s = t_start[s_idx]
            sc, sd, stx = _concordance_stratum_counting(ts_s, te_s, ev_s, eta_s, w_s, s_idx, inf)
        tot_c += sc
        tot_d += sd
        tot_tx += stx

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

    schoen_blocks: list[np.ndarray] = []
    ev_x_blocks: list[np.ndarray] = []
    ev_t_blocks: list[np.ndarray] = []
    used_rows: list[np.ndarray] = []
    ev_group_counts: list[int] = []

    use_efron = method == "efron"

    for st in strata_data:
        ev_times = st["ev_times"]
        n_k = len(ev_times)
        if n_k == 0:
            continue
        idx_ord = st["idx_ord"]
        w_ord = st["w_ord"]
        ev_pos = st["ev_pos"]
        d_start = st["d_start"]
        d_end = st["d_end"]
        m_k = st["m_k"]
        w_d = st["w_d"]
        tied_idx = st["tied_idx"]

        n_s = len(idx_ord)
        r_s = risk[idx_ord]
        wr_s = w_ord * r_s
        # Shift X by stratum mean: both Schoenfeld residuals (x - xb) and Cov(X) are strictly translation-invariant
        x_raw = X[idx_ord]
        xc_s = x_raw - np.mean(x_raw, axis=0, keepdims=True)
        g_s = gtime[idx_ord]
        tt_s = ttimes[idx_ord]
        g_k = g_s[d_start]
        tt_k = tt_s[d_start]

        if not is_counting:
            S0_k = np.cumsum(wr_s[::-1])[::-1][d_start]
            S1_k = np.cumsum((wr_s[:, None] * xc_s)[::-1], axis=0)[::-1][d_start]
            S2d_k = np.cumsum((wr_s[:, None] * (xc_s ** 2))[::-1], axis=0)[::-1][d_start]
            S2_k = None
        else:
            assert st["enter_k"] is not None and st["exit_k"] is not None
            S0_k, S1_k, S2_k = _counting_risk_sums(
                st["enter_k"],
                st["exit_k"],
                n_k,
                wr_s,
                xc_s,
                need_s2=True,
                ts_ord=st["ts_ord"],
                te_ord=st["te_ord"],
                ev_times=ev_times,
            )
            assert S1_k is not None and S2_k is not None
            S2d_k = np.diagonal(S2_k, axis1=1, axis2=2)

        A0 = np.maximum(S0_k, 1e-300)
        xb_avg = S1_k / A0[:, None]
        v_diag = S2d_k / A0[:, None] - xb_avg ** 2

        has_efron_ties = use_efron and len(tied_idx) > 0
        if not has_efron_ties:
            wg = w_d * g_k
            wgg = wg * g_k
            inv_A0 = 1.0 / A0
            imat_bb -= (xb_avg * w_d[:, None]).T @ xb_avg
            imat_bt -= (xb_avg * wg[:, None]).T @ xb_avg
            imat_tt -= (xb_avg * wgg[:, None]).T @ xb_avg
            if not is_counting:
                c_bb = np.zeros(n_s, dtype=np.float64)
                c_bt = np.zeros(n_s, dtype=np.float64)
                c_tt = np.zeros(n_s, dtype=np.float64)
                c_bb[d_start] = w_d * inv_A0
                c_bt[d_start] = wg * inv_A0
                c_tt[d_start] = wgg * inv_A0
                C_bb = np.cumsum(c_bb)
                C_bt = np.cumsum(c_bt)
                C_tt = np.cumsum(c_tt)
                imat_bb += (xc_s * (C_bb * wr_s)[:, None]).T @ xc_s
                imat_bt += (xc_s * (C_bt * wr_s)[:, None]).T @ xc_s
                imat_tt += (xc_s * (C_tt * wr_s)[:, None]).T @ xc_s
            else:
                assert S2_k is not None
                imat_bb += np.tensordot(w_d * inv_A0, S2_k, axes=([0], [0]))
                imat_bt += np.tensordot(wg * inv_A0, S2_k, axes=([0], [0]))
                imat_tt += np.tensordot(wgg * inv_A0, S2_k, axes=([0], [0]))
        else:
            untied = m_k == 1
            if not is_counting:
                c_bb = np.zeros(n_s, dtype=np.float64)
                c_bt = np.zeros(n_s, dtype=np.float64)
                c_tt = np.zeros(n_s, dtype=np.float64)
                cd_bb = np.zeros(n_s, dtype=np.float64)
                cd_bt = np.zeros(n_s, dtype=np.float64)
                cd_tt = np.zeros(n_s, dtype=np.float64)
            else:
                c_bb = c_bt = c_tt = cd_bb = cd_bt = cd_tt = None

            if np.any(untied):
                w_u = w_d[untied]
                g_u = g_k[untied]
                wg_u = w_u * g_u
                wgg_u = wg_u * g_u
                inv_A0_u = 1.0 / A0[untied]
                xb_u = xb_avg[untied]
                imat_bb -= (xb_u * w_u[:, None]).T @ xb_u
                imat_bt -= (xb_u * wg_u[:, None]).T @ xb_u
                imat_tt -= (xb_u * wgg_u[:, None]).T @ xb_u
                if not is_counting:
                    assert c_bb is not None and c_bt is not None and c_tt is not None
                    ds_u = d_start[untied]
                    c_bb[ds_u] = w_u * inv_A0_u
                    c_bt[ds_u] = wg_u * inv_A0_u
                    c_tt[ds_u] = wgg_u * inv_A0_u
                else:
                    assert S2_k is not None
                    S2_u = S2_k[untied]
                    imat_bb += np.tensordot(w_u * inv_A0_u, S2_u, axes=([0], [0]))
                    imat_bt += np.tensordot(wg_u * inv_A0_u, S2_u, axes=([0], [0]))
                    imat_tt += np.tensordot(wgg_u * inv_A0_u, S2_u, axes=([0], [0]))

            for k in tied_idx:
                ds_k = int(d_start[k])
                de_k = int(d_end[k])
                mk = int(m_k[k])
                wr_d = wr_s[ds_k:de_k]
                x_d = xc_s[ds_k:de_k]
                D0 = float(np.sum(wr_d))
                D1 = wr_d @ x_d
                D2d = wr_d @ (x_d ** 2)
                fracs = np.arange(mk, dtype=np.float64) / mk
                A0_j = np.maximum(S0_k[k] - fracs * D0, 1e-300)
                xb_j = (S1_k[k][None, :] - fracs[:, None] * D1[None, :]) / A0_j[:, None]
                xb_avg[k] = np.mean(xb_j, axis=0)
                v_diag[k] = np.mean(
                    (S2d_k[k][None, :] - fracs[:, None] * D2d[None, :]) / A0_j[:, None] - xb_j ** 2,
                    axis=0,
                )
                w_step = float(w_d[k]) / mk
                gk_val = float(g_k[k])
                wg_step = w_step * gk_val
                wgg_step = wg_step * gk_val
                xb_out = xb_j.T @ xb_j
                imat_bb -= w_step * xb_out
                imat_bt -= wg_step * xb_out
                imat_tt -= wgg_step * xb_out
                sum_inv = float(np.sum(1.0 / A0_j))
                sum_f_inv = float(np.sum(fracs / A0_j))
                if not is_counting:
                    assert c_bb is not None and c_bt is not None and c_tt is not None
                    assert cd_bb is not None and cd_bt is not None and cd_tt is not None
                    c_bb[ds_k] += w_step * sum_inv
                    c_bt[ds_k] += wg_step * sum_inv
                    c_tt[ds_k] += wgg_step * sum_inv
                    cd_bb[ds_k:de_k] += w_step * sum_f_inv
                    cd_bt[ds_k:de_k] += wg_step * sum_f_inv
                    cd_tt[ds_k:de_k] += wgg_step * sum_f_inv
                else:
                    assert S2_k is not None
                    D2 = (x_d * wr_d[:, None]).T @ x_d
                    comb = sum_inv * S2_k[k] - sum_f_inv * D2
                    imat_bb += w_step * comb
                    imat_bt += wg_step * comb
                    imat_tt += wgg_step * comb

            if not is_counting:
                assert c_bb is not None and c_bt is not None and c_tt is not None
                assert cd_bb is not None and cd_bt is not None and cd_tt is not None
                C_bb = np.cumsum(c_bb) - cd_bb
                C_bt = np.cumsum(c_bt) - cd_bt
                C_tt = np.cumsum(c_tt) - cd_tt
                imat_bb += (xc_s * (C_bb * wr_s)[:, None]).T @ xc_s
                imat_bt += (xc_s * (C_bt * wr_s)[:, None]).T @ xc_s
                imat_tt += (xc_s * (C_tt * wr_s)[:, None]).T @ xc_s

        sr_s = xc_s[ev_pos] - np.repeat(xb_avg, m_k, axis=0)
        u_theta += (w_ord[ev_pos] * g_s[ev_pos]) @ sr_s
        s_used = np.sum(np.where(v_diag > 1e-14, w_d[:, None], 0.0), axis=0)

        schoen_blocks.append(sr_s)
        ev_x_blocks.append(np.repeat(tt_k, m_k))
        ev_t_blocks.append(np.repeat(ev_times, m_k))
        used_rows.append(s_used)
        ev_group_counts.append(len(ev_pos))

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

    sresid = np.vstack(schoen_blocks) if schoen_blocks else np.zeros((0, p), dtype=np.float64)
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
    xx = np.concatenate(ev_x_blocks) if ev_x_blocks else np.empty(0, dtype=np.float64)
    tt_ev = np.concatenate(ev_t_blocks) if ev_t_blocks else np.empty(0, dtype=np.float64)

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

        # te_ord is already sorted ascending by (t_end, -event)
        uniq_t, first_idx, inv = np.unique(te_ord, return_index=True, return_inverse=True)
        n_t = len(uniq_t)
        n_event = np.bincount(inv, weights=w_ord * ev_ord, minlength=n_t).astype(np.float64)
        n_censor = np.bincount(inv, weights=w_ord * (~ev_ord), minlength=n_t).astype(np.float64)
        m_k_all = np.bincount(inv, weights=ev_ord.astype(np.int64), minlength=n_t).astype(np.int64)

        if not is_counting:
            n_risk = np.cumsum(w_ord[::-1])[::-1][first_idx]
            S0_all = np.cumsum(wr_s[::-1])[::-1][first_idx]
            S1_all = np.cumsum((wr_s[:, None] * x_s)[::-1], axis=0)[::-1][first_idx] if p > 0 else None
        else:
            enter_u = np.searchsorted(uniq_t, ts_ord, side="right")
            exit_u = inv + 1
            valid_u = enter_u < exit_u
            if np.any(valid_u):
                n_risk = np.maximum(
                    np.cumsum(np.bincount(enter_u[valid_u], weights=w_ord[valid_u], minlength=n_t + 1)[:n_t])
                    - np.cumsum(np.bincount(exit_u[valid_u], weights=w_ord[valid_u], minlength=n_t + 1)[:n_t]),
                    0.0,
                )
            else:
                n_risk = np.zeros(n_t, dtype=np.float64)
            S0_all, S1_all, _ = _counting_risk_sums(
                enter_u,
                exit_u,
                n_t,
                wr_s,
                x_s if p > 0 else None,
                need_s2=False,
                ts_ord=ts_ord,
                te_ord=te_ord,
                ev_times=uniq_t,
            )

        has_ev = n_event > 0.0
        A0 = np.maximum(S0_all, 1e-300)
        haz = np.where(has_ev, n_event / A0, 0.0)
        var_haz_base = np.where(has_ev, n_event / (A0 * A0), 0.0)
        if p > 0:
            assert S1_all is not None
            xbar_haz = np.where(has_ev[:, None], (n_event / (A0 * A0))[:, None] * S1_all, 0.0)
        else:
            xbar_haz = np.zeros((n_t, 0), dtype=np.float64)

        if method == "efron":
            tied_t = np.flatnonzero(m_k_all > 1)
            for i_t in tied_t:
                # Events at uniq_t[i_t] occupy contiguous slice [first_idx[i_t], first_idx[i_t] + mk)
                mk = int(m_k_all[i_t])
                ds_t = int(first_idx[i_t])
                de_t = ds_t + mk
                wr_d = wr_s[ds_t:de_t]
                D0 = float(np.sum(wr_d))
                fracs = np.arange(mk, dtype=np.float64) / mk
                A0_j = np.maximum(S0_all[i_t] - fracs * D0, 1e-300)
                w_step = float(n_event[i_t]) / mk
                haz[i_t] = float(np.sum(w_step / A0_j))
                var_haz_base[i_t] = float(np.sum(w_step / (A0_j * A0_j)))
                if p > 0:
                    assert S1_all is not None
                    D1 = wr_d @ x_s[ds_t:de_t]
                    A1_j = S1_all[i_t][None, :] - fracs[:, None] * D1[None, :]
                    xbar_haz[i_t] = np.sum((w_step / (A0_j * A0_j))[:, None] * A1_j, axis=0)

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
    raw_row_ids = df_raw["__row_id"].to_numpy(writable=False).astype(np.int64, copy=True)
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

    all_kept = bool(np.all(keep_mask))
    if all_kept:
        kept_indices = np.arange(n_orig, dtype=np.int64)
        n_missing = 0
        df = df_raw
        kept_row_ids = raw_row_ids
    else:
        kept_indices = np.flatnonzero(keep_mask)
        n_missing = n_orig - len(kept_indices)
        if len(kept_indices) == 0:
            raise ValueError("No observations remain after excluding missing values.")
        df = df_raw[kept_indices.tolist()]
        kept_row_ids = raw_row_ids[kept_indices]
    n = len(kept_indices)
    if n == 0:
        raise ValueError("No observations remain after excluding missing values.")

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
        if n >= 2 and jasp_stats.safe_std(c_arr, ddof=0) == 0.0:
            raise ValueError(f"Covariate '{display_map.get(cov, cov)}' has zero variance.")

    strata_display = [display_map.get(c, c) for c in strata_cols]
    strata_idx, strata_labels = _build_strata_groups(df, strata_cols, strata_display)
    strata_data = _precompute_strata_data(t_start, t_end, event, weights, strata_idx, is_counting)

    cluster_ids: list[str] | None = None
    if cluster_col and not frailty_col:
        cluster_ids = ["" if v is None else str(v) for v in col_to_str_list(df[cluster_col])]

    has_frailty = bool(frailty_col)
    if has_frailty:
        frail_idx, frail_levels = factor_codes_and_levels(df[frailty_col])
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


def _format_zph_time_tick(val: float) -> str:
    """Format an interpolated event-time tick label cleanly (3 significant digits, no trailing junk)."""
    if not math.isfinite(val):
        return ""
    if abs(val) >= 100.0:
        rounded = round(val, 1)
        return f"{rounded:.0f}" if abs(rounded - round(rounded)) < 1e-6 else f"{rounded:.1f}"
    if abs(val) >= 10.0:
        return f"{val:.3g}"
    return f"{val:.3g}"


def _build_zph_plot(item: dict[str, Any], *, time_unit: str | None = None) -> alt.LayerChart | alt.Chart:
    """Build Grambsch-Therneau `Beta(t)` proportional hazards diagnostic plot."""
    x_pts = np.asarray(item["x"], dtype=np.float64)
    y_pts = np.asarray(item["y"], dtype=np.float64)
    t_pts = np.asarray(item["time"], dtype=np.float64)
    transform = str(item["transform"])
    x_title = format_time_label("Time (log scale)" if transform == "log" else "Time", time_unit)
    time_tt = format_time_label("Time", time_unit)
    y_title = "Beta(t)"

    # 1. X-axis transform, domain, and actual-Time tick label mapping
    if transform == "log":
        x_disp = np.exp(x_pts)
        pred_x = np.exp(np.asarray(item["pred_x"], dtype=np.float64)) if "pred_x" in item else None
        all_x = np.concatenate([x_disp, pred_x]) if pred_x is not None and len(pred_x) > 0 else x_disp
        pos_x = all_x[np.isfinite(all_x) & (all_x > 0.0)]
        if len(pos_x) > 0:
            x_dom, x_ticks = nice_log_domain_and_ticks(float(np.min(pos_x)), float(np.max(pos_x)))
            x_scale = alt.Scale(type="log", domain=x_dom, nice=False)
            x_axis = alt.Axis(values=x_ticks, title=x_title)
        else:
            x_scale = alt.Scale(type="log")
            x_axis = alt.Axis(title=x_title)
    else:
        x_disp = x_pts
        pred_x = np.asarray(item["pred_x"], dtype=np.float64) if "pred_x" in item else None
        all_x = np.concatenate([x_disp, pred_x]) if pred_x is not None and len(pred_x) > 0 else x_disp
        fin_x = all_x[np.isfinite(all_x)]
        x_lo, x_hi = (float(np.min(fin_x)), float(np.max(fin_x))) if len(fin_x) > 0 else (0.0, 1.0)
        if x_hi <= x_lo:
            x_lo, x_hi = x_lo - 0.5, x_hi + 0.5

        if transform in ("km", "rank"):
            # Map evenly-spaced transformed-x positions back to actual Time values (matching R `plot.cox.zph`)
            fin_pair = np.isfinite(x_pts) & np.isfinite(t_pts)
            xf_p = x_pts[fin_pair]
            tf_p = t_pts[fin_pair]
            if len(xf_p) >= 2:
                ord_p = np.argsort(xf_p, kind="mergesort")
                xs_p = xf_p[ord_p]
                ts_p = tf_p[ord_p]
                # Keep first occurrence per unique transformed x
                keep_u = np.concatenate([[True], np.diff(xs_p) > 1e-12])
                xu = xs_p[keep_u]
                tu = ts_p[keep_u]
            else:
                xu, tu = xf_p, tf_p

            if len(xu) >= 2:
                tick_x = np.linspace(float(xu[0]), float(xu[-1]), 5)
                tick_t = np.interp(tick_x, xu, tu)
                expr_parts = []
                for tx, tt in zip(tick_x.tolist(), tick_t.tolist()):
                    lbl = _format_zph_time_tick(tt).replace("'", "\\'")
                    expr_parts.append(f"abs(datum.value - {tx:.8f}) < 1e-4 ? '{lbl}'")
                label_expr = " : ".join(expr_parts) + " : format(datum.value, '.2f')"
                x_dom = [min(x_lo, float(tick_x[0])), max(x_hi, float(tick_x[-1]))]
                x_scale = alt.Scale(domain=x_dom, zero=False, nice=False)
                x_axis = alt.Axis(values=[float(v) for v in tick_x], labelExpr=label_expr, title=x_title)
            else:
                x_ticks = jg.pretty_breaks(x_lo, x_hi, n=5)
                x_dom = [min(x_lo, float(x_ticks[0])), max(x_hi, float(x_ticks[-1]))]
                x_scale = alt.Scale(domain=x_dom, zero=False, nice=False)
                x_axis = alt.Axis(values=[float(v) for v in x_ticks], title=x_title)
        else:
            x_ticks = jg.pretty_breaks(x_lo, x_hi, n=5)
            x_dom = [min(x_lo, float(x_ticks[0])), max(x_hi, float(x_ticks[-1]))]
            x_scale = alt.Scale(domain=x_dom, zero=False, nice=False)
            x_axis = alt.Axis(values=[float(v) for v in x_ticks], title=x_title)

    # 2. Y-axis domain snapped to pretty ticks enclosing both points and smooth CI ribbon
    has_smooth = pred_x is not None and "yhat" in item and len(pred_x) > 0
    est_parts = [y_pts]
    lo_ci_arr: np.ndarray | None = None
    hi_ci_arr: np.ndarray | None = None
    if has_smooth:
        yhat_arr = np.asarray(item["yhat"], dtype=np.float64)
        lo_ci_arr = np.asarray(item["ylow"], dtype=np.float64)
        hi_ci_arr = np.asarray(item["yup"], dtype=np.float64)
        est_parts.append(yhat_arr)

    y_lo, y_hi = plot_estimate_range(
        np.concatenate(est_parts),
        lo_ci_arr,
        hi_ci_arr,
        bounded=False,
        trim_lower=True,
        at=pred_x if has_smooth else None,
    )
    if y_hi <= y_lo:
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5
    y_ticks = jg.pretty_breaks(y_lo, y_hi, n=5)
    y_dom = [min(y_lo, float(y_ticks[0])), max(y_hi, float(y_ticks[-1]))]
    y_scale = alt.Scale(domain=y_dom, zero=False, nice=False)
    y_axis = alt.Axis(values=[float(v) for v in y_ticks], title=y_title)

    layers: list[alt.Chart] = []

    if has_smooth:
        assert pred_x is not None and lo_ci_arr is not None and hi_ci_arr is not None
        yhat_arr = np.asarray(item["yhat"], dtype=np.float64)
        lo_clip = np.clip(lo_ci_arr, y_dom[0], y_dom[1])
        hi_clip = np.clip(hi_ci_arr, y_dom[0], y_dom[1])
        df_band = pl.DataFrame(
            {
                "x": [float(v) for v in pred_x],
                "yhat": [float(v) for v in yhat_arr],
                "ylow": [float(v) for v in lo_clip],
                "yup": [float(v) for v in hi_clip],
            }
        )
        layers.append(
            alt.Chart(df_band)
            .mark_area(opacity=0.22, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale, axis=x_axis),
                y=alt.Y("ylow:Q", title=y_title, scale=y_scale, axis=y_axis),
                y2=alt.Y2("yup:Q"),
            )
        )

    if y_dom[0] <= 0.0 <= y_dom[1]:
        layers.append(
            alt.Chart(pl.DataFrame({"y0": [0.0]}))
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.65, clip=True)
            .encode(y=alt.Y("y0:Q", title=y_title, scale=y_scale, axis=y_axis))
        )

    if has_smooth:
        layers.append(
            alt.Chart(df_band)
            .mark_line(strokeWidth=2, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale, axis=x_axis),
                y=alt.Y("yhat:Q", title=y_title, scale=y_scale, axis=y_axis),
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
            x=alt.X("x:Q", title=x_title, scale=x_scale, axis=x_axis),
            y=alt.Y("y:Q", title=y_title, scale=y_scale, axis=y_axis),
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
    zero_line: bool = True,
) -> alt.Chart | alt.LayerChart:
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

    y_lo = float(np.min(yf))
    y_hi = float(np.max(yf))
    if zero_line:
        y_lo = min(y_lo, 0.0)
        y_hi = max(y_hi, 0.0)
    if y_hi <= y_lo:
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5
    y_ticks = jg.pretty_breaks(y_lo, y_hi, n=5)
    y_dom = [min(y_lo, float(y_ticks[0])), max(y_hi, float(y_ticks[-1]))]
    y_scale = alt.Scale(domain=y_dom, zero=False, nice=False)
    y_axis = alt.Axis(values=[float(v) for v in y_ticks], title=y_label)

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)

    if is_discrete:
        uniq_vals = np.unique(xf)
        lbls = [
            str(int(round(float(v)))) if abs(float(v) - round(float(v))) < 1e-9 else f"{float(v):g}"
            for v in uniq_vals
        ]
        val_to_pos = {float(v): float(idx + 1) for idx, v in enumerate(uniq_vals)}
        val_to_lbl = {float(v): lbls[idx] for idx, v in enumerate(uniq_vals)}
        pos_arr = np.array([val_to_pos[float(v)] for v in xf], dtype=np.float64)
        cat_list = [val_to_lbl[float(v)] for v in xf]

        # Deterministic jitter around discrete level positions (matching R NG)
        rng = np.random.default_rng(1)
        xj = pos_arr + rng.uniform(-0.12, 0.12, size=len(xf))
        tick_vals = [float(idx + 1) for idx in range(len(uniq_vals))]
        expr_parts = [
            f"datum.value == {int(tv)} ? '{lbl.replace(chr(39), chr(92) + chr(39))}'"
            for tv, lbl in zip(tick_vals, lbls)
        ]
        label_expr = " : ".join(expr_parts) + " : ''"
        x_scale = alt.Scale(domain=[0.5, float(len(uniq_vals)) + 0.5], zero=False, nice=False)
        x_axis = alt.Axis(values=tick_vals, labelExpr=label_expr, title=x_label)

        df_p = pl.DataFrame(
            {
                "x": xj.tolist(),
                "x_cat": cat_list,
                "y": yf.tolist(),
                "_row_id": rids,
            }
        )
        pts = (
            alt.Chart(df_p)
            .mark_circle(size=45, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale, axis=x_axis),
                y=alt.Y("y:Q", title=y_label, scale=y_scale, axis=y_axis),
                opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
                tooltip=[
                    alt.Tooltip("x_cat:N", title=x_label),
                    alt.Tooltip("y:Q", title=y_label, format=".4f"),
                ],
            )
            .add_params(sel)
        )
    else:
        x_lo = float(np.min(xf))
        x_hi = float(np.max(xf))
        if x_hi <= x_lo:
            x_lo, x_hi = x_lo - 0.5, x_hi + 0.5
        x_ticks = jg.pretty_breaks(x_lo, x_hi, n=5)
        x_dom = [min(x_lo, float(x_ticks[0])), max(x_hi, float(x_ticks[-1]))]
        x_scale = alt.Scale(domain=x_dom, zero=False, nice=False)
        x_axis = alt.Axis(values=[float(v) for v in x_ticks], title=x_label)

        df_p = pl.DataFrame({"x": xf.tolist(), "y": yf.tolist(), "_row_id": rids})
        pts = (
            alt.Chart(df_p)
            .mark_circle(size=45, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale, axis=x_axis),
                y=alt.Y("y:Q", title=y_label, scale=y_scale, axis=y_axis),
                opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
                tooltip=[
                    alt.Tooltip("x:Q", title=x_label, format=".3f"),
                    alt.Tooltip("y:Q", title=y_label, format=".4f"),
                ],
            )
            .add_params(sel)
        )

    if zero_line and y_dom[0] <= 0.0 <= y_dom[1]:
        rule = (
            alt.Chart(pl.DataFrame({"y0": [0.0]}))
            .mark_rule(strokeDash=[4, 4], strokeWidth=1.1, opacity=0.55, clip=True)
            .encode(y=alt.Y("y0:Q", title=y_label, scale=y_scale, axis=y_axis))
        )
        return alt.layer(rule, pts).properties(width=450, height=320)

    return pts.properties(width=450, height=320)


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
            plot_rids = kept_rids[row_idx].tolist() if isinstance(kept_rids, np.ndarray) else [int(kept_rids[int(i)]) for i in row_idx]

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
                    _build_residual_scatter(
                        vals,
                        pred_surv,
                        plot_rids,
                        resid_label,
                        "Predicted Survival",
                        zero_line=False,
                    ),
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
