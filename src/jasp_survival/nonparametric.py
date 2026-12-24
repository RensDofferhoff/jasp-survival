"""Non-Parametric Survival Analysis (Kaplan-Meier, Life Tables, Log-Rank / Fleming-Harrington)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import stats

import jasp
import jasp_graphs as jg
import jasp_stats

from ._common import (
    censoring_summary_rows,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    col_to_float_array,
    col_to_str_list,
    decode_col,
    format_time_label,
    is_whole_number,
    kaplan_meier_fit,
    recode_event_indicator,
    resolve_time_unit,
    safe_float,
    slug,
    unwrap_qml,
)


# ---------------------------------------------------------------------------
# Options Model (100% parity with NonParametricSurvivalAnalysis.qml + SurvivalPlot.qml)
# ---------------------------------------------------------------------------


class NonParametricSurvivalOptions(BaseModel):
    """Typed QML options for `NonParametricSurvivalAnalysis`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    time_to_event: str = Field(default="", alias="timeToEvent")
    event_status: str = Field(default="", alias="eventStatus")
    event_indicator: str = Field(default="", alias="eventIndicator")
    strata: list[str] = Field(default_factory=list, alias="strata")
    weights: str = Field(default="", alias="weights")

    censoring_summary: bool = Field(default=False, alias="censoringSummary")

    tests_log_rank: bool = Field(default=False, alias="testsLogRank")
    tests_peto_and_peto: bool = Field(default=False, alias="testsPetoAndPeto")
    tests_flemming_harrington: bool = Field(default=False, alias="testsFlemmingHarrington")
    tests_flemming_harrington_rho: float = Field(default=0.5, alias="testsFlemmingHarringtonRho")

    life_table: bool = Field(default=False, alias="lifeTable")
    life_table_steps_type: str = Field(default="default", alias="lifeTableStepsType")
    life_table_steps_number: int = Field(default=10, alias="lifeTableStepsNumber")
    life_table_round_steps: bool = Field(default=True, alias="lifeTableRoundSteps")
    life_table_steps_from: float = Field(default=0.0, alias="lifeTableStepsFrom")
    life_table_steps_size: float = Field(default=1.0, alias="lifeTableStepsSize")
    life_table_steps_to: float = Field(default=0.0, alias="lifeTableStepsTo")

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

    @field_validator("time_to_event", "event_status", "weights", "event_indicator", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("strata", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "life_table_steps_type",
        "plot_type",
        "plot_legend",
        "color_palette",
        "plot_theme",
        mode="before",
    )
    @classmethod
    def _coerce_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "tests_flemming_harrington_rho",
        "life_table_steps_from",
        "life_table_steps_size",
        "life_table_steps_to",
        "plot_add_quantile_value",
        mode="before",
    )
    @classmethod
    def _coerce_num(cls, v: Any) -> float:
        return coerce_float(v, 0.0)

    @field_validator("life_table_steps_number", "plot_width", "plot_height", mode="before")
    @classmethod
    def _coerce_i(cls, v: Any) -> int:
        return coerce_int(v, 0)

    @field_validator(
        "censoring_summary",
        "tests_log_rank",
        "tests_peto_and_peto",
        "tests_flemming_harrington",
        "life_table",
        "life_table_round_steps",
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
        mode="before",
    )
    @classmethod
    def _coerce_bool(cls, v: Any) -> bool:
        return bool(unwrap_qml(v))


# ---------------------------------------------------------------------------
# Statistical Helpers (Exact R `survival` Parity)
# ---------------------------------------------------------------------------


def resolve_event_indicator(series: pl.Series, indicator: str) -> str:
    """Resolve effective event indicator (matches QML `currentIndex = 1` fallback)."""
    ind = indicator.strip()
    if ind:
        return ind
    levels = jasp.factor_levels(series)
    if "1" in levels:
        return "1"
    if len(levels) >= 2:
        return levels[1]
    return levels[0] if levels else "1"


def _km_quantile(y: np.ndarray, x: np.ndarray, target_surv: float = 0.5) -> float | None:
    """Exact R `survival:::survmean` `minmin` quantile rule on survival/CI curves."""
    tol = math.sqrt(float(np.finfo(np.float64).eps))
    keep = np.isfinite(y) & (y < target_surv + tol)
    if not np.any(keep):
        return None
    xk = x[keep]
    yk = y[keep]
    if abs(float(yk[0]) - target_surv) < tol:
        strictly_below = np.where(yk < yk[0] - tol)[0]
        if len(strictly_below) > 0:
            return 0.5 * (float(xk[0]) + float(xk[int(strictly_below[0])]))
        # Check exact `< yk[0]` as in R `any(y < y[1])`
        lt = np.where(yk < yk[0])[0]
        if len(lt) > 0:
            return 0.5 * (float(xk[0]) + float(xk[int(lt[0])]))
    return float(xk[0])


def _km_rmst(
    time: np.ndarray,
    surv: np.ndarray,
    n_risk: np.ndarray,
    n_event: np.ndarray,
    start_time: float,
    end_time: float,
) -> tuple[float, float]:
    """Exact R `survival:::survmean` RMST and Greenwood SE (`rmean`, `se(rmean)`)."""
    if not math.isfinite(end_time) or len(time) == 0:
        return 0.0, 0.0
    hh = np.where((n_risk - n_event) <= 0.0, 0.0, n_event / (n_risk * np.maximum(n_risk - n_event, 1e-300)))
    keep = np.where(time <= end_time)[0]
    if len(keep) == 0:
        temptime = np.array([end_time], dtype=np.float64)
        tempsurv = np.array([1.0], dtype=np.float64)
        hh_ext = np.array([0.0], dtype=np.float64)
    else:
        temptime = np.concatenate([time[keep], [end_time]])
        tempsurv = np.concatenate([surv[keep], [surv[keep[-1]]]])
        hh_ext = np.concatenate([hh[keep], [0.0]])

    delta = np.diff(np.concatenate([[start_time], temptime]))
    prev_surv = np.concatenate([[1.0], tempsurv[:-1]])
    rectangles = delta * prev_surv
    rmean = float(np.sum(rectangles))
    if len(rectangles) <= 1:
        return rmean, 0.0
    # R: sum(cumsum(rev(rectangles[-1]))^2 * rev(hh)[-1])
    rev_rect = rectangles[1:][::-1]
    area_tail = np.cumsum(rev_rect)
    rev_hh = hh_ext[::-1][1:]
    varmean = float(np.sum((area_tail ** 2) * rev_hh))
    return rmean, math.sqrt(max(0.0, varmean))


def _km_std_err_r_parity(km: dict[str, np.ndarray]) -> np.ndarray:
    """Match R `survival::survfit` exact `std.err`: NaN when `surv == 0` and `n_risk == n_event`."""
    se = np.array(km["std_err"], dtype=np.float64, copy=True)
    zero_terminal = (km["surv"] == 0.0) & (km["n_risk"] == km["n_event"]) & (km["n_event"] > 0.0)
    if np.any(zero_terminal):
        se[zero_terminal] = np.nan
    return se


def _build_strata_groups(
    df: pl.DataFrame,
    strata_cols: Sequence[str],
    strata_display_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Build integer stratum IDs and R-style stratum labels preserving `jasp.factor_levels` order."""
    n = df.height
    if not strata_cols:
        return np.zeros(n, dtype=np.int64), []

    per_col_levels: list[list[str]] = []
    per_col_vals: list[list[str]] = []
    for col in strata_cols:
        series = df[col]
        levels = jasp.factor_levels(series)
        raw = col_to_str_list(series)
        vals = ["" if v is None else str(v) for v in raw]
        # Drop unused levels while preserving factor_levels order
        present = set(vals)
        ordered = [lv for lv in levels if lv in present]
        for v in vals:
            if v not in present:
                continue
            if v not in ordered:
                ordered.append(v)
        per_col_levels.append(ordered)
        per_col_vals.append(vals)

    # Order observed combinations by lexicographic factor-level index (matching R's survfit ~ s1 + s2)
    level_rank = [{lv: idx for idx, lv in enumerate(lvls)} for lvls in per_col_levels]
    combos = [tuple(per_col_vals[j][i] for j in range(len(strata_cols))) for i in range(n)]
    unique_combos = sorted(
        set(combos),
        key=lambda c: tuple(level_rank[j].get(c[j], len(per_col_levels[j])) for j in range(len(strata_cols))),
    )
    combo_to_idx = {c: idx for idx, c in enumerate(unique_combos)}
    strata_idx = np.array([combo_to_idx[c] for c in combos], dtype=np.int64)
    labels = [
        ", ".join(f"{disp}={val}" for disp, val in zip(strata_display_names, combo))
        for combo in unique_combos
    ]
    return strata_idx, labels


def _survdiff_fleming_harrington(
    time: np.ndarray,
    event: np.ndarray,
    group_idx: np.ndarray,
    n_groups: int,
    weights: np.ndarray,
    rho: float,
) -> dict[str, Any]:
    """Exact R `survival::survdiff` Mantel-Haenszel / Fleming-Harrington G^rho test."""
    if n_groups < 2:
        raise ValueError("There is only 1 stratum; at least 2 strata are required for group comparisons.")

    ev_bool = np.asarray(event, dtype=bool)
    w = np.asarray(weights, dtype=np.float64)
    ev_times = np.unique(time[ev_bool])
    ev_times.sort()

    obs = np.zeros(n_groups, dtype=np.float64)
    exp = np.zeros(n_groups, dtype=np.float64)
    var = np.zeros((n_groups, n_groups), dtype=np.float64)

    km_left = 1.0
    for tk in ev_times:
        at_risk = time >= tk
        at_ev = (time == tk) & ev_bool
        n_total = float(np.sum(w[at_risk]))
        d_total = float(np.sum(w[at_ev]))
        if n_total <= 0.0 or d_total <= 0.0:
            continue

        wt = 1.0 if rho == 0.0 else (km_left ** rho)
        km_left *= max(0.0, (n_total - d_total) / n_total)

        n_g = np.bincount(group_idx[at_risk], weights=w[at_risk], minlength=n_groups).astype(np.float64)
        d_g = np.bincount(group_idx[at_ev], weights=w[at_ev], minlength=n_groups).astype(np.float64)

        obs += wt * d_g
        exp += wt * d_total * (n_g / n_total)

        if n_total > 1.0:
            vf = (wt ** 2) * d_total * (n_total - d_total) / (n_total - 1.0)
            p = n_g / n_total
            var += vf * (np.diag(p) - np.outer(p, p))

    active = exp > 0.0
    n_active = int(np.sum(active))
    df = max(0, n_active - 1)
    if n_active < 2:
        return {"chisq": 0.0, "df": df, "p": 1.0, "obs": obs, "exp": exp, "var": var}

    u_act = (obs - exp)[active][1:]
    v_act = var[np.ix_(active, active)][1:, 1:]
    try:
        sol = np.linalg.solve(v_act, u_act)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(v_act) @ u_act
    chisq = max(0.0, float(u_act @ sol))
    pval = float(stats.chi2.sf(chisq, df))
    return {"chisq": chisq, "df": df, "p": pval, "obs": obs, "exp": exp, "var": var}


def _evaluate_km_at_times(
    km: dict[str, np.ndarray],
    raw_time: np.ndarray,
    raw_event: np.ndarray,
    raw_weights: np.ndarray,
    eval_times: np.ndarray,
) -> list[dict[str, Any]]:
    """Exact R `summary(survfit, times = eval_times)` evaluation (extend = FALSE)."""
    if len(raw_time) == 0:
        return []
    max_t = float(np.max(raw_time))
    km_t = km["time"]
    km_surv = km["surv"]
    km_se = _km_std_err_r_parity(km)
    km_lo = km["lower"]
    km_hi = km["upper"]
    ev_bool = raw_event.astype(bool)

    rows: list[dict[str, Any]] = []
    prev_t = -float("inf")
    for tk in eval_times:
        tk_f = float(tk)
        if tk_f > max_t + 1e-12:
            continue
        at_risk = int(round(float(np.sum(raw_weights[raw_time >= tk_f]))))
        if prev_t == -float("inf"):
            in_int = ev_bool & (raw_time <= tk_f)
        else:
            in_int = ev_bool & (raw_time > prev_t) & (raw_time <= tk_f)
        events = int(round(float(np.sum(raw_weights[in_int]))))
        prev_t = tk_f

        idx = int(np.searchsorted(km_t, tk_f, side="right")) - 1
        if idx < 0:
            s_val, se_val, lo_val, hi_val = 1.0, 0.0, 1.0, 1.0
        else:
            s_val = float(km_surv[idx])
            se_val = float(km_se[idx])  # preserve NaN if terminal surv==0!
            lo_val = safe_float(km_lo[idx])
            hi_val = safe_float(km_hi[idx])

        rows.append(
            {
                "time": tk_f,
                "atRisk": at_risk,
                "events": events,
                "survival": s_val,
                "standardError": se_val,
                "lowerCI": lo_val,
                "upperCI": hi_val,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Cached Steps (`@jasp.step(cache="auto")`)
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _fit_km_step(
    view: jasp.DatasetView,
    time_col: str,
    event_col: str,
    event_indicator: str,
    strata_cols: tuple[str, ...],
    strata_display_names: tuple[str, ...],
    weights_col: str,
) -> dict[str, Any]:
    """Validate inputs, fit per-stratum Kaplan-Meier curves, and build summary statistics."""
    df_raw = view.to_polars()
    n_orig = df_raw.height
    req_cols = [time_col, event_col, *strata_cols] + ([weights_col] if weights_col else [])
    df = df_raw.drop_nulls(subset=req_cols)

    # Also filter non-finite floats in numeric columns
    time_meta = view.column_meta(time_col) if time_col in view.columns else None
    time_unit = resolve_time_unit(time_meta, df_raw[time_col])
    time_arr = col_to_float_array(df[time_col], meta=time_meta, duration_unit=time_unit)
    ev_arr = recode_event_indicator(df[event_col], resolve_event_indicator(df_raw[event_col], event_indicator))
    w_arr = col_to_float_array(df[weights_col]) if weights_col else np.ones(len(time_arr), dtype=np.float64)

    valid_mask = (~np.isnan(time_arr)) & (~np.isnan(ev_arr)) & (~np.isnan(w_arr))
    if not bool(np.all(valid_mask)):
        keep_idx = np.where(valid_mask)[0].tolist()
        df = df[keep_idx]
        time_arr = time_arr[valid_mask]
        ev_arr = ev_arr[valid_mask]
        w_arr = w_arr[valid_mask]

    n_missing = n_orig - len(time_arr)
    if len(time_arr) == 0:
        raise ValueError("No observations remain after excluding missing values.")

    if not bool(np.all(np.isfinite(time_arr))) or bool(np.any(time_arr < 0.0)):
        raise ValueError("Time to event must contain only finite non-negative values.")

    if weights_col:
        if not bool(np.all(np.isfinite(w_arr))):
            raise ValueError("The weights variable must not contain infinite or missing values.")
        if not is_whole_number(w_arr):
            raise ValueError("The weights variable must be an integer.")
        if bool(np.any(w_arr < 1.0)):
            raise ValueError("The weights variable must be positive.")

    strata_idx, strata_labels = _build_strata_groups(df, strata_cols, strata_display_names)
    n_groups = max(1, len(strata_labels))
    has_strata = len(strata_cols) > 0

    start_time = min(0.0, float(np.min(time_arr)))
    common_end_time = float(np.max(time_arr))

    curves: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for g in range(n_groups):
        mask = strata_idx == g if has_strata else np.ones(len(time_arr), dtype=bool)
        t_g = time_arr[mask]
        e_g = ev_arr[mask]
        w_g = w_arr[mask]
        km = kaplan_meier_fit(t_g, e_g, weights=w_g, ci_level=0.95, conf_type="log", estimator="kaplan-meier")
        se_r = _km_std_err_r_parity(km)
        rmean, rmean_se = _km_rmst(
            km["time"], km["surv"], km["n_risk"], km["n_event"], start_time, common_end_time
        )
        median = _km_quantile(km["surv"], km["time"], 0.5)
        lower_ci = _km_quantile(km["lower"], km["time"], 0.5)
        upper_ci = _km_quantile(km["upper"], km["time"], 0.5)
        label = strata_labels[g] if has_strata else None

        n_tot = int(round(float(np.sum(w_g))))
        n_ev = int(round(float(np.sum(w_g[e_g.astype(bool)]))))

        row: dict[str, Any] = {
            "n": n_tot,
            "events": n_ev,
            "restrictedMean": rmean,
            "restrictedMeanSe": rmean_se,
            "median": median,
            "lowerCI": lower_ci,
            "upperCI": upper_ci,
        }
        if has_strata:
            row["strata"] = label
        summary_rows.append(row)

        curves.append(
            {
                "label": label,
                "time": km["time"],
                "n_risk": km["n_risk"],
                "n_event": km["n_event"],
                "n_censor": km["n_censor"],
                "surv": km["surv"],
                "std_err": se_r,
                "lower": km["lower"],
                "upper": km["upper"],
                "cumhaz": km["cumhaz"],
                "n_total": n_tot,
                "raw_time": t_g,
                "raw_event": e_g,
                "raw_weights": w_g,
            }
        )

    cens_rows = censoring_summary_rows("right", event=ev_arr, weights=w_arr)

    return {
        "has_strata": has_strata,
        "strata_labels": strata_labels,
        "n_groups": n_groups,
        "n_missing": n_missing,
        "time_unit": time_unit,
        "time": time_arr,
        "event": ev_arr,
        "weights": w_arr,
        "strata_idx": strata_idx,
        "curves": curves,
        "summary_rows": summary_rows,
        "censoring_rows": cens_rows,
    }


@jasp.step(cache="auto")
def _fit_survdiff_step(km_result: dict[str, Any], rho: float) -> dict[str, Any]:
    """Cached Fleming-Harrington G^rho test across strata."""
    return _survdiff_fleming_harrington(
        km_result["time"],
        km_result["event"],
        km_result["strata_idx"],
        km_result["n_groups"],
        km_result["weights"],
        rho,
    )


@jasp.step(cache="auto")
def _build_life_tables_step(
    km_result: dict[str, Any],
    steps_type: str,
    steps_number: int,
    round_steps: bool,
    steps_from: float,
    steps_size: float,
    steps_to: float,
) -> list[dict[str, Any]]:
    """Build default, quantile-step, or fixed-size life tables for each stratum."""
    eval_times: np.ndarray | None = None
    if steps_type == "quantiles":
        n_steps = max(2, int(steps_number))
        probs = np.linspace(0.0, 1.0, n_steps)
        w_int = np.round(km_result["weights"]).astype(np.int64)
        total_w = int(np.sum(w_int))
        if total_w <= 2_000_000:
            expanded = np.repeat(km_result["time"], w_int)
            ts = np.asarray(jasp_stats.r_quantile(expanded, probs, qtype=7), dtype=np.float64)
        else:
            # Memory-safe exact weighted type-7 quantile for massive frequency totals
            order = np.argsort(km_result["time"])
            t_ord = km_result["time"][order]
            cw = np.cumsum(w_int[order])
            ts_list: list[float] = []
            for p in probs:
                h = 1.0 + (total_w - 1) * float(p)
                lo_i = max(1, int(math.floor(h)))
                hi_i = min(total_w, int(math.ceil(h)))
                v_lo = float(t_ord[int(np.searchsorted(cw, lo_i, side="left"))])
                v_hi = float(t_ord[int(np.searchsorted(cw, hi_i, side="left"))])
                ts_list.append(v_lo + (h - lo_i) * (v_hi - v_lo))
            ts = np.array(ts_list, dtype=np.float64)
        if round_steps:
            ts = np.round(ts)
        eval_times = np.unique(ts)
    elif steps_type == "fixedSize":
        if steps_size <= 0.0:
            raise ValueError("Life table step size must be strictly positive.")
        if steps_to < steps_from:
            raise ValueError("Life table 'To' time must be greater than or equal to 'From'.")
        n_pts = int(math.floor((steps_to - steps_from) / steps_size + 1e-12)) + 1
        n_pts = min(n_pts, 10_000)
        ts = steps_from + np.arange(n_pts, dtype=np.float64) * steps_size
        ts = ts[ts <= steps_to + 1e-12]
        eval_times = np.unique(ts)

    tables: list[dict[str, Any]] = []
    for curve in km_result["curves"]:
        if eval_times is None:
            # Default R `summary(fit)`: rows where n_event > 0
            ev_mask = curve["n_event"] > 0.0
            rows: list[dict[str, Any]] = []
            for idx in np.where(ev_mask)[0]:
                rows.append(
                    {
                        "time": float(curve["time"][idx]),
                        "atRisk": int(round(float(curve["n_risk"][idx]))),
                        "events": int(round(float(curve["n_event"][idx]))),
                        "survival": float(curve["surv"][idx]),
                        "standardError": float(curve["std_err"][idx]),
                        "lowerCI": safe_float(curve["lower"][idx]),
                        "upperCI": safe_float(curve["upper"][idx]),
                    }
                )
        else:
            rows = _evaluate_km_at_times(
                curve,
                curve["raw_time"],
                curve["raw_event"],
                curve["raw_weights"],
                eval_times,
            )
        tables.append({"label": curve["label"], "rows": rows})
    return tables


# ---------------------------------------------------------------------------
# Shared Theme-Free Vega-Lite v6 Survival Plot Builder (`SurvivalPlot.qml`)
# ---------------------------------------------------------------------------


def _transform_survival_y(
    plot_type: str,
    surv: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, list[float] | None, float]:
    """Transform survival curves and CI bounds for Survival / Risk / CumHaz / CLogLog."""
    if plot_type == "risk":
        y = 1.0 - surv
        lo = 1.0 - upper
        hi = 1.0 - lower
        return y, lo, hi, "Risk", [0.0, 1.0], 0.0

    if plot_type == "cumulativeHazard":
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(surv > 0.0, -np.log(np.clip(surv, 1e-15, 1.0)), np.nan)
            lo = np.where(upper > 0.0, -np.log(np.clip(upper, 1e-15, 1.0)), np.nan)
            hi = np.where(lower > 0.0, -np.log(np.clip(lower, 1e-15, 1.0)), np.nan)
        return y, lo, hi, "Cumulative Hazard", None, 0.0

    if plot_type == "complementaryLogLog":
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where((surv > 0.0) & (surv < 1.0), np.log(-np.log(surv)), np.nan)
            lo = np.where((upper > 0.0) & (upper < 1.0), np.log(-np.log(upper)), np.nan)
            hi = np.where((lower > 0.0) & (lower < 1.0), np.log(-np.log(lower)), np.nan)
        return y, lo, hi, "Complementary Log-Log", None, float("nan")

    # Default: "survival"
    return surv.copy(), lower.copy(), upper.copy(), "Survival Probability", [0.0, 1.0], 1.0


def survival_plot_title(plot_type: str) -> str:
    return {
        "survival": "Survival Plot",
        "risk": "Risk Plot",
        "cumulativeHazard": "Cumulative Hazard Plot",
        "complementaryLogLog": "Complementary Log-Log Plot",
    }.get(plot_type, "Survival Plot")


def build_survival_plot(
    curves: Sequence[dict[str, Any]],
    *,
    plot_type: str = "survival",
    plot_ci: bool = True,
    plot_risk_table: bool = False,
    risk_number_at_risk: bool = True,
    risk_cum_events: bool = True,
    risk_cum_censored: bool = False,
    risk_interval_events: bool = False,
    risk_interval_censored: bool = False,
    risk_single_line: bool = False,
    plot_add_quantile: bool = False,
    plot_add_quantile_value: float = 0.5,
    plot_legend: str = "bottom",
    color_palette: str = "colorblind",
    strata_title: str = "Strata",
    show_censor_marks: bool = True,
    time_unit: str | None = None,
    width: int = 460,
    height: int = 320,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart:
    """Build a theme-free Vega-Lite v6 survival plot with optional CI, censor marks, quantiles & risk table."""
    has_strata = len(curves) > 1 or (len(curves) == 1 and curves[0].get("label") is not None)
    strata_order = [str(c["label"]) for c in curves if c.get("label") is not None]
    is_cloglog = plot_type == "complementaryLogLog"
    x_title = format_time_label("Time (log scale)" if is_cloglog else "Time", time_unit)
    time_tt_title = format_time_label("Time", time_unit)
    cens_tt_title = format_time_label("Censored Time", time_unit)

    step_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    censor_rows: list[dict[str, Any]] = []
    quantile_drop_rows: list[dict[str, Any]] = []

    all_x: list[float] = []
    all_est_y: list[float] = []
    all_ci_y: list[float] = []

    for c in curves:
        lbl = str(c["label"]) if c.get("label") is not None else "All"
        t = np.asarray(c["time"], dtype=np.float64)
        s = np.asarray(c["surv"], dtype=np.float64)
        lo = np.asarray(c["lower"], dtype=np.float64)
        hi = np.asarray(c["upper"], dtype=np.float64)
        nc = np.asarray(c.get("n_censor", np.zeros_like(t)), dtype=np.float64)
        if len(t) == 0:
            continue

        y, y_lo, y_hi, y_title, y_domain, baseline = _transform_survival_y(plot_type, s, lo, hi)

        if not is_cloglog:
            if float(t[0]) > 0.0:
                t_ext = np.concatenate([[0.0], t])
                y_ext = np.concatenate([[baseline], y])
                lo_ext = np.concatenate([[baseline], y_lo])
                hi_ext = np.concatenate([[baseline], y_hi])
            else:
                t_ext, y_ext, lo_ext, hi_ext = t, y, y_lo, y_hi
        else:
            valid = (t > 0.0) & np.isfinite(y)
            t_ext = t[valid]
            y_ext = y[valid]
            lo_ext = y_lo[valid]
            hi_ext = y_hi[valid]

        for ti, yi, loi, hii in zip(t_ext, y_ext, lo_ext, hi_ext):
            if not (math.isfinite(float(ti)) and math.isfinite(float(yi))):
                continue
            tf, yf = float(ti), float(yi)
            all_x.append(tf)
            all_est_y.append(yf)
            step_rows.append({"time": tf, "y": yf, "strata": lbl})
            if plot_ci and math.isfinite(float(loi)) and math.isfinite(float(hii)):
                lof, hif = float(loi), float(hii)
                all_ci_y.extend([lof, hif])
                ci_rows.append({"time": tf, "y_lo": lof, "y_hi": hif, "strata": lbl})

        if show_censor_marks and len(nc) == len(t):
            for ti, yi, nci in zip(t, y, nc):
                if nci > 0.0 and math.isfinite(float(ti)) and math.isfinite(float(yi)):
                    if is_cloglog and float(ti) <= 0.0:
                        continue
                    censor_rows.append({"time": float(ti), "y": float(yi), "strata": lbl})

        if plot_add_quantile and 0.0 < plot_add_quantile_value < 1.0:
            q_time = _km_quantile(s, t, 1.0 - plot_add_quantile_value)
            if q_time is not None and math.isfinite(q_time) and (not is_cloglog or q_time > 0.0):
                quantile_drop_rows.append({"time": float(q_time), "strata": lbl})

    _, _, _, y_title, y_domain, _ = _transform_survival_y(
        plot_type, np.array([0.5]), np.array([0.4]), np.array([0.6])
    )

    if not step_rows:
        return (
            alt.Chart(pl.DataFrame({"time": [0.0], "y": [0.0]}))
            .mark_point(opacity=0.0, clip=True)
            .encode(x=alt.X("time:Q", title=x_title), y=alt.Y("y:Q", title=y_title))
            .properties(width=width, height=height)
        )

    # Determine clean axis domains (trimming wild CI tails for unbounded plots like Classic .saPlotEstimateRange)
    x_min = min(all_x) if is_cloglog else min(0.0, min(all_x))
    x_max = max(all_x) if all_x else 1.0
    if x_max <= x_min:
        x_max = x_min + 1.0
    x_ticks = None if is_cloglog else jg.pretty_breaks(x_min, x_max, n=6)
    x_dom = [x_min, x_max] if is_cloglog else [min(x_min, x_ticks[0]), max(x_max, x_ticks[-1])]

    if y_domain is not None:
        y_dom: list[float] | None = y_domain
    else:
        est_lo, est_hi = min(all_est_y), max(all_est_y)
        span = max(est_hi - est_lo, abs(est_hi) * 0.25, 0.5)
        if all_ci_y:
            ci_hi = float(np.quantile(all_ci_y, 0.95))
            ci_lo = float(np.quantile(all_ci_y, 0.025)) if is_cloglog else 0.0
            lo_lim = min(est_lo, max(min(all_ci_y), min(ci_lo, est_lo - 0.25 * span))) if is_cloglog else 0.0
            hi_lim = max(est_hi, min(max(all_ci_y), max(ci_hi, est_hi + 0.25 * span)))
        else:
            lo_lim = est_lo - 0.1 * span if is_cloglog else 0.0
            hi_lim = est_hi + 0.1 * span
        y_dom = [lo_lim, hi_lim] if hi_lim > lo_lim else [lo_lim, lo_lim + 1.0]

    x_scale = alt.Scale(type="log", domain=x_dom) if is_cloglog else alt.Scale(domain=x_dom, nice=False)
    y_scale = alt.Scale(domain=y_dom)
    x_axis = alt.Axis(values=x_ticks) if x_ticks is not None else alt.Axis()

    palette = jg.resolve_palette(color_palette) if has_strata else None
    if has_strata:
        leg = None if plot_legend == "none" else alt.Legend(orient=plot_legend, title=strata_title)
        if palette:
            pal_vals = [palette[i % len(palette)] for i in range(len(strata_order))]
            color_scale = alt.Scale(domain=strata_order, range=pal_vals)
        else:
            color_scale = alt.Scale(domain=strata_order)
        color_enc = alt.Color("strata:N", sort=strata_order, scale=color_scale, legend=leg)
        fill_enc = alt.Fill("strata:N", sort=strata_order, scale=color_scale, legend=leg)
    else:
        color_enc = None
        fill_enc = None

    layers: list[alt.Chart] = []

    if plot_ci and ci_rows:
        df_ci = pl.DataFrame(ci_rows)
        if y_dom is not None:
            df_ci = df_ci.with_columns(
                pl.col("y_lo").clip(y_dom[0], y_dom[1]),
                pl.col("y_hi").clip(y_dom[0], y_dom[1]),
            )
        ci_enc: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale, axis=x_axis),
            "y": alt.Y("y_lo:Q", title=y_title, scale=y_scale),
            "y2": alt.Y2("y_hi:Q"),
        }
        if fill_enc is not None:
            ci_enc["fill"] = fill_enc
        layers.append(
            alt.Chart(df_ci)
            .mark_area(interpolate="step-after", opacity=0.18, clip=True)
            .encode(**ci_enc)
        )

    df_step = pl.DataFrame(step_rows)
    line_enc: dict[str, Any] = {
        "x": alt.X("time:Q", title=x_title, scale=x_scale, axis=x_axis),
        "y": alt.Y("y:Q", title=y_title, scale=y_scale),
        "tooltip": [
            alt.Tooltip("strata:N", title=strata_title) if has_strata else alt.Tooltip("time:Q", title=time_tt_title, format=".3f"),
            alt.Tooltip("time:Q", title=time_tt_title, format=".3f"),
            alt.Tooltip("y:Q", title=y_title, format=".4f"),
        ],
    }
    if color_enc is not None:
        line_enc["color"] = color_enc
    layers.append(
        alt.Chart(df_step)
        .mark_line(interpolate="step-after", strokeWidth=2, clip=True)
        .encode(**line_enc)
    )

    if censor_rows:
        df_cens = pl.DataFrame(censor_rows)
        cens_enc: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale, axis=x_axis),
            "y": alt.Y("y:Q", title=y_title, scale=y_scale),
            "tooltip": [
                alt.Tooltip("time:Q", title=cens_tt_title, format=".3f"),
                alt.Tooltip("y:Q", title=y_title, format=".4f"),
            ],
        }
        if color_enc is not None:
            cens_enc["color"] = alt.Color("strata:N", sort=strata_order, scale=color_scale, legend=leg)
        layers.append(
            alt.Chart(df_cens)
            .mark_point(shape="cross", size=45, strokeWidth=1.5, clip=True)
            .encode(**cens_enc)
        )

    if plot_add_quantile and 0.0 < plot_add_quantile_value < 1.0:
        p = float(plot_add_quantile_value)
        q_y = {
            "survival": 1.0 - p,
            "risk": p,
            "cumulativeHazard": -math.log1p(-p),
            "complementaryLogLog": math.log(-math.log1p(-p)),
        }.get(plot_type, 1.0 - p)
        if math.isfinite(q_y):
            df_qrule = pl.DataFrame({"y": [q_y]})
            layers.append(
                alt.Chart(df_qrule)
                .mark_rule(strokeDash=[4, 4], opacity=0.55, clip=True)
                .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
            )
            if quantile_drop_rows:
                y_base = y_dom[0] if y_dom is not None else 0.0
                df_qdrop = pl.DataFrame(
                    [{"time": r["time"], "y0": y_base, "y1": q_y, "strata": r["strata"]} for r in quantile_drop_rows]
                )
                layers.append(
                    alt.Chart(df_qdrop)
                    .mark_rule(strokeDash=[4, 4], opacity=0.55, clip=True)
                    .encode(
                        x=alt.X("time:Q", title=x_title, scale=x_scale, axis=x_axis),
                        y=alt.Y("y0:Q", title=y_title, scale=y_scale),
                        y2=alt.Y2("y1:Q"),
                    )
                )

    main_chart = alt.layer(*layers).properties(width=width, height=height)

    # Optional Risk Table track below survival plot (aligned on exact x_ticks!)
    if plot_risk_table and not is_cloglog and x_ticks is not None:
        metrics: list[tuple[str, str]] = []
        if risk_number_at_risk:
            metrics.append(("n_risk", "At Risk"))
        if risk_cum_events:
            metrics.append(("cum_event", "Cum. Events"))
        if risk_cum_censored:
            metrics.append(("cum_censor", "Cum. Censored"))
        if risk_interval_events:
            metrics.append(("int_event", "Events"))
        if risk_interval_censored:
            metrics.append(("int_censor", "Censored"))

        if metrics:
            risk_rows: list[dict[str, Any]] = []
            row_order: list[str] = []
            for c in curves:
                lbl = str(c["label"]) if c.get("label") is not None else "All"
                rt = np.asarray(c.get("raw_time", c["time"]), dtype=np.float64)
                re_v = np.asarray(c.get("raw_event", np.zeros_like(rt)), dtype=np.float64)
                rw = np.asarray(c.get("raw_weights", np.ones_like(rt)), dtype=np.float64)
                ev_b = re_v.astype(bool)

                # If raw_time wasn't provided (e.g., Cox adjusted survfit), compute from curve summary arrays
                has_raw = "raw_time" in c
                km_t = np.asarray(c["time"], dtype=np.float64)
                km_nr = np.asarray(c["n_risk"], dtype=np.float64)
                km_ne = np.asarray(c["n_event"], dtype=np.float64)
                km_nc = np.asarray(c["n_censor"], dtype=np.float64)
                n_total = int(c.get("n_total", int(round(float(km_nr[0]))) if len(km_nr) > 0 else 0))

                prev_tk = -float("inf")
                for tk in x_ticks:
                    tk_f = float(tk)
                    if has_raw:
                        nr_v = int(round(float(np.sum(rw[rt >= tk_f]))))
                        ce_v = int(round(float(np.sum(rw[ev_b & (rt <= tk_f)]))))
                        cc_v = int(round(float(np.sum(rw[(~ev_b) & (rt <= tk_f)]))))
                        if prev_tk == -float("inf"):
                            ie_v = ce_v
                            ic_v = cc_v
                        else:
                            ie_v = int(round(float(np.sum(rw[ev_b & (rt > prev_tk) & (rt <= tk_f)]))))
                            ic_v = int(round(float(np.sum(rw[(~ev_b) & (rt > prev_tk) & (rt <= tk_f)]))))
                    else:
                        idx = int(np.searchsorted(km_t, tk_f, side="left"))
                        nr_v = int(round(float(km_nr[idx]))) if idx < len(km_nr) else 0
                        if tk_f <= 0.0 and len(km_t) > 0 and km_t[0] > 0.0:
                            nr_v = n_total
                        ce_v = int(round(float(np.sum(km_ne[km_t <= tk_f]))))
                        cc_v = int(round(float(np.sum(km_nc[km_t <= tk_f]))))
                        if prev_tk == -float("inf"):
                            ie_v, ic_v = ce_v, cc_v
                        else:
                            ie_v = int(round(float(np.sum(km_ne[(km_t > prev_tk) & (km_t <= tk_f)]))))
                            ic_v = int(round(float(np.sum(km_nc[(km_t > prev_tk) & (km_t <= tk_f)]))))
                    prev_tk = tk_f

                    vals_map = {
                        "n_risk": nr_v,
                        "cum_event": ce_v,
                        "cum_censor": cc_v,
                        "int_event": ie_v,
                        "int_censor": ic_v,
                    }
                    if risk_single_line:
                        row_lbl = lbl if has_strata else "/".join(m_lbl for _, m_lbl in metrics)
                        if row_lbl not in row_order:
                            row_order.append(row_lbl)
                        txt = ", ".join(str(vals_map[k]) for k, _ in metrics)
                        risk_rows.append({"time": tk_f, "row": row_lbl, "text": txt})
                    else:
                        for k, m_lbl in metrics:
                            row_lbl = f"{lbl} — {m_lbl}" if has_strata else m_lbl
                            if row_lbl not in row_order:
                                row_order.append(row_lbl)
                            risk_rows.append({"time": tk_f, "row": row_lbl, "text": str(vals_map[k])})

            if risk_rows:
                df_risk = pl.DataFrame(risk_rows)
                risk_height = max(44, 22 * len(row_order))
                risk_chart = (
                    alt.Chart(df_risk)
                    .mark_text(fontSize=11, clip=True)
                    .encode(
                        x=alt.X("time:Q", title=None, scale=x_scale, axis=alt.Axis(values=x_ticks, labels=False, ticks=False, domain=False)),
                        y=alt.Y("row:N", sort=row_order, title=None, axis=alt.Axis(domain=False, ticks=False)),
                        text="text:N",
                    )
                    .properties(width=width, height=risk_height)
                )
                return alt.vconcat(main_chart, risk_chart, spacing=6)

    return main_chart


# ---------------------------------------------------------------------------
# Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("NonParametricSurvivalAnalysis", options_model=NonParametricSurvivalOptions)
def non_parametric_survival_analysis(data: jasp.Dataset, opts: NonParametricSurvivalOptions) -> jasp.Report:
    """NEO JASP Non-Parametric Survival Analysis (Kaplan-Meier)."""
    report = jasp.Report()

    ready = bool(opts.time_to_event) and bool(opts.event_status)
    has_strata = len(opts.strata) > 0
    any_tests = opts.tests_log_rank or opts.tests_peto_and_peto or opts.tests_flemming_harrington

    # Empty / waiting placeholder tables matching Classic JASP structure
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
        summary_cols = ([jasp.TableColumn(key="strata", label="Strata", type="string")] if has_strata else []) + [
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="events", label="Events", type="int"),
            jasp.TableColumn(key="restrictedMean", label="Restricted Mean", type="number"),
            jasp.TableColumn(key="restrictedMeanSe", label="Standard Error", type="number"),
            jasp.TableColumn(key="median", label="Median Survival", type="number"),
            jasp.TableColumn(key="lowerCI", label="Lower", type="number", overtitle="95% CI"),
            jasp.TableColumn(key="upperCI", label="Upper", type="number", overtitle="95% CI"),
        ]
        report.table("summary_table", "Kaplan-Meier Summary Table", columns=summary_cols, rows=[])
        if any_tests:
            fn = [jasp.Footnote(id="fn_need_strata", text="At least one strata needs to be specified.")] if not has_strata else []
            report.table(
                "tests_table",
                "Tests Table",
                columns=[
                    jasp.TableColumn(key="test", label="Test", type="string"),
                    jasp.TableColumn(key="chiSqr", label="Chi Square", type="number"),
                    jasp.TableColumn(key="df", label="df", type="int"),
                    jasp.TableColumn(key="p", label="p", type="pvalue"),
                ],
                rows=[],
                footnotes=fn,
            )
        return report

    # Select ONLY needed columns so edits to unrelated columns hit CAS
    selected_cols = list(
        dict.fromkeys([opts.time_to_event, opts.event_status, *opts.strata] + ([opts.weights] if opts.weights else []))
    )
    view = data.select(selected_cols)
    strata_display = tuple(decode_col(data, col) for col in opts.strata)

    try:
        km_res = _fit_km_step(
            view,
            opts.time_to_event,
            opts.event_status,
            opts.event_indicator,
            tuple(opts.strata),
            strata_display,
            opts.weights,
        )
    except Exception as exc:
        report.callout("km_error", str(exc), level="error", title="Kaplan-Meier Error")
        return report

    # 1. Censoring Summary Table
    if opts.censoring_summary:
        report.table(
            "censoring_summary",
            "Censoring Summary",
            columns=[
                jasp.TableColumn(key="type", label="", type="string"),
                jasp.TableColumn(key="count", label="Count", type="int"),
            ],
            rows=km_res["censoring_rows"],
        )

    time_unit = km_res.get("time_unit")

    # 2. Kaplan-Meier Summary Table
    summary_cols = ([jasp.TableColumn(key="strata", label="Strata", type="string")] if has_strata else []) + [
        jasp.TableColumn(key="n", label="N", type="int"),
        jasp.TableColumn(key="events", label="Events", type="int"),
        jasp.TableColumn(key="restrictedMean", label=format_time_label("Restricted Mean", time_unit), type="number"),
        jasp.TableColumn(key="restrictedMeanSe", label="Standard Error", type="number"),
        jasp.TableColumn(key="median", label=format_time_label("Median Survival", time_unit), type="number"),
        jasp.TableColumn(key="lowerCI", label="Lower", type="number", overtitle="95% CI"),
        jasp.TableColumn(key="upperCI", label="Upper", type="number", overtitle="95% CI"),
    ]
    summary_footnotes: list[jasp.Footnote] = []
    if km_res["n_missing"] > 0:
        summary_footnotes.append(
            jasp.Footnote(
                id="fn_missing_obs",
                text=f"{km_res['n_missing']} observations omitted due to missing values.",
            )
        )
    report.table(
        "summary_table",
        "Kaplan-Meier Summary Table",
        columns=summary_cols,
        rows=km_res["summary_rows"],
        footnotes=summary_footnotes,
    )

    # 3. Hypothesis Tests Table (Log-rank, Peto & Peto, Fleming-Harrington)
    if any_tests:
        test_rows: list[dict[str, Any]] = []
        test_footnotes: list[jasp.Footnote] = []
        if not has_strata:
            test_footnotes.append(
                jasp.Footnote(id="fn_need_strata", text="At least one strata needs to be specified.")
            )
        else:
            test_specs: list[tuple[bool, str, float]] = [
                (opts.tests_log_rank, "Log-rank (Mantel-Haenszel)", 0.0),
                (opts.tests_peto_and_peto, "Peto and Peto", 1.0),
                (
                    opts.tests_flemming_harrington,
                    "Flemming-Harrington",
                    float(opts.tests_flemming_harrington_rho),
                ),
            ]
            for enabled, label, rho in test_specs:
                if not enabled:
                    continue
                try:
                    res = _fit_survdiff_step(km_res, rho)
                    test_rows.append(
                        {
                            "test": label,
                            "chiSqr": res["chisq"],
                            "df": res["df"],
                            "p": res["p"],
                        }
                    )
                except Exception as exc:
                    test_footnotes.append(jasp.Footnote(id=slug(f"fn_test_{label}"), text=f"Warning: {exc}"))

        report.table(
            "tests_table",
            "Tests Table",
            columns=[
                jasp.TableColumn(key="test", label="Test", type="string"),
                jasp.TableColumn(key="chiSqr", label="Chi Square", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=test_rows,
            footnotes=test_footnotes,
        )

    # 4. Survival Plot
    if opts.plot:
        strata_title = ", ".join(strata_display) if strata_display else "Strata"
        chart = build_survival_plot(
            km_res["curves"],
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
            show_censor_marks=True,
            time_unit=time_unit,
        )
        report.plot(
            "survival_plot",
            survival_plot_title(opts.plot_type),
            chart,
            width=max(320, opts.plot_width or 480),
            height=max(240, opts.plot_height or 320),
        )

    # 5. Life Table(s)
    if opts.life_table:
        life_cols = [
            jasp.TableColumn(key="time", label=format_time_label("Time", time_unit), type="number"),
            jasp.TableColumn(key="atRisk", label="At Risk", type="int"),
            jasp.TableColumn(key="events", label="Events", type="int"),
            jasp.TableColumn(key="survival", label="Survival", type="number"),
            jasp.TableColumn(key="standardError", label="Standard Error", type="number"),
            jasp.TableColumn(key="lowerCI", label="Lower", type="number", overtitle="95% CI"),
            jasp.TableColumn(key="upperCI", label="Upper", type="number", overtitle="95% CI"),
        ]
        try:
            life_tables = _build_life_tables_step(
                km_res,
                opts.life_table_steps_type,
                opts.life_table_steps_number,
                opts.life_table_round_steps,
                opts.life_table_steps_from,
                opts.life_table_steps_size,
                opts.life_table_steps_to,
            )
            sub = jasp.Report()
            if not has_strata:
                sub.table("life_table_main", "Life Table", columns=life_cols, rows=life_tables[0]["rows"])
            else:
                for idx, lt in enumerate(life_tables, start=1):
                    sub.table(
                        slug(f"life_table_{idx}"),
                        str(lt["label"]),
                        columns=life_cols,
                        rows=lt["rows"],
                    )
            report.section("life_table_section", "Life Table", sub.to_document().nodes)
        except Exception as exc:
            report.callout("life_table_error", str(exc), level="error", title="Life Table Error")

    return report
