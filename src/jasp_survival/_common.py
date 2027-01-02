"""Shared Survival, flexsurv-parity distributions, censoring, KM/Turnbull, and NEO export helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl
from scipy import integrate, optimize, special, stats

import jasp
import jasp_graphs as jg


# ---------------------------------------------------------------------------
# Numeric conversion & D11 helpers
# ---------------------------------------------------------------------------


def safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    if math.isinf(f):
        return f
    return f


def decode_col(data: jasp.Dataset | None, col: str) -> str:
    if not col:
        return ""
    if data is not None:
        try:
            return str(data.display_name(col))
        except Exception:
            pass
    return jg.decode_label(col)


def slug(text: str) -> str:
    return jasp.slug_node_id(text)


_DURATION_UNIT_US: dict[str, float] = {
    "ns": 1e-3,
    "us": 1.0,
    "ms": 1e3,
    "s": 1e6,
    "min": 60.0 * 1e6,
    "h": 3600.0 * 1e6,
    "d": 86400.0 * 1e6,
}

_TIME_UNIT_TO_US: dict[str, float] = {
    "ns": 1e-3,
    "us": 1.0,
    "ms": 1e3,
}


def _duration_max_abs_us(series: pl.Series | None) -> float:
    if series is None or not isinstance(series.dtype, pl.Duration):
        return 0.0
    tu = getattr(series.dtype, "time_unit", "us") or "us"
    scale = _TIME_UNIT_TO_US.get(tu, 1.0)
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return 0.0
    arr = non_null.cast(pl.Int64).cast(pl.Float64).to_numpy(writable=False)
    fin = arr[np.isfinite(arr)]
    return float(np.max(np.abs(fin)) * scale) if len(fin) > 0 else 0.0


def resolve_time_unit(meta: jasp.ColumnMeta | None, series: pl.Series | None = None) -> str | None:
    """Resolve display/conversion unit for a survival time column (`Duration` or `unit_label`).

    Returns `None` for plain numeric columns so existing outputs remain 100% unchanged.
    """
    is_dur_series = series is not None and isinstance(series.dtype, pl.Duration)
    if meta is not None:
        raw_du = (meta.duration_unit or "").strip().lower()
        if raw_du in _DURATION_UNIT_US:
            return raw_du
        if meta.data_type == "duration" or is_dur_series:
            return "d" if _duration_max_abs_us(series) >= _DURATION_UNIT_US["d"] else "s"
        raw_ul = (meta.unit_label or "").strip()
        if raw_ul:
            return raw_ul
    if is_dur_series:
        return "d" if _duration_max_abs_us(series) >= _DURATION_UNIT_US["d"] else "s"
    return None


def resolve_time_unit_for_columns(
    data: jasp.Dataset | jasp.DatasetView | None,
    df: pl.DataFrame | None,
    *cols: str,
) -> str | None:
    """Resolve a single consistent time unit across one or more survival time columns."""
    valid_cols = [c for c in cols if c]
    if not valid_cols:
        return None
    metas: list[tuple[str, jasp.ColumnMeta | None]] = []
    for c in valid_cols:
        m: jasp.ColumnMeta | None = None
        if data is not None and c in data.columns:
            try:
                m = data.column_meta(c)
            except Exception:
                m = None
        metas.append((c, m))
    # 1. Explicit fixed duration_unit takes priority
    for _, m in metas:
        if m is not None:
            raw_du = (m.duration_unit or "").strip().lower()
            if raw_du in _DURATION_UNIT_US:
                return raw_du
    # 2. Any native Duration column: choose consistent "d" vs "s" across all provided columns
    has_duration = False
    max_us = 0.0
    for c, m in metas:
        ser = df[c] if (df is not None and c in df.columns) else None
        if (m is not None and m.data_type == "duration") or (ser is not None and isinstance(ser.dtype, pl.Duration)):
            has_duration = True
            max_us = max(max_us, _duration_max_abs_us(ser))
    if has_duration:
        return "d" if max_us >= _DURATION_UNIT_US["d"] else "s"
    # 3. Semantic unit_label on numeric time column
    for _, m in metas:
        if m is not None and m.unit_label and m.unit_label.strip():
            return m.unit_label.strip()
    return None


def format_time_label(base: str, unit: str | None) -> str:
    """Append `(<unit>)` to a time axis/table label when `unit` is set."""
    if not unit:
        return base
    if f"({unit})" in base or f"({unit}," in base:
        return base
    if base.endswith(" (log scale)"):
        stem = base[: -len(" (log scale)")]
        return f"{stem} ({unit}, log scale)"
    return f"{base} ({unit})"


def col_to_float_array(
    series: pl.Series,
    *,
    meta: jasp.ColumnMeta | None = None,
    duration_unit: str | None = None,
) -> np.ndarray:
    """Convert a Polars Series (`Float`, `Int`, `Decimal`, `Duration`, `Boolean`, or string) to `float64`."""
    dtype = series.dtype
    if isinstance(dtype, pl.Duration):
        unit = (duration_unit or "").strip().lower()
        if unit not in _DURATION_UNIT_US:
            unit = resolve_time_unit(meta, series) or "s"
        tu = getattr(dtype, "time_unit", "us") or "us"
        to_us = _TIME_UNIT_TO_US.get(tu, 1.0)
        div_us = _DURATION_UNIT_US.get(unit, 1e6)
        raw_num = np.array(series.cast(pl.Int64).cast(pl.Float64).to_numpy(writable=False), dtype=np.float64, copy=True)
        return raw_num * (to_us / div_us)
    return np.array(jasp.series_to_numeric(series).to_numpy(writable=False), dtype=np.float64, copy=True)


def col_to_str_list(series: pl.Series) -> list[str | None]:
    if isinstance(series.dtype, pl.Duration):
        return [None if v is None else str(v) for v in series.to_list()]
    return [None if (v is None or v == "") else v for v in jasp.series_to_factor_labels(series)]


def factor_codes_and_levels(series: pl.Series) -> tuple[np.ndarray, list[str]]:
    """Return `(codes, ordered_levels)` in exact `jasp.factor_levels` order without Python row loops."""
    n = series.len()
    if n == 0:
        return np.empty(0, dtype=np.int64), []

    dtype = series.dtype
    levels = jasp.factor_levels(series)

    # Fast vectorized Polars path for String / Enum / Categorical / Integer dtypes
    if (
        isinstance(dtype, (pl.Enum, pl.Categorical))
        or dtype == pl.String
        or dtype.is_integer()
    ):
        s_str = series.cast(pl.String).fill_null("")
        present_list = s_str.unique(maintain_order=True).to_list()
        present = set(present_list)
        ordered = [lv for lv in levels if lv in present]
        ordered_set = set(ordered)
        for v in present_list:
            if v not in ordered_set:
                ordered.append(v)
                ordered_set.add(v)
        if not ordered:
            return np.zeros(n, dtype=np.int64), []
        codes = s_str.cast(pl.Enum(ordered)).to_physical().to_numpy(writable=False).astype(np.int64, copy=True)
        return codes, ordered

    # Fallback preserving exact `format_level_value` / Duration formatting for Float/Bool/Duration/Date
    raw = col_to_str_list(series)
    vals = ["" if v is None else str(v) for v in raw]
    present = set(vals)
    ordered = [lv for lv in levels if lv in present]
    ordered_set = set(ordered)
    for v in vals:
        if v not in ordered_set:
            ordered.append(v)
            ordered_set.add(v)
    lvl_to_idx = {lv: idx for idx, lv in enumerate(ordered)}
    codes = np.array([lvl_to_idx[v] for v in vals], dtype=np.int64)
    return codes, ordered


def recode_event_indicator(series: pl.Series, indicator: Any) -> np.ndarray:
    """Recode an event status column against `eventIndicator` (handles int/float/string/bool cleanly)."""
    ind_str = str(indicator).strip() if indicator is not None else "1"
    try:
        ind_num: float | None = float(ind_str)
    except ValueError:
        ind_num = None

    dtype = series.dtype
    if dtype == pl.Boolean:
        is_null = series.is_null().to_numpy()
        vals = series.fill_null(False).to_numpy()
        il = ind_str.lower()
        if il in ("true", "1", "1.0"):
            match = vals
        elif il in ("false", "0", "0.0"):
            match = ~vals
        else:
            match = np.where(vals, "True" == ind_str, "False" == ind_str)
        return np.where(is_null, np.nan, np.where(match, 1.0, 0.0)).astype(np.float64)

    if dtype.is_numeric():
        arr = series.cast(pl.Float64).fill_null(float("nan")).to_numpy(writable=False)
        is_na = np.isnan(arr)
        if ind_num is not None:
            match = arr == ind_num
            return np.where(is_na, np.nan, np.where(match, 1.0, 0.0)).astype(np.float64)
        return np.where(is_na, np.nan, 0.0).astype(np.float64)

    if isinstance(dtype, (pl.Enum, pl.Categorical)) or dtype == pl.String:
        s_str = series.cast(pl.String).str.strip_chars()
        is_null = s_str.is_null().to_numpy()
        exact_match = (s_str == ind_str).fill_null(False).to_numpy()
        if ind_num is not None and not math.isnan(ind_num):
            num_match = (s_str.cast(pl.Float64, strict=False) == ind_num).fill_null(False).to_numpy()
            match = exact_match | num_match
        else:
            match = exact_match
        return np.where(is_null, np.nan, np.where(match, 1.0, 0.0)).astype(np.float64)

    raw = series.to_list()
    out = np.full(len(raw), np.nan, dtype=np.float64)
    for i, v in enumerate(raw):
        if v is None:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        if isinstance(v, bool):
            if ind_str.lower() in ("true", "1", "1.0"):
                out[i] = 1.0 if v else 0.0
            elif ind_str.lower() in ("false", "0", "0.0"):
                out[i] = 1.0 if (not v) else 0.0
            else:
                out[i] = 1.0 if str(v) == ind_str else 0.0
            continue
        s = str(v).strip()
        if s == ind_str:
            out[i] = 1.0
            continue
        if ind_num is not None:
            try:
                if float(s) == ind_num:
                    out[i] = 1.0
                    continue
            except ValueError:
                pass
        out[i] = 0.0
    return out


def is_whole_number(arr: np.ndarray, tol: float = 1e-8) -> bool:
    return bool(np.all(np.isfinite(arr)) and np.all(np.abs(arr - np.round(arr)) < tol))


def resolve_primary_dataset(datasets: jasp.Dataset | Mapping[str, jasp.Dataset] | None) -> jasp.Dataset | None:
    if datasets is None:
        return None
    if isinstance(datasets, jasp.Dataset):
        return datasets
    if "data" in datasets:
        return datasets["data"]
    return next(iter(datasets.values()), None)


# ---------------------------------------------------------------------------
# Censoring Summary Helper
# ---------------------------------------------------------------------------


def censoring_summary_rows(
    censoring_type: str,
    *,
    event: np.ndarray | None = None,
    t_start: np.ndarray | None = None,
    t_end: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute Classic JASP `Censoring Summary` table rows."""
    if censoring_type in ("right", "left", "counting"):
        assert event is not None
        w = np.ones(len(event), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        ev = np.asarray(event, dtype=bool)
        return [
            {"type": "Events", "count": int(round(float(np.sum(w[ev]))))},
            {"type": "Censored", "count": int(round(float(np.sum(w[~ev]))))},
        ]
    # interval
    assert t_start is not None and t_end is not None
    w = np.ones(len(t_start), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    left_na = ~np.isfinite(t_start)
    right_na = ~np.isfinite(t_end)
    both_fin = (~left_na) & (~right_na)
    exact = both_fin & (t_start == t_end)
    interval = both_fin & (t_start != t_end)
    return [
        {"type": "Events", "count": int(round(float(np.sum(w[exact]))))},
        {"type": "Left censored", "count": int(round(float(np.sum(w[left_na & ~right_na]))))},
        {"type": "Right censored", "count": int(round(float(np.sum(w[right_na & ~left_na]))))},
        {"type": "Interval censored", "count": int(round(float(np.sum(w[interval]))))},
    ]


# ---------------------------------------------------------------------------
# NEO Output Column Helper (replaces Classic createJaspColumn)
# ---------------------------------------------------------------------------


def emit_aligned_output_columns(
    report: jasp.Report,
    target_dataset: jasp.Dataset,
    raw_row_ids: Sequence[int] | np.ndarray,
    kept_indices: Sequence[int] | np.ndarray,
    columns: Sequence[dict[str, Any]],
) -> list[str]:
    """Emit row-aligned NEO `output_column` entries onto `target_dataset`.

    Each item in `columns` is `{name: str, values: Sequence[Any], type: "scale"|"nominal"}`.
    Returns warning messages for any non-finite values replaced with None.
    """
    row_id_list = raw_row_ids.tolist() if isinstance(raw_row_ids, np.ndarray) else list(raw_row_ids)
    kept_list = kept_indices.tolist() if isinstance(kept_indices, np.ndarray) else list(kept_indices)
    n_orig = len(row_id_list)
    messages: list[str] = []
    seen_names: set[str] = set()

    for rec in columns:
        name = str(rec["name"]).strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        vals = rec["values"]
        col_type = "nominal" if rec.get("type") == "nominal" else "scale"
        if len(vals) != len(kept_list):
            messages.append(f"{name}: length mismatch aligning exported values.")
            continue

        aligned: list[Any] = [None] * n_orig
        had_nonfinite = False
        for pos, orig_idx in enumerate(kept_list):
            v = vals[pos]
            if col_type == "nominal":
                aligned[orig_idx] = None if v is None else str(v)
            else:
                if v is None:
                    aligned[orig_idx] = None
                else:
                    fv = float(v)
                    if math.isfinite(fv):
                        aligned[orig_idx] = fv
                    else:
                        aligned[orig_idx] = None
                        had_nonfinite = True

        if had_nonfinite:
            messages.append(f"{name}: non-finite values were exported as missing.")

        report.output_column(
            slug(f"export_{name}"),
            name=name,
            values=aligned,
            target=target_dataset,
            row_ids=row_id_list,
            column_type=col_type,  # type: ignore[arg-type]
            commit="auto",
        )
    return messages


# ---------------------------------------------------------------------------
# All 10 flexsurv Parametric Survival Distributions (Exact Parity)
# ---------------------------------------------------------------------------

QML_TO_FLEXSURV: dict[str, str] = {
    "exponential": "exp",
    "exp": "exp",
    "weibull": "weibull",
    "logNormal": "lnorm",
    "lnorm": "lnorm",
    "logLogistic": "llogis",
    "llogis": "llogis",
    "gamma": "gamma",
    "gompertz": "gompertz",
    "generalizedGamma": "gengamma",
    "gengamma": "gengamma",
    "generalizedGammaOriginal": "gengamma.orig",
    "gengamma.orig": "gengamma.orig",
    "generalizedF": "genf",
    "genf": "genf",
    "generalizedFOriginal": "genf.orig",
    "genf.orig": "genf.orig",
}

FLEXSURV_DISPLAY_NAMES: dict[str, str] = {
    "exp": "Exponential",
    "weibull": "Weibull",
    "lnorm": "Log-normal",
    "llogis": "Log-logistic",
    "gamma": "Gamma",
    "gompertz": "Gompertz",
    "gengamma": "Generalized gamma",
    "gengamma.orig": "Generalized gamma (original)",
    "genf": "Generalized F",
    "genf.orig": "Generalized F (original)",
}

FLEXSURV_SHORT_CODES: dict[str, str] = {
    "exp": "EXP",
    "gamma": "GA",
    "gengamma": "GG",
    "gengamma.orig": "GGO",
    "genf": "GF",
    "genf.orig": "GFO",
    "gompertz": "GO",
    "llogis": "LL",
    "lnorm": "LN",
    "weibull": "WB",
}


@dataclass(frozen=True)
class DistSpec:
    """flexsurv distribution specification (exact parameter names, location param, and transforms)."""

    name: str
    display_name: str
    pars: tuple[str, ...]
    location: str
    transforms: tuple[str, ...]  # "log" or "identity" per parameter


DIST_SPECS: dict[str, DistSpec] = {
    "exp": DistSpec("exp", "Exponential", ("rate",), "rate", ("log",)),
    "weibull": DistSpec("weibull", "Weibull", ("shape", "scale"), "scale", ("log", "log")),
    "lnorm": DistSpec("lnorm", "Log-normal", ("meanlog", "sdlog"), "meanlog", ("identity", "log")),
    "llogis": DistSpec("llogis", "Log-logistic", ("shape", "scale"), "scale", ("log", "log")),
    "gamma": DistSpec("gamma", "Gamma", ("shape", "rate"), "rate", ("log", "log")),
    "gompertz": DistSpec("gompertz", "Gompertz", ("shape", "rate"), "rate", ("identity", "log")),
    "gengamma": DistSpec("gengamma", "Generalized gamma", ("mu", "sigma", "Q"), "mu", ("identity", "log", "identity")),
    "gengamma.orig": DistSpec("gengamma.orig", "Generalized gamma (original)", ("shape", "scale", "k"), "scale", ("log", "log", "log")),
    "genf": DistSpec("genf", "Generalized F", ("mu", "sigma", "Q", "P"), "mu", ("identity", "log", "identity", "log")),
    "genf.orig": DistSpec("genf.orig", "Generalized F (original)", ("mu", "sigma", "s1", "s2"), "mu", ("identity", "log", "log", "log")),
}


def param_to_unconstrained(val: float | np.ndarray, transform: str) -> Any:
    if transform == "log":
        return np.log(np.maximum(val, 1e-300))
    return val


def unconstrained_to_param(val: float | np.ndarray, transform: str) -> Any:
    if transform == "log":
        return np.exp(np.clip(val, -50.0, 50.0))
    return val


def _safe_log1mexp(log_p: np.ndarray) -> np.ndarray:
    """Compute log(1 - exp(log_p)) stably for log_p <= 0."""
    lp = np.minimum(np.asarray(log_p, dtype=np.float64), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            lp < -math.log(2.0),
            np.log1p(-np.exp(lp)),
            np.log(np.maximum(-np.expm1(lp), 1e-300)),
        )
    return out


def _gengamma_log_eval(
    t: np.ndarray, mu: np.ndarray, sigma: np.ndarray, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Prentice (1974) Generalized Gamma (flexsurv::dgengamma/pgengamma): returns (logpdf, logcdf, logsf)."""
    lt = np.log(np.maximum(t, 1e-300))
    w = (lt - mu) / sigma
    q_arr = np.broadcast_to(Q, lt.shape).astype(np.float64)
    s_arr = np.broadcast_to(sigma, lt.shape).astype(np.float64)
    mu_arr = np.broadcast_to(mu, lt.shape).astype(np.float64)

    logpdf = np.empty_like(lt)
    logcdf = np.empty_like(lt)
    logsf = np.empty_like(lt)

    near_zero = np.abs(q_arr) < 1e-6
    if np.any(near_zero):
        # Limit Q -> 0 is Log-Normal(mu, sigma)
        wz = w[near_zero]
        logpdf[near_zero] = -lt[near_zero] - np.log(s_arr[near_zero]) - 0.5 * math.log(2.0 * math.pi) - 0.5 * (wz ** 2)
        logcdf[near_zero] = special.log_ndtr(wz)
        logsf[near_zero] = special.log_ndtr(-wz)

    nz = ~near_zero
    if np.any(nz):
        qn = q_arr[nz]
        sn = s_arr[nz]
        wn = w[nz]
        ltn = lt[nz]
        k = 1.0 / (qn ** 2)
        # u = k * exp(Q * w)
        qw = np.clip(qn * wn, -500.0, 500.0)
        log_u = np.log(k) + qw
        u = np.exp(np.clip(log_u, -500.0, 500.0))
        logpdf[nz] = (
            np.log(np.abs(qn))
            + k * np.log(k)
            + k * qw
            - u
            - special.gammaln(k)
            - ltn
            - np.log(sn)
        )
        # CDF: if Q > 0 -> P(k, u) = gammainc(k, u); if Q < 0 -> Q(k, u) = gammaincc(k, u)
        gamma_cdf = special.gammainc(k, u)
        gamma_sf = special.gammaincc(k, u)
        cdf_nz = np.where(qn > 0.0, gamma_cdf, gamma_sf)
        sf_nz = np.where(qn > 0.0, gamma_sf, gamma_cdf)
        logcdf[nz] = np.log(np.clip(cdf_nz, 1e-300, 1.0))
        logsf[nz] = np.log(np.clip(sf_nz, 1e-300, 1.0))

    return logpdf, logcdf, logsf


def _genf_orig_log_eval(
    t: np.ndarray, mu: np.ndarray, sigma: np.ndarray, s1: np.ndarray, s2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact flexsurv::dgenf.orig/pgenf.orig: log(T) = mu + sigma * log(F_{2*s1, 2*s2})."""
    lt = np.log(np.maximum(t, 1e-300))
    w = (lt - mu) / sigma
    s1_a = np.broadcast_to(s1, lt.shape).astype(np.float64)
    s2_a = np.broadcast_to(s2, lt.shape).astype(np.float64)
    sig_a = np.broadcast_to(sigma, lt.shape).astype(np.float64)

    # e = (s1 / s2) * exp(w); z = e / (1 + e) = expit(w + log(s1/s2)) ~ Beta(s1, s2)
    eta = np.clip(w + np.log(s1_a / s2_a), -500.0, 500.0)
    # log(z) = -log1p(exp(-eta)), log(1-z) = -log1p(exp(eta))
    log_z = -np.logaddexp(0.0, -eta)
    log_1mz = -np.logaddexp(0.0, eta)
    logpdf = (
        s1_a * log_z
        + s2_a * log_1mz
        - special.betaln(s1_a, s2_a)
        - lt
        - np.log(sig_a)
    )
    z = special.expit(eta)
    cdf_v = special.betainc(s1_a, s2_a, z)
    sf_v = special.betainc(s2_a, s1_a, 1.0 - z)
    return logpdf, np.log(np.clip(cdf_v, 1e-300, 1.0)), np.log(np.clip(sf_v, 1e-300, 1.0))


def _genf_log_eval(
    t: np.ndarray, mu: np.ndarray, sigma: np.ndarray, Q: np.ndarray, P: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Prentice (1975) Generalized F (`flexsurv::dgenf/pgenf`): delta = sqrt(Q^2 + 2*P)."""
    lt = np.log(np.maximum(t, 1e-300))
    q_a = np.broadcast_to(Q, lt.shape).astype(np.float64)
    p_a = np.broadcast_to(P, lt.shape).astype(np.float64)
    mu_a = np.broadcast_to(mu, lt.shape).astype(np.float64)
    sig_a = np.broadcast_to(sigma, lt.shape).astype(np.float64)

    # When P -> 0, genf reduces exactly to gengamma(mu, sigma, Q)
    near_gg = p_a < 1e-7
    if np.all(near_gg):
        return _gengamma_log_eval(t, mu_a, sig_a, q_a)

    logpdf = np.empty_like(lt)
    logcdf = np.empty_like(lt)
    logsf = np.empty_like(lt)

    if np.any(near_gg):
        lp, lc, ls = _gengamma_log_eval(t[near_gg], mu_a[near_gg], sig_a[near_gg], q_a[near_gg])
        logpdf[near_gg], logcdf[near_gg], logsf[near_gg] = lp, lc, ls

    nz = ~near_gg
    if np.any(nz):
        qn = q_a[nz]
        pn = p_a[nz]
        delta = np.sqrt(qn ** 2 + 2.0 * pn)
        s1 = 2.0 / (qn ** 2 + 2.0 * pn + qn * delta)
        s2 = 2.0 / (qn ** 2 + 2.0 * pn - qn * delta)
        # w_orig = delta * (lt - mu) / sigma -> sigma_orig = sigma / delta
        lp, lc, ls = _genf_orig_log_eval(t[nz], mu_a[nz], sig_a[nz] / delta, s1, s2)
        logpdf[nz], logcdf[nz], logsf[nz] = lp, lc, ls

    return logpdf, logcdf, logsf


def _flexsurv_logpdf_at_zero(
    dist: str,
    params: Mapping[str, float | np.ndarray],
    target_shape: tuple[int, ...],
) -> np.ndarray:
    """Exact log f(0) matching R `flexsurv` / `stats` boundary semantics at t == 0."""
    if dist == "exp":
        rate = np.maximum(np.asarray(params["rate"], dtype=np.float64), 1e-300)
        return np.broadcast_to(np.log(rate), target_shape)
    if dist == "gompertz":
        rate = np.maximum(np.asarray(params["rate"], dtype=np.float64), 1e-300)
        return np.broadcast_to(np.log(rate), target_shape)
    if dist in ("weibull", "llogis"):
        shape = np.maximum(np.asarray(params["shape"], dtype=np.float64), 1e-300)
        scale = np.maximum(np.asarray(params["scale"], dtype=np.float64), 1e-300)
        val = np.where(shape < 1.0, np.inf, np.where(shape == 1.0, -np.log(scale), -np.inf))
        return np.broadcast_to(val, target_shape)
    if dist == "gamma":
        shape = np.maximum(np.asarray(params["shape"], dtype=np.float64), 1e-300)
        rate = np.maximum(np.asarray(params["rate"], dtype=np.float64), 1e-300)
        val = np.where(shape < 1.0, np.inf, np.where(shape == 1.0, np.log(rate), -np.inf))
        return np.broadcast_to(val, target_shape)
    if dist == "lnorm":
        return np.full(target_shape, -np.inf, dtype=np.float64)
    if dist == "gengamma.orig":
        b = np.maximum(np.asarray(params["shape"], dtype=np.float64), 1e-300)
        a = np.maximum(np.asarray(params["scale"], dtype=np.float64), 1e-300)
        k = np.maximum(np.asarray(params["k"], dtype=np.float64), 1e-300)
        bk = b * k
        val = np.where(
            bk < 1.0,
            np.inf,
            np.where(bk == 1.0, np.log(b) - np.log(a) - special.gammaln(k), -np.inf),
        )
        return np.broadcast_to(val, target_shape)
    if dist == "gengamma":
        mu = np.broadcast_to(np.asarray(params["mu"], dtype=np.float64), target_shape)
        sigma = np.maximum(np.broadcast_to(np.asarray(params["sigma"], dtype=np.float64), target_shape), 1e-300)
        q = np.broadcast_to(np.asarray(params["Q"], dtype=np.float64), target_shape)
        pos_q = q >= 1e-6
        q_safe = np.where(pos_q, q, 1.0)
        k = 1.0 / (q_safe ** 2)
        qs = q_safe * sigma
        eq_val = np.log(q_safe) + k * np.log(k) - special.gammaln(k) - np.log(sigma) - mu
        val = np.where(
            ~pos_q,
            -np.inf,
            np.where(qs > 1.0, np.inf, np.where(qs == 1.0, eq_val, -np.inf)),
        )
        return val
    if dist == "genf.orig":
        mu = np.broadcast_to(np.asarray(params["mu"], dtype=np.float64), target_shape)
        sigma = np.maximum(np.broadcast_to(np.asarray(params["sigma"], dtype=np.float64), target_shape), 1e-300)
        s1 = np.maximum(np.broadcast_to(np.asarray(params["s1"], dtype=np.float64), target_shape), 1e-300)
        s2 = np.maximum(np.broadcast_to(np.asarray(params["s2"], dtype=np.float64), target_shape), 1e-300)
        ratio = s1 / sigma
        eq_val = s1 * np.log(s1 / s2) - special.betaln(s1, s2) - np.log(sigma) - mu
        return np.where(ratio < 1.0, np.inf, np.where(ratio == 1.0, eq_val, -np.inf))
    if dist == "genf":
        mu = np.broadcast_to(np.asarray(params["mu"], dtype=np.float64), target_shape)
        sigma = np.maximum(np.broadcast_to(np.asarray(params["sigma"], dtype=np.float64), target_shape), 1e-300)
        q = np.broadcast_to(np.asarray(params["Q"], dtype=np.float64), target_shape)
        p = np.broadcast_to(np.asarray(params["P"], dtype=np.float64), target_shape)
        near_gg = p < 1e-7
        out = np.full(target_shape, -np.inf, dtype=np.float64)
        if np.any(near_gg):
            out[near_gg] = _flexsurv_logpdf_at_zero(
                "gengamma",
                {"mu": mu[near_gg], "sigma": sigma[near_gg], "Q": q[near_gg]},
                mu[near_gg].shape,
            )
        nz = ~near_gg
        if np.any(nz):
            qn, pn = q[nz], p[nz]
            delta = np.sqrt(qn ** 2 + 2.0 * pn)
            s1 = 2.0 / (qn ** 2 + 2.0 * pn + qn * delta)
            s2 = 2.0 / (qn ** 2 + 2.0 * pn - qn * delta)
            out[nz] = _flexsurv_logpdf_at_zero(
                "genf.orig",
                {"mu": mu[nz], "sigma": sigma[nz] / delta, "s1": s1, "s2": s2},
                mu[nz].shape,
            )
        return out
    return np.full(target_shape, -np.inf, dtype=np.float64)


def flexsurv_eval(
    dist: str,
    t: np.ndarray | float,
    params: Mapping[str, float | np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact `(logpdf, logcdf, logsf)` for any of the 10 flexsurv distributions.

    Supports scalar or vectorized per-observation parameter arrays.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    scalar = t_arr.ndim == 0
    if scalar:
        t_arr = t_arr.reshape(1)
    pos = np.maximum(t_arr, 1e-300)

    if dist == "exp":
        rate = np.maximum(np.asarray(params["rate"], dtype=np.float64), 1e-300)
        t_nn = np.maximum(t_arr, 0.0)
        logpdf = np.log(rate) - rate * t_nn
        logsf = -rate * t_nn
        logcdf = _safe_log1mexp(logsf)
    elif dist == "weibull":
        shape = np.asarray(params["shape"], dtype=np.float64)
        scale = np.asarray(params["scale"], dtype=np.float64)
        lz = np.log(pos) - np.log(np.maximum(scale, 1e-300))
        z_sh = np.exp(np.clip(shape * lz, -500.0, 500.0))
        logpdf = np.log(np.maximum(shape, 1e-300)) - np.log(np.maximum(scale, 1e-300)) + (shape - 1.0) * lz - z_sh
        logsf = -z_sh
        logcdf = _safe_log1mexp(logsf)
    elif dist == "lnorm":
        mu = np.asarray(params["meanlog"], dtype=np.float64)
        sd = np.maximum(np.asarray(params["sdlog"], dtype=np.float64), 1e-300)
        lt = np.log(pos)
        z = (lt - mu) / sd
        logpdf = -lt - np.log(sd) - 0.5 * math.log(2.0 * math.pi) - 0.5 * (z ** 2)
        logcdf = special.log_ndtr(z)
        logsf = special.log_ndtr(-z)
    elif dist == "llogis":
        shape = np.maximum(np.asarray(params["shape"], dtype=np.float64), 1e-300)
        scale = np.maximum(np.asarray(params["scale"], dtype=np.float64), 1e-300)
        lz = np.log(pos) - np.log(scale)
        u = shape * lz
        abs_u = np.abs(u)
        with np.errstate(under="ignore"):
            log1p_neg = np.log1p(np.exp(-abs_u))
        logpdf = np.log(shape) - np.log(scale) - lz - abs_u - 2.0 * log1p_neg
        logsf = -np.maximum(u, 0.0) - log1p_neg
        logcdf = np.minimum(u, 0.0) - log1p_neg
    elif dist == "gamma":
        shape = np.maximum(np.asarray(params["shape"], dtype=np.float64), 1e-300)
        rate = np.maximum(np.asarray(params["rate"], dtype=np.float64), 1e-300)
        z = rate * pos
        logpdf = shape * np.log(rate) + (shape - 1.0) * np.log(pos) - z - special.gammaln(shape)
        upper = z > shape
        logcdf = np.empty_like(z)
        logsf = np.empty_like(z)
        shape_vec = shape.ndim > 0
        with np.errstate(divide="ignore"):
            if np.any(upper):
                a_hi = shape[upper] if shape_vec else shape
                q_hi = special.gammaincc(a_hi, z[upper])
                logsf[upper] = np.log(q_hi)
                logcdf[upper] = np.log1p(-q_hi)
            if np.any(~upper):
                lo = ~upper
                a_lo = shape[lo] if shape_vec else shape
                p_lo = special.gammainc(a_lo, z[lo])
                logcdf[lo] = np.log(p_lo)
                logsf[lo] = np.log1p(-p_lo)
    elif dist == "gompertz":
        shape = np.broadcast_to(np.asarray(params["shape"], dtype=np.float64), pos.shape)
        rate = np.broadcast_to(np.asarray(params["rate"], dtype=np.float64), pos.shape)
        t_nn = np.maximum(t_arr, 0.0)
        a = shape
        b = np.maximum(rate, 1e-300)
        # Cumulative hazard H(t) = (b / a) * (exp(a*t) - 1) for a != 0, b * t for a == 0
        at = np.clip(a * t_nn, -500.0, 500.0)
        near_zero = np.abs(a) < 1e-8
        H = np.where(near_zero, b * t_nn, (b / np.where(near_zero, 1.0, a)) * np.expm1(at))
        H = np.maximum(H, 0.0)
        logpdf = np.log(b) + at - H
        logsf = -H
        logcdf = _safe_log1mexp(logsf)
    elif dist == "gengamma":
        logpdf, logcdf, logsf = _gengamma_log_eval(
            pos,
            np.asarray(params["mu"], dtype=np.float64),
            np.asarray(params["sigma"], dtype=np.float64),
            np.asarray(params["Q"], dtype=np.float64),
        )
    elif dist == "gengamma.orig":
        # Stacy (1962): shape=b, scale=a, k=k -> u = (t/a)^b ~ Gamma(k, 1)
        b = np.asarray(params["shape"], dtype=np.float64)
        a = np.asarray(params["scale"], dtype=np.float64)
        k = np.asarray(params["k"], dtype=np.float64)
        lz = np.log(pos) - np.log(np.maximum(a, 1e-300))
        bu = np.clip(b * lz, -500.0, 500.0)
        u = np.exp(bu)
        logpdf = np.log(np.maximum(b, 1e-300)) - special.gammaln(k) + k * bu - u - np.log(pos)
        logcdf = np.log(np.clip(special.gammainc(k, u), 1e-300, 1.0))
        logsf = np.log(np.clip(special.gammaincc(k, u), 1e-300, 1.0))
    elif dist == "genf":
        logpdf, logcdf, logsf = _genf_log_eval(
            pos,
            np.asarray(params["mu"], dtype=np.float64),
            np.asarray(params["sigma"], dtype=np.float64),
            np.asarray(params["Q"], dtype=np.float64),
            np.asarray(params["P"], dtype=np.float64),
        )
    elif dist == "genf.orig":
        logpdf, logcdf, logsf = _genf_orig_log_eval(
            pos,
            np.asarray(params["mu"], dtype=np.float64),
            np.asarray(params["sigma"], dtype=np.float64),
            np.asarray(params["s1"], dtype=np.float64),
            np.asarray(params["s2"], dtype=np.float64),
        )
    else:
        raise ValueError(f"Unknown flexsurv distribution: {dist}")

    # Handle t < 0 and t == 0 cleanly (matching R flexsurv boundary semantics)
    lt0 = t_arr < 0.0
    eq0 = t_arr == 0.0
    le0 = lt0 | eq0
    if np.any(le0):
        logcdf = np.where(le0, -np.inf, logcdf)
        logsf = np.where(le0, 0.0, logsf)
        if np.any(lt0):
            logpdf = np.where(lt0, -np.inf, logpdf)
        if np.any(eq0):
            logpdf_0 = _flexsurv_logpdf_at_zero(dist, params, logpdf.shape)
            logpdf = np.where(eq0, logpdf_0, logpdf)

    if scalar:
        return logpdf[0:1], logcdf[0:1], logsf[0:1]
    return logpdf, logcdf, logsf


def flexsurv_ppf(dist: str, p: np.ndarray | float, params: Mapping[str, float]) -> np.ndarray:
    """Exact quantile function `F^{-1}(p)` for all 10 flexsurv distributions."""
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    scalar = p_arr.ndim == 0
    if scalar:
        p_arr = p_arr.reshape(1)

    if dist == "exp":
        q = -np.log1p(-p_arr) / float(params["rate"])
    elif dist == "weibull":
        shape = float(params["shape"])
        scale = float(params["scale"])
        log_q = math.log(max(scale, 1e-300)) + np.log(np.maximum(-np.log1p(-p_arr), 1e-300)) / shape
        with np.errstate(over="ignore", under="ignore"):
            q = np.exp(log_q)
    elif dist == "lnorm":
        with np.errstate(over="ignore", under="ignore"):
            q = np.exp(float(params["meanlog"]) + float(params["sdlog"]) * special.ndtri(p_arr))
    elif dist == "llogis":
        q = float(params["scale"]) * ((p_arr / (1.0 - p_arr)) ** (1.0 / float(params["shape"])))
    elif dist == "gamma":
        q = special.gammaincinv(float(params["shape"]), p_arr) / max(float(params["rate"]), 1e-300)
    elif dist == "gompertz":
        a = float(params["shape"])
        b = float(params["rate"])
        h = -np.log1p(-p_arr)
        if abs(a) < 1e-8:
            q = h / b
        else:
            arg = 1.0 + (a * h) / b
            q = np.where(arg > 0.0, np.log(np.maximum(arg, 1e-300)) / a, np.inf)
    elif dist == "gengamma":
        mu = float(params["mu"])
        sigma = float(params["sigma"])
        Q = float(params["Q"])
        if abs(Q) < 1e-6:
            q = np.exp(mu + sigma * special.ndtri(p_arr))
        else:
            k = 1.0 / (Q * Q)
            u = special.gammaincinv(k, p_arr) if Q > 0.0 else special.gammainccinv(k, p_arr)
            w = (np.log(np.maximum(u, 1e-300)) - math.log(k)) / Q
            q = np.exp(np.clip(mu + sigma * w, -500.0, 500.0))
    elif dist == "gengamma.orig":
        b = float(params["shape"])
        a = float(params["scale"])
        k = float(params["k"])
        u = special.gammaincinv(k, p_arr)
        q = a * (u ** (1.0 / b))
    elif dist == "genf":
        mu = float(params["mu"])
        sigma = float(params["sigma"])
        Q = float(params["Q"])
        P = float(params["P"])
        if P < 1e-7:
            return flexsurv_ppf("gengamma", p_arr[0] if scalar else p_arr, {"mu": mu, "sigma": sigma, "Q": Q})
        delta = math.sqrt(Q * Q + 2.0 * P)
        s1 = 2.0 / (Q * Q + 2.0 * P + Q * delta)
        s2 = 2.0 / (Q * Q + 2.0 * P - Q * delta)
        z = special.betaincinv(s1, s2, p_arr)
        eta = np.log(np.maximum(z, 1e-300) / np.maximum(1.0 - z, 1e-300))
        w = eta - math.log(s1 / s2)
        q = np.exp(np.clip(mu + (sigma / delta) * w, -500.0, 500.0))
    elif dist == "genf.orig":
        mu = float(params["mu"])
        sigma = float(params["sigma"])
        s1 = float(params["s1"])
        s2 = float(params["s2"])
        z = special.betaincinv(s1, s2, p_arr)
        eta = np.log(np.maximum(z, 1e-300) / np.maximum(1.0 - z, 1e-300))
        w = eta - math.log(s1 / s2)
        q = np.exp(np.clip(mu + sigma * w, -500.0, 500.0))
    else:
        raise ValueError(f"Unknown flexsurv distribution: {dist}")

    return q


def flexsurv_mean(dist: str, params: Mapping[str, float]) -> float:
    """Exact mean survival time E[T] (Inf when undefined, matching flexsurv::mean_*)."""
    if dist == "exp":
        return 1.0 / float(params["rate"])
    if dist == "weibull":
        return float(params["scale"]) * math.gamma(1.0 + 1.0 / float(params["shape"]))
    if dist == "lnorm":
        return math.exp(float(params["meanlog"]) + 0.5 * (float(params["sdlog"]) ** 2))
    if dist == "llogis":
        sh = float(params["shape"])
        sc = float(params["scale"])
        if sh <= 1.0:
            return float("inf")
        b = math.pi / sh
        return sc * b / math.sin(b)
    if dist == "gamma":
        return float(params["shape"]) / float(params["rate"])
    if dist == "gompertz":
        a = float(params["shape"])
        b = float(params["rate"])
        if a < 0.0:
            return float("inf")  # improper survival fraction exp(b/a) > 0
        if abs(a) < 1e-8:
            return 1.0 / b
        # E[T] = (1/a) * exp(b/a) * E_1(b/a)
        val, _ = integrate.quad(lambda x: math.exp(float(flexsurv_eval(dist, x, params)[2][0])), 0.0, np.inf, limit=200)
        return float(val)
    if dist == "gengamma":
        mu, sigma, Q = float(params["mu"]), float(params["sigma"]), float(params["Q"])
        if abs(Q) < 1e-6:
            return math.exp(mu + 0.5 * sigma * sigma)
        if Q < 0.0:
            return float("inf")
        k = 1.0 / (Q * Q)
        return math.exp(mu + special.gammaln(k + sigma / Q) - special.gammaln(k) - (sigma / Q) * math.log(k))
    if dist == "gengamma.orig":
        b, a, k = float(params["shape"]), float(params["scale"]), float(params["k"])
        return a * math.exp(special.gammaln(k + 1.0 / b) - special.gammaln(k))
    # genf / genf.orig: closed-form beta moment when s2 > sigma/delta (else Inf)
    if dist == "genf":
        mu, sigma, Q, P = float(params["mu"]), float(params["sigma"]), float(params["Q"]), float(params["P"])
        if P < 1e-7:
            return flexsurv_mean("gengamma", {"mu": mu, "sigma": sigma, "Q": Q})
        delta = math.sqrt(Q * Q + 2.0 * P)
        s1 = 2.0 / (Q * Q + 2.0 * P + Q * delta)
        s2 = 2.0 / (Q * Q + 2.0 * P - Q * delta)
        sig_o = sigma / delta
        if s2 <= sig_o:
            return float("inf")
        return math.exp(mu + sig_o * math.log(s2 / s1) + special.betaln(s1 + sig_o, s2 - sig_o) - special.betaln(s1, s2))
    if dist == "genf.orig":
        mu, sigma, s1, s2 = float(params["mu"]), float(params["sigma"]), float(params["s1"]), float(params["s2"])
        if s2 <= sigma:
            return float("inf")
        return math.exp(mu + sigma * math.log(s2 / s1) + special.betaln(s1 + sigma, s2 - sigma) - special.betaln(s1, s2))
    raise ValueError(f"Unknown distribution: {dist}")


def flexsurv_rmst(dist: str, t: float, params: Mapping[str, float]) -> float:
    """Restricted mean survival time int_0^t S(u) du via adaptive quadrature."""
    if t <= 0.0 or not math.isfinite(t):
        return 0.0 if t <= 0.0 else flexsurv_mean(dist, params)
    val, _ = integrate.quad(
        lambda u: math.exp(float(flexsurv_eval(dist, u, params)[2][0])),
        0.0,
        float(t),
        epsrel=1e-9,
        epsabs=1e-11,
        limit=200,
    )
    return float(val)


def censored_loglik_per_obs(
    dist: str,
    params: Mapping[str, float | np.ndarray],
    censoring_type: str,
    *,
    t1: np.ndarray,
    t2: np.ndarray | None = None,
    event: np.ndarray | None = None,
) -> np.ndarray:
    """Per-observation log-likelihood contribution for right, left, interval, or counting censoring."""
    if censoring_type == "right":
        assert event is not None
        lp, _, ls = flexsurv_eval(dist, t1, params)
        return np.where(event.astype(bool), lp, ls)

    if censoring_type == "left":
        assert event is not None
        lp, lc, _ = flexsurv_eval(dist, t1, params)
        return np.where(event.astype(bool), lp, lc)

    if censoring_type == "counting":
        assert t2 is not None and event is not None
        lp2, _, ls2 = flexsurv_eval(dist, t2, params)
        _, _, ls1 = flexsurv_eval(dist, np.maximum(t1, 0.0), params)
        # Truncated at t1: log(f(t2)/S(t1)) for events, log(S(t2)/S(t1)) for censored
        num = np.where(event.astype(bool), lp2, ls2)
        return num - np.where(t1 > 0.0, ls1, 0.0)

    if censoring_type == "interval":
        assert t2 is not None
        left_fin = np.isfinite(t1)
        right_fin = np.isfinite(t2)
        ll = np.full(len(t1), -1e10, dtype=np.float64)
        # Exact events: t1 == t2
        exact = left_fin & right_fin & (t1 == t2)
        if np.any(exact):
            sub_p = {k: (v[exact] if np.ndim(v) > 0 else v) for k, v in params.items()}
            ll[exact] = flexsurv_eval(dist, t1[exact], sub_p)[0]
        # Right censored: t1 finite, t2 NA
        rc = left_fin & (~right_fin)
        if np.any(rc):
            sub_p = {k: (v[rc] if np.ndim(v) > 0 else v) for k, v in params.items()}
            ll[rc] = flexsurv_eval(dist, t1[rc], sub_p)[2]
        # Left censored: t1 NA, t2 finite
        lc = (~left_fin) & right_fin
        if np.any(lc):
            sub_p = {k: (v[lc] if np.ndim(v) > 0 else v) for k, v in params.items()}
            ll[lc] = flexsurv_eval(dist, t2[lc], sub_p)[1]
        # Interval censored: t1 < t2 both finite -> log(S(t1) - S(t2)) = ls1 + log(1 - exp(ls2 - ls1))
        ic = left_fin & right_fin & (t1 < t2)
        if np.any(ic):
            sub_p = {k: (v[ic] if np.ndim(v) > 0 else v) for k, v in params.items()}
            _, lc1, ls1 = flexsurv_eval(dist, t1[ic], sub_p)
            _, lc2, ls2 = flexsurv_eval(dist, t2[ic], sub_p)
            # Use max precision branch: S(t1) - S(t2) when small CDF, or F(t2) - F(t1) when small SF
            diff_sf = ls1 + _safe_log1mexp(np.minimum(ls2 - ls1, -1e-16))
            diff_cdf = lc2 + _safe_log1mexp(np.minimum(lc1 - lc2, -1e-16))
            ll[ic] = np.where(ls1 > lc2, diff_cdf, diff_sf)
        return ll

    raise ValueError(f"Unknown censoring_type: {censoring_type}")


# ---------------------------------------------------------------------------
# Kaplan-Meier, Nelson-Aalen & Turnbull (Interval-Censored NPMLE) Estimators
# ---------------------------------------------------------------------------


def kaplan_meier_fit(
    time: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray | None = None,
    entry: np.ndarray | None = None,
    ci_level: float = 0.95,
    conf_type: str = "log",
    estimator: str = "kaplan-meier",
) -> dict[str, np.ndarray]:
    """Exact Kaplan-Meier / Fleming-Harrington / Nelson-Aalen estimator (with optional left-truncation & weights)."""
    t = np.asarray(time, dtype=np.float64)
    ev = np.asarray(event, dtype=bool)
    w = np.ones(len(t), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    if len(t) == 0:
        empty = np.empty(0, dtype=np.float64)
        return {
            "time": empty,
            "n_risk": empty.copy(),
            "n_event": empty.copy(),
            "n_censor": empty.copy(),
            "surv": empty.copy(),
            "std_err": empty.copy(),
            "lower": empty.copy(),
            "upper": empty.copy(),
            "cumhaz": empty.copy(),
            "cumhaz_se": empty.copy(),
        }

    # O(N log N) grouped reductions via np.unique + np.bincount + prefix/suffix cumsum
    uniq_t, inv = np.unique(t, return_inverse=True)
    n_t = len(uniq_t)
    n_event = np.bincount(inv, weights=w * ev, minlength=n_t).astype(np.float64)
    n_censor = np.bincount(inv, weights=w * (~ev), minlength=n_t).astype(np.float64)

    if entry is None:
        w_at_t = np.bincount(inv, weights=w, minlength=n_t).astype(np.float64)
        n_risk = np.cumsum(w_at_t[::-1])[::-1]
    else:
        t0 = np.asarray(entry, dtype=np.float64)
        start_idx = np.searchsorted(uniq_t, t0, side="right")
        valid = start_idx <= inv
        if np.any(valid):
            entered = np.cumsum(np.bincount(start_idx[valid], weights=w[valid], minlength=n_t + 1)[:n_t])
            exited = np.cumsum(np.bincount(inv[valid] + 1, weights=w[valid], minlength=n_t + 1)[:n_t])
            n_risk = np.maximum(entered - exited, 0.0)
        else:
            n_risk = np.zeros(n_t, dtype=np.float64)

    active = (n_risk > 0.0) & (n_event > 0.0)
    nr_safe = np.where(active, n_risk, 1.0)
    dh = np.where(active, n_event / nr_safe, 0.0)
    cumhaz = np.cumsum(dh)
    if estimator == "fleming-harrington":
        surv = np.exp(-cumhaz)
    else:
        surv = np.cumprod(np.where(active, np.maximum(0.0, 1.0 - dh), 1.0))

    pos_diff = active & (n_risk > n_event)
    denom_gw = np.where(pos_diff, n_risk * (n_risk - n_event), 1.0)
    gw_inc = np.where(active, np.where(pos_diff, n_event / denom_gw, np.inf), 0.0)
    gw_sum = np.cumsum(gw_inc)
    na_var = np.cumsum(np.where(active, n_event / (nr_safe * nr_safe), 0.0))

    with np.errstate(invalid="ignore", divide="ignore"):
        std_err = np.where(
            (surv > 0.0) & np.isfinite(gw_sum),
            surv * np.sqrt(np.where(np.isfinite(gw_sum), gw_sum, 0.0)),
            np.where(surv == 0.0, 0.0, np.nan),
        )
    ch_se = np.sqrt(na_var)

    # Confidence intervals (matching R survival::survfit conf.type: log, plain, log-log)
    z = float(stats.norm.ppf(0.5 + ci_level / 2.0))
    lower = np.full(n_t, np.nan, dtype=np.float64)
    upper = np.full(n_t, np.nan, dtype=np.float64)
    ge1 = surv >= 1.0
    lower[ge1] = 1.0
    upper[ge1] = 1.0
    mid = (surv > 0.0) & (surv < 1.0) & np.isfinite(std_err) & (std_err != 0.0)
    if np.any(mid):
        sm = surv[mid]
        sem = std_err[mid]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            if conf_type == "plain":
                lower[mid] = np.maximum(0.0, sm - z * sem)
                upper[mid] = np.minimum(1.0, sm + z * sem)
            elif conf_type == "log-log":
                se_ll = sem / (sm * np.abs(np.log(sm)))
                lower[mid] = sm ** np.exp(z * se_ll)
                upper[mid] = sm ** np.exp(-z * se_ll)
            else:  # R survival default: "log"
                se_log = sem / sm
                lower[mid] = np.maximum(0.0, sm * np.exp(-z * se_log))
                upper[mid] = np.minimum(1.0, sm * np.exp(z * se_log))

    return {
        "time": uniq_t,
        "n_risk": n_risk,
        "n_event": n_event,
        "n_censor": n_censor,
        "surv": surv,
        "std_err": std_err,
        "lower": lower,
        "upper": upper,
        "cumhaz": cumhaz,
        "cumhaz_se": ch_se,
    }


def turnbull_fit(
    left: np.ndarray,
    right: np.ndarray,
    weights: np.ndarray | None = None,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Turnbull (1976) EM NPMLE for general interval/left/right/exact censored survival data."""
    L = np.where(np.isfinite(left), left, 0.0).astype(np.float64)
    R = np.where(np.isfinite(right), right, np.inf).astype(np.float64)
    w = np.ones(len(L), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    # Construct Turnbull equivalence intervals [q_j, p_j]
    # Exact events L == R have left endpoint L (closed) and right endpoint R (closed)
    # Mark points: (val, is_right): left endpoints sorted before right at same value except exact
    pts_left = sorted(set(L[np.isfinite(L)].tolist()))
    pts_right = sorted(set(R[np.isfinite(R)].tolist()))
    all_pts = sorted(set(pts_left + pts_right))
    if not all_pts:
        return {"left": np.array([]), "right": np.array([]), "time": np.array([]), "surv": np.array([]), "prob": np.array([])}

    # Build elementary intervals: exact points + open/half-open consecutive gaps
    intervals: list[tuple[float, float]] = []
    exact_vals = sorted(set(L[L == R].tolist()))
    for v in exact_vals:
        intervals.append((v, v))
    for i in range(len(all_pts) - 1):
        a, b = all_pts[i], all_pts[i + 1]
        if a < b:
            intervals.append((a, b))
    # Plus tail interval [max_pt, inf) if any right-censored beyond max
    max_fin = max(all_pts)
    if np.any(np.isinf(R)):
        intervals.append((max_fin, float("inf")))
    intervals.sort(key=lambda x: (x[0], x[1]))

    # Keep only intervals that are subset of at least one observation's [L_i, R_i]
    m = len(intervals)
    n = len(L)
    alpha = np.zeros((n, m), dtype=np.float64)
    for j, (q, p) in enumerate(intervals):
        if q == p:
            inside = (L <= q) & (R >= q)
        else:
            inside = (L <= q) & (R >= p)
        alpha[:, j] = inside.astype(np.float64)

    keep_cols = np.any(alpha > 0.0, axis=0)
    intervals = [intervals[j] for j in range(m) if keep_cols[j]]
    alpha = alpha[:, keep_cols]
    m = len(intervals)
    if m == 0:
        return {"left": np.array([]), "right": np.array([]), "time": np.array([]), "surv": np.array([]), "prob": np.array([])}

    # EM iterations
    prob = np.full(m, 1.0 / m, dtype=np.float64)
    total_w = float(np.sum(w))
    for _ in range(max_iter):
        denom = alpha @ prob
        denom = np.where(denom > 0.0, denom, 1.0)
        new_prob = prob * ((w / denom) @ alpha) / total_w
        if float(np.max(np.abs(new_prob - prob))) < tol:
            prob = new_prob
            break
        prob = new_prob

    # Drop zero-mass intervals and compute survival curve at right endpoints
    nz = prob > 1e-10
    q_arr = np.array([intervals[j][0] for j in range(m) if nz[j]], dtype=np.float64)
    p_arr = np.array([intervals[j][1] for j in range(m) if nz[j]], dtype=np.float64)
    pr = prob[nz]
    pr = pr / np.sum(pr)
    surv = np.maximum(0.0, 1.0 - np.cumsum(pr))
    # Midpoint/right-endpoint time for plotting (finite points only)
    fin_mask = np.isfinite(p_arr)
    times = np.where(q_arr[fin_mask] == p_arr[fin_mask], p_arr[fin_mask], 0.5 * (q_arr[fin_mask] + p_arr[fin_mask]))
    return {
        "left": q_arr[fin_mask],
        "right": p_arr[fin_mask],
        "time": times,
        "surv": surv[fin_mask],
        "prob": pr[fin_mask],
    }


# ---------------------------------------------------------------------------
# Plot Axis Range & Nice Log-Scale Helpers
# ---------------------------------------------------------------------------


def nice_log_domain_and_ticks(lo: float, hi: float) -> tuple[list[float], list[float]]:
    """Compute tight enclosing 1-2-5 log-scale `(domain, ticks)` so Vega-Lite neither
    over-extends to the next power of 10 nor clips data past range-frame axis spines.
    """
    if not (math.isfinite(lo) and lo > 0.0):
        lo = 0.1
    if not (math.isfinite(hi) and hi > 0.0):
        hi = max(lo * 10.0, 1.0)
    if hi <= lo:
        lo = lo * 0.5
        hi = hi * 2.0

    exp_lo = int(math.floor(math.log10(lo))) - 1
    exp_hi = int(math.ceil(math.log10(hi))) + 1

    cands_125: list[float] = []
    for e in range(exp_lo, exp_hi + 1):
        base = 10.0 ** e
        for m in (1.0, 2.0, 5.0):
            cands_125.append(float(f"{m * base:.12g}"))
    cands_125 = sorted(set(v for v in cands_125 if v > 0.0))

    below = [c for c in cands_125 if c <= lo * (1.0 + 1e-9)]
    above = [c for c in cands_125 if c >= hi * (1.0 - 1e-9)]
    dom_lo = below[-1] if below else cands_125[0]
    dom_hi = above[0] if above else cands_125[-1]

    ticks = [c for c in cands_125 if dom_lo * (1.0 - 1e-9) <= c <= dom_hi * (1.0 + 1e-9)]
    if len(ticks) < 4:
        cands_fine: list[float] = []
        for e in range(exp_lo, exp_hi + 1):
            base = 10.0 ** e
            for m in (1.0, 1.5, 2.0, 3.0, 5.0, 7.0):
                v = float(f"{m * base:.12g}")
                if dom_lo * (1.0 - 1e-9) <= v <= dom_hi * (1.0 + 1e-9):
                    cands_fine.append(v)
        ticks = sorted(set([dom_lo, dom_hi, *cands_fine]))
    elif len(ticks) > 9:
        p10 = [
            float(f"{10.0 ** e:.12g}")
            for e in range(exp_lo, exp_hi + 1)
            if dom_lo * (1.0 - 1e-9) <= 10.0 ** e <= dom_hi * (1.0 + 1e-9)
        ]
        # Keep endpoints plus interior powers of 10 that aren't crowded against endpoints
        kept: list[float] = [dom_lo]
        for v in p10:
            if (
                math.log10(v) - math.log10(dom_lo) > 0.16
                and math.log10(dom_hi) - math.log10(v) > 0.16
            ):
                kept.append(v)
        if dom_hi > dom_lo:
            kept.append(dom_hi)
        ticks = sorted(set(kept))

    return [float(dom_lo), float(dom_hi)], [float(t) for t in ticks]


def plot_estimate_range(
    estimate: Sequence[float] | np.ndarray,
    l_ci: Sequence[float] | np.ndarray | None = None,
    u_ci: Sequence[float] | np.ndarray | None = None,
    *,
    bounded: bool = False,
    trim_lower: bool = False,
    at: Sequence[float] | np.ndarray | None = None,
    group: Sequence[Any] | np.ndarray | None = None,
    max_pad_factor: float = 3.0,
) -> tuple[float, float]:
    """Compute a robust y-axis range that keeps all estimates and well-behaved CI ribbons
    unclipped while still safeguarding against genuinely exploding asymptotic CI tails.
    """
    est = np.asarray(estimate, dtype=np.float64).ravel()
    est_fin = est[np.isfinite(est)]
    lo_arr = np.asarray(l_ci, dtype=np.float64).ravel() if l_ci is not None else np.empty(0, dtype=np.float64)
    hi_arr = np.asarray(u_ci, dtype=np.float64).ravel() if u_ci is not None else np.empty(0, dtype=np.float64)

    lo_fin = lo_arr[np.isfinite(lo_arr)]
    hi_fin = hi_arr[np.isfinite(hi_arr)]
    all_parts = [p for p in (est_fin, lo_fin, hi_fin) if len(p) > 0]
    if not all_parts:
        return (0.0, 1.0)

    all_vals = np.concatenate(all_parts)
    full_lo = float(np.min(all_vals))
    full_hi = float(np.max(all_vals))
    if bounded or (len(lo_fin) == 0 and len(hi_fin) == 0):
        return (full_lo, full_hi)

    # Compute optional time-interval weights per (group, at) curve
    node_w: np.ndarray | None = None
    if at is not None:
        at_arr = np.asarray(at, dtype=np.float64).ravel()
        n_at = len(at_arr)
        if n_at > 0 and (len(lo_arr) == n_at or len(hi_arr) == n_at):
            grp_arr = np.zeros(n_at, dtype=object) if group is None else np.asarray(group, dtype=object).ravel()
            node_w = np.zeros(n_at, dtype=np.float64)
            has_ci = np.zeros(n_at, dtype=bool)
            if len(lo_arr) == n_at:
                has_ci |= np.isfinite(lo_arr)
            if len(hi_arr) == n_at:
                has_ci |= np.isfinite(hi_arr)
            valid_idx = np.flatnonzero(np.isfinite(at_arr) & has_ci)
            if len(valid_idx) > 0:
                by_grp: dict[Any, list[int]] = {}
                for i in valid_idx.tolist():
                    by_grp.setdefault(grp_arr[i], []).append(i)
                for idxs in by_grp.values():
                    idx_np = np.asarray(idxs, dtype=np.int64)
                    ord_local = np.argsort(at_arr[idx_np], kind="mergesort")
                    idx_s = idx_np[ord_local]
                    gaps = np.diff(at_arr[idx_s])
                    tot_gap = float(np.sum(gaps))
                    if len(gaps) == 0 or tot_gap <= 0.0:
                        node_w[idx_s] = 1.0 / len(idx_s)
                    else:
                        left_g = np.concatenate([[0.0], gaps])
                        right_g = np.concatenate([gaps, [0.0]])
                        node_w[idx_s] = (left_g + right_g) / (2.0 * tot_gap)

    def _w_quantile(vals: np.ndarray, weights: np.ndarray | None, q: float) -> float:
        fin = np.isfinite(vals)
        if weights is not None and len(weights) == len(vals):
            fin &= weights > 0.0
            v = vals[fin]
            w = weights[fin]
        else:
            v = vals[fin]
            w = np.ones(len(v), dtype=np.float64)
        if len(v) == 0:
            return float("nan")
        order = np.argsort(v, kind="mergesort")
        vs = v[order]
        cw = np.cumsum(w[order])
        cw /= cw[-1]
        hit = np.flatnonzero(cw >= q)
        return float(vs[int(hit[0])] if len(hit) > 0 else vs[-1])

    q_lo = _w_quantile(lo_arr, node_w, 0.025 if trim_lower else 0.0) if len(lo_fin) > 0 else full_lo
    q_hi = _w_quantile(hi_arr, node_w, 0.975 if trim_lower else 0.95) if len(hi_fin) > 0 else full_hi
    if not math.isfinite(q_lo):
        q_lo = full_lo
    if not math.isfinite(q_hi):
        q_hi = full_hi

    if len(est_fin) > 0:
        est_lo = float(np.min(est_fin))
        est_hi = float(np.max(est_fin))
        span = est_hi - est_lo
        if span <= 0.0:
            span = max(abs(est_lo), abs(est_hi), 1.0)
        pad = max_pad_factor * span
        lim_lo = min(est_lo, max(full_lo, min(q_lo, est_lo - pad))) if trim_lower else min(est_lo, full_lo)
        lim_hi = max(est_hi, min(full_hi, max(q_hi, est_hi + pad)))
    else:
        lim_lo, lim_hi = min(q_lo, full_hi), max(q_hi, full_lo)

    return (float(lim_lo), float(lim_hi))
