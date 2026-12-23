"""Comprehensive tests for NEO JASP RecurrentEventAnalysis (ReliaGrowR 0.7 parity)."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from scipy import optimize, stats

import jasp
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    make_dataset,
    make_encoded_dataset,
)

from jasp_survival import MODULE
from jasp_survival.recurrent_events import (
    RecurrentEventOptions,
    recurrent_event_analysis,
)

# Canonical datasets from upstream jaspSurvival tests
SURPYVAL_TIME = [10.0, 20.0, 30.0, 40.0]
SURPYVAL_COUNT = [3.0, 7.0, 9.0, 13.0]

GROWTH_TIME = [50.0, 120.0, 210.0, 330.0, 480.0, 650.0]
GROWTH_COUNTS = [4.0, 5.0, 4.0, 5.0, 4.0, 3.0]

PIECEWISE_TIME = [float(10 * i) for i in range(1, 17)]
PIECEWISE_COUNTS = [6.0, 7.0, 8.0, 8.0, 8.0, 8.0, 9.0, 8.0, 4.0, 3.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0]


def _make_dict_dataset(df: pl.DataFrame, path: Path, factor_orders: dict[str, list[str]]) -> jasp.Dataset:
    """Create an Arrow IPC jasp.Dataset with explicit Arrow Dictionary factor level ordering."""
    arrays = []
    fields = []
    for name in df.columns:
        if name in factor_orders:
            levels = factor_orders[name]
            idx_map = {lv: i for i, lv in enumerate(levels)}
            raw = df[name].to_list()
            codes = pa.array([idx_map[v] if v is not None else None for v in raw], type=pa.int32())
            dict_arr = pa.DictionaryArray.from_arrays(codes, pa.array(levels, type=pa.utf8()))
            arrays.append(dict_arr)
            fields.append(pa.field(name, dict_arr.type, metadata={b"jasp:type": b"nominal"}))
        else:
            arr = df[name].to_arrow()
            arrays.append(arr)
            fields.append(pa.field(name, arr.type, metadata={b"jasp:type": b"scale"}))
    tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, tbl.schema) as writer:
            writer.write_table(tbl)
    return jasp.Dataset(path, dataset_id="dict-ds")


def _independent_power_law_profile_mle(time: list[float], counts: list[float]) -> float:
    t = np.asarray(time, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    s = t / np.max(t)
    ratio = np.concatenate(([0.0], s[:-1])) / s

    def neg_prof(log_beta: float) -> float:
        b = math.exp(log_beta)
        log_r = np.where(ratio > 0, np.log(np.where(ratio > 0, ratio, 1.0)), 0.0)
        term = b * np.log(s) + np.where(ratio > 0, np.log(np.where(ratio > 0, -np.expm1(b * log_r), 1.0)), 0.0)
        return -float(np.sum(c * term))

    res = optimize.minimize_scalar(neg_prof, bounds=(-40.0, 3.0), method="bounded", options={"xatol": 1e-12})
    return math.exp(float(res.x))


def _independent_log_linear_profile_mle(time: list[float], counts: list[float]) -> tuple[float, float]:
    t = np.asarray(time, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    s = t / np.max(t)
    lo = np.concatenate(([0.0], s[:-1]))

    def log_int(a0: float, a1: float, b: float) -> float:
        if abs(b) < 1e-10:
            return math.log(a1 - a0)
        if b > 0:
            return b * a1 + math.log(-math.expm1(-b * (a1 - a0))) - math.log(b)
        return b * a0 + math.log(-math.expm1(b * (a1 - a0))) - math.log(-b)

    def neg_prof(b: float) -> float:
        lt = log_int(0.0, 1.0, b)
        return -sum(ci * (log_int(float(l0), float(s1), b) - lt) for ci, l0, s1 in zip(c, lo, s))

    res = optimize.minimize_scalar(neg_prof, bounds=(-40.0, 40.0), method="bounded", options={"xatol": 1e-11})
    b_star = float(res.x)
    a_star = math.log(float(np.sum(c))) - log_int(0.0, 1.0, b_star)
    return a_star, b_star


def _all_plot_nodes(doc: jasp.ResultDocument) -> list[jasp.VegaLitePlotNode]:
    out: list[jasp.VegaLitePlotNode] = []

    def _walk(nodes):
        for n in nodes:
            if isinstance(n, jasp.VegaLitePlotNode):
                out.append(n)
            elif isinstance(n, jasp.SectionNode):
                _walk(n.children)

    _walk(doc.nodes)
    return out


# ---------------------------------------------------------------------------
# 1. QML Options Coverage & Empty State
# ---------------------------------------------------------------------------


def test_qml_options_complete_coverage():
    """Every bound control across RecurrentEventAnalysis.qml and all 4 sub-components exists on RecurrentEventOptions."""
    qml_dir = Path(MODULE.ui_dir) / "qml"
    files = [
        qml_dir / "RecurrentEventAnalysis.qml",
        qml_dir / "qml_components" / "RecurrentEventDiagnostics.qml",
        qml_dir / "qml_components" / "RecurrentEventExport.qml",
        qml_dir / "qml_components" / "RecurrentEventPredictions.qml",
        qml_dir / "qml_components" / "RecurrentEventProbabilityPlot.qml",
    ]
    fields = set(RecurrentEventOptions.model_fields.keys())
    for qml_file in files:
        assert qml_file.is_file()
        names = set(re.findall(r'\bname\s*:\s*"([^"]+)"', qml_file.read_text(encoding="utf-8"))) - {"allVariablesList"}
        missing = sorted(n for n in names if n not in fields)
        assert not missing, f"{qml_file.name} missing options: {missing}"


def test_empty_time_returns_empty_report(jasp_run, tmp_path):
    ds = make_dataset({"Time": SURPYVAL_TIME, "Count": SURPYVAL_COUNT}, tmp_path / "empty.arrow")
    res = jasp_run(recurrent_event_analysis, ds, {"time": ""})
    assert_valid_document(res.document)
    assert res.document.nodes == []


# ---------------------------------------------------------------------------
# 2. Exact Parity with Classic jaspSurvival verified-SurPyval Golden Snapshots
# ---------------------------------------------------------------------------


def test_verified_surpyval_analysis1_crow_amsaa_mle(jasp_run, tmp_path):
    """Exact match against tmp/classic_refs/jaspSurvival/tests/testthat/_snaps/verified-SurPyval/analysis-1-*."""
    ds = make_dataset({"Time": SURPYVAL_TIME, "Count": SURPYVAL_COUNT}, tmp_path / "surpyval1.arrow")
    opts = {
        "time": {"value": "Time", "types": ["scale"]},
        "eventCount": {"value": "Count", "types": ["scale"]},
        "model": "crowAmsaa",
        "estimationMethod": "mle",
        "timeType": "cumulative",
        "modelSummary": True,
        "coefficients": True,
        "coefficientsConfidenceIntervals": True,
        "coefficientsConfidenceIntervalsLevel": 0.95,
        "predictionsOutcomeCumulativeEvents": True,
        "predictionsOutcomeEventIntensity": True,
        "predictionsOutputPlot": False,
        "predictionsOutputTable": True,
        "predictionsOutputTableFormat": "wide",
        "predictionsTimeGrid": "customAbsolute",
        "predictionsTimeValues": 40,
    }
    res = jasp_run(recurrent_event_analysis, ds, opts)
    assert_valid_document(res.document)

    summary = res.table("summaryTable").rows
    assert len(summary) == 1
    assert summary[0]["df"] == 2
    assert math.isclose(summary[0]["logLik"], -7.682341226654842, rel_tol=1e-7)
    assert math.isclose(summary[0]["aic"], 19.364682453309683, rel_tol=1e-7)
    assert math.isclose(summary[0]["bic"], 18.137271175549458, rel_tol=1e-7)

    coefs = {r["parameter"]: r for r in res.table("coefficientsTable").rows}
    assert math.isclose(coefs["lambda"]["estimate"], 0.05674372937031432, rel_tol=1e-5)
    assert math.isclose(coefs["lambda"]["se"], 0.06913945406597687, rel_tol=1e-5)
    assert math.isclose(coefs["lambda"]["lower"], 0.005209193619675806, rel_tol=1e-5)
    assert math.isclose(coefs["lambda"]["upper"], 0.6181092618039143, rel_tol=1e-5)
    assert math.isclose(coefs["beta"]["estimate"], 1.7173090381535898, rel_tol=1e-5)
    assert math.isclose(coefs["beta"]["se"], 0.32680903708454706, rel_tol=1e-5)
    assert math.isclose(coefs["beta"]["lower"], 1.1826664057405125, rel_tol=1e-5)
    assert math.isclose(coefs["beta"]["upper"], 2.493645137977376, rel_tol=1e-5)

    cum_tbl = res.table("cumulativeEventsTable")
    assert cum_tbl.columns[0].overtitle == "Cumulative Events (Time: 40)"
    assert math.isclose(cum_tbl.rows[0]["at1.estimate"], 32.0, rel_tol=1e-6)
    assert math.isclose(cum_tbl.rows[0]["at1.lower1"], 22.629625637168235, rel_tol=1e-5)
    assert math.isclose(cum_tbl.rows[0]["at1.upper1"], 45.25041714922797, rel_tol=1e-5)

    int_tbl = res.table("eventIntensityTable")
    assert math.isclose(int_tbl.rows[0]["at1.estimate"], 1.3738472305314091, rel_tol=1e-5)
    assert math.isclose(int_tbl.rows[0]["at1.lower1"], 0.82574652959289, rel_tol=1e-5)
    assert math.isclose(int_tbl.rows[0]["at1.upper1"], 2.285757366451637, rel_tol=1e-5)


def test_verified_surpyval_analysis2_log_linear_mle(jasp_run, tmp_path):
    """Exact match against tmp/classic_refs/jaspSurvival/tests/testthat/_snaps/verified-SurPyval/analysis-2-*."""
    ds = make_dataset({"Time": SURPYVAL_TIME, "Count": SURPYVAL_COUNT}, tmp_path / "surpyval2.arrow")
    opts = {
        "time": "Time",
        "eventCount": "Count",
        "model": "logLinear",
        "estimationMethod": "mle",
        "timeType": "cumulative",
        "predictionsOutcomeCumulativeEvents": True,
        "predictionsOutcomeEventIntensity": True,
        "predictionsOutcomeInstantaneousMeanTimeBetweenEvents": True,
        "predictionsOutputPlot": False,
        "predictionsOutputTable": True,
        "predictionsOutputTableFormat": "wide",
        "predictionsTimeGrid": "customAbsolute",
        "predictionsTimeValues": "40",
    }
    res = jasp_run(recurrent_event_analysis, ds, opts)
    assert_valid_document(res.document)

    summary = res.table("summaryTable").rows[0]
    assert summary["df"] == 2
    assert math.isclose(summary["logLik"], -7.852381349694923, rel_tol=1e-6)
    assert math.isclose(summary["aic"], 19.704762699389846, rel_tol=1e-6)
    assert math.isclose(summary["bic"], 18.47735142162962, rel_tol=1e-6)

    coefs = {r["parameter"]: r for r in res.table("coefficientsTable").rows}
    assert math.isclose(coefs["a"]["estimate"], -1.177198437280167, rel_tol=1e-3)
    assert math.isclose(coefs["a"]["se"], 0.4656571218465252, rel_tol=1e-3)
    assert math.isclose(coefs["a"]["lower"], -2.089869625243936, rel_tol=1e-3)
    assert math.isclose(coefs["a"]["upper"], -0.26452724931639815, rel_tol=1e-3)
    assert math.isclose(coefs["b"]["estimate"], 0.0419647408403258, rel_tol=1e-3)
    assert math.isclose(coefs["b"]["se"], 0.016994659475666054, rel_tol=1e-3)
    assert math.isclose(coefs["b"]["lower"], 0.008655820338497988, rel_tol=1e-3)
    assert math.isclose(coefs["b"]["upper"], 0.07527366134215362, rel_tol=1e-3)

    cum_row = res.table("cumulativeEventsTable").rows[0]
    assert math.isclose(cum_row["at1.estimate"], 32.0, rel_tol=1e-5)
    assert math.isclose(cum_row["at1.lower1"], 22.629707670150896, rel_tol=1e-4)
    assert math.isclose(cum_row["at1.upper1"], 45.25052597496698, rel_tol=1e-4)

    int_row = res.table("eventIntensityTable").rows[0]
    assert math.isclose(int_row["at1.estimate"], 1.6510165619160069, rel_tol=1e-3)
    assert math.isclose(int_row["at1.lower1"], 0.9074606288471994, rel_tol=1e-3)
    assert math.isclose(int_row["at1.upper1"], 3.003828046164126, rel_tol=1e-3)

    mtbf_row = res.table("instantaneousMeanTimeBetweenEventsTable").rows[0]
    assert math.isclose(mtbf_row["at1.estimate"], 0.6056874431589582, rel_tol=1e-3)
    assert math.isclose(mtbf_row["at1.lower1"], 0.3329085369174161, rel_tol=1e-3)
    assert math.isclose(mtbf_row["at1.upper1"], 1.1019761830002022, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 3. Upstream test-recurrentevents-reliagrowr.R Mathematical Invariants
# ---------------------------------------------------------------------------


def test_power_law_mle_time_unit_scaling_and_hessian_covariance(jasp_run, tmp_path):
    """Exact parity with test-recurrentevents-reliagrowr.R (profile MLE, Hessian vcov, hours->seconds)."""
    ds_h = make_dataset({"t": GROWTH_TIME, "c": GROWTH_COUNTS}, tmp_path / "growth_h.arrow")
    ds_s = make_dataset({"t": [3600.0 * v for v in GROWTH_TIME], "c": GROWTH_COUNTS}, tmp_path / "growth_s.arrow")

    r_h = jasp_run(
        recurrent_event_analysis,
        ds_h,
        {"time": "t", "eventCount": "c", "model": "crowAmsaa", "estimationMethod": "mle", "coefficientsCovarianceMatrix": True},
    )
    r_s = jasp_run(
        recurrent_event_analysis,
        ds_s,
        {"time": "t", "eventCount": "c", "model": "crowAmsaa", "estimationMethod": "mle"},
    )
    assert_valid_document(r_h.document)
    assert_valid_document(r_s.document)

    ch = {r["parameter"]: r["estimate"] for r in r_h.table("coefficientsTable").rows}
    cs = {r["parameter"]: r["estimate"] for r in r_s.table("coefficientsTable").rows}
    ref_beta = _independent_power_law_profile_mle(GROWTH_TIME, GROWTH_COUNTS)
    assert math.isclose(ch["beta"], ref_beta, rel_tol=1e-7)
    assert math.isclose(cs["beta"], ch["beta"], rel_tol=1e-9)
    assert math.isclose(cs["lambda"], ch["lambda"] / (3600.0 ** ch["beta"]), rel_tol=1e-9)

    # Compare reported covariance matrix against finite-difference Hessian of full Poisson NLL
    cov_rows = r_h.table("covarianceMatrices").rows
    cov = np.array([[cov_rows[0]["p1"], cov_rows[0]["p2"]], [cov_rows[1]["p1"], cov_rows[1]["p2"]]])
    t_arr = np.asarray(GROWTH_TIME)
    c_arr = np.asarray(GROWTH_COUNTS)

    def nll(par: np.ndarray) -> float:
        inc = par[0] * np.diff(np.concatenate(([0.0], t_arr ** par[1])))
        return -float(np.sum(stats.poisson.logpmf(c_arr, inc)))

    theta = np.array([ch["lambda"], ch["beta"]])
    eps = 1e-5 * theta
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei = np.zeros(2); ei[i] = eps[i]
            ej = np.zeros(2); ej[j] = eps[j]
            H[i, j] = (nll(theta + ei + ej) - nll(theta + ei - ej) - nll(theta - ei + ej) + nll(theta - ei - ej)) / (4 * eps[i] * eps[j])
    cov_fd = np.linalg.inv(H)
    np.testing.assert_allclose(cov, cov_fd, rtol=1e-4)


def test_log_linear_and_power_law_boundary_checks(jasp_run, tmp_path):
    """Exact parity with ReliaGrowR 0.7 bound rejections and near-bound acceptances."""
    # 1. Log-linear beyond |b*| >= 5 bound -> rejected
    t10 = [float(i) for i in range(1, 11)]
    growth = [float(round(math.exp(0.8 * i))) for i in range(1, 11)]
    for idx, counts in enumerate([growth, list(reversed(growth))]):
        ds = make_dataset({"t": t10, "c": counts}, tmp_path / f"ll_oob_{idx}.arrow")
        res = jasp_run(recurrent_event_analysis, ds, {"time": "t", "eventCount": "c", "model": "logLinear"})
        assert_valid_document(res.document)
        fn_txt = " ".join(fn.text for fn in res.table("summaryTable").footnotes)
        assert "numerical bound" in fn_txt
        assert res.table("summaryTable").rows[0]["logLik"] is None

    # 2. Log-linear beyond a* >= 20 bound -> rejected
    ds_a = make_dataset({"t": [1.0, 2.0, 3.0], "c": [2e8, 2e8, 2e8]}, tmp_path / "ll_a_oob.arrow")
    res_a = jasp_run(recurrent_event_analysis, ds_a, {"time": "t", "eventCount": "c", "model": "logLinear"})
    assert "numerical bound" in " ".join(fn.text for fn in res_a.table("summaryTable").footnotes)

    # 3. Log-linear just inside bounds -> accepted and matches independent profile MLE
    growth_ok = [float(round(math.exp(0.4 * i))) for i in range(1, 11)]
    for idx, (t_v, c_v) in enumerate([(t10, growth_ok), (t10, list(reversed(growth_ok))), ([1.0, 2.0, 3.0], [1e8, 1e8, 1e8])]):
        ds = make_dataset({"t": t_v, "c": c_v}, tmp_path / f"ll_ok_{idx}.arrow")
        res = jasp_run(recurrent_event_analysis, ds, {"time": "t", "eventCount": "c", "model": "logLinear"})
        coefs = {r["parameter"]: r["estimate"] for r in res.table("coefficientsTable").rows}
        a_ref, b_ref = _independent_log_linear_profile_mle(t_v, c_v)
        assert math.isclose(coefs["a"], a_ref - math.log(max(t_v)), rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(coefs["b"], b_ref / max(t_v), rel_tol=1e-4, abs_tol=1e-4)

    # 4. Power-law MLE beta < 1e-6 -> rejected, while LS succeeds
    ds_pl = make_dataset({"t": [1.0, 1e3, 2e3], "c": [1e6, 1.0, 1.0]}, tmp_path / "pl_oob.arrow")
    r_mle = jasp_run(recurrent_event_analysis, ds_pl, {"time": "t", "eventCount": "c", "model": "crowAmsaa", "estimationMethod": "mle"})
    assert "numerical bound" in " ".join(fn.text for fn in r_mle.table("summaryTable").footnotes)
    r_ls = jasp_run(recurrent_event_analysis, ds_pl, {"time": "t", "eventCount": "c", "model": "crowAmsaa", "estimationMethod": "ls"})
    coefs_ls = {r["parameter"]: r["estimate"] for r in r_ls.table("coefficientsTable").rows}
    assert math.isfinite(coefs_ls["beta"])


# ---------------------------------------------------------------------------
# 4. All 4 Models (Duane, Crow-AMSAA LS/MLE, Log-Linear, Piecewise) & Input Modes
# ---------------------------------------------------------------------------


def test_duane_and_crow_amsaa_ls_exact_ols_and_interval_time_mode(jasp_run, tmp_path):
    """Duane and Crow-AMSAA LS match exact log-log OLS; interval vs cumulative inputs match identically."""
    gaps = np.diff(np.concatenate(([0.0], GROWTH_TIME))).tolist()
    ds_cum = make_dataset({"t": GROWTH_TIME, "c": GROWTH_COUNTS}, tmp_path / "cum.arrow")
    ds_gap = make_dataset({"t": gaps, "c": GROWTH_COUNTS}, tmp_path / "gap.arrow")

    # Duane cumulative vs interval
    r_duane_cum = jasp_run(
        recurrent_event_analysis,
        ds_cum,
        {
            "time": "t",
            "eventCount": "c",
            "model": "duane",
            "timeType": "cumulative",
            "dataSummary": True,
            "fittedModelEquation": True,
            "fittedModelEquationDecimals": 4,
            "coefficientsCovarianceMatrix": True,
        },
    )
    r_duane_gap = jasp_run(
        recurrent_event_analysis,
        ds_gap,
        {"time": "t", "eventCount": "c", "model": "duane", "timeType": "interval", "dataSummary": True},
    )
    assert_valid_document(r_duane_cum.document)
    assert_valid_document(r_duane_gap.document)

    # Independent OLS on log(t / cum_N) ~ log(t)
    t_arr = np.asarray(GROWTH_TIME)
    n_arr = np.cumsum(GROWTH_COUNTS)
    slope, intercept = np.polyfit(np.log(t_arr), np.log(t_arr / n_arr), 1)
    c_duane = {r["parameter"]: r for r in r_duane_cum.table("coefficientsTable").rows}
    c_duane_g = {r["parameter"]: r for r in r_duane_gap.table("coefficientsTable").rows}
    assert math.isclose(c_duane["A"]["estimate"], math.exp(intercept), rel_tol=1e-10)
    assert math.isclose(c_duane["alpha"]["estimate"], slope, rel_tol=1e-10)
    assert math.isclose(c_duane["A"]["estimate"], c_duane_g["A"]["estimate"], rel_tol=1e-12)
    assert math.isclose(c_duane["alpha"]["estimate"], c_duane_g["alpha"]["estimate"], rel_tol=1e-12)
    assert r_duane_cum.table("summaryTable").rows[0]["df"] == 3
    eq_txt = r_duane_cum.table("modelEquations").rows[0]["equation"]
    assert eq_txt.startswith("t / M(t) = ") and "* t^(" in eq_txt

    # Data summary check
    ds_row = r_duane_cum.table("dataSummaryTable").rows[0]
    assert ds_row["intervals"] == len(GROWTH_TIME)
    assert ds_row["events"] == int(sum(GROWTH_COUNTS))
    assert math.isclose(ds_row["time"], 650.0, rel_tol=1e-12)
    assert math.isclose(ds_row["cumulativeMeanTimeBetweenEvents"], 650.0 / 25.0, rel_tol=1e-12)

    # Crow-AMSAA LS matches exact OLS on log(N) ~ log(t) + exact predict.lm confidence band
    r_ca_ls = jasp_run(
        recurrent_event_analysis,
        ds_cum,
        {
            "time": "t",
            "eventCount": "c",
            "model": "crowAmsaa",
            "estimationMethod": "ls",
            "fittedModelEquation": True,
            "predictionsOutcomeCumulativeEvents": True,
            "predictionsOutputPlot": False,
            "predictionsOutputTable": True,
            "predictionsOutputTableFormat": "long",
            "predictionsTimeGrid": "customAbsolute",
            "predictionsTimeValues": "120, 480",
            "predictionsDisplayConfidenceIntervalsLevel": 0.90,
        },
    )
    assert_valid_document(r_ca_ls.document)
    b_ls, a_ls = np.polyfit(np.log(t_arr), np.log(n_arr), 1)
    c_ca = {r["parameter"]: r["estimate"] for r in r_ca_ls.table("coefficientsTable").rows}
    assert math.isclose(c_ca["lambda"], math.exp(a_ls), rel_tol=1e-10)
    assert math.isclose(c_ca["beta"], b_ls, rel_tol=1e-10)
    assert r_ca_ls.table("modelEquations").rows[0]["equation"].startswith("M(t) = ")

    # Check exact predict.lm 90% CI at t=120
    X = np.column_stack([np.ones(len(t_arr)), np.log(t_arr)])
    resid = np.log(n_arr) - (a_ls + b_ls * np.log(t_arr))
    s2 = float(np.sum(resid ** 2)) / (len(t_arr) - 2)
    vcov = s2 * np.linalg.inv(X.T @ X)
    x0 = np.array([1.0, math.log(120.0)])
    eta0 = a_ls + b_ls * math.log(120.0)
    se0 = math.sqrt(float(x0 @ vcov @ x0))
    tcrit = float(stats.t.ppf(0.95, len(t_arr) - 2))
    pred_row0 = r_ca_ls.table("cumulativeEventsTable").rows[0]
    assert math.isclose(pred_row0["estimate"], math.exp(eta0), rel_tol=1e-10)
    assert math.isclose(pred_row0["lower1"], math.exp(eta0 - tcrit * se0), rel_tol=1e-10)
    assert math.isclose(pred_row0["upper1"], math.exp(eta0 + tcrit * se0), rel_tol=1e-10)


def test_implicit_unit_event_counts_when_event_count_omitted(jasp_run, tmp_path):
    """Leaving eventCount empty treats each interval as having 1 event."""
    times = [12.0, 28.0, 50.0, 82.0, 125.0, 180.0]
    ds = make_dataset({"t": times}, tmp_path / "unit_counts.arrow")
    res = jasp_run(
        recurrent_event_analysis,
        ds,
        {"time": "t", "eventCount": "", "model": "crowAmsaa", "estimationMethod": "mle", "dataSummary": True},
    )
    assert_valid_document(res.document)
    drow = res.table("dataSummaryTable").rows[0]
    assert drow["intervals"] == 6
    assert drow["events"] == 6
    coefs = {r["parameter"]: r["estimate"] for r in res.table("coefficientsTable").rows}
    # M(T) == sum(counts) == 6
    assert math.isclose(coefs["lambda"] * (180.0 ** coefs["beta"]), 6.0, rel_tol=1e-8)


def test_piecewise_nhpp_explicit_and_automatic_breakpoints(jasp_run, tmp_path):
    """Piecewise NHPP recovers the change point near t=80 with exact segment slopes, growth rates, scales & equations."""
    ds = make_dataset({"t": PIECEWISE_TIME, "c": PIECEWISE_COUNTS}, tmp_path / "pw.arrow")

    for use_start, start_val in [(True, "60"), (False, "")]:
        res = jasp_run(
            recurrent_event_analysis,
            ds,
            {
                "time": "t",
                "eventCount": "c",
                "model": "piecewise",
                "piecewiseStartingBreakpoints": use_start,
                "piecewiseStartingBreakpointsValues": start_val,
                "piecewiseSegmentEstimates": True,
                "piecewiseChangePoints": True,
                "fittedModelEquation": True,
                "coefficientsCovarianceMatrix": True,
                "predictionsOutcomeCumulativeEvents": True,
                "predictionsOutcomeEventIntensity": True,
                "predictionsOutcomeMissionReliability": True,
                "predictionsMissionDuration": 10.0,
                "predictionsOutputPlot": True,
                "predictionsOutputTable": True,
                "predictionsOutputTableFormat": "long",
                "predictionsTimeGrid": "customAbsolute",
                "predictionsTimeValues": "25, 160, 200",
                "setSeed": True,
                "seed": 1,
            },
        )
        assert_valid_document(res.document)

        cp_rows = res.table("changePointsTable").rows
        assert len(cp_rows) == 1
        tau = cp_rows[0]["time"]
        assert 70.0 < tau < 85.0
        assert cp_rows[0]["logTimeSe"] > 0.0

        seg_rows = res.table("segmentEstimatesTable").rows
        assert len(seg_rows) == 2
        assert seg_rows[0]["slope"] > 1.0  # wear-out before change point
        assert seg_rows[1]["slope"] < 0.7  # reliability growth after change point
        for s in seg_rows:
            assert math.isclose(s["growthRate"], 1.0 - s["slope"], rel_tol=1e-12)
            assert s["slopeSe"] > 0.0
            assert s["scale"] > 0.0

        # Continuity at breakpoint tau: scale1 * tau^slope1 == scale2 * tau^slope2
        lhs = seg_rows[0]["scale"] * (tau ** seg_rows[0]["slope"])
        rhs = seg_rows[1]["scale"] * (tau ** seg_rows[1]["slope"])
        assert math.isclose(lhs, rhs, rel_tol=1e-9)

        # Fitted equations have 2 segment rows
        eq_rows = res.table("modelEquations").rows
        assert len(eq_rows) == 2
        assert "Segment 1:" in eq_rows[0]["equation"]
        assert "Segment 2:" in eq_rows[1]["equation"] and "Inf" in eq_rows[1]["equation"]

        # Rate-based CIs unavailable for piecewise (None + footnote)
        int_tbl = res.table("eventIntensityTable")
        assert all(r["lower1"] is None and r["upper1"] is None for r in int_tbl.rows)
        assert any("unavailable for piecewise" in fn.text for fn in int_tbl.footnotes)

        # Mission reliability CIs ARE available for piecewise
        mr_tbl = res.table("missionReliabilityTable")
        assert all(0.0 < r["lower1"] < r["estimate"] < r["upper1"] < 1.0 for r in mr_tbl.rows)


# ---------------------------------------------------------------------------
# 5. All 7 Prediction Measures, Grids, Bounds, Merged Tables & Log Scales
# ---------------------------------------------------------------------------


def test_all_seven_prediction_measures_identities_and_bounds(jasp_run, tmp_path):
    """Verify all 7 prediction measures, identities, one-sided bounds, merged tables, and Altair validation."""
    ds = make_dataset({"t": GROWTH_TIME, "c": GROWTH_COUNTS}, tmp_path / "pred7.arrow")
    all_measures_opts = {
        "time": "t",
        "eventCount": "c",
        "model": "crowAmsaa",
        "estimationMethod": "mle",
        "predictionsOutcomeMissionReliability": True,
        "predictionsOutcomeSurvivalProbability": True,
        "predictionsOutcomeFailureProbability": True,
        "predictionsOutcomeCumulativeEvents": True,
        "predictionsOutcomeEventIntensity": True,
        "predictionsOutcomeCumulativeMeanTimeBetweenEvents": True,
        "predictionsOutcomeInstantaneousMeanTimeBetweenEvents": True,
        "predictionsMissionDuration": 50.0,
        "predictionsTimeGrid": "sequence",
        "predictionsTimeFrom": "100",
        "predictionsTimeTo": "700",
        "predictionsTimeStep": "200",
        "predictionsOutputPlot": True,
        "predictionsOutputTable": True,
        "predictionsOutputTableFormat": "long",
        "predictionsMergeTablesAcrossMeasures": True,
        "predictionsXAxisTransformation": "log",
        "predictionsYAxisScale": "log",
    }
    prev = os.environ.get("JASP_ALTAIR_VALIDATE")
    os.environ["JASP_ALTAIR_VALIDATE"] = "1"
    try:
        res = jasp_run(recurrent_event_analysis, ds, all_measures_opts)
    finally:
        if prev is None:
            os.environ.pop("JASP_ALTAIR_VALIDATE", None)
        else:
            os.environ["JASP_ALTAIR_VALIDATE"] = prev

    assert_valid_document(res.document)
    assert len(_all_plot_nodes(res.document)) == 7

    tbl = res.table("predictionsTable")
    assert len(tbl.rows) == 4  # 100, 300, 500, 700
    for r in tbl.rows:
        t = r["time"]
        M = r["cumulativeEvents.estimate"]
        lam_t = r["eventIntensity.estimate"]
        S = r["survivalProbability.estimate"]
        F = r["failureProbability.estimate"]
        assert math.isclose(S + F, 1.0, rel_tol=1e-12)
        assert math.isclose(S, math.exp(-M), rel_tol=1e-12)
        assert math.isclose(r["cumulativeMeanTimeBetweenEvents.estimate"], t / M, rel_tol=1e-12)
        assert math.isclose(r["instantaneousMeanTimeBetweenEvents.estimate"], 1.0 / lam_t, rel_tol=1e-12)
        assert 0.0 < r["missionReliability.lower1"] < r["missionReliability.estimate"] < r["missionReliability.upper1"] < 1.0
    assert any("extrapolate" in fn.text for fn in tbl.footnotes)

    # Verify one-sided lower & upper bounds (including survival probability direction reversal)
    for direction in ("lower", "upper"):
        r_dir = jasp_run(
            recurrent_event_analysis,
            ds,
            {
                "time": "t",
                "eventCount": "c",
                "model": "crowAmsaa",
                "estimationMethod": "mle",
                "confidenceIntervalBounds": direction,
                "predictionsOutcomeSurvivalProbability": True,
                "predictionsOutcomeCumulativeEvents": True,
                "predictionsOutputPlot": True,
                "predictionsOutputTable": True,
                "predictionsOutputTableFormat": "long",
                "predictionsTimeGrid": "customRelative",
                "predictionsTimePercentages": "25, 75, 120",
            },
        )
        assert_valid_document(r_dir.document)
        s_rows = r_dir.table("survivalProbabilityTable").rows
        m_rows = r_dir.table("cumulativeEventsTable").rows
        for sr, mr in zip(s_rows, m_rows):
            if direction == "lower":
                assert "lower1" in sr and "upper1" not in sr
                assert sr["lower1"] < sr["estimate"]
                assert mr["lower1"] < mr["estimate"]
            else:
                assert "upper1" in sr and "lower1" not in sr
                assert sr["upper1"] > sr["estimate"]
                assert mr["upper1"] > mr["estimate"]


def test_quantiles_grid_and_rounded_time_values(jasp_run, tmp_path):
    ds = make_dataset({"t": [10.4, 25.2, 41.8, 60.1], "c": [2.0, 3.0, 4.0, 5.0]}, tmp_path / "round.arrow")
    res = jasp_run(
        recurrent_event_analysis,
        ds,
        {
            "time": "t",
            "eventCount": "c",
            "predictionsOutcomeCumulativeEvents": True,
            "predictionsOutputPlot": False,
            "predictionsOutputTable": True,
            "predictionsOutputTableFormat": "long",
            "predictionsTimeGrid": "quantiles",
            "predictionsTimeIntervals": 4,
            "predictionsRoundTimeTableValues": True,
        },
    )
    assert_valid_document(res.document)
    times = [r["time"] for r in res.table("cumulativeEventsTable").rows]
    assert all(t == round(t) and t > 0 for t in times)


# ---------------------------------------------------------------------------
# 6. Subgroups (Non-Alphabetical Arrow Dictionary Order & Partial Failure)
# ---------------------------------------------------------------------------


def test_subgroups_preserve_factor_level_order_and_handle_partial_failure(jasp_run, tmp_path):
    """Non-alphabetical factor levels ["High", "Medium", "Low"] stay in exact order; short subgroup fails gracefully."""
    # Interleaved rows across 3 subgroups ("Low" only has 2 rows -> fails cleanly)
    df = pl.DataFrame(
        {
            "t": [10.0, 15.0, 10.0, 20.0, 30.0, 25.0, 40.0, 50.0, 60.0, 75.0],
            "c": [3.0, 2.0, 5.0, 4.0, 3.0, 5.0, 5.0, 4.0, 6.0, 5.0],
            "grp": ["Medium", "High", "Low", "Medium", "High", "Low", "Medium", "High", "Medium", "High"],
        }
    )
    ds = _make_dict_dataset(df, tmp_path / "subgroups.arrow", {"grp": ["High", "Medium", "Low"]})
    res = jasp_run(
        recurrent_event_analysis,
        ds,
        {
            "time": "t",
            "eventCount": "c",
            "subgroup": ["grp"],
            "model": "crowAmsaa",
            "estimationMethod": "mle",
            "modelSummary": False,  # Must still render due to Low subgroup failure!
            "dataSummary": True,
            "coefficientsCovarianceMatrix": True,
            "predictionsOutcomeCumulativeEvents": True,
            "predictionsMergeSeriesAcrossSubgroups": True,
            "predictionsOutputPlot": True,
            "predictionsOutputTable": True,
            "probabilityPlot": True,
            "probabilityPlotMergePlotsAcrossSubgroups": True,
            "exportResidualsPearson": True,
            "exportFittedValuesCumulativeEvents": True,
            "exportColumnPrefix": "SubTest",
        },
    )
    assert_valid_document(res.document)

    # Exact factor level order preserved: High, Medium, Low
    ds_rows = res.table("dataSummaryTable").rows
    assert [r["subgroup"] for r in ds_rows] == ["High", "Medium", "Low"]
    sum_rows = res.table("summaryTable").rows
    assert [r["subgroup"] for r in sum_rows] == ["High", "Medium", "Low"]
    assert sum_rows[0]["logLik"] is not None
    assert sum_rows[1]["logLik"] is not None
    assert sum_rows[2]["logLik"] is None
    assert any("Low:" in fn.text and "three" in fn.text for fn in res.table("summaryTable").footnotes)

    # Coefficients only for valid subgroups, in order High then Medium
    coef_subgroups = [r["subgroup"] for r in res.table("coefficientsTable").rows if r["subgroup"] is not None]
    assert coef_subgroups == ["High", "Medium"]

    # Exported columns align to all 10 original rows; "Low" rows (indices 2, 5) are null, others finite!
    cum_s = res.output_column("export_SubTest_CumulativeEvents")
    assert len(cum_s) == 10
    assert cum_s[2] is None and cum_s[5] is None
    for idx in [0, 1, 3, 4, 6, 7, 8, 9]:
        assert cum_s[idx] is not None and math.isfinite(cum_s[idx]) and cum_s[idx] > 0.0
    # At max time for High (row 9, t=75) and Medium (row 8, t=60), MLE M(T) == sum(counts)
    assert math.isclose(cum_s[9], 2 + 3 + 4 + 5, rel_tol=1e-7)
    assert math.isclose(cum_s[8], 3 + 4 + 5 + 6, rel_tol=1e-7)


# ---------------------------------------------------------------------------
# 7. Diagnostics, Probability Plots, & All 7 NEO output_column Exports
# ---------------------------------------------------------------------------


def test_diagnostics_probability_plots_and_all_seven_exports_with_identical_quantiles(jasp_run, tmp_path):
    """Test all 5 residual types, probability plot canvases, all 7 exports, and identical cached quantile draws."""
    ds = make_dataset({"t": PIECEWISE_TIME, "c": PIECEWISE_COUNTS}, tmp_path / "diag.arrow")

    prev = os.environ.get("JASP_ALTAIR_VALIDATE")
    os.environ["JASP_ALTAIR_VALIDATE"] = "1"
    try:
        # LS fit: all 7 exports + quantile diagnostic plots + normal Q-Q probability plot
        r_ls = jasp_run(
            recurrent_event_analysis,
            ds,
            {
                "time": "t",
                "eventCount": "c",
                "model": "crowAmsaa",
                "estimationMethod": "ls",
                "residualPlotResidualVsTime": True,
                "residualPlotResidualVsPredicted": True,
                "residualPlotResidualHistogram": True,
                "residualPlotResidualType": "quantile",
                "probabilityPlot": True,
                "probabilityPlotCanvas": "normal",
                "probabilityPlotEmpiricalPoints": True,
                "probabilityPlotEmpiricalPointsCoordinates": True,
                "probabilityPlotReferenceLine": True,
                "probabilityPlotReferenceEnvelope": True,
                "probabilityPlotReferenceEnvelopeLevel": 0.90,
                "probabilityPlotPlottingPosition": "blom",
                "exportColumnPrefix": "GrowthLS",
                "exportResidualsRegression": True,
                "exportResidualsResponse": True,
                "exportResidualsPearson": True,
                "exportResidualsDeviance": True,
                "exportResidualsQuantile": True,
                "exportFittedValuesCumulativeEvents": True,
                "exportFittedValuesIntervalEvents": True,
                "setSeed": True,
                "seed": 42,
            },
        )
    finally:
        if prev is None:
            os.environ.pop("JASP_ALTAIR_VALIDATE", None)
        else:
            os.environ["JASP_ALTAIR_VALIDATE"] = prev

    assert_valid_document(r_ls.document)
    expected_keys = [
        "export_GrowthLS_RegressionResidual",
        "export_GrowthLS_ResponseResidual",
        "export_GrowthLS_PearsonResidual",
        "export_GrowthLS_DevianceResidual",
        "export_GrowthLS_QuantileResidual",
        "export_GrowthLS_CumulativeEvents",
        "export_GrowthLS_IntervalEvents",
    ]
    for k in expected_keys:
        s = r_ls.output_column(k)
        assert len(s) == len(PIECEWISE_TIME)
        assert all(v is not None and math.isfinite(v) for v in s.to_list())

    # Exact identity checks between exported columns
    cum_ev = np.array(r_ls.output_column("export_GrowthLS_CumulativeEvents").to_list())
    int_ev = np.array(r_ls.output_column("export_GrowthLS_IntervalEvents").to_list())
    resp = np.array(r_ls.output_column("export_GrowthLS_ResponseResidual").to_list())
    pear = np.array(r_ls.output_column("export_GrowthLS_PearsonResidual").to_list())
    dev = np.array(r_ls.output_column("export_GrowthLS_DevianceResidual").to_list())
    quant = np.array(r_ls.output_column("export_GrowthLS_QuantileResidual").to_list())

    np.testing.assert_allclose(np.cumsum(int_ev), cum_ev, rtol=1e-12)
    np.testing.assert_allclose(resp, np.asarray(PIECEWISE_COUNTS) - int_ev, rtol=1e-12)
    np.testing.assert_allclose(pear, resp / np.sqrt(int_ev), rtol=1e-12)
    assert np.all(np.sign(dev) == np.sign(resp))

    # Quantile residuals in diagnostic plot and probability plot MUST match exported QuantileResidual identically!
    rvt_spec = r_ls.plot("residualsVsTimePlot").spec
    plotted_res = None
    for ds_rows in rvt_spec["datasets"].values():
        if ds_rows and "residual" in ds_rows[0]:
            plotted_res = np.array([row["residual"] for row in ds_rows])
            break
    assert plotted_res is not None
    np.testing.assert_allclose(plotted_res, quant, rtol=0.0, atol=1e-15)

    qq_spec = r_ls.plot("probabilityPlot").spec
    qq_obs = None
    for ds_rows in qq_spec["datasets"].values():
        if ds_rows and "observed" in ds_rows[0] and "coord" in ds_rows[0]:
            qq_obs = np.array([row["observed"] for row in ds_rows])
            break
    assert qq_obs is not None
    np.testing.assert_allclose(qq_obs, np.sort(quant), rtol=0.0, atol=1e-15)

    # Histogram uses pre-binned Vega-Lite encoding
    hist_spec = r_ls.plot("residualHistogram").spec
    assert hist_spec["encoding"]["x"]["bin"] == {"binned": True}

    # Changing seed produces different quantile residuals; repeating seed reproduces bit-for-bit
    r_seed99 = jasp_run(
        recurrent_event_analysis,
        ds,
        {
            "time": "t",
            "eventCount": "c",
            "model": "crowAmsaa",
            "estimationMethod": "ls",
            "exportColumnPrefix": "GrowthLS",
            "exportResidualsQuantile": True,
            "setSeed": True,
            "seed": 99,
        },
    )
    quant99 = np.array(r_seed99.output_column("export_GrowthLS_QuantileResidual").to_list())
    assert not np.allclose(quant, quant99)

    # MLE fit omits regression residual export cleanly and shows error callout (not empty spec) for regression residual plot
    r_mle = jasp_run(
        recurrent_event_analysis,
        ds,
        {
            "time": "t",
            "eventCount": "c",
            "model": "crowAmsaa",
            "estimationMethod": "mle",
            "residualPlotResidualVsTime": True,
            "residualPlotResidualType": "regression",
            "probabilityPlot": True,
            "probabilityPlotCanvas": "uniform",
            "probabilityPlotPlottingPosition": "hazen",
            "exportColumnPrefix": "GrowthMLE",
            "exportResidualsRegression": True,
            "exportResidualsDeviance": True,
        },
    )
    assert_valid_document(r_mle.document)
    assert "export_GrowthMLE_RegressionResidual" not in r_mle.output_column_tables
    assert "export_GrowthMLE_DevianceResidual" in r_mle.output_column_tables
    err_node = r_mle.node("residualsVsTimePlot")
    assert isinstance(err_node, jasp.CalloutNode) and err_node.level == "error"


# ---------------------------------------------------------------------------
# 8. CAS Step Caching & D11 _end Token Safety
# ---------------------------------------------------------------------------


def test_cas_caching_and_d11_token_safety(jasp_run, tmp_path):
    """Verify @jasp.step CAS hits across UI toggles and zero D11 _end token leaks in document & IDs."""
    df = pl.DataFrame(
        {
            "Follow-up Time (hrs)": [10.0, 20.0, 30.0, 40.0, 12.0, 24.0, 36.0, 48.0],
            "Failure Count #": [3.0, 7.0, 9.0, 13.0, 5.0, 4.0, 3.0, 2.0],
            "Unit / Line": ["Line A", "Line A", "Line A", "Line A", "Line B", "Line B", "Line B", "Line B"],
        }
    )
    ds, tok_map = make_encoded_dataset(df, tmp_path / "d11.arrow")
    t_tok = tok_map["Follow-up Time (hrs)"]
    c_tok = tok_map["Failure Count #"]
    g_tok = tok_map["Unit / Line"]
    assert t_tok.endswith("_end") and c_tok.endswith("_end") and g_tok.endswith("_end")

    base_opts = {
        "time": t_tok,
        "eventCount": c_tok,
        "subgroup": [g_tok],
        "model": "crowAmsaa",
        "estimationMethod": "mle",
        "dataSummary": True,
        "coefficientsCovarianceMatrix": True,
        "fittedModelEquation": True,
        "predictionsOutcomeCumulativeEvents": True,
        "predictionsOutputPlot": True,
        "predictionsOutputTable": True,
        "probabilityPlot": True,
        "setSeed": True,
        "seed": 7,
    }
    r1 = jasp_run(recurrent_event_analysis, ds, base_opts, cas_threshold_ms=0.0)
    assert_valid_document(r1.document)
    assert_no_leaked_tokens(r1.document, check_ids=True)
    assert r1.stats.misses_persisted >= 4  # 2 subgroup fits + 2 quantile residual steps

    # Toggle display + export options without changing model inputs -> 100% CAS hit on fits AND quantile draws!
    toggled_opts = {
        **base_opts,
        "fittedModelEquationDecimals": 5,
        "predictionsMergeSeriesAcrossSubgroups": True,
        "exportResidualsQuantile": True,
        "exportColumnPrefix": "D11Export",
    }
    r2 = jasp_run(recurrent_event_analysis, ds, toggled_opts, cas_threshold_ms=0.0)
    assert_valid_document(r2.document)
    assert_no_leaked_tokens(r2.document, check_ids=True)
    assert r2.stats.hits >= 4
    assert r2.stats.misses_persisted == 0


# ---------------------------------------------------------------------------
# 9. Input Validation Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data_dict,extra_opts,expected_msg",
    [
        ({"t": [10.0, None, 30.0], "c": [1.0, 2.0, 3.0]}, {}, "missing values"),
        ({"t": [10.0, 0.0, 30.0], "c": [1.0, 2.0, 3.0]}, {}, "greater than zero"),
        ({"t": [10.0, float("inf"), 30.0], "c": [1.0, 2.0, 3.0]}, {}, "greater than zero"),
        ({"t": [10.0, 20.0, 30.0], "c": [1.0, 2.5, 3.0]}, {}, "non-negative integers"),
        ({"t": [10.0, 20.0, 30.0], "c": [1.0, 0.0, 3.0]}, {}, "positive event count"),
        ({"t": [20.0, 10.0, 30.0], "c": [1.0, 2.0, 3.0]}, {"timeType": "cumulative"}, "strictly increasing"),
    ],
)
def test_validation_errors_handled_cleanly(jasp_run, tmp_path, data_dict, extra_opts, expected_msg):
    ds = make_dataset(data_dict, tmp_path / "invalid.arrow")
    res = jasp_run(
        recurrent_event_analysis,
        ds,
        {"time": "t", "eventCount": "c", **extra_opts},
    )
    assert_valid_document(res.document)
    raw = res.document.model_dump_json()
    assert expected_msg in raw


def test_multi_column_subgroups_and_two_piecewise_breakpoints(jasp_run, tmp_path):
    """Multi-column subgroups preserve factor levels and 2-change-point piecewise fits cleanly."""
    # Two-column subgroup test
    df_multi = pl.DataFrame(
        {
            "t": [10.0, 20.0, 30.0, 40.0] * 4,
            "c": [3, 5, 4, 6, 6, 4, 3, 2, 2, 3, 5, 7, 5, 5, 4, 3],
            "site": ["West"] * 8 + ["East"] * 8,
            "shift": ["Night"] * 4 + ["Day"] * 4 + ["Night"] * 4 + ["Day"] * 4,
        }
    )
    ds_m = _make_dict_dataset(
        df_multi,
        tmp_path / "multi_sub.arrow",
        {"site": ["West", "East"], "shift": ["Night", "Day"]},
    )
    res_m = jasp_run(
        recurrent_event_analysis,
        ds_m,
        {
            "time": "t",
            "eventCount": "c",
            "subgroup": ["site", "shift"],
            "model": "duane",
            "dataSummary": True,
            "fittedModelEquation": True,
            "predictionsOutcomeCumulativeMeanTimeBetweenEvents": True,
            "predictionsOutcomeMissionReliability": True,
            "predictionsMissionDuration": 5.0,
            "predictionsOutputPlot": True,
            "predictionsOutputTable": True,
            "predictionsMergeSeriesAcrossSubgroups": True,
        },
    )
    assert_valid_document(res_m.document)
    labels = [r["subgroup"] for r in res_m.table("dataSummaryTable").rows]
    assert labels == ["West / Night", "West / Day", "East / Night", "East / Day"]

    # Two-breakpoint piecewise NHPP (3 distinct regimes across 18 intervals)
    t18 = [float(10 * i) for i in range(1, 19)]
    c18 = [2, 2, 3, 2, 3, 2, 10, 11, 10, 12, 11, 10, 3, 2, 3, 2, 2, 2]
    ds_pw2 = make_dataset({"t": t18, "c": [float(v) for v in c18]}, tmp_path / "pw2.arrow")
    res_pw2 = jasp_run(
        recurrent_event_analysis,
        ds_pw2,
        {
            "time": "t",
            "eventCount": "c",
            "model": "piecewise",
            "piecewiseStartingBreakpoints": True,
            "piecewiseStartingBreakpointsValues": "60, 120",
            "piecewiseSegmentEstimates": True,
            "piecewiseChangePoints": True,
            "fittedModelEquation": True,
            "setSeed": True,
            "seed": 1,
        },
    )
    assert_valid_document(res_pw2.document)
    cps = res_pw2.table("changePointsTable").rows
    segs = res_pw2.table("segmentEstimatesTable").rows
    eqs = res_pw2.table("modelEquations").rows
    assert len(cps) == 2
    assert cps[0]["time"] < cps[1]["time"]
    assert len(segs) == 3
    assert len(eqs) == 3


def test_all_residual_types_empty_prefix_and_probability_plot_variants(jasp_run, tmp_path):
    """Test every residual type, probability plot variants (including all overlays off), and empty export prefix."""
    ds = make_dataset({"t": GROWTH_TIME, "c": GROWTH_COUNTS}, tmp_path / "variants.arrow")

    for rtype in ("regression", "response", "pearson", "deviance", "quantile"):
        res = jasp_run(
            recurrent_event_analysis,
            ds,
            {
                "time": "t",
                "eventCount": "c",
                "model": "duane",
                "residualPlotResidualVsTime": True,
                "residualPlotResidualVsPredicted": True,
                "residualPlotResidualHistogram": True,
                "residualPlotResidualType": rtype,
            },
        )
        assert_valid_document(res.document)
        assert isinstance(res.plot("residualsVsTimePlot"), jasp.VegaLitePlotNode)
        assert isinstance(res.plot("residualVsPredictedPlot"), jasp.VegaLitePlotNode)
        assert isinstance(res.plot("residualHistogram"), jasp.VegaLitePlotNode)

    # Probability plot with all visual overlays turned off + one-sided envelopes + every plotting position
    for pos in ("median", "benard", "hazen", "mean", "blom"):
        res_p = jasp_run(
            recurrent_event_analysis,
            ds,
            {
                "time": "t",
                "eventCount": "c",
                "model": "logLinear",
                "probabilityPlot": True,
                "probabilityPlotCanvas": "uniform",
                "probabilityPlotPlottingPosition": pos,
                "probabilityPlotEmpiricalPoints": pos != "blom",
                "probabilityPlotReferenceLine": pos != "blom",
                "probabilityPlotReferenceEnvelope": pos != "blom",
                "confidenceIntervalBounds": "lower" if pos == "hazen" else ("upper" if pos == "mean" else "twoSided"),
            },
        )
        assert_valid_document(res_p.document)
        pnode = res_p.plot("probabilityPlot")
        spec_str = str(pnode.spec)
        assert "jasp_zoom" not in spec_str

    # Empty export prefix reports a clean error callout
    res_emp = jasp_run(
        recurrent_event_analysis,
        ds,
        {
            "time": "t",
            "eventCount": "c",
            "exportColumnPrefix": "   ",
            "exportResidualsPearson": True,
        },
    )
    assert_valid_document(res_emp.document)
    err = res_emp.node("export_error")
    assert isinstance(err, jasp.CalloutNode) and err.level == "error"
    assert "non-empty prefix" in err.content
