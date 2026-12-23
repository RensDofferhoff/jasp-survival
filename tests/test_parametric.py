"""Comprehensive test suite for NEO JASP ParametricSurvivalAnalysis."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
import jasp.testing as jt

from jasp_survival import MODULE
from jasp_survival._common import flexsurv_eval
from jasp_survival.parametric import (
    ParametricSurvivalOptions,
    _empirical_plotting_positions,
    _eval_measure_vec,
    parametric_survival_analysis,
)
from jasp_survival.parametric_mixture import (
    _fast_censored_ll,
    parametric_mixture_survival_analysis,
)

# ---------------------------------------------------------------------------
# Compact Self-Contained Golden Reference Datasets (Exact R flexsurv Fixtures)
# ---------------------------------------------------------------------------


def _ovarian_df() -> pl.DataFrame:
    return pl.DataFrame({
        "futime": [59.0, 115.0, 156.0, 421.0, 431.0, 448.0, 464.0, 475.0, 477.0, 563.0, 638.0, 744.0, 769.0, 770.0, 803.0, 855.0, 1040.0, 1106.0, 1129.0, 1206.0, 1227.0, 268.0, 329.0, 353.0, 365.0, 377.0],
        "fustat": ["1", "1", "1", "0", "1", "0", "1", "1", "0", "1", "1", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "1", "1", "1", "1", "0"],
        "age": [72.3315, 74.4932, 66.4658, 53.3644, 50.3397, 56.4301, 56.937, 59.8548, 64.1753, 55.1781, 56.7562, 50.1096, 59.6301, 57.0521, 39.2712, 43.1233, 38.8932, 44.6, 53.9068, 44.2055, 59.589, 74.5041, 43.137, 63.2192, 64.4247, 58.3096],
        "rx": ["1", "1", "1", "2", "1", "1", "2", "2", "1", "2", "1", "2", "2", "2", "1", "1", "1", "1", "2", "2", "2", "1", "1", "2", "2", "2"],
    })


def _tantalum_df() -> pl.DataFrame:
    return pl.DataFrame({
        "Hours": [20.0, 90.0, 700.0, 37000.0, 37000.0, 20.0, 3600.0, 9500.0, 27000.0, 27000.0, 800.0, 2800.0, 2800.0, 500.0, 800.0, 2400.0, 10700.0, 10700.0, 100.0, 1200.0, 7500.0, 20000.0, 26000.0, 27300.0, 27300.0, 1000.0, 1000.0, 25.0, 50.0, 165.0, 500.0, 620.0, 720.0, 820.0, 910.0, 980.0, 1270.0, 1600.0, 2270.0, 2370.0, 4590.0, 4880.0, 7560.0, 8730.0, 12500.0, 12500.0, 8900.0, 8900.0],
        "Censoring Indicator": ["Failure", "Failure", "Failure", "Failure", "Censored", "Failure", "Failure", "Failure", "Failure", "Censored", "Failure", "Failure", "Censored", "Failure", "Failure", "Failure", "Failure", "Censored", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Censored", "Failure", "Censored", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Failure", "Censored", "Failure", "Censored"],
        "Count": [1, 1, 1, 1, 996, 1, 1, 1, 1, 196, 1, 1, 48, 1, 1, 1, 1, 49, 1, 1, 1, 1, 1, 1, 496, 1, 174, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 156, 1, 49],
        "Volts": [35.0, 35.0, 35.0, 35.0, 35.0, 40.6, 40.6, 40.6, 40.6, 40.6, 46.5, 46.5, 46.5, 51.5, 51.5, 51.5, 51.5, 51.5, 46.5, 46.5, 46.5, 46.5, 46.5, 46.5, 46.5, 46.5, 46.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 62.5, 57.0, 57.0],
        "DegreesC": [85.0] * 18 + [45.0] * 7 + [5.0] * 21 + [45.0] * 2,
    })


def _vassiliou1_df() -> pl.DataFrame:
    return pl.DataFrame({
        "time": [3850.0, 4340.0, 4760.0, 5320.0, 5740.0, 6160.0, 6580.0, 7140.0, 7980.0, 8960.0, 3300.0, 3720.0, 4080.0, 4560.0, 4920.0, 5280.0, 5640.0, 6120.0, 6840.0, 7680.0, 2750.0, 3100.0, 3400.0, 3800.0, 4100.0, 4400.0, 4700.0, 5100.0, 5700.0, 6400.0],
        "stress_K": [393.0] * 10 + [408.0] * 10 + [423.0] * 10,
        "observed": ["1"] * 30,
    })


def _vassiliou2_df() -> pl.DataFrame:
    return pl.DataFrame({
        "time": [310.0, 316.0, 329.0, 411.0, 190.0, 208.0, 230.0, 298.0, 108.0, 123.0, 166.0, 200.0],
        "temp_K": [378.0] * 8 + [398.0] * 4,
        "humidity": [0.4] * 4 + [0.8] * 4 + [0.4] * 4,
        "event": ["1"] * 12,
    })


def _vassiliou3_df() -> pl.DataFrame:
    return pl.DataFrame({
        "time": [16.0, 17.0, 18.0, 21.0, 22.0, 23.0, 4.0, 5.0, 5.0, 5.5, 6.0, 6.5],
        "stress_deg": [90.0] * 6 + [180.0] * 6,
        "event": ["1"] * 12,
    })


def _synthetic_regression_df() -> pl.DataFrame:
    rng = np.random.default_rng(2025)
    n = 90
    age = rng.normal(55.0, 10.0, n)
    grp = np.array(["High"] * 30 + ["Medium"] * 30 + ["Low"] * 30)
    shift = np.where(grp == "High", 0.0, np.where(grp == "Medium", 0.5, 1.0))
    scale = np.exp(5.0 - 0.02 * age + shift)
    shape = 1.6
    u = rng.uniform(0.02, 0.98, n)
    t_raw = scale * ((-np.log(u)) ** (1.0 / shape))
    c_time = rng.uniform(150.0, 900.0, n)
    time = np.minimum(t_raw, c_time)
    event = np.where(t_raw <= c_time, "1", "0")
    return pl.DataFrame({
        "time": time.tolist(),
        "status": event.tolist(),
        "age": age.tolist(),
        "risk": pl.Series("risk", grp.tolist(), dtype=pl.Enum(["High", "Medium", "Low"])),
    })


# ---------------------------------------------------------------------------
# 1. Golden Parity Tests (flexsurv Ovarian, Tantalum, Vassiliou 2003 1-3)
# ---------------------------------------------------------------------------


def test_golden_flexsurv_ovarian(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    ds = jt.make_dataset(_ovarian_df(), tmp_path / "ovarian.arrow")
    opts = {
        "censoringType": "right",
        "censoringSummary": True,
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "distribution": "all",
        "selectedParametricDistributionsWeibull": True,
        "selectedParametricDistributionsGeneralizedGamma": True,
        "selectedParametricDistributionsExponential": False,
        "selectedParametricDistributionsGamma": False,
        "selectedParametricDistributionsLogNormal": False,
        "selectedParametricDistributionsLogLogistic": False,
        "selectedParametricDistributionsGompertz": False,
        "selectedParametricDistributionsGeneralizedF": False,
        "modelSummaryRankModels": True,
        "modelSummaryRankModelsBy": "aic",
        "modelSummaryBicWeights": True,
        "predictionsOutcomeSurvivalProbability": True,
        "predictionsTimeIntervals": 9,
        "predictionsOutputPlot": True,
        "predictionsOutputTable": True,
        "predictionsOutputTableFormat": "long",
        "predictionsMergeSeriesAcrossDistributions": True,
        "setSeed": True,
        "seed": 1,
        "confidenceIntervalSimulationDraws": 2000,
    }
    res = jt.run(parametric_survival_analysis, {"data": ds}, opts, tmp_path=tmp_path)
    jt.assert_valid_document(res.document)

    # Censoring summary exact parity
    cs = {r["type"]: r["count"] for r in res.table("censoring_summary").rows}
    assert cs == {"Events": 12, "Censored": 14}

    # Model summary exact parity with R flexsurv
    ms = {r["distribution"]: r for r in res.table("model_summary").rows}
    assert ms["Generalized gamma"]["rank"] == 1
    assert ms["Weibull"]["rank"] == 2
    assert ms["Weibull"]["logLik"] == pytest.approx(-97.953901047, abs=1e-6)
    assert ms["Weibull"]["aic"] == pytest.approx(199.90780209, abs=1e-5)
    assert ms["Weibull"]["bic"] == pytest.approx(202.42399517, abs=1e-5)
    assert ms["Generalized gamma"]["logLik"] == pytest.approx(-96.9490667, abs=1e-4)
    assert ms["Weibull"]["bicWeight"] == pytest.approx(0.6511763, abs=1e-4)
    assert ms["Generalized gamma"]["bicWeight"] == pytest.approx(0.3488237, abs=1e-4)

    # Coefficients exact parity
    coefs = res.table("coefficients_summary").rows
    wb_rows = [r for r in coefs if r["coefficient"] in ("shape", "scale")]
    wb_map = {r["coefficient"]: r for r in wb_rows}
    assert wb_map["shape"]["est"] == pytest.approx(1.10805974, rel=1e-5)
    assert wb_map["shape"]["se"] == pytest.approx(0.28100916, rel=1e-4)
    assert wb_map["shape"]["lower"] == pytest.approx(0.67405365, rel=1e-4)
    assert wb_map["shape"]["upper"] == pytest.approx(1.82151138, rel=1e-4)
    assert wb_map["scale"]["est"] == pytest.approx(1225.41896, rel=1e-5)
    assert wb_map["scale"]["se"] == pytest.approx(358.71439, rel=1e-4)

    # Survival probability predictions at t = 136, 273, 545
    wb_pred = res.table("pred_tbl_survivalProbability_1_fullDataset_weibull_model1").rows
    by_t = {r["at"]: r["est"] for r in wb_pred}
    assert by_t[0.0] == pytest.approx(1.0)
    assert by_t[136.0] == pytest.approx(0.9162047, abs=1e-5)
    assert by_t[273.0] == pytest.approx(0.8274446, abs=1e-5)
    assert by_t[545.0] == pytest.approx(0.6653368, abs=1e-5)


def test_golden_flexsurv_tantalum_alt_and_contour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    ds = jt.make_dataset(_tantalum_df(), tmp_path / "tantalum.arrow")
    opts = {
        "censoringType": "right",
        "timeToEvent": "Hours",
        "eventStatus": "Censoring Indicator",
        "eventIndicator": "Failure",
        "weights": "Count",
        "covariates": ["Volts", "DegreesC"],
        "distribution": "weibull",
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["Volts"], ["DegreesC"], ["Volts", "DegreesC"]]}],
        "modelAdvancedSpecification": True,
        "modelAdvancedSpecificationTerms": [{
            "model": "model1",
            "predictors": [
                {"variable": "Volts", "predictorTransformation": "power"},
                {"variable": "DegreesC", "predictorTransformation": "arrhenius", "predictorTransformationFrom": "celsius"},
            ],
        }],
        "fittedModelEquation": True,
        "fittedModelEquationDecimals": 3,
        "predictionsOutcomeFailureProbability": True,
        "predictionsOutputPlot": True,
        "predictionsOutputPlotType": "contour",
        "predictionsContourXAxis": "Volts",
        "predictionsContourYAxis": "DegreesC",
        "predictionsDisplayObservedData": True,
        "predictionsTimeGrid": "customAbsolute",
        "predictionsTimeValues": "20000",
    }
    res = jt.run(parametric_survival_analysis, {"data": ds}, opts, tmp_path=tmp_path)
    jt.assert_valid_document(res.document)

    ms = res.table("model_summary").rows[0]
    assert ms["logLik"] == pytest.approx(-538.39565242, abs=1e-4)
    assert ms["df"] == 5
    assert ms["aic"] == pytest.approx(1086.7913048, abs=1e-3)
    assert ms["bic"] == pytest.approx(1115.2814507, abs=1e-3)

    cm = {r["coefficient"]: r for r in res.table("coefficients_summary").rows}
    assert cm["shape"]["est"] == pytest.approx(0.428888, rel=1e-4)
    assert math.log(cm["scale"]["est"]) == pytest.approx(math.log(7.14678157e-35), abs=1e-3)
    assert cm["log(Volts)"]["est"] == pytest.approx(19.914855, rel=1e-4)
    assert cm["Arrhenius(DegreesC) [eV]"]["est"] == pytest.approx(5.126584, rel=1e-4)
    assert cm["log(Volts) * Arrhenius(DegreesC) [eV]"]["est"] == pytest.approx(-1.176294, rel=1e-4)

    eq = res.table("fitted_model_equations").rows[0]
    assert "k_B" in eq["scale"]
    assert "DegreesC + 273.15" in eq["scale"]
    assert eq["shape"] == "shape = 0.429"

    # Contour plot exists & is valid VL6 with rect + line + circle layers
    plots = [n for n in res.document.nodes if n.type == "plot"]
    assert any("contour" in p.id for p in plots)


def test_golden_vassiliou_2003_alt_benchmarks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    # --- Vassiliou 2003-1: Weibull + Reciprocal(stress_K) ---
    ds1 = jt.make_dataset(_vassiliou1_df(), tmp_path / "v1.arrow")
    opts1 = {
        "timeToEvent": "time",
        "eventStatus": "observed",
        "eventIndicator": "1",
        "covariates": ["stress_K"],
        "distribution": "weibull",
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["stress_K"]]}],
        "modelAdvancedSpecification": True,
        "modelAdvancedSpecificationTerms": [{
            "model": "model1",
            "predictors": [{"variable": "stress_K", "predictorTransformation": "reciprocal"}],
        }],
        "fittedModelEquation": True,
    }
    r1 = jt.run(parametric_survival_analysis, {"data": ds1}, opts1, tmp_path=tmp_path)
    assert r1.table("model_summary").rows[0]["logLik"] == pytest.approx(-258.13814666, abs=1e-6)
    c1 = {r["coefficient"]: r for r in r1.table("coefficients_summary").rows}
    assert c1["shape"]["est"] == pytest.approx(4.2915822, rel=1e-5)
    assert c1["scale"]["est"] == pytest.approx(58.984869, rel=1e-5)
    assert c1["Reciprocal(stress_K)"]["est"] == pytest.approx(1861.61867, rel=1e-5)
    assert c1["Reciprocal(stress_K)"]["se"] == pytest.approx(585.97278, rel=1e-4)
    assert c1["Reciprocal(stress_K)"]["pValue"] == pytest.approx(0.00148822, rel=1e-4)
    assert r1.table("fitted_model_equations").rows[0]["scale"] == "log(scale) = 4.077 + 1861.619 * (1 / stress_K)"

    # --- Vassiliou 2003-2: Weibull + Reciprocal(temp_K) + Reciprocal(humidity) ---
    ds2 = jt.make_dataset(_vassiliou2_df(), tmp_path / "v2.arrow")
    opts2 = {
        "timeToEvent": "time",
        "eventStatus": "event",
        "eventIndicator": "1",
        "covariates": ["temp_K", "humidity"],
        "distribution": "weibull",
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["temp_K"], ["humidity"]]}],
        "modelAdvancedSpecification": True,
        "modelAdvancedSpecificationTerms": [{
            "model": "model1",
            "predictors": [
                {"variable": "temp_K", "predictorTransformation": "reciprocal"},
                {"variable": "humidity", "predictorTransformation": "reciprocal"},
            ],
        }],
        "predictionsOutcomeSurvivalTime": True,
        "predictionsLifetimePercentiles": False,
        "predictionsLifetimeMean": True,
        "predictionsXAxisVariables": ["temp_K", "humidity"],
        "predictionsOutputPlot": True,
        "confidenceIntervalSimulationDraws": 500,
        "setSeed": True,
        "seed": 1,
    }
    r2 = jt.run(parametric_survival_analysis, {"data": ds2}, opts2, tmp_path=tmp_path)
    jt.assert_valid_document(r2.document)
    assert r2.table("model_summary").rows[0]["logLik"] == pytest.approx(-62.24245430, abs=1e-6)
    c2 = {r["coefficient"]: r for r in r2.table("coefficients_summary").rows}
    assert c2["shape"]["est"] == pytest.approx(5.8744445, rel=1e-5)
    assert c2["scale"]["est"] == pytest.approx(5.970201e-5, rel=1e-4)
    assert c2["Reciprocal(temp_K)"]["est"] == pytest.approx(5630.3264, rel=1e-5)
    assert c2["Reciprocal(humidity)"]["est"] == pytest.approx(0.2805983, rel=1e-5)

    # --- Vassiliou 2003-3: Log-normal IPL + Manual Prediction at stress_deg = 45 ---
    ds3 = jt.make_dataset(_vassiliou3_df(), tmp_path / "v3.arrow")
    opts3 = {
        "timeToEvent": "time",
        "eventStatus": "event",
        "eventIndicator": "1",
        "covariates": ["stress_deg"],
        "distribution": "logNormal",
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["stress_deg"]]}],
        "modelAdvancedSpecification": True,
        "modelAdvancedSpecificationTerms": [{
            "model": "model1",
            "predictors": [{"variable": "stress_deg", "predictorTransformation": "power"}],
        }],
        "predictionsPredictFor": "manual",
        "predictionsManualInput": [{"name": "data 1", "values": ["45"]}],
        "predictionsOutcomeSurvivalTime": True,
        "predictionsLifetimePercentiles": False,
        "predictionsLifetimeMean": True,
        "predictionsOutputTable": True,
        "predictionsOutputPlot": False,
        "confidenceIntervalSimulationDraws": 2000,
        "setSeed": True,
        "seed": 1,
    }
    r3 = jt.run(parametric_survival_analysis, {"data": ds3}, opts3, tmp_path=tmp_path)
    c3 = {r["coefficient"]: r for r in r3.table("coefficients_summary").rows}
    assert c3["meanlog"]["est"] == pytest.approx(11.3938554, rel=1e-6)
    assert c3["sdlog"]["est"] == pytest.approx(0.14588016, rel=1e-5)
    assert c3["log(stress_deg)"]["est"] == pytest.approx(-1.8740015, rel=1e-6)
    pred_rows = [n for n in r3.document.nodes if n.type == "table" and "custom_pred_tbl" in n.id][0].rows
    assert pred_rows[0]["est"] == pytest.approx(71.5792218, rel=1e-5)


# ---------------------------------------------------------------------------
# 2. All 10 Distributions + all / bestAic / bestBic
# ---------------------------------------------------------------------------


def test_all_10_distributions_and_best_selection(tmp_path: Path) -> None:
    ds = jt.make_dataset(_ovarian_df(), tmp_path / "ov10.arrow")
    base_opts = {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "selectedParametricDistributionsExponential": True,
        "selectedParametricDistributionsGamma": True,
        "selectedParametricDistributionsGeneralizedF": True,
        "selectedParametricDistributionsGeneralizedFOriginal": True,
        "selectedParametricDistributionsGeneralizedGamma": True,
        "selectedParametricDistributionsGeneralizedGammaOriginal": True,
        "selectedParametricDistributionsGompertz": True,
        "selectedParametricDistributionsLogLogistic": True,
        "selectedParametricDistributionsLogNormal": True,
        "selectedParametricDistributionsWeibull": True,
        "modelSummaryAicWeights": True,
        "modelSummaryBicWeights": True,
        "modelSummaryRankModels": True,
    }

    r_all = jt.run(parametric_survival_analysis, {"data": ds}, {**base_opts, "distribution": "all"}, tmp_path=tmp_path)
    rows = r_all.table("model_summary").rows
    assert len(rows) == 10
    for row in rows:
        assert row["logLik"] is not None and math.isfinite(row["logLik"])
        assert row["aic"] is not None and math.isfinite(row["aic"])
    assert sum(r["aicWeight"] for r in rows) == pytest.approx(1.0, abs=1e-6)
    assert sum(r["bicWeight"] for r in rows) == pytest.approx(1.0, abs=1e-6)

    best_aic_dist = min(rows, key=lambda r: r["aic"])["distribution"]
    best_bic_dist = min(rows, key=lambda r: r["bic"])["distribution"]

    r_aic = jt.run(parametric_survival_analysis, {"data": ds}, {**base_opts, "distribution": "bestAic", "outputFormattingAlwaysDisplayModelInformation": True}, tmp_path=tmp_path)
    assert r_aic.table("coefficients_summary").rows[0]["distribution"] == best_aic_dist

    r_bic = jt.run(parametric_survival_analysis, {"data": ds}, {**base_opts, "distribution": "bestBic", "outputFormattingAlwaysDisplayModelInformation": True}, tmp_path=tmp_path)
    assert r_bic.table("coefficients_summary").rows[0]["distribution"] == best_bic_dist


# ---------------------------------------------------------------------------
# 3. Censoring Types: Right, Left, Interval, Counting
# ---------------------------------------------------------------------------


def test_censoring_types_left_interval_counting(tmp_path: Path) -> None:
    # --- Counting (left-truncated) exact exponential MLE: rate = sum(event) / sum(stop - start) ---
    df_cnt = pl.DataFrame({
        "t0": [0.0, 2.0, 5.0, 1.0, 3.0, 0.0, 4.0, 2.0],
        "t1": [10.0, 14.0, 20.0, 9.0, 18.0, 12.0, 25.0, 15.0],
        "ev": ["1", "1", "0", "1", "0", "1", "1", "0"],
    })
    ds_cnt = jt.make_dataset(df_cnt, tmp_path / "cnt.arrow")
    r_cnt = jt.run(parametric_survival_analysis, {"data": ds_cnt}, {
        "censoringType": "counting",
        "censoringSummary": True,
        "intervalStart": "t0",
        "intervalEnd": "t1",
        "eventStatus": "ev",
        "eventIndicator": "1",
        "distribution": "exponential",
    }, tmp_path=tmp_path)
    expected_rate = 5.0 / float(np.sum(df_cnt["t1"].to_numpy() - df_cnt["t0"].to_numpy()))
    assert r_cnt.table("coefficients_summary").rows[0]["est"] == pytest.approx(expected_rate, rel=1e-5)

    # --- Interval censoring (exact, left, right, interval) + Turnbull probability plot ---
    df_int = pl.DataFrame({
        "L": [10.0, None, 25.0, 5.0, 15.0, 20.0, None, 30.0, 8.0, 12.0],
        "R": [10.0, 12.0, None, 15.0, 25.0, 20.0, 18.0, None, 16.0, 22.0],
    })
    ds_int = jt.make_dataset(df_int, tmp_path / "int.arrow")
    r_int = jt.run(parametric_survival_analysis, {"data": ds_int}, {
        "censoringType": "interval",
        "censoringSummary": True,
        "intervalStart": "L",
        "intervalEnd": "R",
        "distribution": "weibull",
        "probabilityPlot": True,
        "probabilityPlotConfidenceIntervals": False,
        "residualPlotResidualVsPredicted": True,
    }, tmp_path=tmp_path)
    jt.assert_valid_document(r_int.document)
    cs = {r["type"]: r["count"] for r in r_int.table("censoring_summary").rows}
    assert cs == {"Events": 2, "Left censored": 2, "Right censored": 2, "Interval censored": 4}
    assert r_int.table("model_summary").rows[0]["logLik"] < 0.0
    assert any(n.type == "plot" and "prob_plot" in n.id for n in r_int.document.nodes)
    # Residuals callout emitted cleanly for interval censoring (no crash, no spec={})
    assert any(n.type == "callout" and n.id == "residuals_interval_unavail" for n in r_int.document.nodes)

    # --- Left censoring ---
    df_left = pl.DataFrame({
        "t": [5.0, 8.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0],
        "ev": ["0", "0", "1", "1", "1", "1", "1", "0", "1", "1"],
    })
    ds_left = jt.make_dataset(df_left, tmp_path / "left.arrow")
    r_left = jt.run(parametric_survival_analysis, {"data": ds_left}, {
        "censoringType": "left",
        "censoringSummary": True,
        "timeToEvent": "t",
        "eventStatus": "ev",
        "eventIndicator": "1",
        "distribution": "weibull",
    }, tmp_path=tmp_path)
    assert r_left.table("coefficients_summary").rows[0]["est"] > 0.0
    assert {r["type"]: r["count"] for r in r_left.table("censoring_summary").rows} == {"Events": 7, "Censored": 3}


# ---------------------------------------------------------------------------
# 4. Fixed Parameters, One-Sided CIs, Ancillary Regression, Eyring & Contrasts
# ---------------------------------------------------------------------------


def test_fixed_parameters_and_one_sided_bounds(tmp_path: Path) -> None:
    df = _ovarian_df()
    ds = jt.make_dataset(df, tmp_path / "ov_fix.arrow")

    # Weibull with fixed shape=1 MUST match Exponential exactly!
    r_wb_fix = jt.run(parametric_survival_analysis, {"data": ds}, {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "covariates": ["age"],
        "factors": ["rx"],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["rx"]]}],
        "distribution": "weibull",
        "restrictParameters": True,
        "restrictParametersValues": [{"restriction": "weibull:1", "shape": "1", "scale": ""}],
    }, tmp_path=tmp_path)
    r_exp = jt.run(parametric_survival_analysis, {"data": ds}, {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "covariates": ["age"],
        "factors": ["rx"],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["rx"]]}],
        "distribution": "exponential",
    }, tmp_path=tmp_path)

    assert r_wb_fix.table("model_summary").rows[0]["logLik"] == pytest.approx(
        r_exp.table("model_summary").rows[0]["logLik"], abs=1e-6
    )
    assert r_wb_fix.table("model_summary").rows[0]["df"] == 3
    c_wb = {r["coefficient"]: r for r in r_wb_fix.table("coefficients_summary").rows}
    c_ex = {r["coefficient"]: r for r in r_exp.table("coefficients_summary").rows}
    assert c_wb["shape"]["est"] == pytest.approx(1.0)
    assert c_wb["shape"]["se"] is None
    assert c_wb["age"]["est"] == pytest.approx(-c_ex["age"]["est"], rel=1e-5)
    assert c_wb["rx (2)"]["est"] == pytest.approx(-c_ex["rx (2)"]["est"], rel=1e-5)

    # Fully fixed parameters (npars == 0)
    r_zero = jt.run(parametric_survival_analysis, {"data": ds}, {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "distribution": "weibull",
        "restrictParameters": True,
        "restrictParametersValues": [{"restriction": "weibull:1", "shape": "1.2", "scale": "1000"}],
    }, tmp_path=tmp_path)
    assert r_zero.table("model_summary").rows[0]["df"] == 0
    assert all(r["se"] is None for r in r_zero.table("coefficients_summary").rows)

    # One-sided lower CI bound check
    r_lo = jt.run(parametric_survival_analysis, {"data": ds}, {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "covariates": ["age"],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"]]}],
        "distribution": "weibull",
        "confidenceIntervalBounds": "lower",
        "coefficientsConfidenceIntervalsLevel": 0.95,
    }, tmp_path=tmp_path)
    age_row = [r for r in r_lo.table("coefficients_summary").rows if r["coefficient"] == "age"][0]
    assert "upper" not in age_row
    assert age_row["lower"] == pytest.approx(age_row["est"] - stats.norm.ppf(0.95) * age_row["se"], rel=1e-10)


def test_eyring_ancillary_contrasts_and_sequential_lrt(tmp_path: Path) -> None:
    # Eyring ALT preset on Vassiliou-1 data (Weibull -> fixed structural -1; Gompertz omitted)
    ds_ey = jt.make_dataset(_vassiliou1_df(), tmp_path / "eyring.arrow")
    r_ey = jt.run(parametric_survival_analysis, {"data": ds_ey}, {
        "timeToEvent": "time",
        "eventStatus": "observed",
        "eventIndicator": "1",
        "covariates": ["stress_K"],
        "distribution": "all",
        "selectedParametricDistributionsWeibull": True,
        "selectedParametricDistributionsGompertz": True,
        "selectedParametricDistributionsExponential": False,
        "selectedParametricDistributionsGamma": False,
        "selectedParametricDistributionsLogNormal": False,
        "selectedParametricDistributionsLogLogistic": False,
        "selectedParametricDistributionsGeneralizedGamma": False,
        "selectedParametricDistributionsGeneralizedF": False,
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["stress_K"]]}],
        "modelAdvancedSpecification": True,
        "modelAdvancedSpecificationTerms": [{
            "model": "model1",
            "predictors": [{"variable": "stress_K", "predictorTransformation": "eyring", "predictorTransformationFrom": "kelvin"}],
        }],
        "outputFormattingAlwaysDisplayModelInformation": True,
    }, tmp_path=tmp_path)
    ms_ey = r_ey.table("model_summary").rows
    assert len(ms_ey) == 1 and ms_ey[0]["distribution"] == "Weibull"
    assert any("Gompertz was omitted" in fn.text for fn in r_ey.table("model_summary").footnotes)
    c_ey = {r["coefficient"]: r for r in r_ey.table("coefficients_summary").rows}
    ey_struct = [v for k, v in c_ey.items() if "Eyring log temperature" in k][0]
    assert ey_struct["est"] == pytest.approx(-1.0)
    assert ey_struct["se"] is None

    # Ancillary regression + multiple nested models + Sequential LRT + Factor Contrasts + Polynomial/Spline
    df_syn = _synthetic_regression_df()
    ds_syn = jt.make_dataset(df_syn, tmp_path / "syn.arrow")
    r_multi = jt.run(parametric_survival_analysis, {"data": ds_syn}, {
        "timeToEvent": "time",
        "eventStatus": "status",
        "eventIndicator": "1",
        "covariates": ["age"],
        "factors": ["risk"],
        "distribution": "weibull",
        "modelTerms": [
            {"name": "model1", "title": "Model 1", "components": [["age"]]},
            {"name": "model2", "title": "Model 2", "components": [["age"], ["risk"]]},
        ],
        "modelAdvancedSpecification": True,
        "modelAdvancedSpecificationTerms": [
            {"model": "model1", "predictors": [{"variable": "age", "predictorTransformation": "polynomial", "predictorTransformationDegree": 2}]},
            {"model": "model2", "predictors": [
                {"variable": "age", "predictorTransformation": "polynomial", "predictorTransformationDegree": 2},
                {"variable": "risk", "factorContrast": "sum"},
            ]},
        ],
        "modelAncillaryParameterRegression": True,
        "modelAncillaryParameter1ModelTerms": [
            {"name": "ancillary1model1", "title": "Model 1", "components": []},
            {"name": "ancillary1model2", "title": "Model 2", "components": [["age"]]},
        ],
        "interpretModel": "all",
        "sequentialModelComparison": True,
        "coefficientsCovarianceMatrix": True,
        "fittedModelEquation": True,
    }, tmp_path=tmp_path)
    jt.assert_valid_document(r_multi.document)

    lrt = r_multi.table("sequential_model_comparison").rows[0]
    ms_rows = r_multi.table("model_summary").rows
    assert lrt["df"] == ms_rows[1]["df"] - ms_rows[0]["df"]
    assert lrt["chi2"] == pytest.approx(2.0 * (ms_rows[1]["logLik"] - ms_rows[0]["logLik"]), rel=1e-6)
    assert lrt["pValue"] == pytest.approx(stats.chi2.sf(lrt["chi2"], lrt["df"]), rel=1e-6)
    # Check ancillary regression coefficient labeled with [shape]
    coef_lbls = [r["coefficient"] for r in r_multi.table("coefficients_summary").rows]
    assert any(lbl.startswith("[shape]") for lbl in coef_lbls)
    assert any("Sum" in lbl for lbl in coef_lbls)


# ---------------------------------------------------------------------------
# 5. Subgroups (Factor Level Order Preservation) & Frequency Weights Parity
# ---------------------------------------------------------------------------


def test_subgroups_preserve_factor_order_and_weights_invariance(tmp_path: Path) -> None:
    df_syn = _synthetic_regression_df()
    ds_syn = jt.make_dataset(df_syn, tmp_path / "sg.arrow")
    r_sg = jt.run(parametric_survival_analysis, {"data": ds_syn}, {
        "timeToEvent": "time",
        "eventStatus": "status",
        "eventIndicator": "1",
        "subgroup": ["risk"],
        "distribution": "weibull",
        "censoringSummary": True,
        "outputFormattingIncludeFullDatasetInSubgroupAnalysis": True,
    }, tmp_path=tmp_path)
    ms_rows = r_sg.table("model_summary").rows
    # Exact order: Full dataset, High, Medium, Low (NOT alphabetical High/Low/Medium!)
    assert [r["subgroup"] for r in ms_rows] == ["Full dataset", "High", "Medium", "Low"]

    # Frequency weights invariance vs row expansion
    df_w = _ovarian_df().with_columns(pl.Series("freq", [1 + (i % 3) for i in range(26)]))
    exp_idx = [i for i, f in enumerate(df_w["freq"].to_list()) for _ in range(f)]
    df_exp = df_w[exp_idx].with_columns(pl.lit(1).alias("freq"))
    ds_w = jt.make_dataset(df_w, tmp_path / "w_comp.arrow")
    ds_e = jt.make_dataset(df_exp, tmp_path / "w_exp.arrow")
    opts_w = {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "covariates": ["age"],
        "weights": "freq",
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"]]}],
        "distribution": "weibull",
    }
    rw = jt.run(parametric_survival_analysis, {"data": ds_w}, opts_w, tmp_path=tmp_path)
    re_ = jt.run(parametric_survival_analysis, {"data": ds_e}, opts_w, tmp_path=tmp_path)
    assert rw.table("model_summary").rows[0]["logLik"] == pytest.approx(re_.table("model_summary").rows[0]["logLik"], abs=1e-6)
    assert rw.table("model_summary").rows[0]["bic"] == pytest.approx(re_.table("model_summary").rows[0]["bic"], abs=1e-6)


# ---------------------------------------------------------------------------
# 6. Multi-Dataset NEO `predictionData` Slot, Population Avg, Ratios & Exports
# ---------------------------------------------------------------------------


def test_multidataset_prediction_data_slot_and_zero_disk_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    df_fit = _synthetic_regression_df()
    # D11-encode primary dataset while keeping plain display names in external predictionData!
    ds_fit, tok = jt.make_encoded_dataset(df_fit, tmp_path / "fit_enc")
    t_col, s_col, age_col, risk_col = tok["time"], tok["status"], tok["age"], tok["risk"]

    df_pred = pl.DataFrame({
        "age": [40.0, 55.0, 70.0],
        "risk": ["High", "Medium", "Low"],
    })
    ds_pred = jt.make_dataset(df_pred, tmp_path / "pred_ext.arrow")

    opts_ext = {
        "timeToEvent": t_col,
        "eventStatus": s_col,
        "eventIndicator": "1",
        "covariates": [age_col],
        "factors": [risk_col],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [[age_col], [risk_col]]}],
        "distribution": "weibull",
        "predictionsPredictFor": "csv",
        "predictionsOutcomeSurvivalTime": True,
        "predictionsLifetimePercentiles": False,
        "predictionsLifetimeMedian": True,
        "predictionsOutcomeSurvivalProbability": True,
        "predictionsTimeGrid": "customAbsolute",
        "predictionsTimeValues": "100, 250",
        "predictionsOutputTable": True,
        "predictionsOutputPlot": True,
        "confidenceIntervalSimulationDraws": 400,
        "setSeed": True,
        "seed": 7,
    }

    # 1) Bound predictionData succeeds and matches column names via display names!
    r_ok = jt.run(parametric_survival_analysis, {"data": ds_fit, "predictionData": ds_pred}, opts_ext, tmp_path=tmp_path)
    jt.assert_valid_document(r_ok.document)
    jt.assert_no_leaked_tokens(r_ok.document, check_ids=True)
    med_tbl = [n for n in r_ok.document.nodes if n.type == "table" and "medianSurvivalTime" in n.id][0]
    assert len(med_tbl.rows) == 3
    # Higher risk group ("Low" has +1.0 shift) should predict longer median than "High"
    assert med_tbl.rows[2]["est"] > med_tbl.rows[0]["est"]

    # 2) Unbound predictionData emits friendly warning callout without crashing
    r_unbound = jt.run(parametric_survival_analysis, {"data": ds_fit}, opts_ext, tmp_path=tmp_path)
    assert any(n.type == "callout" and n.id == "prediction_data_missing" for n in r_unbound.document.nodes)

    # 3) Missing required column in predictionData emits clean error callout
    ds_bad = jt.make_dataset(pl.DataFrame({"age": [50.0]}), tmp_path / "pred_bad.arrow")
    r_bad = jt.run(parametric_survival_analysis, {"data": ds_fit, "predictionData": ds_bad}, opts_ext, tmp_path=tmp_path)
    assert any(n.type == "callout" and n.id == "prediction_data_columns_missing" for n in r_bad.document.nodes)


def test_population_standardization_and_ratios(tmp_path: Path) -> None:
    df_syn = _synthetic_regression_df()
    ds_syn = jt.make_dataset(df_syn, tmp_path / "pop.arrow")
    opts_ratio = {
        "timeToEvent": "time",
        "eventStatus": "status",
        "eventIndicator": "1",
        "covariates": ["age"],
        "factors": ["risk"],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["risk"]]}],
        "distribution": "weibull",
        "predictionsPredictFor": "variables",
        "predictionsXAxisVariables": ["risk"],
        "predictionsUnassignedReferenceValues": "average",
        "predictionsOutcomeTimeRatio": True,
        "predictionsOutcomeRelativeSurvivalTime": True,
        "predictionsLifetimePercentiles": False,
        "predictionsLifetimeMedian": True,
        "predictionsOutputTable": True,
        "predictionsOutputPlot": False,
        "confidenceIntervalSimulationDraws": 600,
        "setSeed": True,
        "seed": 11,
    }
    res = jt.run(parametric_survival_analysis, {"data": ds_syn}, opts_ratio, tmp_path=tmp_path)
    tr_rows = [n for n in res.document.nodes if n.type == "table" and "timeRatioMedian" in n.id][0].rows
    af_rows = [n for n in res.document.nodes if n.type == "table" and "relativeMedianSurvivalTime" in n.id][0].rows
    for tr, af in zip(tr_rows, af_rows):
        assert tr["est"] * af["est"] == pytest.approx(1.0, rel=1e-10)
        assert tr["lcl"] * af["ucl"] == pytest.approx(1.0, rel=1e-4)

    # Population standardization survival probability
    opts_pop = {
        "timeToEvent": "time",
        "eventStatus": "status",
        "eventIndicator": "1",
        "covariates": ["age"],
        "factors": ["risk"],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["risk"]]}],
        "distribution": "weibull",
        "predictionsPredictFor": "variables",
        "predictionsXAxisVariables": ["risk"],
        "predictionsUnassignedReferenceValues": "population",
        "predictionsOutcomeSurvivalProbability": True,
        "predictionsTimeGrid": "customAbsolute",
        "predictionsTimeValues": "100",
        "predictionsOutputTable": True,
        "predictionsOutputPlot": False,
        "predictionsDisplayConfidenceIntervals": False,
    }
    r_pop = jt.run(parametric_survival_analysis, {"data": ds_syn}, opts_pop, tmp_path=tmp_path)
    pop_tbl = [n for n in r_pop.document.nodes if n.type == "table" and "survivalProbability" in n.id][0]
    assert len(pop_tbl.rows) == 3
    assert all(0.0 < r["m_0_est"] < 1.0 if "m_0_est" in r else 0.0 < r["survivalProbability_0_est"] < 1.0 for r in pop_tbl.rows)


def test_output_column_exports_and_missing_outcome_dataset_export(tmp_path: Path) -> None:
    df = _ovarian_df()
    # Append 2 rows with missing outcome for dataset-mode predictions & alignment check!
    df_with_na = pl.concat([
        df,
        pl.DataFrame({"futime": [None, None], "fustat": [None, None], "age": [50.0, 65.0], "rx": ["1", "2"]}),
    ])
    ds = jt.make_dataset(df_with_na, tmp_path / "exp.arrow")
    opts = {
        "timeToEvent": "futime",
        "eventStatus": "fustat",
        "eventIndicator": "1",
        "covariates": ["age"],
        "factors": ["rx"],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["rx"]]}],
        "distribution": "all",
        "selectedParametricDistributionsWeibull": True,
        "selectedParametricDistributionsLogNormal": True,
        "selectedParametricDistributionsExponential": False,
        "selectedParametricDistributionsGamma": False,
        "selectedParametricDistributionsGeneralizedF": False,
        "selectedParametricDistributionsGeneralizedGamma": False,
        "selectedParametricDistributionsGompertz": False,
        "selectedParametricDistributionsLogLogistic": False,
        "exportColumnPrefix": "Surv",
        "exportResidualsResponse": True,
        "exportResidualsCoxSnell": True,
        "exportFittedValuesMeanSurvivalTime": True,
        "exportFittedValuesMedianSurvivalTime": True,
        "predictionsPredictFor": "dataset",
        "predictionsOutcomeSurvivalTime": True,
        "predictionsLifetimePercentiles": False,
        "predictionsLifetimeMedian": True,
        "predictionsOutputPlot": False,
        "predictionsOutputTable": True,
        "predictionsOutputExportPredictionsToDataset": True,
        "predictionsOutputExportPredictionsToDatasetColumnPrefix": "Pred",
        "predictionsDisplayConfidenceIntervals": False,
    }
    res = jt.run(parametric_survival_analysis, {"data": ds}, opts, tmp_path=tmp_path)
    jt.assert_valid_document(res.document)

    out_cols = {n.columnName: n for n in res.document.nodes if n.type == "column_output"}
    # Expect WB-M1 and LN-M1 short codes with prefix "Surv: "
    assert "Surv: WB-M1: Fitted mean survival time" in out_cols
    assert "Surv: WB-M1: Fitted median survival time" in out_cols
    assert "Surv: WB-M1: Response residual" in out_cols
    assert "Surv: WB-M1: Cox-Snell residual" in out_cols
    assert "Surv: LN-M1: Fitted median survival time" in out_cols
    assert "Pred: WB-M1: Median Survival Time" in out_cols

    # Check row alignment: 28 total rows; fitted exports have 26 non-null + 2 None at tail
    wb_med_node = out_cols["Surv: WB-M1: Fitted median survival time"]
    wb_med_df = res.output_column_frame(wb_med_node.outputKey)
    wb_med_vals = wb_med_df["value"].to_list()
    assert len(wb_med_vals) == 28
    assert all(v is not None and v > 0.0 for v in wb_med_vals[:26])
    assert wb_med_vals[26] is None and wb_med_vals[27] is None

    # Dataset missing-outcome prediction exports have 26 None + 2 finite predictions at tail!
    pred_med_node = out_cols["Pred: WB-M1: Median Survival Time"]
    pred_med_vals = res.output_column_frame(pred_med_node.outputKey)["value"].to_list()
    assert len(pred_med_vals) == 28
    assert all(v is None for v in pred_med_vals[:26])
    assert pred_med_vals[26] is not None and pred_med_vals[27] is not None


# ---------------------------------------------------------------------------
# 7. Diagnostics, Probability Paper Plots, CAS Caching & D11 Token Safety
# ---------------------------------------------------------------------------


def test_probability_plot_canvases_and_plotting_positions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    # Unit-check plotting position formulas directly
    t = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    e = np.array([1.0, 0.0, 1.0, 1.0, 1.0])
    w = np.ones(5)
    for method in ("median", "benard", "hazen", "mean", "blom", "kaplanMeier"):
        for adj in ("johnson", "kaplanMeier"):
            ft, fp = _empirical_plotting_positions(t, e, w, method=method, rank_adj=adj, ties="none")
            assert len(ft) == 4
            assert np.all((fp > 0.0) & (fp < 1.0))
            assert np.all(np.diff(fp) >= 0.0)

    # Full end-to-end probability plot across canvases & density plot
    ds = jt.make_dataset(_ovarian_df(), tmp_path / "pp.arrow")
    for canvas in ("weibull", "exponential", "lognormal", "loglogistic"):
        res = jt.run(parametric_survival_analysis, {"data": ds}, {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "distribution": "weibull",
            "probabilityPlot": True,
            "probabilityPlotCanvas": canvas,
            "probabilityPlotEmpiricalPointsCoordinates": True,
            "probabilityPlotCensoringEvents": True,
            "probabilityPlotConfidenceIntervals": True,
            "confidenceIntervalSimulationDraws": 300,
            "setSeed": True,
            "seed": 1,
        }, tmp_path=tmp_path)
        jt.assert_valid_document(res.document)
        assert any(n.type == "plot" and canvas in n.id for n in res.document.nodes)


def test_cas_caching_and_d11_token_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    df = _synthetic_regression_df()
    ds, tok = jt.make_encoded_dataset(df, tmp_path / "d11_cas")
    t_col, s_col, age_col, risk_col = tok["time"], tok["status"], tok["age"], tok["risk"]

    cache = jasp.LocalDiskCas(tmp_path / "cas")
    opts_base = {
        "timeToEvent": t_col,
        "eventStatus": s_col,
        "eventIndicator": "1",
        "covariates": [age_col],
        "factors": [risk_col],
        "modelTerms": [{"name": "model1", "title": "Model 1", "components": [[age_col], [risk_col]]}],
        "distribution": "weibull",
        "fittedModelEquation": True,
        "coefficientsCovarianceMatrix": True,
        "predictionsOutcomeSurvivalProbability": True,
        "predictionsTimeIntervals": 9,
        "predictionsOutputPlot": True,
        "predictionsOutputTable": True,
        "predictionsDisplayKaplanMeier": True,
        "predictionsDisplayCensoringEvents": True,
        "densityPlot": True,
        "densityPlotConfidenceIntervals": True,
        "probabilityPlot": True,
        "residualPlotResidualVsTime": True,
        "residualPlotResidualVsPredictors": True,
        "residualPlotResidualVsPredicted": True,
        "residualPlotResidualHistogram": True,
        "residualPlotResidualType": "coxSnell",
        "exportResidualsCoxSnell": True,
        "exportFittedValuesMeanSurvivalTime": True,
        "confidenceIntervalSimulationDraws": 300,
        "setSeed": True,
        "seed": 1,
    }

    r1 = jt.run(parametric_survival_analysis, {"data": ds}, opts_base, tmp_path=tmp_path, cache=cache, cas_threshold_ms=0.0)
    jt.assert_valid_document(r1.document)
    jt.assert_no_leaked_tokens(r1.document, check_ids=True)
    assert r1.stats.misses_persisted >= 1

    # Toggle UI/plot/CI/title options only -> MLE fitting step MUST hit CAS cache!
    opts_2 = {
        **opts_base,
        "modelTerms": [{"name": "model1", "title": "Renamed Model", "components": [[age_col], [risk_col]]}],
        "coefficientsConfidenceIntervalsLevel": 0.90,
        "densityPlot": False,
        "probabilityPlot": False,
    }
    r2 = jt.run(parametric_survival_analysis, {"data": ds}, opts_2, tmp_path=tmp_path, cache=cache, cas_threshold_ms=0.0)
    assert r2.stats.hits >= 1
    assert r2.stats.misses_persisted == 0


def test_zero_host_disk_io_and_qml_option_contract() -> None:
    # Verify static contract: parametric.py contains ZERO host disk I/O calls
    src_path = Path(__file__).resolve().parents[1] / "src" / "jasp_survival" / "parametric.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_funcs = {"open"}
    forbidden_attrs = {"read_csv", "read_text", "read_bytes", "read_parquet", "read_ipc", "scan_csv"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_funcs:
                pytest.fail(f"Forbidden host disk I/O call '{node.func.id}()' found in parametric.py")
            if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_attrs:
                pytest.fail(f"Forbidden host disk I/O call '.{node.func.attr}()' found in parametric.py")

    # Verify zero jasp-check warnings for ParametricSurvivalAnalysis
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    param_warnings = [w for w in warnings if "ParametricSurvivalAnalysis" in w]
    assert param_warnings == []
    assert ParametricSurvivalOptions.model_config.get("populate_by_name") is True


# ---------------------------------------------------------------------------
# 8. Regression Tests (Classic R462 3-Way Cross-Verification Fixes)
# ---------------------------------------------------------------------------


def test_loglogistic_overflow_free_extreme_params_and_mle(tmp_path: Path) -> None:
    """P0 #1: Log-logistic logpdf/logsf/logcdf must never overflow or create a +inf ridge."""
    t = np.array([1.0, 10.0, 50.0], dtype=np.float64)

    # Extreme u >> +500 (huge shape, tiny scale)
    shape_hi, scale_lo = 1e15, 1e-16
    lp, lc, ls = flexsurv_eval("llogis", t, {"shape": shape_hi, "scale": scale_lo})
    assert np.all(np.isfinite(lp))
    assert np.all(lp < -1e15)  # strictly huge negative, NEVER spurious positive
    assert np.all(ls < -1e15)
    assert np.allclose(lc, 0.0, atol=1e-12)

    # Same check for parametric_mixture._fast_censored_ll
    ev = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    ll_fast = _fast_censored_ll(
        "llogis", {"shape": shape_hi, "scale": scale_lo}, "right", t1=t, t2=None, event=ev
    )
    assert np.all(np.isfinite(ll_fast))
    assert np.allclose(ll_fast, np.where(ev.astype(bool), lp, ls), rtol=1e-12, atol=1e-12)

    # Extreme u << -500 (huge shape, huge scale)
    lp2, lc2, ls2 = flexsurv_eval("llogis", t, {"shape": 1e15, "scale": 1e16})
    assert np.all(np.isfinite(lp2))
    assert np.all(lp2 < -1e15)
    assert np.all(lc2 < -1e15)
    assert np.allclose(ls2, 0.0, atol=1e-12)

    # Moderate parameters: exact probability identity F(t) + S(t) = 1 & parity with _fast_censored_ll
    lp3, lc3, ls3 = flexsurv_eval("llogis", t, {"shape": 1.724, "scale": 33.58})
    assert np.allclose(np.exp(lc3) + np.exp(ls3), 1.0, atol=1e-14)
    ll_fast3 = _fast_censored_ll(
        "llogis", {"shape": 1.724, "scale": 33.58}, "right", t1=t, t2=None, event=ev
    )
    assert np.allclose(ll_fast3, np.where(ev.astype(bool), lp3, ls3), rtol=1e-14, atol=1e-14)

    # End-to-end MLE convergence on ovarian data: finite negative logLik and valid CIs
    ds = jt.make_dataset(_ovarian_df(), tmp_path / "ovarian_llogis.arrow")
    res = jt.run(
        parametric_survival_analysis,
        {"data": ds},
        {
            "censoringType": "right",
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "distribution": "logLogistic",
            "modelSummary": True,
            "coefficients": True,
            "coefficientsConfidenceIntervals": True,
        },
        tmp_path=tmp_path,
    )
    jt.assert_valid_document(res.document)
    ms_row = res.table("model_summary").rows[0]
    assert math.isfinite(ms_row["logLik"]) and ms_row["logLik"] < 0.0
    coefs = {r["coefficient"]: r for r in res.table("coefficients_summary").rows}
    assert 0.1 < coefs["shape"]["est"] < 20.0
    assert 10.0 < coefs["scale"]["est"] < 1e5
    assert coefs["shape"]["se"] is not None and coefs["shape"]["se"] > 0.0
    assert coefs["scale"]["se"] is not None and coefs["scale"]["se"] > 0.0


def test_censoring_summary_excludes_missing_predictors(tmp_path: Path) -> None:
    """P0 #2: Censoring Summary must count complete cases matching the fitted model sample."""
    # 20 rows total:
    # - rows 0..1: missing time / status (2 omitted)
    # - rows 2..4: valid time/status (2 events, 1 censored), missing covariate age (3 omitted)
    # - rows 5..6: valid time/status (1 event, 1 censored), missing factor arm (2 omitted)
    # - rows 7..19: 13 complete cases -> 8 Events, 5 Censored
    df = pl.DataFrame(
        {
            "time": [
                None, 15.0,
                10.0, 20.0, 30.0,
                12.0, 24.0,
                5.0, 8.0, 11.0, 14.0, 18.0, 22.0, 27.0, 33.0, 40.0, 48.0, 55.0, 62.0, 70.0,
            ],
            "status": [
                "1", None,
                "1", "1", "0",
                "1", "0",
                "1", "1", "0", "1", "1", "0", "1", "0", "1", "1", "0", "1", "0",
            ],
            "age": [
                50.0, 52.0,
                None, float("nan"), None,
                45.0, 60.0,
                40.0, 44.0, 48.0, 51.0, 55.0, 58.0, 61.0, 63.0, 66.0, 69.0, 71.0, 74.0, 77.0,
            ],
            "arm": [
                "A", "B",
                "A", "B", "A",
                None, None,
                "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A",
            ],
            "site": [
                "S1", "S2",
                "S1", "S2", "S1",
                "S2", "S1",
                "S1", "S1", "S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2", "S2", "S2", "S2",
            ],
        }
    )
    ds = jt.make_dataset(df, tmp_path / "missing_preds.arrow")

    # 1) ParametricSurvivalAnalysis (no subgroup)
    res = jt.run(
        parametric_survival_analysis,
        {"data": ds},
        {
            "censoringType": "right",
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "covariates": ["age"],
            "factors": ["arm"],
            "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["arm"]]}],
            "distribution": "logNormal",
            "censoringSummary": True,
            "modelSummary": True,
        },
        tmp_path=tmp_path,
    )
    jt.assert_valid_document(res.document)
    cs = {r["type"]: r["count"] for r in res.table("censoring_summary").rows}
    assert cs == {"Events": 8, "Censored": 5}
    ms_notes = [fn.text for fn in (res.table("model_summary").footnotes or [])]
    assert any("7 observations omitted" in note for note in ms_notes)

    # 2) ParametricSurvivalAnalysis with subgroups (S1: 4 events, 2 cens; S2: 4 events, 3 cens)
    res_sg = jt.run(
        parametric_survival_analysis,
        {"data": ds},
        {
            "censoringType": "right",
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "covariates": ["age"],
            "subgroup": ["site"],
            "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"]]}],
            "distribution": "weibull",
            "censoringSummary": True,
            "modelSummary": True,
        },
        tmp_path=tmp_path,
    )
    jt.assert_valid_document(res_sg.document)
    sg_rows = res_sg.table("censoring_summary").rows
    # Note: arm is NOT in modelTerms here, so rows 5 (S2, event) and 6 (S1, cens) are kept!
    # Complete cases for (time, status, age, site): rows 5..19 = 15 rows ->
    # S1: row 6 (0) + rows 7..12 (1,1,0,1,1,0) => 4 events, 3 censored
    # S2: row 5 (1) + rows 13..19 (1,0,1,1,0,1,0) => 5 events, 3 censored
    by_pair: dict[tuple[str, str], int] = {}
    cur_type = ""
    for r in sg_rows:
        if r["type"]:
            cur_type = r["type"]
        by_pair[(cur_type, r["subgroup"])] = r["count"]
    assert by_pair[("Events", "S1")] == 4
    assert by_pair[("Censored", "S1")] == 3
    assert by_pair[("Events", "S2")] == 5
    assert by_pair[("Censored", "S2")] == 3

    # 3) ParametricMixtureSurvivalAnalysis also excludes missing predictor rows in Censoring Summary
    res_mix = jt.run(
        parametric_mixture_survival_analysis,
        {"data": ds},
        {
            "censoringType": "right",
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "covariates": ["age"],
            "factors": ["arm"],
            "modelTerms": [{"name": "model1", "title": "Model 1", "components": [["age"], ["arm"]]}],
            "distribution": "logNormal",
            "mixtureComponents": "1",
            "censoringSummary": True,
            "modelSummary": True,
        },
        tmp_path=tmp_path,
    )
    jt.assert_valid_document(res_mix.document)
    cs_mix = {r["type"]: r["count"] for r in res_mix.table("censoring_summary").rows}
    assert cs_mix == {"Events": 8, "Censored": 5}


def test_flexsurv_eval_and_hazard_at_zero_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #3: flexsurv_eval and hazard predictions must match R flexsurv at t == 0 vs t < 0."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    t_vec = np.array([-1.0, 0.0, 2.0], dtype=np.float64)

    # Exponential: f(0) = h(0) = rate, f(-1) = 0
    lp, lc, ls = flexsurv_eval("exp", t_vec, {"rate": 0.05})
    assert lp[0] == -np.inf and lc[0] == -np.inf and ls[0] == 0.0
    assert lp[1] == pytest.approx(math.log(0.05), rel=1e-12)
    assert lc[1] == -np.inf and ls[1] == 0.0
    assert lp[2] == pytest.approx(math.log(0.05) - 0.1, rel=1e-12)

    # Gompertz: f(0) = h(0) = rate for positive, negative, and zero shape
    for sh in (0.01, -0.01, 0.0):
        lp_g, lc_g, ls_g = flexsurv_eval("gompertz", t_vec, {"shape": sh, "rate": 0.02})
        assert lp_g[0] == -np.inf and ls_g[0] == 0.0
        assert lp_g[1] == pytest.approx(math.log(0.02), rel=1e-12)
        assert lc_g[1] == -np.inf and ls_g[1] == 0.0

    # Weibull, Gamma, Log-logistic boundary behavior at t == 0 across shape < 1, == 1, > 1
    assert flexsurv_eval("weibull", 0.0, {"shape": 0.5, "scale": 2.0})[0][0] == np.inf
    assert flexsurv_eval("weibull", 0.0, {"shape": 1.0, "scale": 2.0})[0][0] == pytest.approx(-math.log(2.0))
    assert flexsurv_eval("weibull", 0.0, {"shape": 2.0, "scale": 2.0})[0][0] == -np.inf

    assert flexsurv_eval("gamma", 0.0, {"shape": 0.5, "rate": 2.0})[0][0] == np.inf
    assert flexsurv_eval("gamma", 0.0, {"shape": 1.0, "rate": 2.0})[0][0] == pytest.approx(math.log(2.0))
    assert flexsurv_eval("gamma", 0.0, {"shape": 2.0, "rate": 2.0})[0][0] == -np.inf

    assert flexsurv_eval("llogis", 0.0, {"shape": 0.5, "scale": 2.0})[0][0] == np.inf
    assert flexsurv_eval("llogis", 0.0, {"shape": 1.0, "scale": 2.0})[0][0] == pytest.approx(-math.log(2.0))
    assert flexsurv_eval("llogis", 0.0, {"shape": 2.0, "scale": 2.0})[0][0] == -np.inf

    assert flexsurv_eval("lnorm", 0.0, {"meanlog": 1.0, "sdlog": 0.5})[0][0] == -np.inf

    # _eval_measure_vec preserves exact Inf at t == 0 for shape < 1 (no exp(700) clipping!)
    h_wb_lt1 = _eval_measure_vec("weibull", "hazard", np.array([0.0, 1.0]), {"shape": np.array([0.5]), "scale": np.array([2.0])})
    assert math.isinf(h_wb_lt1[0]) and h_wb_lt1[0] > 0.0
    assert math.isfinite(h_wb_lt1[1])

    # End-to-end Predicted Hazard at Time = 0.0 for Exponential and Gompertz
    ds = jt.make_dataset(_ovarian_df(), tmp_path / "ovarian_haz0.arrow")
    res = jt.run(
        parametric_survival_analysis,
        {"data": ds},
        {
            "censoringType": "right",
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "distribution": "all",
            "selectedParametricDistributionsExponential": True,
            "selectedParametricDistributionsGompertz": True,
            "selectedParametricDistributionsWeibull": True,
            "selectedParametricDistributionsGamma": False,
            "selectedParametricDistributionsLogNormal": False,
            "selectedParametricDistributionsLogLogistic": False,
            "selectedParametricDistributionsGeneralizedGamma": False,
            "selectedParametricDistributionsGeneralizedGammaOriginal": False,
            "selectedParametricDistributionsGeneralizedF": False,
            "selectedParametricDistributionsGeneralizedFOriginal": False,
            "coefficients": True,
            "predictionsOutcomeHazard": True,
            "predictionsOutputTable": True,
            "predictionsOutputTableFormat": "long",
            "predictionsOutputPlot": True,
            "predictionsTimeIntervals": 5,
            "setSeed": True,
            "seed": 42,
            "confidenceIntervalSimulationDraws": 300,
        },
        tmp_path=tmp_path,
    )
    jt.assert_valid_document(res.document)

    # Extract fitted rates for Exponential & Gompertz
    coefs = res.table("coefficients_summary").rows
    dist_cur = ""
    rates: dict[str, float] = {}
    for r in coefs:
        if r.get("distribution"):
            dist_cur = r["distribution"]
        if r["coefficient"] == "rate":
            rates[dist_cur] = float(r["est"])

    exp_haz0 = {r["at"]: r for r in res.table("pred_tbl_hazard_0_fullDataset_exp_model1").rows}[0.0]
    assert exp_haz0["est"] == pytest.approx(rates["Exponential"], rel=1e-10)
    assert exp_haz0["lcl"] > 0.0 and exp_haz0["ucl"] > exp_haz0["est"]

    gomp_haz0 = {r["at"]: r for r in res.table("pred_tbl_hazard_1_fullDataset_gompertz_model1").rows}[0.0]
    assert gomp_haz0["est"] == pytest.approx(rates["Gompertz"], rel=1e-10)
    assert gomp_haz0["lcl"] > 0.0 and gomp_haz0["ucl"] > gomp_haz0["est"]

    wb_haz0 = {r["at"]: r for r in res.table("pred_tbl_hazard_2_fullDataset_weibull_model1").rows}[0.0]
    assert wb_haz0["est"] == pytest.approx(0.0, abs=1e-12)
