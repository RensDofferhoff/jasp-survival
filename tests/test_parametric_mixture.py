"""Comprehensive test suite for NEO `ParametricMixtureSurvivalAnalysis`."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
import jasp.testing as jt

from jasp_survival import MODULE
from jasp_survival._common import flexsurv_eval, flexsurv_mean
from jasp_survival.parametric_mixture import (
    _mixture_eval_curves,
    _mixture_mean,
    _mixture_quantile,
    parametric_mixture_survival_analysis,
)


# ---------------------------------------------------------------------------
# Synthetic Data Generators
# ---------------------------------------------------------------------------


def _make_bimodal_weibull(
    n: int = 240,
    pi1: float = 0.35,
    shape1: float = 3.2,
    scale1: float = 10.0,
    shape2: float = 2.6,
    scale2: float = 120.0,
    censor_rate: float = 0.12,
    seed: int = 123,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n1 = int(round(n * pi1))
    n2 = n - n1
    t1 = scale1 * rng.weibull(shape1, size=n1)
    t2 = scale2 * rng.weibull(shape2, size=n2)
    t_true = np.concatenate([t1, t2])
    true_comp = np.concatenate([np.ones(n1, dtype=int), np.full(n2, 2, dtype=int)])

    # Independent right censoring
    is_cens = rng.random(n) < censor_rate
    c_mult = rng.uniform(0.3, 0.95, size=n)
    t_obs = np.where(is_cens, t_true * c_mult, t_true)
    status = np.where(is_cens, "0", "1")
    order = rng.permutation(n)
    return pl.DataFrame(
        {
            "time": t_obs[order].astype(float),
            "status": status[order].tolist(),
            "true_comp": true_comp[order].tolist(),
        }
    )


def _make_trimodal_lnorm(n: int = 330, seed: int = 77) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    counts = [int(n * 0.25), int(n * 0.45), n - int(n * 0.25) - int(n * 0.45)]
    mus = [1.0, 3.2, 5.4]
    sds = [0.22, 0.28, 0.24]
    ts = [np.exp(rng.normal(m, s, size=c)) for m, s, c in zip(mus, sds, counts)]
    t_all = np.concatenate(ts)
    ev = np.where(rng.random(n) < 0.92, "1", "0")
    perm = rng.permutation(n)
    return pl.DataFrame({"time": t_all[perm], "status": ev[perm].tolist()})


def _fast_opts(**extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "timeToEvent": "time",
        "eventStatus": "status",
        "eventIndicator": "1",
        "mixtureStartingValuesRandomCount": 3,
        "mixtureStartMembershipProbabilities": "0.95",
        "mixtureEmIterations": 5,
        "setSeed": True,
        "seed": 1,
    }
    base.update(extra)
    return base


# ---------------------------------------------------------------------------
# 1. QML Contract & Readiness Checks
# ---------------------------------------------------------------------------


def test_qml_options_zero_warnings() -> None:
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    pm_warnings = [w for w in warnings if "ParametricMixtureSurvivalAnalysis" in w]
    assert pm_warnings == [], f"Unexpected QML option warnings: {pm_warnings}"


def test_empty_or_unready_options_return_empty_report() -> None:
    df = _make_bimodal_weibull(n=40)
    res = jt.run(parametric_mixture_survival_analysis, {"data": df}, {})
    jt.assert_valid_document(res.document)
    assert res.node_ids == []


# ---------------------------------------------------------------------------
# 2. Exact 1-Component Parity Across Parametric Families
# ---------------------------------------------------------------------------


def test_one_component_exact_exponential_and_lognormal() -> None:
    rng = np.random.default_rng(2025)
    t = rng.exponential(scale=25.0, size=150)
    ev = (rng.random(150) < 0.8).astype(int)
    df = pl.DataFrame({"time": t, "status": [str(e) for e in ev]})

    # Exponential exact closed-form MLE: rate = sum(ev) / sum(t)
    expected_rate = float(np.sum(ev) / np.sum(t))
    expected_ll = float(np.sum(ev * np.log(expected_rate) - expected_rate * t))
    res_exp = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(distribution="exponential", mixtureComponents="1"),
    )
    jt.assert_valid_document(res_exp.document)
    sum_row = res_exp.table("summary_table").rows[0]
    coef_row = res_exp.table("coefficients_table").rows[0]
    assert math.isclose(sum_row["logLik"], expected_ll, rel_tol=1e-7)
    assert sum_row["df"] == 1
    assert math.isclose(coef_row["est"], expected_rate, rel_tol=1e-5)

    # Uncensored Log-normal exact closed-form MLE
    t_ln = np.exp(rng.normal(2.5, 0.7, size=180))
    df_ln = pl.DataFrame({"time": t_ln, "status": ["1"] * 180})
    lt = np.log(t_ln)
    mu_hat = float(np.mean(lt))
    sd_hat = float(np.sqrt(np.mean((lt - mu_hat) ** 2)))
    ll_ln = float(np.sum(stats.lognorm.logpdf(t_ln, s=sd_hat, scale=math.exp(mu_hat))))
    res_ln = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_ln},
        _fast_opts(distribution="logNormal", mixtureComponents="1"),
    )
    jt.assert_valid_document(res_ln.document)
    assert math.isclose(res_ln.table("summary_table").rows[0]["logLik"], ll_ln, rel_tol=1e-7)
    coefs = {r["coefficient"]: r["est"] for r in res_ln.table("coefficients_table").rows}
    assert math.isclose(coefs["meanlog"], mu_hat, rel_tol=1e-5)
    assert math.isclose(coefs["sdlog"], sd_hat, rel_tol=1e-5)


@pytest.mark.parametrize(
    "dist_qml",
    [
        "exponential",
        "weibull",
        "logNormal",
        "logLogistic",
        "gamma",
        "gompertz",
        "generalizedGamma",
        "generalizedGammaOriginal",
        "generalizedF",
        "generalizedFOriginal",
    ],
)
def test_all_ten_flexsurv_families_fit_cleanly(dist_qml: str) -> None:
    rng = np.random.default_rng(11)
    t = 15.0 * rng.weibull(1.8, size=80)
    ev = np.where(rng.random(80) < 0.85, "1", "0")
    df = pl.DataFrame({"time": t, "status": ev.tolist()})

    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(distribution=dist_qml, mixtureComponents="1"),
    )
    jt.assert_valid_document(res.document)
    row = res.table("summary_table").rows[0]
    assert math.isfinite(row["logLik"])
    assert math.isfinite(row["aic"])
    assert math.isfinite(row["bic"])


# ---------------------------------------------------------------------------
# 3. 2-Component & 3-Component Mixture Recovery + Mean/Median + Classification
# ---------------------------------------------------------------------------


def test_bimodal_weibull_two_component_recovery() -> None:
    df = _make_bimodal_weibull(
        n=300, pi1=0.35, shape1=3.2, scale1=10.0, shape2=2.6, scale2=120.0, censor_rate=0.10, seed=42
    )
    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            mixtureMeanAndMedian=True,
            mixtureClassification=True,
            mixtureEstimationDiagnostics=True,
            coefficientsCovarianceMatrix=True,
            fittedModelEquation=True,
        ),
    )
    jt.assert_valid_document(res.document)

    # Check parameter recovery & canonical ascending median ordering
    c_rows = res.table("coefficients_table").rows
    assert len(c_rows) == 6
    pi1_hat = c_rows[0]["est"]
    sh1_hat = c_rows[1]["est"]
    sc1_hat = c_rows[2]["est"]
    pi2_hat = c_rows[3]["est"]
    sh2_hat = c_rows[4]["est"]
    sc2_hat = c_rows[5]["est"]

    assert math.isclose(pi1_hat + pi2_hat, 1.0, abs_tol=1e-9)
    assert abs(pi1_hat - 0.35) < 0.08
    assert abs(sc1_hat - 10.0) < 2.0
    assert abs(sc2_hat - 120.0) < 15.0
    assert abs(sh1_hat - 3.2) < 0.9
    assert abs(sh2_hat - 2.6) < 0.7
    assert sc1_hat < sc2_hat  # canonical ordering

    # Verify positive-definite Hessian & finite SEs/CIs
    for r in c_rows:
        assert r["se"] is not None and r["se"] > 0.0
        assert r["lower"] is not None and r["upper"] is not None
        assert r["lower"] < r["est"] < r["upper"]

    # Verify Mixture Mean = sum_k pi_k E[T_k] and Mixture Median solves S_mix(m) = 0.5
    mm_rows = res.table("mixture_components_table").rows
    mix_mean = mm_rows[0]["est"]
    mix_med = mm_rows[1]["est"]
    comp1_mean = mm_rows[2]["est"]
    comp2_mean = mm_rows[4]["est"]

    expected_mix_mean = pi1_hat * comp1_mean + pi2_hat * comp2_mean
    assert math.isclose(mix_mean, expected_mix_mean, rel_tol=1e-9)

    base_params = [{"shape": sh1_hat, "scale": sc1_hat}, {"shape": sh2_hat, "scale": sc2_hat}]
    sf_at_med = float(_mixture_eval_curves("weibull", np.array([mix_med]), base_params, [pi1_hat, pi2_hat])["sf"][0])
    assert math.isclose(sf_at_med, 0.5, abs_tol=1e-9)

    # Verify classification summary & high entropy
    cl_tbl = res.table("mixture_classification_table")
    assert sum(r["count"] for r in cl_tbl.rows) == 300
    assert math.isclose(sum(r["proportion"] for r in cl_tbl.rows), 1.0, abs_tol=1e-9)
    assert all(r["meanPosterior"] > 0.90 for r in cl_tbl.rows)
    assert any("relative entropy" in fn.text for fn in cl_tbl.footnotes)

    # Verify estimation diagnostics
    dg = res.table("mixture_diagnostics_table").rows[0]
    assert dg["components"] == 2
    assert dg["starts"] >= 5
    assert dg["failedStarts"] == 0
    assert dg["converged"] == "yes"
    assert dg["hessian"] == "yes"

    # Covariance matrix & fitted equation present
    cov_tbl = res.table("coefficients_covariance_matrix")
    assert len(cov_tbl.rows) == 5
    eq_tbl = res.table("fitted_model_equation")
    assert "S(t) =" in eq_tbl.rows[0]["equation"]


def test_trimodal_lognormal_three_component_recovery() -> None:
    df = _make_trimodal_lnorm(n=330, seed=99)
    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="logNormal",
            mixtureComponents="3",
            mixtureStartingValuesRandomCount=4,
            mixtureStartMembershipProbabilities="0.95, 0.99",
            mixtureClassification=True,
        ),
    )
    jt.assert_valid_document(res.document)
    c_rows = res.table("coefficients_table").rows
    assert len(c_rows) == 9
    mus = [r["est"] for r in c_rows if r["coefficient"] == "meanlog"]
    pis = [r["est"] for r in c_rows if r["coefficient"] == "mixing probability"]
    assert mus == sorted(mus)
    assert abs(mus[0] - 1.0) < 0.25
    assert abs(mus[1] - 3.2) < 0.25
    assert abs(mus[2] - 5.4) < 0.25
    assert math.isclose(sum(pis), 1.0, abs_tol=1e-9)
    assert abs(pis[0] - 0.25) < 0.08
    assert abs(pis[1] - 0.45) < 0.08
    assert abs(pis[2] - 0.30) < 0.08


# ---------------------------------------------------------------------------
# 4. All 4 Censoring Types + Frequency Weights + Subgroups + Covariates
# ---------------------------------------------------------------------------


def test_left_interval_and_counting_censoring_exact_loglik() -> None:
    rng = np.random.default_rng(314)

    # A. Left censoring
    n = 120
    t_true = np.concatenate([rng.lognormal(1.2, 0.3, 50), rng.lognormal(3.4, 0.3, 70)])
    is_left = rng.random(n) < 0.2
    t_obs = np.where(is_left, t_true * rng.uniform(1.05, 1.6, n), t_true)
    ev = np.where(is_left, "0", "1")
    df_left = pl.DataFrame({"time": t_obs, "status": ev.tolist()})
    res_l = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_left},
        _fast_opts(censoringType="left", censoringSummary=True, distribution="logNormal", mixtureComponents="2"),
    )
    jt.assert_valid_document(res_l.document)
    # Cross-check exact mixture log-likelihood independently
    c_rows = res_l.table("coefficients_table").rows
    p1, m1, s1 = c_rows[0]["est"], c_rows[1]["est"], c_rows[2]["est"]
    p2, m2, s2 = c_rows[3]["est"], c_rows[4]["est"], c_rows[5]["est"]
    lp1, lc1, _ = flexsurv_eval("lnorm", t_obs, {"meanlog": m1, "sdlog": s1})
    lp2, lc2, _ = flexsurv_eval("lnorm", t_obs, {"meanlog": m2, "sdlog": s2})
    ev_b = ~is_left
    ind_ll = float(
        np.sum(
            np.where(
                ev_b,
                np.log(p1 * np.exp(lp1) + p2 * np.exp(lp2)),
                np.log(p1 * np.exp(lc1) + p2 * np.exp(lc2)),
            )
        )
    )
    assert math.isclose(res_l.table("summary_table").rows[0]["logLik"], ind_ll, rel_tol=1e-7)

    # B. Interval censoring (exact + left + right + interval rows)
    t_raw = np.concatenate([rng.weibull(2.5, 50) * 10.0, rng.weibull(2.5, 70) * 80.0])
    t_start = t_raw.copy()
    t_end = t_raw.copy()
    # Left censored (NA, t2)
    t_start[:15] = np.nan
    t_end[:15] = t_raw[:15] * 1.3
    # Right censored (t1, NA)
    t_start[15:30] = t_raw[15:30] * 0.7
    t_end[15:30] = np.nan
    # Interval censored (t1, t2) with t1 < t2
    t_start[30:55] = t_raw[30:55] * 0.8
    t_end[30:55] = t_raw[30:55] * 1.25
    df_int = pl.DataFrame({"t1": t_start, "t2": t_end})
    res_i = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_int},
        _fast_opts(
            censoringType="interval",
            intervalStart="t1",
            intervalEnd="t2",
            censoringSummary=True,
            distribution="weibull",
            mixtureComponents="2",
        ),
    )
    jt.assert_valid_document(res_i.document)
    cs_map = {r["type"]: r["count"] for r in res_i.table("censoring_summary").rows}
    assert cs_map == {"Events": 65, "Left censored": 15, "Right censored": 15, "Interval censored": 25}

    # Verify exact interval-censored mixture log-likelihood independently
    ic_rows = res_i.table("coefficients_table").rows
    w1, sh1, sc1 = ic_rows[0]["est"], ic_rows[1]["est"], ic_rows[2]["est"]
    w2, sh2, sc2 = ic_rows[3]["est"], ic_rows[4]["est"], ic_rows[5]["est"]
    pars_int = [{"shape": sh1, "scale": sc1}, {"shape": sh2, "scale": sc2}]
    ll_ind = 0.0
    for a, b in zip(t_start, t_end):
        if math.isfinite(a) and math.isfinite(b) and a == b:
            ll_ind += float(_mixture_eval_curves("weibull", np.array([a]), pars_int, [w1, w2])["logpdf"][0])
        elif math.isfinite(a) and not math.isfinite(b):
            ll_ind += float(_mixture_eval_curves("weibull", np.array([a]), pars_int, [w1, w2])["logsf"][0])
        elif not math.isfinite(a) and math.isfinite(b):
            ll_ind += float(_mixture_eval_curves("weibull", np.array([b]), pars_int, [w1, w2])["logcdf"][0])
        else:
            s_a = float(_mixture_eval_curves("weibull", np.array([a]), pars_int, [w1, w2])["sf"][0])
            s_b = float(_mixture_eval_curves("weibull", np.array([b]), pars_int, [w1, w2])["sf"][0])
            ll_ind += math.log(max(s_a - s_b, 1e-300))
    assert math.isclose(res_i.table("summary_table").rows[0]["logLik"], ll_ind, rel_tol=1e-7)

    # C. Counting (left-truncated) censoring
    entry = rng.uniform(0.0, 4.0, size=n)
    stop = entry + np.concatenate([rng.weibull(2.2, 50) * 10.0, rng.weibull(2.5, 70) * 60.0])
    ev_c = np.where(rng.random(n) < 0.85, "1", "0")
    df_cnt = pl.DataFrame({"start": entry, "stop": stop, "status": ev_c.tolist()})
    res_c = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_cnt},
        _fast_opts(
            censoringType="counting",
            intervalStart="start",
            intervalEnd="stop",
            eventStatus="status",
            eventIndicator="1",
            distribution="weibull",
            mixtureComponents="2",
        ),
    )
    jt.assert_valid_document(res_c.document)
    cc_rows = res_c.table("coefficients_table").rows
    w1, sh1, sc1 = cc_rows[0]["est"], cc_rows[1]["est"], cc_rows[2]["est"]
    w2, sh2, sc2 = cc_rows[3]["est"], cc_rows[4]["est"], cc_rows[5]["est"]
    pars_c = [{"shape": sh1, "scale": sc1}, {"shape": sh2, "scale": sc2}]
    ev_cb = ev_c == "1"
    ev_mix = _mixture_eval_curves("weibull", stop, pars_c, [w1, w2])
    en_mix = _mixture_eval_curves("weibull", entry, pars_c, [w1, w2])
    num_ll = np.where(ev_cb, ev_mix["logpdf"], ev_mix["logsf"])
    den_ll = np.where(entry > 0.0, en_mix["logsf"], 0.0)
    ind_cnt_ll = float(np.sum(num_ll - den_ll))
    assert math.isclose(res_c.table("summary_table").rows[0]["logLik"], ind_cnt_ll, rel_tol=1e-7)


def test_frequency_weights_match_expanded_rows() -> None:
    df_base = _make_bimodal_weibull(n=60, seed=55).drop("true_comp")
    w = np.array([(i % 3) + 1 for i in range(60)], dtype=int)
    df_w = df_base.with_columns(pl.Series("freq", w))
    # Expanded dataset
    idx_exp = np.repeat(np.arange(60), w).tolist()
    df_exp = df_base[idx_exp]

    res_w = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_w},
        _fast_opts(weights="freq", distribution="weibull", mixtureComponents="2", censoringSummary=True),
    )
    res_e = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_exp},
        _fast_opts(distribution="weibull", mixtureComponents="2", censoringSummary=True),
    )
    assert math.isclose(
        res_w.table("summary_table").rows[0]["logLik"],
        res_e.table("summary_table").rows[0]["logLik"],
        rel_tol=1e-5,
    )
    assert math.isclose(
        res_w.table("summary_table").rows[0]["bic"],
        res_e.table("summary_table").rows[0]["bic"],
        rel_tol=1e-5,
    )
    assert res_w.table("censoring_summary").rows == res_e.table("censoring_summary").rows


def test_subgroups_preserve_non_alphabetical_factor_order() -> None:
    df1 = _make_bimodal_weibull(n=50, scale1=8.0, scale2=60.0, seed=1)
    df2 = _make_bimodal_weibull(n=50, scale1=12.0, scale2=90.0, seed=2)
    df3 = _make_bimodal_weibull(n=50, scale1=15.0, scale2=110.0, seed=3)
    levels = ["High", "Medium", "Low"]  # non-alphabetical!
    df = pl.concat(
        [
            df1.with_columns(pl.lit("High").alias("tier")),
            df2.with_columns(pl.lit("Medium").alias("tier")),
            df3.with_columns(pl.lit("Low").alias("tier")),
        ]
    ).with_columns(pl.col("tier").cast(pl.Enum(levels)))

    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            subgroup=["tier"],
            distribution="weibull",
            mixtureComponents="2",
            outputFormattingIncludeFullDatasetInSubgroupAnalysis=True,
        ),
    )
    jt.assert_valid_document(res.document)
    # Summary tables or coefficients rows preserve Full dataset -> High -> Medium -> Low
    coef_rows = res.table("coefficients_table").rows
    seen_sg = list(dict.fromkeys(r["subgroup"] for r in coef_rows))
    assert seen_sg == ["Full dataset", "tier = High", "tier = Medium", "tier = Low"]


def test_covariate_regression_sequential_lrt_and_fixed_restrictions() -> None:
    rng = np.random.default_rng(707)
    n = 180
    trt = np.where(np.arange(n) % 2 == 0, "Control", "Active")
    age = rng.normal(0.0, 1.0, size=n)
    shift = np.where(trt == "Active", 0.7, 0.0) + 0.3 * age
    comp = rng.random(n) < 0.4
    t = np.where(
        comp,
        np.exp(2.0 + shift) * rng.weibull(2.5, size=n),
        np.exp(4.5 + shift) * rng.weibull(2.5, size=n),
    )
    ev = np.where(rng.random(n) < 0.9, "1", "0")
    df = pl.DataFrame(
        {
            "time": t,
            "status": ev.tolist(),
            "trt": pl.Series(trt.tolist()).cast(pl.Enum(["Control", "Active"])),
            "age": age,
        }
    )

    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            covariates=["age"],
            factors=["trt"],
            modelTerms=[
                {"name": "model1", "title": "Null", "components": []},
                {"name": "model2", "title": "Full", "components": [["trt"], ["age"]]},
            ],
            sequentialModelComparison=True,
            residualPlotResidualVsPredictors=True,
            residualPlotResidualType="response",
        ),
    )
    jt.assert_valid_document(res.document)
    lrt = res.table("sequential_model_comparison").rows
    assert len(lrt) == 1
    assert lrt[0]["df"] == 4  # 2 covariates x 2 components
    assert lrt[0]["chi2"] > 10.0
    assert lrt[0]["pValue"] < 0.01

    # Fixed parameter restriction: fix shape = 1.0 on component 1
    res_fix = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            restrictParameters=True,
            restrictParametersValues=[{"restriction": "weibull:1", "shape": "1.0"}],
        ),
    )
    jt.assert_valid_document(res_fix.document)
    c_rows = res_fix.table("coefficients_table").rows
    sh1_row = next(r for r in c_rows if r["coefficient"] == "shape")
    assert math.isclose(sh1_row["est"], 1.0, abs_tol=1e-12)
    assert sh1_row["se"] is None
    assert res_fix.table("summary_table").rows[0]["df"] == 4


# ---------------------------------------------------------------------------
# 5. Model Selection (`all` / `bestAic` / `bestBic`) Across K & Families
# ---------------------------------------------------------------------------


def test_selection_best_bic_and_all_across_k_and_families() -> None:
    df = _make_bimodal_weibull(n=220, seed=19)

    # Best BIC across K = 1..3 should select K = 2 on strongly bimodal Weibull data
    res_k = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="bestBic",
            mixtureMaximumComponents=3,
            modelSummaryAicWeights=True,
            modelSummaryBicWeights=True,
            modelSummaryRankModels=True,
            modelSummaryRankModelsBy="bic",
        ),
    )
    jt.assert_valid_document(res_k.document)
    s_rows = res_k.table("summary_table").rows
    assert len(s_rows) == 3
    assert s_rows[0]["rank"] == 1
    assert s_rows[0]["components"] == 2
    assert math.isclose(sum(r["aicWeight"] for r in s_rows), 1.0, abs_tol=1e-6)
    assert math.isclose(sum(r["bicWeight"] for r in s_rows), 1.0, abs_tol=1e-6)
    # Selected coefficients table should only have K = 2 (6 rows)
    assert len(res_k.table("coefficients_table").rows) == 6

    # Best AIC across multiple distributions
    res_fam = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="bestAic",
            mixtureComponents="2",
            selectedParametricDistributionsExponential=True,
            selectedParametricDistributionsWeibull=True,
            selectedParametricDistributionsLogNormal=True,
            selectedParametricDistributionsLogLogistic=False,
            selectedParametricDistributionsGamma=False,
            selectedParametricDistributionsGompertz=False,
            selectedParametricDistributionsGeneralizedGamma=False,
            selectedParametricDistributionsGeneralizedF=False,
        ),
    )
    jt.assert_valid_document(res_fam.document)
    assert len(res_fam.table("summary_table").rows) == 3
    # Best AIC selects one winning family in coefficients table
    assert len(res_fam.table("coefficients_table").rows) in (3, 6)


# ---------------------------------------------------------------------------
# 6. Minimum Spread Constraints (Absolute & Relative)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spread_type", ["absolute", "relative"])
@pytest.mark.parametrize("dist_qml", ["weibull", "logNormal", "logLogistic", "gamma"])
def test_minimum_spread_constraints(spread_type: str, dist_qml: str) -> None:
    df = _make_bimodal_weibull(n=120, shape1=4.5, scale1=10.0, shape2=4.0, scale2=80.0, seed=8)
    opts = _fast_opts(
        distribution=dist_qml,
        mixtureComponents="2",
        mixtureConstrainMinimumSpread=True,
        mixtureConstrainMinimumSpreadType=spread_type,
        mixtureMinimumLogTimeSd=0.45,
        mixtureMinimumLogTimeSdRelative=0.35,
    )
    res = jt.run(parametric_mixture_survival_analysis, {"data": df}, opts)
    jt.assert_valid_document(res.document)
    s_tbl = res.table("summary_table")
    assert any("Minimum component log-time SD constrained" in fn.text for fn in s_tbl.footnotes)

    # Verify natural parameter obeys bound
    c_rows = res.table("coefficients_table").rows
    if spread_type == "absolute":
        if dist_qml == "logNormal":
            sds = [r["est"] for r in c_rows if r["coefficient"] == "sdlog"]
            assert all(s >= 0.45 - 1e-6 for s in sds)
        elif dist_qml == "weibull":
            max_sh = math.pi / (math.sqrt(6.0) * 0.45)
            shs = [r["est"] for r in c_rows if r["coefficient"] == "shape"]
            assert all(s <= max_sh + 1e-5 for s in shs)
        elif dist_qml == "logLogistic":
            max_sh = math.pi / (math.sqrt(3.0) * 0.45)
            shs = [r["est"] for r in c_rows if r["coefficient"] == "shape"]
            assert all(s <= max_sh + 1e-5 for s in shs)


def test_minimum_spread_active_boundary_suppresses_se_and_unsupported_family_errors() -> None:
    df = _make_bimodal_weibull(n=100, shape1=5.0, scale1=10.0, shape2=5.0, scale2=90.0, seed=3)
    # Very large absolute log-time SD forces bound to be active
    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="logNormal",
            mixtureComponents="2",
            mixtureConstrainMinimumSpread=True,
            mixtureConstrainMinimumSpreadType="absolute",
            mixtureMinimumLogTimeSd=1.5,
        ),
    )
    jt.assert_valid_document(res.document)
    c_rows = res.table("coefficients_table").rows
    assert all(r["se"] is None for r in c_rows)
    assert any("Minimum spread bound reached" in fn.text for fn in res.table("summary_table").footnotes)

    # Unsupported family (exponential) returns clean error callout
    res_bad = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(distribution="exponential", mixtureComponents="2", mixtureConstrainMinimumSpread=True),
    )
    jt.assert_valid_document(res_bad.document)
    assert "fit_error" in res_bad.node_ids


def test_invalid_start_options_emit_input_error() -> None:
    df = _make_bimodal_weibull(n=50)
    res1 = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(mixtureStartMembershipProbabilities="0.5, 0.95"),
    )
    assert "input_error" in res1.node_ids

    res2 = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            mixtureStartingValuesKMeans=False,
            mixtureStartingValuesQuantiles=False,
            mixtureStartTails=False,
            mixtureStartingValuesSplitOfThePreviousSolution=False,
            mixtureStartingValuesRandom=False,
        ),
    )
    assert "input_error" in res2.node_ids


# ---------------------------------------------------------------------------
# 7. NEO `output_column` Exports (with Missing Rows & Exact Alignment!)
# ---------------------------------------------------------------------------


def test_output_column_exports_aligned_with_missing_rows() -> None:
    df = _make_bimodal_weibull(n=100, seed=64).drop("true_comp")
    # Inject missing values at rows 3 and 47
    t_list = df["time"].to_list()
    t_list[3] = None
    t_list[47] = None
    df_miss = df.with_columns(pl.Series("time", t_list, dtype=pl.Float64))

    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_miss},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            exportColumnPrefix="Mix",
            exportResidualsResponse=True,
            exportResidualsCoxSnell=True,
            exportFittedValuesMeanSurvivalTime=True,
            exportFittedValuesMedianSurvivalTime=True,
            exportMixtureClassificationComponentProbabilities=True,
            exportMixtureClassificationComponentIndex=True,
        ),
    )
    jt.assert_valid_document(res.document)

    keys = sorted(res.output_column_tables.keys())
    assert len(keys) == 7  # response, cox-snell, mean, median, comp1 prob, comp2 prob, comp index

    p1 = res.output_column(jasp.slug_node_id("export_Mix: Component 1 probability")).to_list()
    p2 = res.output_column(jasp.slug_node_id("export_Mix: Component 2 probability")).to_list()
    cidx = res.output_column(jasp.slug_node_id("export_Mix: Component index")).to_list()
    mean_c = res.output_column(jasp.slug_node_id("export_Mix: Fitted mean survival time")).to_list()
    med_c = res.output_column(jasp.slug_node_id("export_Mix: Fitted median survival time")).to_list()
    resp_c = res.output_column(jasp.slug_node_id("export_Mix: Response residual")).to_list()
    cs_c = res.output_column(jasp.slug_node_id("export_Mix: Cox-Snell residual")).to_list()

    assert len(p1) == 100
    # Missing rows aligned to None
    for miss_i in (3, 47):
        assert p1[miss_i] is None
        assert p2[miss_i] is None
        assert cidx[miss_i] is None
        assert resp_c[miss_i] is None
        assert cs_c[miss_i] is None

    # Non-missing rows: probabilities sum to 1, index matches argmax, response residual = t - mean
    for i in range(100):
        if i in (3, 47):
            continue
        assert math.isclose(p1[i] + p2[i], 1.0, abs_tol=1e-9)
        expected_idx = "1" if p1[i] >= p2[i] else "2"
        assert cidx[i] == expected_idx
        assert mean_c[i] > 0.0 and med_c[i] > 0.0
        assert math.isclose(resp_c[i], t_list[i] - mean_c[i], rel_tol=1e-9)
        assert cs_c[i] >= 0.0


# ---------------------------------------------------------------------------
# 8. Optional `"predictionData"` Multi-Dataset Slot + Prediction Modes
# ---------------------------------------------------------------------------


def test_prediction_dataset_slot_and_all_prediction_modes() -> None:
    rng = np.random.default_rng(512)
    n = 140
    grp = np.where(np.arange(n) % 2 == 0, "Low", "High")
    x = rng.normal(0.0, 1.0, size=n)
    shift = np.where(grp == "High", 0.5, 0.0) + 0.25 * x
    t = np.where(
        rng.random(n) < 0.4,
        np.exp(2.0 + shift) * rng.weibull(2.2, n),
        np.exp(4.2 + shift) * rng.weibull(2.4, n),
    )
    df_train = pl.DataFrame(
        {"time": t, "status": ["1"] * n, "grp": grp.tolist(), "x": x}
    )
    df_pred = pl.DataFrame({"grp": ["Low", "High", "Low"], "x": [-1.0, 0.0, 1.5]})

    # A. Multi-dataset `"predictionData"` slot (ZERO disk I/O!)
    res_slot = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_train, "predictionData": df_pred},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            covariates=["x"],
            factors=["grp"],
            predictionsPredictFor="csv",
            predictionsOutcomeSurvivalProbability=True,
            predictionsOutcomeFailureProbability=True,
            predictionsOutcomeHazard=True,
            predictionsOutcomeCumulativeHazard=True,
            predictionsOutcomeRestrictedMeanSurvivalTime=True,
            predictionsOutcomeSurvivalTime=True,
            predictionsLifetimeMean=True,
            predictionsLifetimeMedian=True,
            predictionsLifetimePercentiles=True,
            predictionsLifetimePercentilesGrid="custom",
            predictionsLifetimePercentilesValues="25, 50, 75",
            predictionsTimeGrid="custom",
            predictionsTimeValues="10, 50, 100",
            predictionsOutputTable=True,
            predictionsOutputPlot=False,
        ),
    )
    jt.assert_valid_document(res_slot.document)
    sp_rows = res_slot.table("pred_table_survival_1").rows
    fp_rows = res_slot.table("pred_table_failure_1").rows
    assert len(sp_rows) == 9  # 3 rows x 3 times
    for s_r, f_r in zip(sp_rows, fp_rows):
        assert math.isclose(s_r["est"] + f_r["est"], 1.0, abs_tol=1e-9)
    lt_rows = res_slot.table("pred_lifetime_1").rows
    assert len(lt_rows) == 15  # 3 rows x (Mean, Median, 25%, 50%, 75%)

    # B. Missing `"predictionData"` emits clean warning callout
    res_missing = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_train},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            predictionsPredictFor="csv",
            predictionsOutcomeSurvivalProbability=True,
            predictionsOutputTable=True,
            predictionsOutputPlot=False,
        ),
    )
    jt.assert_valid_document(res_missing.document)
    assert "prediction_warning" in res_missing.node_ids

    # C. Manual input mode
    res_man = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_train},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            covariates=["x"],
            factors=["grp"],
            predictionsPredictFor="manual",
            predictionsManualInput=[{"x": "0.5", "grp": "High"}],
            predictionsOutcomeSurvivalTime=True,
            predictionsLifetimeMedian=True,
            predictionsLifetimePercentiles=False,
            predictionsOutputTable=True,
            predictionsOutputPlot=False,
        ),
    )
    jt.assert_valid_document(res_man.document)
    assert len(res_man.table("pred_lifetime_1").rows) == 1

    # D. Dataset mode with prediction column export
    t_with_na = t.tolist()
    t_with_na[0] = None
    t_with_na[1] = None
    df_ds = df_train.with_columns(pl.Series("time", t_with_na, dtype=pl.Float64))
    res_ds = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_ds},
        _fast_opts(
            distribution="weibull",
            mixtureComponents="2",
            covariates=["x"],
            factors=["grp"],
            predictionsPredictFor="dataset",
            predictionsOutcomeSurvivalTime=True,
            predictionsLifetimeMedian=True,
            predictionsLifetimeMean=True,
            predictionsLifetimePercentiles=False,
            predictionsOutputTable=True,
            predictionsOutputPlot=False,
            predictionsOutputExportPredictionsToDataset=True,
        ),
    )
    jt.assert_valid_document(res_ds.document)
    med_exp = res_ds.output_column(jasp.slug_node_id("export_Predicted: Median survival time")).to_list()
    assert med_exp[0] is not None and med_exp[1] is not None and med_exp[2] is None


# ---------------------------------------------------------------------------
# 9. CAS Step Caching
# ---------------------------------------------------------------------------


def test_cas_cache_hits_across_output_toggles(tmp_path: Path) -> None:
    df = _make_bimodal_weibull(n=100, seed=17).with_columns(pl.Series("unused", np.arange(100, dtype=float)))
    cache = jasp.LocalDiskCas(tmp_path / "cas")

    base_opts = _fast_opts(distribution="weibull", mixtureComponents="2")
    res1 = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        base_opts,
        cache=cache,
        cas_threshold_ms=0.0,
    )
    assert res1.stats.misses_persisted >= 1

    # Toggle tables, plots & exports ON without changing model -> 100% CAS hit!
    rich_opts = {
        **base_opts,
        "mixtureMeanAndMedian": True,
        "mixtureClassification": True,
        "mixtureEstimationDiagnostics": True,
        "mixtureComponentPlot": True,
        "probabilityPlot": True,
        "densityPlot": True,
        "exportMixtureClassificationComponentIndex": True,
    }
    res2 = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        rich_opts,
        cache=cache,
        cas_threshold_ms=0.0,
    )
    assert res2.stats.hits >= 1
    assert res2.stats.misses_persisted == 0
    jt.assert_valid_document(res2.document)

    # Editing an unrelated column still hits CAS because the step projects only needed columns
    df_edited = df.with_columns(pl.Series("unused", np.arange(100, dtype=float) * 99.0))
    res3 = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df_edited},
        base_opts,
        cache=cache,
        cas_threshold_ms=0.0,
    )
    assert res3.stats.hits >= 1
    assert res3.stats.misses_persisted == 0


# ---------------------------------------------------------------------------
# 10. Theme-Free Vega-Lite v6 Validation (`JASP_ALTAIR_VALIDATE=1`)
# ---------------------------------------------------------------------------


def test_vegalite_v6_plots_theme_free_and_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    df = _make_bimodal_weibull(n=110, seed=29)

    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        _fast_opts(
            distribution="all",
            mixtureComponents="all",
            mixtureMaximumComponents=2,
            selectedParametricDistributionsWeibull=True,
            selectedParametricDistributionsLogNormal=True,
            selectedParametricDistributionsExponential=False,
            selectedParametricDistributionsGamma=False,
            selectedParametricDistributionsGompertz=False,
            selectedParametricDistributionsLogLogistic=False,
            selectedParametricDistributionsGeneralizedGamma=False,
            selectedParametricDistributionsGeneralizedF=False,
            mixtureComponentPlot=True,
            mixtureComponentPlotMergePlotsAcrossDistributions=True,
            probabilityPlot=True,
            probabilityPlotMergePlotsAcrossComponents=True,
            probabilityPlotMergePlotsAcrossDistributions=True,
            probabilityPlotCensoringEvents=True,
            densityPlot=True,
            densityPlotMergePlotsAcrossDistributions=True,
            residualPlotResidualVsTime=True,
            residualPlotResidualVsPredicted=True,
            residualPlotResidualHistogram=True,
            residualPlotResidualType="coxSnell",
            predictionsOutcomeSurvivalProbability=True,
            predictionsOutputPlot=True,
            predictionsDisplayKaplanMeier=True,
            predictionsMergeSeriesAcrossComponents=True,
            predictionsMergeSeriesAcrossDistributions=True,
        ),
    )
    jt.assert_valid_document(res.document)

    plot_nodes = [n for n in res.document.nodes if getattr(n, "type", None) == "plot"]
    assert len(plot_nodes) >= 6
    for pnode in plot_nodes:
        raw = json.dumps(pnode.spec)
        assert "jasp_zoom" not in raw
        assert '"background"' not in raw
        assert "#6B7280" not in raw

    # Verify pre-binned histogram uses binned=True + x2
    hist_spec = json.dumps(res.plot("residuals_histogram_1").spec)
    assert '"binned": true' in hist_spec
    assert '"x2"' in hist_spec
    dens_spec = json.dumps(res.plot("density_plot_1").spec)
    assert '"binned": true' in dens_spec
    assert '"x2"' in dens_spec


# ---------------------------------------------------------------------------
# 11. D11 `_end` Token Safety (Titles, Cells, Footnotes, Plots, Node IDs)
# ---------------------------------------------------------------------------


def test_d11_encoded_tokens_zero_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    rng = np.random.default_rng(888)
    n = 120
    t = np.concatenate([rng.weibull(2.5, 50) * 12.0, rng.weibull(2.5, 70) * 90.0])
    ev = np.where(rng.random(n) < 0.88, "Event", "Censored")
    grp = np.where(np.arange(n) % 2 == 0, "Group A", "Group B")
    cov = rng.normal(0.0, 1.0, size=n)

    df = pl.DataFrame(
        {
            "Survival Time (days)": t,
            "Event Status!": ev.tolist(),
            "Risk Subgroup #1": grp.tolist(),
            "Biomarker [ng/mL]": cov,
        }
    )

    res = jt.run(
        parametric_mixture_survival_analysis,
        {"data": df},
        {
            "timeToEvent": "Survival Time (days)",
            "eventStatus": "Event Status!",
            "eventIndicator": "Event",
            "covariates": ["Biomarker [ng/mL]"],
            "subgroup": ["Risk Subgroup #1"],
            "distribution": "weibull",
            "mixtureComponents": "2",
            "mixtureStartingValuesRandomCount": 2,
            "mixtureStartMembershipProbabilities": "0.95",
            "mixtureEmIterations": 3,
            "censoringSummary": True,
            "mixtureMeanAndMedian": True,
            "mixtureClassification": True,
            "mixtureEstimationDiagnostics": True,
            "fittedModelEquation": True,
            "mixtureComponentPlot": True,
            "probabilityPlot": True,
            "densityPlot": True,
            "residualPlotResidualVsPredictors": True,
            "residualPlotResidualType": "response",
            "predictionsOutcomeSurvivalProbability": True,
            "predictionsOutputTable": True,
            "predictionsOutputPlot": True,
            "exportMixtureClassificationComponentProbabilities": True,
            "exportMixtureClassificationComponentIndex": True,
            "setSeed": True,
            "seed": 1,
        },
        encoded=True,
    )
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
