"""Tests for SemiParametricSurvivalAnalysis (Cox PH, Counting, Cluster, Frailty, Schoenfeld, Exports, D11, CAS)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    make_encoded_dataset,
    run,
)
from jasp_survival.semiparametric import semi_parametric_survival_analysis


# Upstream Classic JASP `coxph_full_output.jasp` ovarian dataset (26 obs + 1 NA row)
OVARIAN_DF = pl.DataFrame(
    {
        "futime": [
            59.0, 115.0, 156.0, 421.0, 431.0, 448.0, 464.0, 475.0, 477.0, 563.0,
            638.0, 744.0, 769.0, 770.0, 803.0, 855.0, 1040.0, 1106.0, 1129.0, 1206.0,
            1227.0, 268.0, 329.0, 353.0, 365.0, 377.0, None,
        ],
        "fustat": [
            "1", "1", "1", "0", "1", "0", "1", "1", "0", "1",
            "1", "0", "0", "0", "0", "0", "0", "0", "0", "0",
            "0", "1", "1", "1", "1", "0", None,
        ],
        "age": [
            72.3315, 74.4932, 66.4658, 53.3644, 50.3397, 56.4301, 56.937, 59.8548, 64.1753, 55.1781,
            56.7562, 50.1096, 59.6301, 57.0521, 39.2712, 43.1233, 38.8932, 44.6, 53.9068, 44.2055,
            59.589, 74.5041, 43.137, 63.2192, 64.4247, 58.3096, None,
        ],
        "rx": [
            "1", "1", "1", "2", "1", "1", "2", "2", "1", "2",
            "1", "2", "2", "2", "1", "1", "1", "1", "2", "2",
            "2", "1", "1", "2", "2", "1", None,
        ],
        "G": [
            "1", "1", "1", "2", "2", "2", "3", "3", "3", "4",
            "4", "4", "5", "5", "5", "6", "6", "6", "7", "7",
            "7", "8", "8", "8", "9", "9", None,
        ],
    }
)

TIES_DF = pl.DataFrame(
    {
        "time": [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0],
        "status": ["1", "1", "1", "1", "0", "1", "1", "0", "1", "1", "1", "0"],
        "x1": [0.5, 1.2, -0.3, 0.8, -1.1, 0.2, 1.5, -0.7, 0.1, -0.5, 0.9, -1.3],
        "x2": pl.Series(
            "x2",
            ["B", "A", "B", "C", "A", "C", "B", "A", "C", "A", "B", "C"],
            dtype=pl.Enum(["B", "C", "A"]),
        ),
        "cl": ["1", "1", "2", "2", "2", "3", "3", "4", "4", "5", "5", "6"],
    }
)


def _find_section(doc, sec_id: str):
    for node in doc.nodes:
        if node.id == sec_id:
            return node
    raise KeyError(f"Section {sec_id!r} not found")


def test_coxph_full_output_analysis_1_and_2_parity(monkeypatch):
    """Exact Classic JASP snapshot parity for null model (A1) & full covariate Cox PH (A2)."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")

    # Analysis 1: Null Cox model
    r1 = run(
        semi_parametric_survival_analysis,
        OVARIAN_DF,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "modelTerms": [],
            "modelFit": True,
            "plot": True,
        },
    )
    assert_valid_document(r1.document)
    s1 = r1.table("summary_table").rows
    assert s1[0]["loglik"] == pytest.approx(-34.98494037116256, rel=1e-12)
    assert s1[0]["aic"] == pytest.approx(69.96988074232512, rel=1e-12)
    assert s1[0]["bic"] == pytest.approx(69.96988074232512, rel=1e-12)
    mf1 = r1.table("model_fit_table").rows
    assert mf1[0]["concordanceEstimate"] == 0.5 and mf1[0]["concordanceSe"] == 0.0

    # Analysis 2: Full Cox PH with covariate, PH test, and all 4 residual plots
    r2 = run(
        semi_parametric_survival_analysis,
        OVARIAN_DF,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "modelTerms": [{"components": ["age"], "isNuisance": False}],
            "censoringSummary": True,
            "modelFit": True,
            "testsLikelihoodRatio": True,
            "testsWald": True,
            "testsScore": True,
            "vovkSellke": True,
            "proportionalHazardsTable": True,
            "proportionalHazardsPlot": True,
            "proportionalHazardsTransformation": "km",
            "proportionalHazardsTestTerms": True,
            "residualPlotResidualType": "martingale",
            "residualPlotResidualVsTime": True,
            "residualPlotResidualVsPredictors": True,
            "residualPlotResidualVsPredicted": True,
            "residualPlotResidualHistogram": True,
            "plot": True,
            "plotCi": True,
            "plotAddQuantile": True,
            "plotRiskTable": True,
        },
    )
    assert_valid_document(r2.document)
    assert_no_leaked_tokens(r2.document, check_ids=True)

    # Summary table (H0 & H1)
    s2 = r2.table("summary_table").rows
    assert s2[1]["loglik"] == pytest.approx(-27.83814729108247, rel=1e-12)
    assert s2[1]["df"] == 1
    assert s2[1]["aic"] == pytest.approx(57.67629458216494, rel=1e-12)
    assert s2[1]["bic"] == pytest.approx(58.161201231952944, rel=1e-12)

    # Model Fit (Concordance + exact IJ SE)
    mf2 = r2.table("model_fit_table").rows
    assert mf2[1]["concordanceEstimate"] == pytest.approx(0.7844036697247707, rel=1e-12)
    assert mf2[1]["concordanceSe"] == pytest.approx(0.0826697943707723, rel=1e-12)

    # Model Tests
    t2 = r2.table("tests_table").rows
    assert t2[0]["chiSqr"] == pytest.approx(14.293586160160174, rel=1e-12)
    assert t2[1]["chiSqr"] == pytest.approx(10.557855227285293, rel=1e-11)
    assert t2[1]["p"] == pytest.approx(0.0011569536100349946, rel=1e-11)
    assert t2[2]["chiSqr"] == pytest.approx(12.259405758132692, rel=1e-12)

    # Estimates + Hazard Ratios + VS-MPR
    e2 = r2.table("estimates_table").rows[0]
    assert e2["est"] == pytest.approx(0.16161985740631596, rel=1e-12)
    assert e2["se"] == pytest.approx(0.04974012450264217, rel=1e-12)
    assert e2["lower"] == pytest.approx(0.06413100479459906, rel=1e-12)
    assert e2["upper"] == pytest.approx(0.2591087100180329, rel=1e-12)
    assert e2["zval"] == pytest.approx(3.249285341007355, rel=1e-12)
    assert e2["pval"] == pytest.approx(0.0011569536100349946, rel=1e-11)
    assert e2["vsmpr"] > 40.0

    hr2 = r2.table("hazard_ratio_table").rows[0]
    assert hr2["est"] == pytest.approx(1.1754133317091253, rel=1e-12)
    assert hr2["lower"] == pytest.approx(1.0662320711259035, rel=1e-12)
    assert hr2["upper"] == pytest.approx(1.2957746608584273, rel=1e-12)

    # Schoenfeld PH test (KM transform)
    ph2 = r2.table("proportional_hazards_table").rows
    assert ph2[0]["param"] == "age"
    assert ph2[0]["chisq"] == pytest.approx(0.69143093228958, rel=1e-11)
    assert ph2[0]["p"] == pytest.approx(0.405678093672719, rel=1e-11)
    assert ph2[1]["param"] == "Global"

    # Residual plots section has 4 charts with _row_id brushing on scatter charts
    res_sec = _find_section(r2.document, "residuals_plots")
    assert len(res_sec.children) == 4


def test_coxph_full_output_analysis_3_strata_and_4_frailty(monkeypatch):
    """Exact Classic JASP parity for stratified Cox (A3) & Gamma EM penalized frailty (A4)."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")

    # Analysis 3: Stratified by fustat
    r3 = run(
        semi_parametric_survival_analysis,
        OVARIAN_DF,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "strata": ["fustat"],
            "modelTerms": [
                {"components": ["fustat"], "isNuisance": False},
                {"components": ["age"], "isNuisance": False},
            ],
            "modelFit": True,
            "proportionalHazardsTable": True,
            "plot": True,
        },
    )
    assert_valid_document(r3.document)
    e3 = r3.table("estimates_table").rows[0]
    assert e3["est"] == pytest.approx(0.123879936963637, rel=1e-10)
    assert e3["se"] == pytest.approx(0.0598435942915716, rel=1e-10)
    assert e3["pval"] == pytest.approx(0.03844655997898226, rel=1e-9)

    # Analysis 4: Gamma EM penalized frailty on G
    r4 = run(
        semi_parametric_survival_analysis,
        OVARIAN_DF,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "frailty": "G",
            "frailtyDistribution": "gamma",
            "frailtyMethod": "em",
            "modelFit": True,
            "testsLikelihoodRatio": True,
            "proportionalHazardsTable": True,
            "proportionalHazardsPlot": True,
        },
    )
    assert_valid_document(r4.document)
    fr4 = r4.table("frailty_table").rows[0]
    assert fr4["param"] == "G"
    assert fr4["variance"] == pytest.approx(6.082738840326614, rel=1e-3)
    assert fr4["chisq"] == pytest.approx(44.913746237973044, rel=1e-3)
    assert fr4["df"] == pytest.approx(7.990098619230819, rel=1e-3)

    e4 = r4.table("estimates_table").rows[0]
    assert e4["est"] == pytest.approx(0.06231832955565298, rel=1e-3)
    assert e4["se"] == pytest.approx(0.0590227630983666, rel=1e-3)

    mf4 = r4.table("model_fit_table").rows[1]
    assert mf4["concordanceEstimate"] == pytest.approx(0.9678899082568807, rel=1e-6)

    ph4 = r4.table("proportional_hazards_table").rows
    assert ph4[0]["chisq"] == pytest.approx(0.019568573247486624, rel=1e-3)
    assert ph4[0]["df"] == pytest.approx(0.986724813170825, rel=1e-3)
    assert ph4[1]["df"] == pytest.approx(8.976823432401645, rel=1e-3)


@pytest.mark.parametrize(
    ("method", "exp_coef", "exp_se", "exp_ll"),
    [
        (
            "efron",
            [1.258657666413, 0.995519964656, 1.066672692710],
            [0.669549003602, 1.106756590835, 1.251881733663],
            -13.780527678023,
        ),
        (
            "breslow",
            [1.137710251051, 0.887837266391, 0.850762609207],
            [0.643996578689, 1.072035537159, 1.205691134560],
            -14.699088064452,
        ),
        (
            "exact",
            [1.340500250494, 0.935707620356, 0.859400756662],
            [0.716675355278, 1.166187941335, 1.385193732419],
            -11.614309796863,
        ),
    ],
)
def test_tie_methods_efron_breslow_exact_and_factor_order(method, exp_coef, exp_se, exp_ll):
    """Exact R parity for Efron, Breslow, and Exact partial likelihood + pl.Enum factor ordering."""
    res = run(
        semi_parametric_survival_analysis,
        TIES_DF,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "covariates": ["x1"],
            "factors": ["x2"],
            "method": method,
            "testsLikelihoodRatio": True,
            "testsWald": True,
            "testsScore": True,
        },
    )
    assert_valid_document(res.document)
    est = res.table("estimates_table").rows
    # Reference level is "B" (first Enum level), so contrast order MUST be C then A!
    assert [r["param"] for r in est] == ["x1", "x2 (C)", "x2 (A)"]
    np.testing.assert_allclose([r["est"] for r in est], exp_coef, rtol=1e-8)
    np.testing.assert_allclose([r["se"] for r in est], exp_se, rtol=1e-8)
    assert res.table("summary_table").rows[1]["loglik"] == pytest.approx(exp_ll, rel=1e-10)


def test_cluster_lin_wei_robust_sandwich_and_counting_process():
    """Exact R parity for Lin-Wei robust SE + counting-process Cox PH + rank/identity PH tests."""
    # Lin-Wei robust covariance
    res_cl = run(
        semi_parametric_survival_analysis,
        TIES_DF,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "covariates": ["x1"],
            "factors": ["x2"],
            "cluster": "cl",
            "testsLikelihoodRatio": True,
            "testsWald": True,
            "testsScore": True,
            "modelFit": True,
        },
    )
    assert_valid_document(res_cl.document)
    est_cl = res_cl.table("estimates_table").rows
    np.testing.assert_allclose(
        [r["rse"] for r in est_cl],
        [0.669549211728, 1.336345804932, 1.196595776179],
        rtol=1e-9,
    )
    t_cl = res_cl.table("tests_table").rows
    assert t_cl[1]["test"] == "Robust Wald"
    assert t_cl[1]["chiSqr"] == pytest.approx(13.127902426222, rel=1e-9)
    mf_cl = res_cl.table("model_fit_table").rows[1]
    assert mf_cl["concordanceEstimate"] == pytest.approx(0.730769230769, rel=1e-9)
    assert mf_cl["concordanceSe"] == pytest.approx(0.069171635596, rel=1e-9)

    # Counting-process (start, stop, event)
    df_cp = pl.DataFrame(
        {
            "t0": [0.0, 2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 2.0, 1.0, 0.0],
            "t1": [5.0, 7.0, 4.0, 6.0, 3.0, 9.0, 8.0, 5.0, 7.0, 10.0],
            "ev": ["1", "1", "1", "0", "1", "1", "0", "1", "1", "0"],
            "x": [1.2, -0.4, 0.9, -1.0, 2.1, -0.8, -1.5, 0.5, 0.1, -0.3],
        }
    )
    res_cp = run(
        semi_parametric_survival_analysis,
        df_cp,
        {
            "censoringType": "counting",
            "intervalStart": "t0",
            "intervalEnd": "t1",
            "eventStatus": "ev",
            "eventIndicator": "1",
            "covariates": ["x"],
            "modelFit": True,
            "proportionalHazardsTable": True,
            "proportionalHazardsTransformation": "identity",
            "exportResidualsMartingale": True,
        },
    )
    assert_valid_document(res_cp.document)
    e_cp = res_cp.table("estimates_table").rows[0]
    assert e_cp["est"] == pytest.approx(2.171309695504, rel=1e-10)
    assert e_cp["se"] == pytest.approx(0.846704248366, rel=1e-10)
    mf_cp = res_cp.table("model_fit_table").rows[1]
    assert mf_cp["concordanceEstimate"] == pytest.approx(0.914285714286, rel=1e-10)
    assert mf_cp["concordanceSe"] == pytest.approx(0.058479982657, rel=1e-10)
    assert res_cp.table("proportional_hazards_table").rows[0]["chisq"] == pytest.approx(
        1.0708080005, rel=1e-9
    )


def test_frailty_gaussian_reml_t_aic_fixed_theta_and_fixed_df():
    """Verify Gaussian REML, t AIC, dense Fixed Theta (with frailty HRs), Fixed Df, and waiting state."""
    df_ov26 = OVARIAN_DF.slice(0, 26).with_columns(
        pl.Series("G4", [str((i % 4) + 1) for i in range(26)])
    )

    # Waiting state when fixed theta == 0
    r_wait = run(
        semi_parametric_survival_analysis,
        df_ov26,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "frailty": "G",
            "frailtyDistribution": "gamma",
            "frailtyMethod": "fixed",
            "frailtyMethodFixed": "theta",
            "frailtyMethodFixedTheta": 0.0,
        },
    )
    assert_valid_document(r_wait.document)
    assert r_wait.table("summary_table").rows == []
    assert any("theta" in fn.text for fn in r_wait.table("summary_table").footnotes)

    # Gaussian REML (parity with R)
    r_g = run(
        semi_parametric_survival_analysis,
        df_ov26,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "frailty": "G",
            "frailtyDistribution": "gaussian",
            "frailtyMethod": "reml",
        },
    )
    assert_valid_document(r_g.document)
    assert r_g.table("estimates_table").rows[0]["est"] == pytest.approx(0.07838431, rel=1e-3)
    assert r_g.table("frailty_table").rows[0]["df"] == pytest.approx(6.853461, rel=1e-3)

    # Dense frailty (G4, 4 levels <= 5) + Fixed theta + include frailty in HR table
    r_d = run(
        semi_parametric_survival_analysis,
        df_ov26,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "frailty": "G4",
            "frailtyDistribution": "gaussian",
            "frailtyMethod": "fixed",
            "frailtyMethodFixed": "theta",
            "frailtyMethodFixedTheta": 0.5,
            "coefficientHazardRatioEstimatesIncludeFrailty": True,
        },
    )
    assert_valid_document(r_d.document)
    assert r_d.table("estimates_table").rows[0]["est"] == pytest.approx(0.1834180220, rel=1e-8)
    assert r_d.table("frailty_table").rows[0]["chisq"] == pytest.approx(1.951123, rel=1e-5)
    assert r_d.table("frailty_table").rows[0]["df"] == pytest.approx(1.64917232, rel=1e-7)
    hr_params = [r["param"] for r in r_d.table("hazard_ratio_table").rows]
    assert any("(frailty) gauss:" in p for p in hr_params)

    # Student-t AIC & Fixed df
    r_t = run(
        semi_parametric_survival_analysis,
        df_ov26,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "frailty": "G",
            "frailtyDistribution": "t",
            "frailtyMethod": "aic",
            "frailtyMethodTDf": 5.0,
        },
    )
    assert_valid_document(r_t.document)
    assert r_t.table("frailty_table").rows[0]["df"] > 1.0

    r_df = run(
        semi_parametric_survival_analysis,
        df_ov26,
        {
            "timeToEvent": "futime",
            "eventStatus": "fustat",
            "eventIndicator": "1",
            "covariates": ["age"],
            "frailty": "G",
            "frailtyDistribution": "gamma",
            "frailtyMethod": "fixed",
            "frailtyMethodFixed": "df",
            "frailtyMethodFixedDf": 4.0,
        },
    )
    assert_valid_document(r_df.document)
    assert r_df.table("frailty_table").rows[0]["df"] == pytest.approx(4.0, abs=0.1)


def test_nuisance_model_comparison_and_all_residual_plot_types(monkeypatch):
    """Nuisance terms in H0 vs H1 + all residual plot types (deviance, score, schoenfeld, scaledSchoenfeld)."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    for rtype in ("deviance", "score", "schoenfeld", "scaledSchoenfeld"):
        res = run(
            semi_parametric_survival_analysis,
            TIES_DF,
            {
                "timeToEvent": "time",
                "eventStatus": "status",
                "eventIndicator": "1",
                "covariates": ["x1"],
                "factors": ["x2"],
                "modelTerms": [
                    {"components": ["x1"], "isNuisance": True},
                    {"components": ["x2"], "isNuisance": False},
                ],
                "proportionalHazardsTable": (rtype == "deviance"),
                "proportionalHazardsTransformation": "rank",
                "proportionalHazardsTestTerms": True,
                "residualPlotResidualType": rtype,
                "residualPlotResidualVsTime": True,
                "residualPlotResidualVsPredictors": True,
                "residualPlotResidualVsPredicted": True,
                "residualPlotResidualHistogram": True,
            },
        )
        assert_valid_document(res.document)
        est = res.table("estimates_table").rows
        # H0 has x1; H1 has x1, x2(C), x2(A)
        assert est[0]["model"] == "H\u2080" and est[0]["param"] == "x1"
        assert est[1]["model"] == "H\u2081" and est[1]["param"] == "x1"
        assert len(est) == 4


def test_output_column_export_alignment_with_missing_rows():
    """Verify NEO `report.output_column(...)` exports align across omitted missing rows & match R."""
    # Insert a missing row in the middle of TIES_DF (index 3) to verify alignment!
    df_with_na = pl.concat(
        [
            TIES_DF.slice(0, 3),
            pl.DataFrame(
                {"time": [None], "status": [None], "x1": [None], "x2": [None], "cl": [None]},
                schema=TIES_DF.schema,
            ),
            TIES_DF.slice(3, 9),
        ]
    )
    res = run(
        semi_parametric_survival_analysis,
        df_with_na,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "covariates": ["x1"],
            "factors": ["x2"],
            "exportColumnPrefix": "Cox1",
            "exportResidualsMartingale": True,
            "exportResidualsDeviance": True,
            "exportResidualsCoxSnell": True,
            "exportFittedValuesRelativeRisk": True,
            "exportFittedValuesLinearPredictor": True,
        },
    )
    assert_valid_document(res.document)
    cols = res.data_outputs["columns"]
    assert len(cols) == 5
    by_name = {c["display_name"]: res.output_column(c["output_key"]).to_list() for c in cols}

    expected_names = {
        "Cox1: Martingale residual",
        "Cox1: Deviance residual",
        "Cox1: Cox-Snell residual",
        "Cox1: Fitted relative risk",
        "Cox1: Fitted linear predictor",
    }
    assert set(by_name.keys()) == expected_names

    # Row index 3 MUST be None in every exported column; total length MUST equal 13!
    for name, vals in by_name.items():
        assert len(vals) == 13, name
        assert vals[3] is None, f"{name}: missing row should be None"
        assert all(v is not None for i, v in enumerate(vals) if i != 3), name

    # Exact R parity on kept rows + Cox-Snell == event - martingale identity
    mart_kept = [v for i, v in enumerate(by_name["Cox1: Martingale residual"]) if i != 3]
    dev_kept = [v for i, v in enumerate(by_name["Cox1: Deviance residual"]) if i != 3]
    cs_kept = [v for i, v in enumerate(by_name["Cox1: Cox-Snell residual"]) if i != 3]
    lp_kept = [v for i, v in enumerate(by_name["Cox1: Fitted linear predictor"]) if i != 3]
    rk_kept = [v for i, v in enumerate(by_name["Cox1: Fitted relative risk"]) if i != 3]

    r_mart = [
        0.9306114985, 0.5133942588, 0.9268274738, 0.2093436502, -0.0926426081, 0.3787370566,
        -0.5904431678, -0.2898587702, -0.1109652432, -0.1308928806, -1.2669958044, -0.4771154636,
    ]
    r_dev = [
        1.8640936730, 0.6432834388, 1.8374481107, 0.2260451536, -0.4304476928, 0.4410528557,
        -0.5028527986, -0.7613918441, -0.1071075841, -0.1255818463, -0.9471433720, -0.9768474432,
    ]
    r_lp = [
        0.4929742527, 2.4407073119, -0.5139518805, 1.8660915173, -0.4542053209, 1.1108969174,
        1.7516319191, 0.0492577457, 0.9850311508, 0.3009892790, 0.9964373192, -0.7770895822,
    ]
    r_rk = [
        1.6371783679, 11.4811586314, 0.5981271750, 6.4629864987, 0.6349523509, 3.0370811842,
        5.7640013889, 1.0504910754, 2.6778953016, 1.3511948553, 2.7086146888, 0.4597421077,
    ]
    events = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(mart_kept, r_mart, atol=1e-8)
    np.testing.assert_allclose(dev_kept, r_dev, atol=1e-8)
    np.testing.assert_allclose(cs_kept, events - np.array(mart_kept), atol=1e-12)
    np.testing.assert_allclose(lp_kept, r_lp, atol=1e-8)
    np.testing.assert_allclose(rk_kept, r_rk, atol=1e-7)


def test_d11_tokens_and_cas_caching(jasp_run, tmp_path, monkeypatch):
    """Verify zero leaked D11 `_end` tokens and CAS cache hits across repeated & downstream runs."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    ds, tok = make_encoded_dataset(TIES_DF, tmp_path)
    t_col, s_col, x1_col, x2_col, cl_col = tok["time"], tok["status"], tok["x1"], tok["x2"], tok["cl"]

    opts = {
        "timeToEvent": t_col,
        "eventStatus": s_col,
        "eventIndicator": "1",
        "covariates": [x1_col],
        "factors": [x2_col],
        "cluster": cl_col,
        "censoringSummary": True,
        "modelFit": True,
        "testsLikelihoodRatio": True,
        "testsWald": True,
        "testsScore": True,
        "proportionalHazardsTable": True,
        "proportionalHazardsPlot": True,
        "proportionalHazardsTransformation": "km",
        "proportionalHazardsTestTerms": True,
        "residualPlotResidualType": "martingale",
        "residualPlotResidualVsTime": True,
        "residualPlotResidualVsPredictors": True,
        "residualPlotResidualVsPredicted": True,
        "residualPlotResidualHistogram": True,
        "plot": True,
        "exportResidualsMartingale": True,
        "exportResidualsCoxSnell": True,
    }

    r1 = jasp_run(semi_parametric_survival_analysis, ds, opts, cas_threshold_ms=0.0)
    assert_valid_document(r1.document)
    assert_no_leaked_tokens(r1.document, check_ids=True)
    assert [r["param"] for r in r1.table("estimates_table").rows] == ["x1", "x2 (C)", "x2 (A)"]
    assert r1.stats.misses_persisted >= 3

    # Re-run with identical options hits CAS on every step
    r2 = jasp_run(semi_parametric_survival_analysis, ds, opts, cas_threshold_ms=0.0)
    assert r2.stats.hits >= 3
    assert r2.stats.misses_persisted == 0

    # Changing only proportionalHazardsTransformation hits Cox fit & residual step caches!
    opts_rank = {**opts, "proportionalHazardsTransformation": "rank"}
    r3 = jasp_run(semi_parametric_survival_analysis, ds, opts_rank, cas_threshold_ms=0.0)
    assert r3.stats.hits >= 2
    assert_no_leaked_tokens(r3.document, check_ids=True)
