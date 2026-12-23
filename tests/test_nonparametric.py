"""Tests for NonParametricSurvivalAnalysis (Kaplan-Meier, Life Tables, Log-Rank/FH, Plots, D11, CAS)."""

from __future__ import annotations

import math
import os

import numpy as np
import polars as pl
import pytest

from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    make_encoded_dataset,
    run,
)
from jasp_survival.nonparametric import non_parametric_survival_analysis


# Upstream Classic JASP `inst/examples/Leukemia.csv`
LEUKEMIA_DF = pl.DataFrame(
    {
        "time": [
            9.0, 13.0, 13.0, 18.0, 23.0, 28.0, 31.0, 34.0, 45.0, 48.0, 161.0,
            5.0, 5.0, 8.0, 8.0, 12.0, 16.0, 23.0, 27.0, 30.0, 33.0, 43.0, 45.0,
        ],
        "status": [
            "1", "1", "0", "1", "1", "0", "1", "1", "0", "1", "0",
            "1", "1", "1", "1", "1", "0", "1", "1", "1", "1", "1", "1",
        ],
        "x": pl.Series(
            "x",
            ["Maintained"] * 11 + ["Nonmaintained"] * 12,
            dtype=pl.Enum(["Maintained", "Nonmaintained"]),
        ),
    }
)


def _find_section(doc, sec_id: str):
    for node in doc.nodes:
        if node.id == sec_id:
            return node
    raise KeyError(f"Section {sec_id!r} not found")


def test_leukemia_exact_classic_jasp_parity(monkeypatch):
    """Exact parity against Classic JASP Leukemia snapshots (summary, tests, life tables, plot)."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    opts = {
        "timeToEvent": {"types": ["scale"], "value": "time"},
        "eventStatus": {"types": ["nominal"], "value": "status"},
        "eventIndicator": "1",
        "strata": {"types": ["nominal"], "value": ["x"]},
        "censoringSummary": True,
        "testsLogRank": True,
        "testsPetoAndPeto": True,
        "testsFlemmingHarrington": True,
        "testsFlemmingHarringtonRho": 1.0,
        "lifeTable": True,
        "lifeTableStepsType": "default",
        "plot": True,
        "plotType": "survival",
        "plotCi": True,
        "plotRiskTable": True,
        "plotRiskTableNumberAtRisk": True,
        "plotRiskTableCumulativeNumberOfObservedEvents": True,
        "plotAddQuantile": True,
        "plotAddQuantileValue": 0.5,
    }
    res = run(non_parametric_survival_analysis, LEUKEMIA_DF, opts)
    assert_valid_document(res.document)
    assert_no_leaked_tokens(res.document, check_ids=True)

    # Censoring summary: 18 events, 5 censored
    cens = res.table("censoring_summary").rows
    assert cens == [{"type": "Events", "count": 18}, {"type": "Censored", "count": 5}]

    # Kaplan-Meier summary table (exact Classic snapshot values)
    srows = res.table("summary_table").rows
    assert len(srows) == 2
    assert srows[0]["strata"] == "x=Maintained"
    assert srows[0]["n"] == 11
    assert srows[0]["events"] == 7
    assert srows[0]["restrictedMean"] == pytest.approx(52.64545454545454, rel=1e-12)
    assert srows[0]["restrictedMeanSe"] == pytest.approx(19.828602795562585, rel=1e-12)
    assert srows[0]["median"] == pytest.approx(31.0, abs=1e-12)
    assert srows[0]["lowerCI"] == pytest.approx(18.0, abs=1e-12)
    assert srows[0]["upperCI"] is None

    assert srows[1]["strata"] == "x=Nonmaintained"
    assert srows[1]["n"] == 12
    assert srows[1]["events"] == 11
    assert srows[1]["restrictedMean"] == pytest.approx(22.708333333333336, rel=1e-12)
    assert srows[1]["restrictedMeanSe"] == pytest.approx(4.180941981033154, rel=1e-12)
    assert srows[1]["median"] == pytest.approx(23.0, abs=1e-12)
    assert srows[1]["lowerCI"] == pytest.approx(8.0, abs=1e-12)
    assert srows[1]["upperCI"] is None

    # Hypothesis tests (exact survdiff Mantel-Haenszel & Peto-Peto G^rho)
    trows = res.table("tests_table").rows
    assert len(trows) == 3
    assert trows[0]["test"] == "Log-rank (Mantel-Haenszel)"
    assert trows[0]["chiSqr"] == pytest.approx(3.396388698977601, rel=1e-12)
    assert trows[0]["df"] == 1
    assert trows[0]["p"] == pytest.approx(0.06533932204050513, rel=1e-11)

    assert trows[1]["test"] == "Peto and Peto"
    assert trows[1]["chiSqr"] == pytest.approx(2.7792795447517733, rel=1e-12)
    assert trows[1]["df"] == 1
    assert trows[1]["p"] == pytest.approx(0.0954911154064931, rel=1e-11)

    assert trows[2]["test"] == "Flemming-Harrington"
    assert trows[2]["chiSqr"] == pytest.approx(2.7792795447517733, rel=1e-12)

    # Life tables (7 event rows for Maintained, 9 for Nonmaintained; terminal SE = NaN)
    lt_sec = _find_section(res.document, "life_table_section")
    assert len(lt_sec.children) == 2
    lt1 = lt_sec.children[0].rows
    lt2 = lt_sec.children[1].rows
    assert len(lt1) == 7
    assert lt1[0]["time"] == 9.0
    assert lt1[0]["survival"] == pytest.approx(10.0 / 11.0, rel=1e-12)
    assert lt1[0]["lowerCI"] == pytest.approx(0.7541338450815255, rel=1e-12)
    assert lt1[0]["upperCI"] == pytest.approx(1.0, rel=1e-12)
    assert lt1[-1]["time"] == 48.0
    assert lt1[-1]["survival"] == pytest.approx(0.18409090909090908, rel=1e-12)

    assert len(lt2) == 9
    assert lt2[-1]["time"] == 45.0
    assert lt2[-1]["survival"] == 0.0
    assert lt2[-1]["standardError"] == "NaN" or (
        isinstance(lt2[-1]["standardError"], float) and math.isnan(lt2[-1]["standardError"])
    )
    assert lt2[-1]["lowerCI"] is None
    assert lt2[-1]["upperCI"] is None


def test_fleming_harrington_rho_05_and_frequency_weights():
    """Verify Fleming-Harrington rho=0.5 against R survdiff and frequency weights scaling."""
    res_fh = run(
        non_parametric_survival_analysis,
        LEUKEMIA_DF,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "strata": ["x"],
            "testsFlemmingHarrington": True,
            "testsFlemmingHarringtonRho": 0.5,
        },
    )
    trow = res_fh.table("tests_table").rows[0]
    assert trow["chiSqr"] == pytest.approx(3.018643, rel=1e-5)
    assert trow["df"] == 1

    # Duplicating every observation via weights=2 doubles N and Events, keeps survival identical
    df_w = LEUKEMIA_DF.with_columns(pl.lit(2.0).alias("w"))
    res_w = run(
        non_parametric_survival_analysis,
        df_w,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "strata": ["x"],
            "weights": "w",
            "censoringSummary": True,
            "testsLogRank": True,
        },
    )
    srows = res_w.table("summary_table").rows
    assert srows[0]["n"] == 22
    assert srows[0]["events"] == 14
    assert srows[0]["restrictedMean"] == pytest.approx(52.64545454545454, rel=1e-12)
    assert res_w.table("censoring_summary").rows == [
        {"type": "Events", "count": 36},
        {"type": "Censored", "count": 10},
    ]


def test_life_table_quantiles_and_fixed_size():
    """Verify quantile-based (rounded & unrounded) and fixed-size life table modes."""
    res_q = run(
        non_parametric_survival_analysis,
        LEUKEMIA_DF,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "strata": ["x"],
            "lifeTable": True,
            "lifeTableStepsType": "quantiles",
            "lifeTableStepsNumber": 5,
            "lifeTableRoundSteps": True,
        },
    )
    assert_valid_document(res_q.document)
    lt_sec = _find_section(res_q.document, "life_table_section")
    # Rounded quantile times should all be integers and Nonmaintained omits times > 45
    assert all(r["time"] == round(r["time"]) for r in lt_sec.children[0].rows)
    assert all(r["time"] <= 45.0 for r in lt_sec.children[1].rows)

    # Fixed size: 0, 10, 20, 30, 40, 50
    res_f = run(
        non_parametric_survival_analysis,
        LEUKEMIA_DF,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "strata": ["x"],
            "lifeTable": True,
            "lifeTableStepsType": "fixedSize",
            "lifeTableStepsFrom": 0.0,
            "lifeTableStepsSize": 10.0,
            "lifeTableStepsTo": 50.0,
        },
    )
    lt_f = _find_section(res_f.document, "life_table_section")
    # Matches R summary(sf_leuk, times=c(0, 10, ...))
    r0 = lt_f.children[0].rows
    assert [r["time"] for r in r0] == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    assert r0[0]["atRisk"] == 11 and r0[0]["events"] == 0 and r0[0]["survival"] == 1.0
    assert r0[1]["atRisk"] == 10 and r0[1]["events"] == 1
    assert r0[1]["survival"] == pytest.approx(10.0 / 11.0, rel=1e-12)


def test_factor_level_ordering_and_all_plot_types(monkeypatch):
    """Non-alphabetical Enum strata order must be preserved, and all 4 plot types validate cleanly."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    df_ord = pl.DataFrame(
        {
            "t": [2.0, 5.0, 8.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0],
            "e": ["1", "0", "1", "1", "1", "0", "1", "0", "1"],
            "grp": pl.Series(
                "grp",
                ["High", "High", "High", "Medium", "Medium", "Medium", "Low", "Low", "Low"],
                dtype=pl.Enum(["High", "Medium", "Low"]),
            ),
        }
    )
    for ptype in ("survival", "risk", "cumulativeHazard", "complementaryLogLog"):
        res = run(
            non_parametric_survival_analysis,
            df_ord,
            {
                "timeToEvent": "t",
                "eventStatus": "e",
                "eventIndicator": "1",
                "strata": ["grp"],
                "plot": True,
                "plotType": ptype,
                "plotCi": True,
                "plotAddQuantile": True,
                "plotRiskTable": (ptype != "complementaryLogLog"),
                "plotRiskTableAsASingleLine": (ptype == "risk"),
                "plotLegend": "right",
            },
        )
        assert_valid_document(res.document)
        strata_names = [r["strata"] for r in res.table("summary_table").rows]
        assert strata_names == ["grp=High", "grp=Medium", "grp=Low"]


def test_unstratified_waiting_and_edge_errors():
    """Unstratified KM, waiting state, missing-value footnote, and validation errors."""
    # Waiting state (no timeToEvent)
    res_wait = run(non_parametric_survival_analysis, LEUKEMIA_DF, {"testsLogRank": True})
    assert_valid_document(res_wait.document)
    assert res_wait.table("summary_table").rows == []

    # Unstratified KM with tests requested -> footnote asking for strata
    df_na = pl.concat([LEUKEMIA_DF, pl.DataFrame({"time": [None], "status": [None], "x": [None]}, schema=LEUKEMIA_DF.schema)])
    res_un = run(
        non_parametric_survival_analysis,
        df_na,
        {
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "testsLogRank": True,
            "lifeTable": True,
            "plot": True,
        },
    )
    assert_valid_document(res_un.document)
    assert len(res_un.table("summary_table").rows) == 1
    assert any("1 observations omitted" in fn.text for fn in res_un.table("summary_table").footnotes)
    assert any("At least one strata" in fn.text for fn in res_un.table("tests_table").footnotes)

    # Negative time error callout
    df_bad = pl.DataFrame({"t": [-1.0, 2.0], "e": ["1", "0"]})
    res_err = run(
        non_parametric_survival_analysis,
        df_bad,
        {"timeToEvent": "t", "eventStatus": "e", "eventIndicator": "1"},
    )
    assert_valid_document(res_err.document)
    assert any(getattr(n, "level", None) == "error" for n in res_err.document.nodes)


def test_d11_tokens_and_cas_caching(jasp_run, tmp_path, monkeypatch):
    """Verify zero leaked D11 `_end` tokens and CAS cache hits across repeated & downstream runs."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    df_extra = LEUKEMIA_DF.with_columns(pl.lit(42.0).alias("unrelated_col"))
    ds, tok = make_encoded_dataset(df_extra, tmp_path)
    t_col, s_col, x_col = tok["time"], tok["status"], tok["x"]

    opts = {
        "timeToEvent": t_col,
        "eventStatus": s_col,
        "eventIndicator": "1",
        "strata": [x_col],
        "censoringSummary": True,
        "testsLogRank": True,
        "testsPetoAndPeto": True,
        "lifeTable": True,
        "plot": True,
        "plotRiskTable": True,
    }

    r1 = jasp_run(non_parametric_survival_analysis, ds, opts, cas_threshold_ms=0.0)
    assert_valid_document(r1.document)
    assert_no_leaked_tokens(r1.document, check_ids=True)
    assert r1.table("summary_table").rows[0]["strata"] == "x=Maintained"
    assert r1.stats.misses_persisted >= 3

    # Exact re-run hits CAS on all steps
    r2 = jasp_run(non_parametric_survival_analysis, ds, opts, cas_threshold_ms=0.0)
    assert r2.stats.hits >= 3
    assert r2.stats.misses_persisted == 0

    # Changing only lifeTableStepsType still hits KM + survdiff step caches!
    opts_lt = {**opts, "lifeTableStepsType": "quantiles", "lifeTableStepsNumber": 4}
    r3 = jasp_run(non_parametric_survival_analysis, ds, opts_lt, cas_threshold_ms=0.0)
    assert r3.stats.hits >= 3
    assert_no_leaked_tokens(r3.document, check_ids=True)
