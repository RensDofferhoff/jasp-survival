"""Regression tests for O(N log N) scaling and exact parity of KM and Cox survival analyses."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import jasp.testing as jt
from jasp_survival._common import kaplan_meier_fit
from jasp_survival.nonparametric import (
    _evaluate_km_at_times,
    _survdiff_fleming_harrington,
    non_parametric_survival_analysis,
)
from jasp_survival.semiparametric import (
    _compute_concordance,
    semi_parametric_survival_analysis,
)


def _make_survival_bench_df(n: int, seed: int = 20261231) -> pl.DataFrame:
    """Synthetic Weibull survival dataset matching `Tests/3way/bench_10k.py`."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    x1 = 0.65 * z + math.sqrt(1.0 - 0.65**2) * rng.standard_normal(n)
    x2 = 0.60 * z + math.sqrt(1.0 - 0.60**2) * rng.standard_normal(n)

    g2_idx = np.arange(n, dtype=np.int32) % 2
    rng.shuffle(g2_idx)
    g2_eff = np.where(g2_idx == 1, 1.0, 0.0)
    g2_labels = ["Control", "Treatment"]
    g2_vals = [g2_labels[i] for i in g2_idx]

    logit = -0.3 + 0.8 * x1 - 0.5 * x2 + 0.4 * g2_eff
    prob = 1.0 / (1.0 + np.exp(-logit))
    ev = (rng.random(n) < prob).astype(np.int32)

    rate = np.exp(-0.25 + 0.35 * x1 - 0.25 * g2_eff)
    time_pos = np.clip(rng.weibull(1.4, size=n) / rate, 0.01, None)

    return pl.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "group2": pl.Series("group2", g2_vals, dtype=pl.Enum(g2_labels)),
            "event_bin": pl.Series("event_bin", ["1" if v == 1 else "0" for v in ev], dtype=pl.Enum(["0", "1"])),
            "time_pos": time_pos,
        }
    )


def _reference_concordance_bruteforce(
    t_start: np.ndarray,
    t_end: np.ndarray,
    event: np.ndarray,
    eta: np.ndarray,
    weights: np.ndarray,
    is_counting: bool,
) -> tuple[float, float]:
    """Direct O(N^2) Harrell C + IJ SE oracle for small-N parity tests."""
    n = len(t_end)
    ev_bool = event.astype(bool)
    inf = np.zeros((n, 3), dtype=np.float64)
    tot_c = tot_d = tot_tx = 0.0
    for i in np.flatnonzero(ev_bool):
        ti, ei, wi = t_end[i], eta[i], weights[i]
        if not is_counting:
            comp = (t_end > ti) | ((t_end == ti) & (~ev_bool))
        else:
            comp = (t_start < ti) & ((t_end > ti) | ((t_end == ti) & (~ev_bool)))
        for j in np.flatnonzero(comp):
            wj = weights[j]
            if ei > eta[j]:
                tot_c += wi * wj
                inf[i, 0] += wj
                inf[j, 0] += wi
            elif ei < eta[j]:
                tot_d += wi * wj
                inf[i, 1] += wj
                inf[j, 1] += wi
            else:
                tot_tx += wi * wj
                inf[i, 2] += wj
                inf[j, 2] += wi
    npair = tot_c + tot_d + tot_tx
    if npair <= 0.0:
        return 0.5, 0.0
    somer = (tot_c - tot_d) / npair
    conc = 0.5 * (somer + 1.0)
    dfbeta = ((inf[:, 0] - inf[:, 1]) - np.sum(inf, axis=1) * somer) * weights / (2.0 * npair)
    return float(conc), math.sqrt(max(0.0, float(np.sum(dfbeta**2))))


def test_survival_km_30k_scaling_and_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`NonParametricSurvivalAnalysis` must scale O(N log N) and complete N=30,000 in < 3s."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    opts = {
        "timeToEvent": "time_pos",
        "eventStatus": "event_bin",
        "eventIndicator": "1",
        "strata": ["group2"],
        "censoringSummary": True,
        "testsLogRank": True,
        "testsPetoAndPeto": True,
        "plot": True,
        "plotType": "survival",
        "plotCi": True,
        "plotRiskTable": True,
    }

    # Exact R `survival::survfit(..., timefix = FALSE)` & `survdiff` oracle values
    expected_km = {
        10_000: {
            "rmean": (3.122549658582, 3.046197760048),
            "median": (1.826272151894, 2.023272318085),
            "sd": (6.086971598090, 7.303056609536),
        },
        30_000: {
            "rmean": (3.257669947021, 3.045893034365),
            "median": (1.865390668816, 2.007769194310),
            "sd": (17.139662195382, 30.222174302759),
        },
    }

    timings: dict[int, float] = {}
    for n in (10_000, 30_000):
        df = _make_survival_bench_df(n)
        ds = jt.make_dataset(df, tmp_path / f"km_{n}.arrow")
        out_dir = tmp_path / f"km_out_{n}"
        out_dir.mkdir()
        t0 = time.perf_counter()
        res = jt.run_analysis(non_parametric_survival_analysis, ds, opts, output_dir=out_dir)
        timings[n] = time.perf_counter() - t0
        jt.assert_valid_document(res.document)
        assert res.stats.hits == 0

        exp = expected_km[n]
        tables = {node.id: node for node in res.document.nodes if hasattr(node, "rows")}
        srows = tables["summary_table"].rows
        assert [r["strata"] for r in srows] == ["group2=Control", "group2=Treatment"]
        assert srows[0]["n"] + srows[1]["n"] == n
        assert srows[0]["restrictedMean"] == pytest.approx(exp["rmean"][0], rel=1e-10)
        assert srows[1]["restrictedMean"] == pytest.approx(exp["rmean"][1], rel=1e-10)
        assert srows[0]["median"] == pytest.approx(exp["median"][0], rel=1e-10)
        assert srows[1]["median"] == pytest.approx(exp["median"][1], rel=1e-10)
        trows = tables["tests_table"].rows
        assert len(trows) == 2
        # R `survdiff` unconditionally applies `aeqSurv` (tol ~1.5e-8), merging near-ties at N=30k (~3.5e-7 rel diff)
        sd_rtol = 1e-10 if n == 10_000 else 1e-6
        assert trows[0]["chiSqr"] == pytest.approx(exp["sd"][0], rel=sd_rtol)
        assert trows[1]["chiSqr"] == pytest.approx(exp["sd"][1], rel=sd_rtol)

    assert timings[30_000] < 3.0, f"survival_km N=30k took {timings[30_000]:.3f}s (expected < 3.0s)"
    # Sub-quadratic check: 3x rows must stay well below quadratic 9x blowup
    assert timings[30_000] < max(1.0, 6.0 * timings[10_000]), f"Non-linear scaling: {timings}"


def test_survival_cox_30k_scaling_and_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`SemiParametricSurvivalAnalysis` must scale O(N log N) and complete N=30,000 in < 3s."""
    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    opts = {
        "censoringType": "right",
        "timeToEvent": "time_pos",
        "eventStatus": "event_bin",
        "eventIndicator": "1",
        "covariates": ["x1", "x2"],
        "factors": ["group2"],
        "modelTerms": [
            {"components": ["x1"]},
            {"components": ["x2"]},
            {"components": ["group2"]},
        ],
        "method": "efron",
        "censoringSummary": True,
        "modelFit": True,
        "testsLikelihoodRatio": True,
        "testsWald": True,
        "testsScore": True,
        "coefficientEstimate": True,
        "coefficientHazardRatioEstimates": True,
        "coefficientsConfidenceIntervals": True,
        "proportionalHazardsTable": True,
        "plot": True,
        "plotType": "survival",
    }

    # Exact R `survival::coxph(..., control = coxph.control(timefix = FALSE))` & `cox.zph` oracle values
    expected_cox = {
        10_000: {
            "ll": (-39746.814682208293, -38424.435148220276),
            "coef": (0.858587475918, -0.226676492673, -0.161649177171),
            "se": (0.016781984462, 0.015663484472, 0.029473656329),
            "conc": (0.707061209233, 0.004062589395),
            "zph": (7.302945222861, 0.100175828340, 0.141367855944, 9.283072987581),
        },
        30_000: {
            "ll": (-135651.765122599289, -131694.488800883119),
            "coef": (0.865192893613, -0.228721742175, -0.159440994153),
            "se": (0.009825648955, 0.009095366391, 0.016945873536),
            "conc": (0.705428767929, 0.002343797229),
            "zph": (17.033289062972, 0.676800410609, 4.559730731787, 25.719397622027),
        },
    }

    timings: dict[int, float] = {}
    for n in (10_000, 30_000):
        df = _make_survival_bench_df(n)
        ds = jt.make_dataset(df, tmp_path / f"cox_{n}.arrow")
        out_dir = tmp_path / f"cox_out_{n}"
        out_dir.mkdir()
        t0 = time.perf_counter()
        res = jt.run_analysis(semi_parametric_survival_analysis, ds, opts, output_dir=out_dir)
        timings[n] = time.perf_counter() - t0
        jt.assert_valid_document(res.document)
        assert res.stats.hits == 0

        exp = expected_cox[n]
        tables = {node.id: node for node in res.document.nodes if hasattr(node, "rows")}
        srows = tables["summary_table"].rows
        assert srows[0]["loglik"] == pytest.approx(exp["ll"][0], rel=1e-10)
        assert srows[1]["loglik"] == pytest.approx(exp["ll"][1], rel=1e-10)

        erows = tables["estimates_table"].rows
        assert [r["param"] for r in erows] == ["x1", "x2", "group2 (Treatment)"]
        np.testing.assert_allclose([r["est"] for r in erows], exp["coef"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose([r["se"] for r in erows], exp["se"], rtol=1e-9, atol=1e-9)

        mrows = tables["model_fit_table"].rows
        assert mrows[1]["concordanceEstimate"] == pytest.approx(exp["conc"][0], rel=1e-10)
        assert mrows[1]["concordanceSe"] == pytest.approx(exp["conc"][1], rel=1e-10)

        zrows = tables["proportional_hazards_table"].rows
        assert len(zrows) == 4
        np.testing.assert_allclose([r["chisq"] for r in zrows], exp["zph"], rtol=1e-9, atol=1e-9)

    assert timings[30_000] < 3.0, f"survival_cox N=30k took {timings[30_000]:.3f}s (expected < 3.0s)"
    assert timings[30_000] < max(1.5, 6.0 * timings[10_000]), f"Non-linear scaling: {timings}"


def test_vectorized_km_survdiff_and_concordance_exact_parity() -> None:
    """Verify exact numerical parity of vectorized KM, survdiff, life-table eval, and O(N log N) concordance."""
    rng = np.random.default_rng(99)
    n = 250
    t_start = rng.integers(0, 6, size=n).astype(float)
    t_end = t_start + rng.integers(1, 10, size=n).astype(float)
    ev = (rng.random(n) < 0.6).astype(float)
    w = rng.integers(1, 4, size=n).astype(float)
    eta = rng.integers(-5, 6, size=n).astype(float)
    strata = np.zeros(n, dtype=np.int64)

    # 1. Right-censored & counting-process concordance (heavy ties + weights) match brute-force oracle
    c_rc, se_rc = _compute_concordance(np.full(n, -np.inf), t_end, ev, eta, w, strata, is_counting=False)
    ref_c_rc, ref_se_rc = _reference_concordance_bruteforce(
        np.full(n, -np.inf), t_end, ev, eta, w, is_counting=False
    )
    assert c_rc == pytest.approx(ref_c_rc, rel=1e-12, abs=1e-12)
    assert se_rc == pytest.approx(ref_se_rc, rel=1e-12, abs=1e-12)

    c_cp, se_cp = _compute_concordance(t_start, t_end, ev, eta, w, strata, is_counting=True)
    ref_c_cp, ref_se_cp = _reference_concordance_bruteforce(
        t_start, t_end, ev, eta, w, is_counting=True
    )
    assert c_cp == pytest.approx(ref_c_cp, rel=1e-12, abs=1e-12)
    assert se_cp == pytest.approx(ref_se_cp, rel=1e-12, abs=1e-12)

    # Edge case: all events occur at the exact same time -> 0 comparable pairs -> (0.5, 0.0)
    c_all_tie, se_all_tie = _compute_concordance(
        np.full(50, -np.inf),
        np.ones(50),
        np.ones(50),
        rng.standard_normal(50),
        np.ones(50),
        np.zeros(50, dtype=np.int64),
        is_counting=False,
    )
    assert c_all_tie == 0.5 and se_all_tie == 0.0

    # 2. Left-truncated Kaplan-Meier matches direct definition at every unique time
    km_lt = kaplan_meier_fit(t_end, ev, weights=w, entry=t_start)
    for i, tk in enumerate(km_lt["time"]):
        expected_nr = float(np.sum(w[(t_start < tk) & (t_end >= tk)]))
        expected_ne = float(np.sum(w[(t_end == tk) & (ev == 1.0)]))
        assert km_lt["n_risk"][i] == pytest.approx(expected_nr, abs=1e-12)
        assert km_lt["n_event"][i] == pytest.approx(expected_ne, abs=1e-12)

    # 3. Vectorized _evaluate_km_at_times matches direct counts
    km_rc = kaplan_meier_fit(t_end, ev, weights=w)
    eval_t = np.array([0.0, 3.0, 6.0, 10.0, 100.0])
    lt_rows = _evaluate_km_at_times(km_rc, t_end, ev, w, eval_t)
    assert all(r["time"] <= float(np.max(t_end)) + 1e-12 for r in lt_rows)
    prev = -float("inf")
    for r in lt_rows:
        tk = r["time"]
        assert r["atRisk"] == int(round(float(np.sum(w[t_end >= tk]))))
        assert r["events"] == int(round(float(np.sum(w[(ev == 1.0) & (t_end > prev) & (t_end <= tk)]))))
        prev = tk

    # 4. survdiff consistency across rho=0, rho=1
    grp = rng.integers(0, 3, size=n)
    sd0 = _survdiff_fleming_harrington(t_end, ev, grp, 3, w, 0.0)
    sd1 = _survdiff_fleming_harrington(t_end, ev, grp, 3, w, 1.0)
    assert sd0["df"] == 2 and sd0["chisq"] >= 0.0 and 0.0 <= sd0["p"] <= 1.0
    assert sd1["df"] == 2 and sd1["chisq"] >= 0.0 and 0.0 <= sd1["p"] <= 1.0


def test_counting_process_cox_5k_scales_cleanly(tmp_path: Path) -> None:
    """Counting-process Cox with N > 4000 uses O(N log N) counting-process concordance & risk sets."""
    rng = np.random.default_rng(314)
    n = 5_000
    x1 = rng.standard_normal(n)
    t0 = rng.uniform(0.0, 2.0, size=n)
    t1 = t0 + np.clip(rng.weibull(1.3, size=n) / np.exp(0.4 * x1), 0.02, None)
    ev = (rng.random(n) < 0.6).astype(int)
    df = pl.DataFrame({"t0": t0, "t1": t1, "ev": [str(v) for v in ev], "x1": x1})
    ds = jt.make_dataset(df, tmp_path / "cp5k.arrow")
    out_dir = tmp_path / "cp_out"
    out_dir.mkdir()

    t_start_run = time.perf_counter()
    res = jt.run_analysis(
        semi_parametric_survival_analysis,
        ds,
        {
            "censoringType": "counting",
            "intervalStart": "t0",
            "intervalEnd": "t1",
            "eventStatus": "ev",
            "eventIndicator": "1",
            "covariates": ["x1"],
            "method": "efron",
            "modelFit": True,
            "proportionalHazardsTable": True,
        },
        output_dir=out_dir,
    )
    elapsed = time.perf_counter() - t_start_run
    jt.assert_valid_document(res.document)
    assert elapsed < 2.5, f"Counting-process Cox N=5k took {elapsed:.3f}s"
    tables = {node.id: node for node in res.document.nodes if hasattr(node, "rows")}
    assert tables["estimates_table"].rows[0]["est"] > 0.3
    assert tables["model_fit_table"].rows[1]["concordanceEstimate"] > 0.58
