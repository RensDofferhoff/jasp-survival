"""Layer 0 & module-wide contract tests for `jaspSurvivalNeo`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import jasp
import jasp.testing as jt
import jasp_survival as sv
from jasp_survival import _common as common

EXPECTED_ANALYSES = {
    "NonParametricSurvivalAnalysis",
    "SemiParametricSurvivalAnalysis",
    "ParametricSurvivalAnalysis",
    "ParametricMixtureSurvivalAnalysis",
    "RecurrentEventAnalysis",
}


def test_layer0_module_validation_and_discovery() -> None:
    assert set(sv.MODULE.analyses.keys()) == EXPECTED_ANALYSES
    warnings = jt.assert_valid_module(sv.MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected jasp-check warnings: {warnings}"
    discovered = jasp.discover_modules()
    assert "jaspSurvivalNeo" in discovered


def test_no_file_selector_in_shipped_qml() -> None:
    ui_dir = sv.MODULE.ui_dir
    assert ui_dir is not None and Path(ui_dir).is_dir()
    qml_files = list(Path(ui_dir).rglob("*.qml"))
    assert len(qml_files) >= 30
    for qml in qml_files:
        text = qml.read_text(encoding="utf-8")
        assert "FileSelector" not in text, f"Forbidden FileSelector found in {qml}"


def test_common_ten_flexsurv_distributions_and_turnbull() -> None:
    t = np.array([0.8, 2.0, 5.5])
    test_pars = {
        "exp": {"rate": 0.3},
        "weibull": {"shape": 1.8, "scale": 4.0},
        "lnorm": {"meanlog": 1.2, "sdlog": 0.5},
        "llogis": {"shape": 2.5, "scale": 3.0},
        "gamma": {"shape": 2.0, "rate": 0.5},
        "gompertz": {"shape": 0.1, "rate": 0.2},
        "gengamma": {"mu": 1.1, "sigma": 0.6, "Q": 0.8},
        "gengamma.orig": {"shape": 1.5, "scale": 3.0, "k": 2.0},
        "genf": {"mu": 1.1, "sigma": 0.6, "Q": 0.5, "P": 0.4},
        "genf.orig": {"mu": 1.1, "sigma": 0.5, "s1": 2.0, "s2": 3.0},
    }
    for d, pars in test_pars.items():
        lp, lc, ls = common.flexsurv_eval(d, t, pars)
        assert np.all(np.isfinite(lp)), d
        assert np.allclose(np.exp(lc) + np.exp(ls), 1.0, atol=1e-10), d
        q50 = float(common.flexsurv_ppf(d, 0.5, pars)[0])
        assert abs(float(np.exp(common.flexsurv_eval(d, q50, pars)[1][0])) - 0.5) < 1e-8, d
        assert common.flexsurv_mean(d, pars) > 0.0
        assert common.flexsurv_rmst(d, 5.0, pars) > 0.0

    km = common.kaplan_meier_fit(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1, 0, 1, 1, 0]))
    assert np.allclose(km["surv"], [0.8, 0.8, 0.5333333333, 0.2666666667, 0.2666666667], atol=1e-8)

    tb = common.turnbull_fit(np.array([0.0, 1.0, 2.0, 4.0]), np.array([2.0, 3.0, np.inf, 4.0]))
    assert len(tb["time"]) >= 2 and np.all(np.diff(tb["surv"]) <= 1e-9)
