"""Regression tests for extreme time-range survival inputs in `jasp_survival`."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp
import jasp.testing as jt
import jasp_survival as js
from jasp_survival._common import flexsurv_ppf


def test_parametric_weibull_fits_extreme_exponential_times(tmp_path: Path) -> None:
    """Parametric Weibull must not reject valid initial finite NLL > 1e14 on huge time ranges."""
    rng = np.random.default_rng(53)
    n = 60
    df = pl.DataFrame(
        {
            "t_expon": np.geomspace(1e-45, 3.44e57, n),
            "ev": [1 if i % 2 == 0 else 0 for i in range(n)],
            "x": rng.normal(0.0, 1.0, size=n),
        }
    )
    ds = jt.make_dataset(df, tmp_path / "surv_ext.arrow")

    out = jt.run_analysis(
        js.MODULE.analyses["ParametricSurvivalAnalysis"],
        {"primary": ds},
        {
            "time_to_event": "t_expon",
            "event_status": "ev",
            "covariates": ["x"],
            "selected_parametric_distributions_exponential": True,
            "selected_parametric_distributions_weibull": True,
            "selected_parametric_distributions_gamma": False,
            "selected_parametric_distributions_generalized_f": False,
        },
    )
    jt.assert_valid_document(out.document)
    summary_tbl = next(n_node for n_node in out.document.nodes if isinstance(n_node, jasp.TableNode) and n_node.id == "model_summary")
    assert summary_tbl.rows
    assert any(r.get("logLik") is not None and math.isfinite(float(r["logLik"])) for r in summary_tbl.rows)


def test_weibull_ppf_tiny_shape_no_runtime_warning() -> None:
    """`flexsurv_ppf('weibull', ...)` must not emit overflow RuntimeWarning when shape is tiny."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", RuntimeWarning)
        q = flexsurv_ppf("weibull", np.array([0.1, 0.5, 0.9]), {"shape": 1e-3, "scale": 10.0})
    assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
    assert q.shape == (3,)
