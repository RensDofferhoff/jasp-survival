"""Regression tests for survival plot layout, axis scaling, risk tables, and legends."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from jasp.testing import assert_valid_document, run
from jasp_survival._common import nice_log_domain_and_ticks, plot_estimate_range
from jasp_survival.nonparametric import non_parametric_survival_analysis
from jasp_survival.parametric import parametric_survival_analysis
from jasp_survival.recurrent_events import recurrent_event_analysis
from jasp_survival.semiparametric import (
    _build_residual_scatter,
    _build_zph_plot,
    semi_parametric_survival_analysis,
)


def _find_all_plots(nodes):
    out = []
    for n in nodes:
        if getattr(n, "type", None) == "plot":
            out.append(n)
        for attr in ("children", "nodes"):
            ch = getattr(n, attr, None)
            if ch:
                out.extend(_find_all_plots(ch))
    return out


def test_nice_log_domain_and_ticks_enclosing_and_tight():
    dom, ticks = nice_log_domain_and_ticks(1.5, 117.0)
    assert dom == [1.0, 200.0]
    assert ticks[0] == 1.0 and ticks[-1] == 200.0
    assert 200.0 < 1000.0  # never snaps all the way up to 1000

    dom2, ticks2 = nice_log_domain_and_ticks(12.18, 90.02)
    assert dom2 == [10.0, 100.0]
    assert ticks2[0] == 10.0 and ticks2[-1] == 100.0
    assert ticks2[0] <= 12.18 and ticks2[-1] >= 90.02


def test_plot_estimate_range_keeps_smooth_ci_unclipped_and_caps_explosions():
    # Smooth increasing cumulative hazard CI: est in [0, 2.72], CI upper up to 3.92
    x = np.linspace(0.0, 117.0, 50)
    est = np.linspace(0.0, 2.72, 50)
    lo = np.linspace(0.0, 1.95, 50)
    hi = np.linspace(0.0, 3.92, 50)
    ymin, ymax = plot_estimate_range(est, lo, hi, at=x)
    assert ymin == pytest.approx(0.0)
    assert ymax >= 3.92

    # Extreme asymptotic singularity (CI explodes to 500 while estimate is in [0, 1])
    hi_expl = np.concatenate([[500.0], np.linspace(0.1, 1.5, 49)])
    _, ymax_expl = plot_estimate_range(np.linspace(0.0, 1.0, 50), np.zeros(50), hi_expl, at=x)
    assert ymax_expl < 50.0
    assert ymax_expl >= 1.5


def test_cox_zph_plot_maps_time_ticks_and_encloses_y_points_and_ci():
    item = {
        "name": "Treatment Arm (Drug β)",
        "x": np.linspace(0.0, 0.88, 30),
        "time": np.linspace(2.1, 83.4, 30),
        "y": np.linspace(-5.3, 5.56, 30),
        "transform": "km",
        "pred_x": np.linspace(0.0, 0.88, 40),
        "yhat": np.linspace(-3.3, 1.3, 40),
        "ylow": np.linspace(-6.4, -3.6, 40),
        "yup": np.linspace(-0.2, 6.45, 40),
    }
    spec = _build_zph_plot(item).to_dict(validate=False)
    area_layer = spec["layer"][0]
    x_enc = area_layer["encoding"]["x"]
    y_enc = area_layer["encoding"]["y"]

    # X-axis must map transformed positions back to actual Time values via labelExpr
    assert "labelExpr" in x_enc["axis"]
    assert "2.1" in x_enc["axis"]["labelExpr"]
    assert "83.4" in x_enc["axis"]["labelExpr"]
    assert len(x_enc["axis"]["values"]) == 5

    # Y-axis domain and ticks must strictly enclose max CI (6.45) and min CI (-6.4)
    y_dom = y_enc["scale"]["domain"]
    y_vals = y_enc["axis"]["values"]
    assert y_dom[0] <= -6.4 and y_dom[1] >= 6.45
    assert y_vals[0] <= -6.4 and y_vals[-1] >= 6.45


def test_cox_discrete_residual_scatter_uses_discrete_ticks_only():
    rng = np.random.default_rng(7)
    x = np.array([0.0] * 40 + [1.0] * 40)
    y = rng.normal(0.0, 1.0, size=80)
    y[0] = -5.25
    ch = _build_residual_scatter(x, y, list(range(80)), "group (HighDose)", "Martingale Residuals", is_discrete=True)
    spec = ch.to_dict(validate=False)

    # Layered with dashed zero rule + selectable circle points
    layers = spec["layer"]
    pt_layer = [l for l in layers if (l.get("mark") or {}).get("type") == "circle"][0]
    x_enc = pt_layer["encoding"]["x"]
    y_enc = pt_layer["encoding"]["y"]

    assert x_enc["axis"]["values"] == [1.0, 2.0]
    assert "'0'" in x_enc["axis"]["labelExpr"]
    assert "'1'" in x_enc["axis"]["labelExpr"]
    assert x_enc["scale"]["domain"] == [0.5, 2.5]
    assert y_enc["scale"]["domain"][0] <= -5.25
    all_params = list(spec.get("params", [])) + list(pt_layer.get("params", []))
    assert any(p.get("name") == "jasp_select" for p in all_params)


def test_np_risk_table_padded_domain_unclipped_text_and_wrapped_bottom_legend():
    rng = np.random.default_rng(12)
    n = 120
    df = pl.DataFrame(
        {
            "time": rng.exponential(scale=35.0, size=n).clip(1.0, 118.0),
            "status": rng.choice(["0", "1"], size=n, p=[0.25, 0.75]),
            "group": pl.Series(
                "group",
                np.repeat(["Control", "LowDose", "HighDose"], n // 3),
                dtype=pl.Enum(["Control", "LowDose", "HighDose"]),
            ),
            "stratum": pl.Series(
                "stratum",
                np.tile(["Site B", "Site A"], n // 2),
                dtype=pl.Enum(["Site B", "Site A"]),
            ),
        }
    )

    # 1. Risk table: padded x-domain + unclipped text + labelPadding + labelLimit=0
    res_risk = run(
        non_parametric_survival_analysis,
        df,
        {
            "timeToEvent": {"types": ["scale"], "value": "time"},
            "eventStatus": {"types": ["nominal"], "value": "status"},
            "eventIndicator": "1",
            "strata": {"types": ["nominal"], "value": ["group"]},
            "plot": True,
            "plotType": "survival",
            "plotRiskTable": True,
            "plotRiskTableNumberAtRisk": True,
            "plotRiskTableCumulativeNumberOfObservedEvents": True,
            "plotLegend": "right",
        },
    )
    assert_valid_document(res_risk.document)
    spec_risk = _find_all_plots(res_risk.document.nodes)[0].spec
    assert "vconcat" in spec_risk
    main_x = spec_risk["vconcat"][0]["layer"][0]["encoding"]["x"]
    risk_unit = spec_risk["vconcat"][1]
    assert main_x["scale"]["domain"][0] < 0.0
    assert main_x["scale"]["domain"][1] > max(main_x["axis"]["values"])
    assert risk_unit["mark"]["clip"] is False
    assert risk_unit["encoding"]["y"]["axis"]["labelPadding"] >= 8
    assert risk_unit["encoding"]["y"]["axis"]["labelLimit"] == 0

    # 2. Multi-strata CumHaz with bottom legend: wrapped columns + labelLimit=0 + unclipped CI
    res_ch = run(
        non_parametric_survival_analysis,
        df,
        {
            "timeToEvent": {"types": ["scale"], "value": "time"},
            "eventStatus": {"types": ["nominal"], "value": "status"},
            "eventIndicator": "1",
            "strata": {"types": ["nominal"], "value": ["group", "stratum"]},
            "plot": True,
            "plotType": "cumulativeHazard",
            "plotCi": True,
            "plotLegend": "bottom",
        },
    )
    assert_valid_document(res_ch.document)
    spec_ch = _find_all_plots(res_ch.document.nodes)[0].spec
    line_layer = [l for l in spec_ch["layer"] if (l.get("mark") or {}).get("type") == "line"][0]
    leg = line_layer["encoding"]["color"]["legend"]
    assert leg["orient"] == "bottom"
    assert leg["direction"] == "horizontal"
    assert 1 <= leg["columns"] <= 3
    assert leg["labelLimit"] == 0
    y_dom = line_layer["encoding"]["y"]["scale"]["domain"]
    y_vals = line_layer["encoding"]["y"]["axis"]["values"]
    assert y_vals[-1] >= y_dom[1]


def test_parametric_density_plot_tight_log_x_enclosing_y_and_subgroup_titles():
    rng = np.random.default_rng(42)
    n = 100
    df = pl.DataFrame(
        {
            "time": np.concatenate([rng.lognormal(3.2, 0.7, n // 2), rng.lognormal(3.5, 0.6, n // 2)]).clip(1.5, 115.0),
            "status": rng.choice(["0", "1"], size=n, p=[0.2, 0.8]),
            "site": pl.Series("site", ["Site B"] * (n // 2) + ["Site A"] * (n // 2), dtype=pl.Enum(["Site B", "Site A"])),
        }
    )
    res = run(
        parametric_survival_analysis,
        {"data": df},
        {
            "censoringType": "right",
            "timeToEvent": "time",
            "eventStatus": "status",
            "eventIndicator": "1",
            "subgroup": ["site"],
            "distribution": "logLogistic",
            "densityPlot": True,
            "densityPlotObservedData": True,
            "densityPlotXAxisTransformation": "log",
            "predictionsOutputPlot": False,
        },
    )
    assert_valid_document(res.document)
    plots = [p for p in _find_all_plots(res.document.nodes) if "Density Plot" in (p.title or "")]
    assert len(plots) == 2
    titles = [p.title for p in plots]
    assert any("Site B" in t for t in titles)
    assert any("Site A" in t for t in titles)

    for p in plots:
        spec = p.spec
        bar_layer = [l for l in spec["layer"] if (l.get("mark") or {}).get("type") == "bar"][0]
        x_enc = bar_layer["encoding"]["x"]
        y_enc = bar_layer["encoding"]["y"]
        assert x_enc["scale"]["type"] == "log"
        assert x_enc["scale"]["nice"] is False
        assert x_enc["scale"]["domain"][1] <= 500.0  # must not jump to 1000
        assert x_enc["axis"]["values"][0] == x_enc["scale"]["domain"][0]
        assert x_enc["axis"]["values"][-1] == x_enc["scale"]["domain"][1]

        ds_name = bar_layer["data"]["name"]
        max_bar = max(r["dens"] for r in spec["datasets"][ds_name])
        assert y_enc["scale"]["domain"][1] >= max_bar
        assert y_enc["axis"]["values"][-1] >= max_bar


def test_recurrent_probability_plot_grid_is_themefree():
    df = pl.DataFrame(
        {
            "time": [10.0, 25.0, 45.0, 70.0, 100.0, 135.0, 175.0, 220.0],
            "events": [2, 3, 2, 4, 3, 2, 3, 2],
        }
    )
    res = run(
        recurrent_event_analysis,
        df,
        {
            "time": "time",
            "eventCount": "events",
            "model": "crowAmsaa",
            "estimationMethod": "mle",
            "probabilityPlot": True,
            "probabilityPlotGrid": True,
            "setSeed": True,
            "seed": 1,
        },
    )
    assert_valid_document(res.document)
    plots = _find_all_plots(res.document.nodes)
    assert len(plots) >= 1
    spec = plots[-1].spec
    x_ax = spec["layer"][0]["encoding"]["x"]["axis"]
    assert x_ax["grid"] is True
    assert x_ax["tickCount"] == 5
    # Must NOT hardcode gridColor or gridOpacity so @jasp/results-core Dark theme applies cleanly
    assert "gridColor" not in x_ax
    assert "gridOpacity" not in x_ax


def test_np_cumhaz_preserves_terminal_zero_survival_step_without_truncation():
    """When S(t) drops to 0 at final event time, cumhaz keeps the terminal step clamped to y_dom[1]."""
    df = pl.DataFrame(
        {
            "time": [10.0, 20.0, 40.0, 59.5, 64.0, 15.0, 35.0, 60.0, 90.0, 117.0],
            "status": ["Event", "Event", "Event", "Event", "Event", "Event", "Event", "Event", "Censored", "Censored"],
            "group": pl.Series(
                "group",
                ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
                dtype=pl.Enum(["A", "B"]),
            ),
        }
    )
    res = run(
        non_parametric_survival_analysis,
        df,
        {
            "timeToEvent": {"types": ["scale"], "value": "time"},
            "eventStatus": {"types": ["nominal"], "value": "status"},
            "eventIndicator": "Event",
            "strata": {"types": ["nominal"], "value": ["group"]},
            "plot": True,
            "plotType": "cumulativeHazard",
            "plotCi": True,
            "plotLegend": "bottom",
        },
    )
    assert_valid_document(res.document)
    spec = _find_all_plots(res.document.nodes)[0].spec
    line_layer = [l for l in spec["layer"] if (l.get("mark") or {}).get("type") == "line"][0]
    y_dom = line_layer["encoding"]["y"]["scale"]["domain"]
    ds_name = line_layer["data"]["name"]
    rows = spec["datasets"][ds_name]

    # Stratum A reaches S(64.0) = 0; must NOT truncate at 59.5
    rows_a = [r for r in rows if r["strata"] == "group=A"]
    times_a = [r["time"] for r in rows_a]
    assert 59.5 in times_a
    assert 64.0 in times_a
    pt_59 = [r for r in rows_a if r["time"] == 59.5][0]
    pt_64 = [r for r in rows_a if r["time"] == 64.0][0]
    # S(59.5) = 1/5 = 0.2 -> -log(0.2) = log(5)
    assert pt_59["y"] == pytest.approx(-np.log(0.2), rel=1e-9)
    # S(64.0) = 0 -> clamped cleanly to top of finite y_dom
    assert np.isfinite(pt_64["y"])
    assert pt_64["y"] == pytest.approx(y_dom[1])
    assert all(np.isfinite(r["y"]) for r in rows)
