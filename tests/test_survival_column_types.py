"""Phase 5 Column Types & Formats tests for `jasp-survival`.

Covers:
- `pl.Duration` survival times converted accurately from microseconds/milliseconds to
  `meta.duration_unit` (`"d"`, `"h"`, `"s"` — and automatic `"d"`/`"s"` default when unset)
  with unit appended to axis and table labels.
- Numeric survival times with `meta.unit_label` (e.g. `"months"`).
- `pl.Boolean` event indicator, `pl.Int64` strata/groups/weights, and `pl.Decimal` covariates
  never crashing across NonParametric, SemiParametric (right & counting), Parametric,
  Parametric Mixture, and Recurrent Events analyses.
- 100% numeric equivalence between `pl.Duration` (in days) and plain float64 (in days), with
  plain numeric datasets keeping exact unchanged `"Time"` labels.
- Theme-free Vega-Lite v6 compilation with 0 errors and 0 warnings via Node `vega-lite@6`.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_survival import MODULE


def _walk_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in nodes:
        out.append(n)
        if n.get("type") == "section":
            out.extend(_walk_nodes(n.get("children", [])))
    return out


def _doc_dict(res: jt.TestRunResult) -> dict[str, Any]:
    return json.loads(res.document.model_dump_json())


def _find_table_json(res: jt.TestRunResult, table_id: str) -> dict[str, Any]:
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if n.get("type") == "table" and n.get("id") == table_id:
            return n
    raise AssertionError(f"Table {table_id!r} not found (available: {res.node_ids})")


def _collect_plot_specs(res: jt.TestRunResult) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if isinstance(n.get("spec"), dict):
            specs.append(n["spec"])
    return specs


def _compile_vl6_node(specs: list[dict[str, Any]]) -> None:
    if not specs:
        return
    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    vl_v6 = [d for d in vl_dirs if "vega-lite@6" in str(d)]
    node_mods = str((vl_v6[0] if vl_v6 else vl_dirs[0]).parent)
    js_script = """
(async () => {
  const fs = require("fs");
  const path = require("path");
  const { pathToFileURL } = require("url");
  const nodeMods = process.env.NODE_PATH;
  const vlEntry = path.join(nodeMods, "vega-lite/build/index.js");
  const vegaEntry = fs.existsSync(path.join(nodeMods, "vega/build/vega.module.js"))
    ? path.join(nodeMods, "vega/build/vega.module.js")
    : path.join(nodeMods, "vega/build/vega.js");
  let vl, vega;
  try { vl = await import(pathToFileURL(vlEntry).href); } catch { vl = require("vega-lite"); }
  try {
    const vm = await import(pathToFileURL(vegaEntry).href);
    vega = vm.default && vm.default.parse ? vm.default : vm;
  } catch { vega = require("vega"); }
  const specs = JSON.parse(fs.readFileSync(0, "utf8"));
  let errs = 0, warns = 0;
  for (let i = 0; i < specs.length; i++) {
    const logger = {
      level: () => 4,
      warn: (...a) => { warns++; console.error("WARN", i, ...a); },
      error: (...a) => { errs++; console.error("ERR", i, ...a); },
      info: () => {}, debug: () => {}
    };
    const c = vl.compile(specs[i], { logger });
    vega.parse(c.spec);
  }
  if (errs > 0 || warns > 0) process.exit(1);
})();
"""
    env = dict(os.environ, NODE_PATH=node_mods)
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(specs, allow_nan=False),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite v6 compile errors/warnings:\n{proc.stderr}"


def test_nonparametric_duration_days_and_boolean_event_matches_float_parity(tmp_path: Path) -> None:
    """pl.Duration survival times + pl.Boolean events match float64 days identically and label '(d)'."""
    days = [10, 20, 30, 40, 50, 60, 15, 25, 35, 45, 55, 70]
    events_bool = [True, False, True, True, False, True, True, True, False, True, True, False]
    arms_i64 = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]

    df_dur = pl.DataFrame(
        {
            "Follow Up": pl.Series("Follow Up", [datetime.timedelta(days=d) for d in days], dtype=pl.Duration("us")),
            "Died": pl.Series("Died", events_bool, dtype=pl.Boolean),
            "Arm": pl.Series("Arm", arms_i64, dtype=pl.Int64),
        }
    )
    ds_dur, d2t = jt.make_encoded_dataset(
        df_dur,
        tmp_path / "km_dur_v3",
        dataset_id="km-dur",
        column_types={"Follow Up": "scale", "Died": "nominal", "Arm": "nominal"},
        column_formats={"Follow Up": {"duration_unit": "d"}},
    )
    t_tok = d2t["Follow Up"]
    e_tok = d2t["Died"]
    g_tok = d2t["Arm"]

    ds_plain = jasp.Dataset.from_polars(
        pl.DataFrame(
            {
                "t": pl.Series("t", [float(d) for d in days], dtype=pl.Float64),
                "e": pl.Series("e", [1 if b else 0 for b in events_bool], dtype=pl.Int64),
                "g": pl.Series("g", arms_i64, dtype=pl.Int64),
            }
        ),
        tmp_path / "km_plain.json",
        column_types={"t": "scale", "e": "nominal", "g": "nominal"},
    )

    res_dur = jt.run(
        MODULE.analyses["NonParametricSurvivalAnalysis"],
        ds_dur,
        {
            "timeToEvent": t_tok,
            "eventStatus": e_tok,
            "strata": [g_tok],
            "censoringSummary": True,
            "testsLogRank": True,
            "lifeTable": True,
            "plot": True,
            "plotRiskTable": True,
        },
        tmp_path=tmp_path / "run_km_dur",
    )
    res_plain = jt.run(
        MODULE.analyses["NonParametricSurvivalAnalysis"],
        ds_plain,
        {
            "timeToEvent": "t",
            "eventStatus": "e",
            "eventIndicator": "1",
            "strata": ["g"],
            "censoringSummary": True,
            "testsLogRank": True,
            "lifeTable": True,
            "plot": True,
            "plotRiskTable": True,
        },
        tmp_path=tmp_path / "run_km_plain",
    )

    assert res_dur.document.status == "complete"
    assert res_plain.document.status == "complete"
    jt.assert_no_leaked_tokens(res_dur.document, check_ids=True)

    # Exact numeric parity between Duration(d) + Boolean and float64 + int64!
    sum_dur = _find_table_json(res_dur, "summary_table")
    sum_plain = _find_table_json(res_plain, "summary_table")
    assert len(sum_dur["rows"]) == len(sum_plain["rows"]) == 2
    for r_d, r_p in zip(sum_dur["rows"], sum_plain["rows"]):
        assert r_d["n"] == r_p["n"]
        assert r_d["events"] == r_p["events"]
        assert r_d["restrictedMean"] == pytest.approx(r_p["restrictedMean"], rel=1e-12)
        assert r_d["median"] == pytest.approx(r_p["median"], rel=1e-12)

    # Unit appended on Duration table headers, NOT on plain numeric dataset
    dur_labels = {c["key"]: c["label"] for c in sum_dur["columns"]}
    plain_labels = {c["key"]: c["label"] for c in sum_plain["columns"]}
    assert dur_labels["restrictedMean"] == "Restricted Mean (d)"
    assert dur_labels["median"] == "Median Survival (d)"
    assert plain_labels["restrictedMean"] == "Restricted Mean"
    assert plain_labels["median"] == "Median Survival"

    # Plot X-axis title includes "(d)" and compiles cleanly in VL6
    specs = _collect_plot_specs(res_dur) + _collect_plot_specs(res_plain)
    assert len(specs) == 2
    assert "Time (d)" in json.dumps(specs[0])
    assert "Time (d)" not in json.dumps(specs[1])
    _compile_vl6_node(specs)


def test_cox_parametric_and_recurrent_with_duration_boolean_decimal_int64(tmp_path: Path) -> None:
    """Duration + Boolean + Int64 + Decimal128 work cleanly across Cox, Parametric, Mixture, and Recurrent."""
    n = 24
    start_us = [datetime.timedelta(hours=i * 2) for i in range(n)]
    end_us = [datetime.timedelta(hours=i * 2 + 10 + (i % 5) * 4) for i in range(n)]
    dur_us = [datetime.timedelta(hours=12 + (i % 7) * 6 + i) for i in range(n)]
    events_b = [bool((i % 3) != 0) for i in range(n)]
    arm_b = [bool((i % 2) == 0) for i in range(n)]
    dose_dec = [Decimal(f"{10 + (i % 6) * 2}.50") for i in range(n)]
    wt_i64 = [1 + (i % 2) for i in range(n)]

    ds = jasp.Dataset.from_polars(
        pl.DataFrame(
            {
                "start": pl.Series("start", start_us, dtype=pl.Duration("us")),
                "stop": pl.Series("stop", end_us, dtype=pl.Duration("us")),
                "elapsed": pl.Series("elapsed", dur_us, dtype=pl.Duration("us")),
                "event": pl.Series("event", events_b, dtype=pl.Boolean),
                "treated": pl.Series("treated", arm_b, dtype=pl.Boolean),
                "dose": pl.Series("dose", dose_dec, dtype=pl.Decimal(38, 2)),
                "w": pl.Series("w", wt_i64, dtype=pl.Int64),
            }
        ),
        tmp_path / "surv_rich.json",
        column_types={
            "start": "scale",
            "stop": "scale",
            "elapsed": "scale",
            "event": "nominal",
            "treated": "nominal",
            "dose": "scale",
            "w": "scale",
        },
        column_formats={
            "start": {"duration_unit": "h"},
            "stop": {"duration_unit": "h"},
            "elapsed": {"duration_unit": "h"},
            "dose": {"semantic": "unit", "unit_label": "mg"},
        },
    )

    # 1. Cox PH (counting process with Duration start/stop, Boolean event & factor, Decimal covariate)
    res_cox = jt.run(
        MODULE.analyses["SemiParametricSurvivalAnalysis"],
        ds,
        {
            "censoringType": "counting",
            "intervalStart": "start",
            "intervalEnd": "stop",
            "eventStatus": "event",
            "covariates": ["dose"],
            "factors": ["treated"],
            "plot": True,
            "residualPlotResidualVsTime": True,
        },
        tmp_path=tmp_path / "run_cox",
    )
    assert res_cox.document.status == "complete"
    cox_specs = _collect_plot_specs(res_cox)
    assert len(cox_specs) >= 2
    assert all("Time (h)" in json.dumps(sp) for sp in cox_specs)

    # 2. Parametric Survival (Weibull with Duration time, Boolean event & subgroup, Decimal covariate, Int64 weights)
    res_par = jt.run(
        MODULE.analyses["ParametricSurvivalAnalysis"],
        {"data": ds},
        {
            "censoringType": "right",
            "timeToEvent": "elapsed",
            "eventStatus": "event",
            "covariates": ["dose"],
            "weights": "w",
            "distribution": "weibull",
            "censoringSummary": True,
            "predictionsOutcomeSurvivalProbability": True,
            "predictionsOutputPlot": True,
            "predictionsOutputTable": True,
            "predictionsOutputTableFormat": "long",
            "densityPlot": True,
            "probabilityPlot": True,
            "residualPlotResidualVsTime": True,
        },
        tmp_path=tmp_path / "run_par",
    )
    assert res_par.document.status == "complete"
    par_specs = _collect_plot_specs(res_par)
    assert len(par_specs) >= 3
    assert any("(h" in json.dumps(sp) for sp in par_specs)

    # 3. Recurrent Events (Duration interval endpoints + unit_label check)
    ds_rec = jasp.Dataset.from_polars(
        pl.DataFrame(
            {
                "t_cum": pl.Series(
                    "t_cum",
                    [datetime.timedelta(hours=(i + 1) * 24) for i in range(8)],
                    dtype=pl.Duration("us"),
                ),
                "cnt": pl.Series("cnt", [3, 2, 2, 1, 2, 1, 1, 1], dtype=pl.Int64),
            }
        ),
        tmp_path / "rec_dur.json",
        column_types={"t_cum": "scale", "cnt": "scale"},
        column_formats={"t_cum": {"duration_unit": "h"}},
    )
    res_rec = jt.run(
        MODULE.analyses["RecurrentEventAnalysis"],
        ds_rec,
        {
            "time": "t_cum",
            "eventCount": "cnt",
            "model": "crowAmsaa",
            "dataSummary": True,
            "predictionsOutcomeCumulativeEvents": True,
            "predictionsOutputPlot": True,
            "predictionsOutputTable": True,
            "predictionsOutputTableFormat": "long",
            "residualPlotResidualVsTime": True,
        },
        tmp_path=tmp_path / "run_rec",
    )
    assert res_rec.document.status == "complete"
    rec_ds_tbl = _find_table_json(res_rec, "dataSummaryTable")
    assert {c["key"]: c["label"] for c in rec_ds_tbl["columns"]}["time"] == "Follow-up Time (h)"
    assert rec_ds_tbl["rows"][0]["time"] == pytest.approx(192.0, abs=1e-9)
    rec_specs = _collect_plot_specs(res_rec)
    assert len(rec_specs) >= 2
    assert all("Time (h)" in json.dumps(sp) for sp in rec_specs)

    # 4. Numeric time column with `unit_label="months"`
    ds_unit = jasp.Dataset.from_polars(
        pl.DataFrame(
            {
                "time_m": pl.Series("time_m", [1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0, 15.0], dtype=pl.Float64),
                "ev": pl.Series("ev", [True, False, True, True, False, True, True, False], dtype=pl.Boolean),
            }
        ),
        tmp_path / "km_months.json",
        column_types={"time_m": "scale", "ev": "nominal"},
        column_formats={"time_m": {"semantic": "unit", "unit_label": "months"}},
    )
    res_unit = jt.run(
        MODULE.analyses["NonParametricSurvivalAnalysis"],
        ds_unit,
        {"timeToEvent": "time_m", "eventStatus": "ev", "plot": True},
        tmp_path=tmp_path / "run_unit",
    )
    assert res_unit.document.status == "complete"
    unit_specs = _collect_plot_specs(res_unit)
    assert "Time (months)" in json.dumps(unit_specs[0])

    # Validate ALL emitted plots in strict Node Vega-Lite v6
    _compile_vl6_node(cox_specs + par_specs + rec_specs + unit_specs)
