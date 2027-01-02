"""Parametric Mixture Survival Analysis for NEO JASP (`jaspSurvivalNeo`).

Ports Classic JASP `ParametricMixtureSurvivalAnalysis` (multi-start EM + direct L-BFGS-B/BFGS
MLE, minimum log-time SD spread constraints, all 10 `flexsurv` parametric families, right/left/
interval/counting censoring, frequency weights, subgroups, covariates/factors, model comparison,
classification & diagnostics, multi-dataset prediction slot, theme-free Vega-Lite v6 plots, and
NEO `output_column` exports) with zero host disk I/O.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg
import jasp_stats as js

from ._common import (
    DIST_SPECS,
    FLEXSURV_DISPLAY_NAMES,
    FLEXSURV_SHORT_CODES,
    QML_TO_FLEXSURV,
    DistSpec,
    censored_loglik_per_obs,
    censoring_summary_rows,
    col_to_float_array,
    col_to_str_list,
    decode_col,
    emit_aligned_output_columns,
    flexsurv_eval,
    flexsurv_mean,
    flexsurv_ppf,
    flexsurv_rmst,
    format_time_label,
    is_whole_number,
    kaplan_meier_fit,
    param_to_unconstrained,
    recode_event_indicator,
    resolve_primary_dataset,
    resolve_time_unit_for_columns,
    safe_float,
    nice_log_domain_and_ticks,
    plot_estimate_range,
    slug,
    unconstrained_to_param,
)


# ---------------------------------------------------------------------------
# Constants & Family Ordering
# ---------------------------------------------------------------------------

_FAMILY_ORDER: tuple[str, ...] = (
    "exp",
    "gamma",
    "genf",
    "gengamma",
    "gompertz",
    "llogis",
    "lnorm",
    "weibull",
    "gengamma.orig",
    "genf.orig",
)

_CONSTRAINT_FAMILIES: frozenset[str] = frozenset({"lnorm", "weibull", "llogis", "gamma"})

_QML_DIST_CHECKBOX_MAP: dict[str, str] = {
    "exp": "selectedParametricDistributionsExponential",
    "gamma": "selectedParametricDistributionsGamma",
    "genf": "selectedParametricDistributionsGeneralizedF",
    "gengamma": "selectedParametricDistributionsGeneralizedGamma",
    "gompertz": "selectedParametricDistributionsGompertz",
    "llogis": "selectedParametricDistributionsLogLogistic",
    "lnorm": "selectedParametricDistributionsLogNormal",
    "weibull": "selectedParametricDistributionsWeibull",
    "gengamma.orig": "selectedParametricDistributionsGeneralizedGammaOriginal",
    "genf.orig": "selectedParametricDistributionsGeneralizedFOriginal",
}

_LEGEND_ORIENT_MAP: dict[str, str | None] = {
    "right": "right",
    "left": "left",
    "top": "top",
    "bottom": "bottom",
    "none": None,
}


# ---------------------------------------------------------------------------
# Pydantic Options Model (100% coverage of QML + included qml_components)
# ---------------------------------------------------------------------------


class ParametricMixtureOptions(jasp.OptionsModel):
    """Typed options for `ParametricMixtureSurvivalAnalysis` (zero `jasp-check` warnings)."""

    # Variables & censoring
    censoringType: jasp.QmlStr = "right"
    censoringSummary: jasp.QmlBool = False
    timeToEvent: jasp.QmlVar = ""
    eventStatus: jasp.QmlVar = ""
    eventIndicator: jasp.QmlStr = ""
    intervalStart: jasp.QmlVar = ""
    intervalEnd: jasp.QmlVar = ""
    covariates: jasp.QmlVars = Field(default_factory=list)
    factors: jasp.QmlVars = Field(default_factory=list)
    weights: jasp.QmlVar = ""
    subgroup: jasp.QmlVars = Field(default_factory=list)

    # Distribution & mixture component selection
    distribution: jasp.QmlStr = "weibull"
    mixtureComponents: jasp.QmlStr = "2"
    mixtureMaximumComponents: jasp.QmlInt = 4
    restrictParameters: jasp.QmlBool = False
    restrictParametersValues: list[Any] = Field(default_factory=list)

    # Selected distributions checklist (Advanced)
    selectedParametricDistributionsExponential: jasp.QmlBool = True
    selectedParametricDistributionsGamma: jasp.QmlBool = True
    selectedParametricDistributionsGeneralizedF: jasp.QmlBool = True
    selectedParametricDistributionsGeneralizedFOriginal: jasp.QmlBool = False
    selectedParametricDistributionsGeneralizedGamma: jasp.QmlBool = True
    selectedParametricDistributionsGeneralizedGammaOriginal: jasp.QmlBool = False
    selectedParametricDistributionsGompertz: jasp.QmlBool = True
    selectedParametricDistributionsLogLogistic: jasp.QmlBool = True
    selectedParametricDistributionsLogNormal: jasp.QmlBool = True
    selectedParametricDistributionsWeibull: jasp.QmlBool = True

    # Model terms & ancillary equations
    interpretModel: jasp.QmlStr = "all"
    modelTerms: list[Any] = Field(
        default_factory=lambda: [{"components": [], "name": "model1", "title": "Model 1"}]
    )
    modelAdvancedSpecification: jasp.QmlBool = False
    modelAdvancedSpecificationTerms: list[Any] = Field(default_factory=list)
    modelAncillaryParameterRegression: jasp.QmlBool = False
    modelAncillaryParameter1ModelTerms: list[Any] = Field(default_factory=list)
    modelAncillaryParameter1AdvancedSpecification: jasp.QmlBool = False
    modelAncillaryParameter1AdvancedSpecificationTerms: list[Any] = Field(default_factory=list)
    modelAncillaryParameter2ModelTerms: list[Any] = Field(default_factory=list)
    modelAncillaryParameter2AdvancedSpecification: jasp.QmlBool = False
    modelAncillaryParameter2AdvancedSpecificationTerms: list[Any] = Field(default_factory=list)
    modelAncillaryParameter3ModelTerms: list[Any] = Field(default_factory=list)
    modelAncillaryParameter3AdvancedSpecification: jasp.QmlBool = False
    modelAncillaryParameter3AdvancedSpecificationTerms: list[Any] = Field(default_factory=list)

    # Statistics tables
    modelSummary: jasp.QmlBool = True
    modelSummaryRankModels: jasp.QmlBool = False
    modelSummaryRankModelsBy: jasp.QmlStr = "aic"
    modelSummaryAicWeights: jasp.QmlBool = False
    modelSummaryBicWeights: jasp.QmlBool = False
    coefficients: jasp.QmlBool = True
    coefficientsConfidenceIntervals: jasp.QmlBool = True
    coefficientsConfidenceIntervalsLevel: jasp.QmlCI = 0.95
    coefficientsCovarianceMatrix: jasp.QmlBool = False
    fittedModelEquation: jasp.QmlBool = False
    fittedModelEquationDecimals: jasp.QmlInt = 3
    sequentialModelComparison: jasp.QmlBool = False

    # Mixture-specific statistics & diagnostics
    mixtureMeanAndMedian: jasp.QmlBool = False
    mixtureClassification: jasp.QmlBool = False
    mixtureEstimationDiagnostics: jasp.QmlBool = False

    # Mixture Component Plot
    mixtureComponentPlot: jasp.QmlBool = False
    mixtureComponentPlotType: jasp.QmlStr = "density"
    mixtureComponentPlotXAxisTransformation: jasp.QmlStr = "log"
    mixtureComponentPlotYAxisTransformation: jasp.QmlStr = "none"
    mixtureComponentPlotMergePlotsAcrossDistributions: jasp.QmlBool = False
    mixtureComponentPlotLegend: jasp.QmlStr = "right"
    mixtureComponentPlotStratifyBy: jasp.QmlBool = True
    mixtureComponentPlotStratifyByVariables: jasp.QmlVars = Field(default_factory=list)
    mixtureComponentPlotStratifyByQuantiles: jasp.QmlInt = 3
    mixtureComponentPlotStratifyByGroupUniqueLevels: jasp.QmlBool = True
    mixtureComponentPlotStratifyByGroupUniqueLevelsLimit: jasp.QmlInt = 5

    # Mixture constraints, starting values & EM
    mixtureConstrainMinimumSpread: jasp.QmlBool = False
    mixtureConstrainMinimumSpreadType: jasp.QmlStr = "relative"
    mixtureMinimumLogTimeSdRelative: jasp.QmlProportion = 0.01
    mixtureMinimumLogTimeSd: jasp.QmlFloat = 0.1
    mixtureStartingValuesKMeans: jasp.QmlBool = True
    mixtureStartingValuesQuantiles: jasp.QmlBool = True
    mixtureStartTails: jasp.QmlBool = True
    mixtureStartingValuesSplitOfThePreviousSolution: jasp.QmlBool = True
    mixtureStartingValuesRandom: jasp.QmlBool = True
    mixtureStartingValuesRandomCount: jasp.QmlInt = 10
    mixtureStartMembershipProbabilities: Any = "0.95, 0.99"
    mixtureEmIterations: jasp.QmlInt = 10

    # Predictions
    predictionsPredictFor: jasp.QmlStr = "variables"
    predictionsOutcomeSurvivalTime: jasp.QmlBool = False
    predictionsOutcomeTimeRatio: jasp.QmlBool = False
    predictionsOutcomeRelativeSurvivalTime: jasp.QmlBool = False
    predictionsOutcomeSurvivalProbability: jasp.QmlBool = False
    predictionsOutcomeFailureProbability: jasp.QmlBool = False
    predictionsOutcomeHazard: jasp.QmlBool = False
    predictionsOutcomeCumulativeHazard: jasp.QmlBool = False
    predictionsOutcomeRestrictedMeanSurvivalTime: jasp.QmlBool = False
    predictionsLifetimeMean: jasp.QmlBool = False
    predictionsLifetimeMedian: jasp.QmlBool = False
    predictionsLifetimePercentiles: jasp.QmlBool = True
    predictionsLifetimePercentilesGrid: jasp.QmlStr = "quantiles"
    predictionsLifetimePercentilesIntervals: jasp.QmlInt = 10
    predictionsLifetimePercentilesFrom: Any = ""
    predictionsLifetimePercentilesTo: Any = ""
    predictionsLifetimePercentilesStep: Any = ""
    predictionsLifetimePercentilesValues: Any = "25, 50, 75"
    predictionsLifetimeTimeId: jasp.QmlStr = "Lifetime / Time"
    predictionsTimeGrid: jasp.QmlStr = "quantiles"
    predictionsTimeIntervals: jasp.QmlInt = 10
    predictionsTimeFrom: Any = ""
    predictionsTimeTo: Any = ""
    predictionsTimeStep: Any = ""
    predictionsTimeValues: Any = "0"
    predictionsTimePercentages: Any = "25, 50, 75"
    predictionsOutputPlot: jasp.QmlBool = True
    predictionsOutputPlotType: jasp.QmlStr = "standard"
    predictionsOutputTable: jasp.QmlBool = False
    predictionsOutputTableFormat: jasp.QmlStr = "wide"
    predictionsOutputExportPredictionsToDataset: jasp.QmlBool = False
    predictionsOutputExportPredictionsToDatasetColumnPrefix: jasp.QmlStr = "Predicted"
    predictionsRoundTimeTableValues: jasp.QmlBool = True
    predictionsMergeSeriesAcrossComponents: jasp.QmlBool = False
    predictionsMergeSeriesAcrossDistributions: jasp.QmlBool = False
    predictionsMergeSeriesAcrossSubgroups: jasp.QmlBool = False
    predictionsMergeTablesAcrossMeasures: jasp.QmlBool = False
    predictionsDisplayConfidenceIntervals: jasp.QmlBool = True
    predictionsDisplayConfidenceIntervalsLevel: jasp.QmlCI = 0.95
    predictionsDisplayPredictionInterval: jasp.QmlBool = False
    predictionsDisplayPredictionIntervalLevel: jasp.QmlCI = 0.95
    predictionsDisplayKaplanMeier: jasp.QmlBool = False
    predictionsDisplayCensoringEvents: jasp.QmlBool = False
    predictionsDisplayObservedData: jasp.QmlBool = False
    predictionsDisplayCombinePredictorPlots: jasp.QmlBool = False
    predictionsDisplayConnectXAxisLevels: jasp.QmlBool = True
    predictionsManualInput: list[Any] = Field(default_factory=list)
    predictionsCsvFile: jasp.QmlStr = ""
    predictionsPredictorValuesInTable: jasp.QmlInt = 10
    predictionsProbabilityYAxisScale: jasp.QmlStr = "none"
    predictionsSurvivalTimeYAxisScale: jasp.QmlStr = "none"
    predictionsXAxisTransformation: jasp.QmlStr = "none"
    predictionsXAxisVariables: jasp.QmlVars = Field(default_factory=list)
    predictionsSeparateLines: jasp.QmlVars = Field(default_factory=list)
    predictionsSeparatePlots: jasp.QmlVars = Field(default_factory=list)
    predictionsRolesAutomatic: jasp.QmlBool = True
    predictionsAssignedCovariateValues: jasp.QmlStr = "quantiles"
    predictionsAssignedCovariateValuesCustomValues: list[Any] = Field(default_factory=list)
    predictionsAssignedCovariateValuesGroupUniqueLevels: jasp.QmlBool = True
    predictionsAssignedCovariateValuesGroupUniqueLevelsLimit: jasp.QmlInt = 5
    predictionsAssignedCovariateValuesQuantiles: jasp.QmlInt = 3
    predictionsUnassignedReferenceValues: jasp.QmlStr = "average"
    predictionsUnassignedReferenceValuesCustomValues: list[Any] = Field(default_factory=list)
    predictionsCovariateXAxisSettings: list[Any] = Field(default_factory=list)
    predictionsCovariateXAxisSettingsXAxisFrom: Any = ""
    predictionsCovariateXAxisSettingsXAxisTo: Any = ""
    predictionsCovariateXAxisSettingsXAxisTransformation: jasp.QmlStr = "none"
    predictionsCovariateXAxisSettingsYAxisFrom: Any = ""
    predictionsCovariateXAxisSettingsYAxisTo: Any = ""
    predictionsCovariateXAxisSettingsYAxisTransformation: jasp.QmlStr = "none"
    predictionsContourXAxis: jasp.QmlVar = ""
    predictionsContourYAxis: jasp.QmlVar = ""
    predictionsContourSeparateLines: jasp.QmlVars = Field(default_factory=list)
    predictionsContourSeparatePlots: jasp.QmlVars = Field(default_factory=list)
    predictionsContoursCommonAcrossFigures: jasp.QmlBool = False
    predictionsContoursLevels: jasp.QmlStr = "number"
    predictionsContoursLevelsNumber: jasp.QmlInt = 5
    predictionsContoursLevelsCumulativeHazard: jasp.QmlStr = ""
    predictionsContoursLevelsFailureProbability: jasp.QmlStr = ""
    predictionsContoursLevelsHazard: jasp.QmlStr = ""
    predictionsContoursLevelsRelativeSurvivalTime: jasp.QmlStr = ""
    predictionsContoursLevelsRestrictedMeanSurvivalTime: jasp.QmlStr = ""
    predictionsContoursLevelsSurvivalProbability: jasp.QmlStr = ""
    predictionsContoursLevelsSurvivalTime: jasp.QmlStr = ""
    predictionsHeatmapScaleCumulativeHazardFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleCumulativeHazardTo: jasp.QmlStr = ""
    predictionsHeatmapScaleCumulativeHazardTransformation: jasp.QmlStr = "none"
    predictionsHeatmapScaleFailureProbabilityFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleFailureProbabilityTo: jasp.QmlStr = ""
    predictionsHeatmapScaleFailureProbabilityTransformation: jasp.QmlStr = "none"
    predictionsHeatmapScaleHazardFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleHazardTo: jasp.QmlStr = ""
    predictionsHeatmapScaleHazardTransformation: jasp.QmlStr = "none"
    predictionsHeatmapScaleRelativeSurvivalTimeFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleRelativeSurvivalTimeTo: jasp.QmlStr = ""
    predictionsHeatmapScaleRelativeSurvivalTimeTransformation: jasp.QmlStr = "none"
    predictionsHeatmapScaleRestrictedMeanSurvivalTimeFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleRestrictedMeanSurvivalTimeTo: jasp.QmlStr = ""
    predictionsHeatmapScaleRestrictedMeanSurvivalTimeTransformation: jasp.QmlStr = "none"
    predictionsHeatmapScaleSurvivalProbabilityFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleSurvivalProbabilityTo: jasp.QmlStr = ""
    predictionsHeatmapScaleSurvivalProbabilityTransformation: jasp.QmlStr = "none"
    predictionsHeatmapScaleSurvivalTimeFrom: jasp.QmlStr = ""
    predictionsHeatmapScaleSurvivalTimeTo: jasp.QmlStr = ""
    predictionsHeatmapScaleSurvivalTimeTransformation: jasp.QmlStr = "none"

    # Residual plots
    residualPlotResidualVsTime: jasp.QmlBool = False
    residualPlotResidualVsPredictors: jasp.QmlBool = False
    residualPlotResidualVsPredicted: jasp.QmlBool = False
    residualPlotResidualHistogram: jasp.QmlBool = False
    residualPlotResidualType: jasp.QmlStr = "response"

    # Density plot
    densityPlot: jasp.QmlBool = False
    densityPlotObservedData: jasp.QmlBool = True
    densityPlotObservedDataBinWidthType: jasp.QmlStr = "fd"
    densityPlotObservedDataNumberOfBins: jasp.QmlInt = 30
    densityPlotMergePlotsAcrossDistributions: jasp.QmlBool = False
    densityPlotConfidenceIntervals: jasp.QmlBool = False
    densityPlotConfidenceIntervalsLevel: jasp.QmlCI = 0.95
    densityPlotXAxisTransformation: jasp.QmlStr = "log"
    densityPlotStratifyBy: jasp.QmlBool = True
    densityPlotStratifyByVariables: jasp.QmlVars = Field(default_factory=list)
    densityPlotStratifyByQuantiles: jasp.QmlInt = 3
    densityPlotStratifyByGroupUniqueLevels: jasp.QmlBool = True
    densityPlotStratifyByGroupUniqueLevelsLimit: jasp.QmlInt = 5

    # Probability plot
    probabilityPlot: jasp.QmlBool = False
    probabilityPlotCanvas: jasp.QmlStr = "weibull"
    probabilityPlotEmpiricalPoints: jasp.QmlBool = True
    probabilityPlotEmpiricalPointsCoordinates: jasp.QmlBool = False
    probabilityPlotFittedCurve: jasp.QmlBool = True
    probabilityPlotCensoringEvents: jasp.QmlBool = False
    probabilityPlotMergePlotsAcrossDistributions: jasp.QmlBool = False
    probabilityPlotMergePlotsAcrossSubgroups: jasp.QmlBool = False
    probabilityPlotMergePlotsAcrossStrata: jasp.QmlBool = True
    probabilityPlotMergePlotsAcrossComponents: jasp.QmlBool = False
    probabilityPlotConfidenceIntervals: jasp.QmlBool = True
    probabilityPlotConfidenceIntervalsLevel: jasp.QmlCI = 0.90
    probabilityPlotGrid: jasp.QmlBool = True
    probabilityPlotPlottingPosition: jasp.QmlStr = "median"
    probabilityPlotRankAdjustment: jasp.QmlStr = "johnson"
    probabilityPlotTies: jasp.QmlStr = "none"
    probabilityPlotLegend: jasp.QmlStr = "right"
    probabilityPlotColorPalette: jasp.QmlStr = "colorblind"
    probabilityPlotTheme: jasp.QmlStr = "jasp"
    probabilityPlotStratifyBy: jasp.QmlBool = True
    probabilityPlotStratifyByVariables: jasp.QmlVars = Field(default_factory=list)
    probabilityPlotStratifyByQuantiles: jasp.QmlInt = 3
    probabilityPlotStratifyByGroupUniqueLevels: jasp.QmlBool = True
    probabilityPlotStratifyByGroupUniqueLevelsLimit: jasp.QmlInt = 5

    # Exports (`SurvivalExport.qml`)
    exportColumnPrefix: jasp.QmlStr = ""
    exportResidualsResponse: jasp.QmlBool = False
    exportResidualsCoxSnell: jasp.QmlBool = False
    exportResidualsMartingale: jasp.QmlBool = False
    exportResidualsDeviance: jasp.QmlBool = False
    exportFittedValuesMeanSurvivalTime: jasp.QmlBool = False
    exportFittedValuesMedianSurvivalTime: jasp.QmlBool = False
    exportFittedValuesRelativeRisk: jasp.QmlBool = False
    exportFittedValuesLinearPredictor: jasp.QmlBool = False
    exportMixtureClassificationComponentProbabilities: jasp.QmlBool = False
    exportMixtureClassificationComponentIndex: jasp.QmlBool = False

    # Output formatting, CI bounds, simulation, plot styling, seed
    outputFormattingIncludeFullDatasetInSubgroupAnalysis: jasp.QmlBool = False
    outputFormattingCompareModelsAcrossDistributions: jasp.QmlBool = True
    outputFormattingCompareModelsAcrossComponents: jasp.QmlBool = True
    outputFormattingAlwaysDisplayModelInformation: jasp.QmlBool = False
    confidenceIntervalBounds: jasp.QmlStr = "twoSided"
    confidenceIntervalSimulationDraws: jasp.QmlInt = 10000
    setSeed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1
    colorPalette: jasp.QmlStr = "colorblind"
    plotLegend: jasp.QmlStr = "right"
    plotTheme: jasp.QmlStr = "jasp"
    plotWidth: jasp.QmlInt = 480
    plotHeight: jasp.QmlInt = 320


# ---------------------------------------------------------------------------
# Numeric List & Expression Parsing
# ---------------------------------------------------------------------------


def _parse_numeric_list(raw: Any) -> list[float]:
    """Parse comma/semicolon/whitespace separated floats (or scalar/list) without disk I/O."""
    val = jasp.qml.unwrap_qml(raw)
    if val is None:
        return []
    if isinstance(val, (int, float)):
        fv = float(val)
        return [fv] if math.isfinite(fv) else [float("nan")]
    if isinstance(val, (list, tuple)):
        out: list[float] = []
        for item in val:
            out.extend(_parse_numeric_list(item))
        return out
    text = str(val).strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"[,;\r\n\t]+", text) if p.strip()]
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value '{p}'.") from exc
    return out


def _parse_membership_probs(raw: Any) -> tuple[float, ...]:
    """Validate `mixtureStartMembershipProbabilities` (exact parity with Classic R)."""
    try:
        probs = _parse_numeric_list(raw)
    except ValueError as exc:
        raise ValueError(
            "Membership probabilities were specified in an incorrect format. Try '0.95, 0.99'."
        ) from exc
    if not probs or any((not math.isfinite(p)) for p in probs):
        raise ValueError(
            "Membership probabilities were specified in an incorrect format. Try '0.95, 0.99'."
        )
    if any(p <= 0.5 or p >= 1.0 for p in probs):
        raise ValueError("Membership probabilities must be greater than 0.5 and less than 1.")
    if len(set(probs)) != len(probs):
        raise ValueError("Membership probabilities must be distinct.")
    return tuple(probs)


def _selected_distributions(opts: ParametricMixtureOptions) -> list[str]:
    """Resolve `opts.distribution` + checklist into ordered flexsurv family names."""
    d = opts.distribution.strip()
    if d in ("all", "bestAic", "bestBic"):
        chosen = [
            fam
            for fam in _FAMILY_ORDER
            if bool(getattr(opts, _QML_DIST_CHECKBOX_MAP[fam], False))
        ]
        if opts.mixtureConstrainMinimumSpread:
            chosen = [fam for fam in chosen if fam in _CONSTRAINT_FAMILIES]
        return chosen or ["weibull"]
    fam = QML_TO_FLEXSURV.get(d, d)
    if fam not in DIST_SPECS:
        raise ValueError(f"Unsupported distribution: '{d}'.")
    return [fam]


def _selected_component_counts(opts: ParametricMixtureOptions) -> list[int]:
    mc = str(opts.mixtureComponents).strip()
    if mc in ("all", "bestAic", "bestBic"):
        k_max = max(1, min(int(opts.mixtureMaximumComponents), 8))
        return list(range(1, k_max + 1))
    k = max(1, jasp.qml.coerce_int(mc, 2))
    return [k]


def _extract_fixed_params(
    opts: ParametricMixtureOptions, dist: str, components: int
) -> tuple[tuple[int, str, float], ...]:
    """Parse `restrictParametersValues` for `(dist, 1..components)` -> sorted tuple of `(comp_idx, par, val)`."""
    if not opts.restrictParameters or not opts.restrictParametersValues:
        return ()
    spec = DIST_SPECS[dist]
    out: list[tuple[int, str, float]] = []
    for entry in opts.restrictParametersValues:
        row = jasp.qml.unwrap_qml(entry)
        if not isinstance(row, dict):
            continue
        key = str(row.get("restriction", "")).strip()
        if ":" not in key:
            continue
        raw_dist, raw_k = key.split(":", 1)
        fam = QML_TO_FLEXSURV.get(raw_dist.strip(), raw_dist.strip())
        if fam != dist:
            continue
        try:
            k_one_based = int(raw_k.strip())
        except ValueError:
            continue
        if k_one_based < 1 or k_one_based > components:
            continue
        for par in spec.pars:
            v = jasp.qml.unwrap_qml(row.get(par))
            if v is None or str(v).strip() == "":
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fv):
                continue
            idx = spec.pars.index(par)
            if spec.transforms[idx] == "log" and fv <= 0.0:
                raise ValueError(f"Fixed parameter '{par}' for {spec.display_name} must be positive.")
            out.append((k_one_based - 1, par, fv))
    out.sort()
    return tuple(out)


def _extract_models(opts: ParametricMixtureOptions) -> list[dict[str, Any]]:
    """Normalize `opts.modelTerms` into `[{'id': str, 'title': str, 'terms': tuple[tuple[str, ...], ...]}]`."""
    raw_models = opts.modelTerms or []
    parsed: list[dict[str, Any]] = []
    for idx, m in enumerate(raw_models):
        md = jasp.qml.unwrap_qml(m)
        if not isinstance(md, dict):
            continue
        m_id = str(md.get("name") or f"model{idx + 1}")
        m_title = str(md.get("title") or f"Model {idx + 1}")
        raw_comps = jasp.qml.unwrap_qml(md.get("components")) or []
        terms: list[tuple[str, ...]] = []
        for comp in raw_comps:
            c = jasp.qml.unwrap_qml(comp)
            if isinstance(c, str):
                if c.strip():
                    terms.append((c.strip(),))
            elif isinstance(c, list):
                tup = tuple(str(x).strip() for x in c if str(x).strip())
                if tup:
                    terms.append(tup)
        parsed.append({"id": m_id, "title": m_title, "terms": tuple(terms)})

    if not parsed:
        parsed = [{"id": "model1", "title": "Model 1", "terms": ()}]

    # If caller passed covariates/factors programmatically without specifying modelTerms,
    # include main effects in Model 1 automatically (matching QML behavior).
    if (
        len(parsed) == 1
        and not parsed[0]["terms"]
        and "modelTerms" not in opts.model_fields_set
        and (opts.covariates or opts.factors)
    ):
        main_terms = tuple((v,) for v in [*opts.covariates, *opts.factors] if v)
        parsed[0]["terms"] = main_terms

    return parsed


# ---------------------------------------------------------------------------
# Design Matrix Construction (Preserving Arrow Factor Level Order!)
# ---------------------------------------------------------------------------


def _build_design_matrix(
    df: pl.DataFrame,
    terms: tuple[tuple[str, ...], ...],
    factor_cols: set[str],
    *,
    data_ref: jasp.Dataset | None = None,
    schema: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Build treatment-coded design matrix `X` (`n x p`, no intercept) & column labels.

    Preserves exact `jasp.factor_levels` ordering (first level is reference).
    When `schema` is provided (for new prediction data), reuses exact factor levels
    and column means for missing-value imputation.
    """
    n = df.height
    if not terms:
        return np.zeros((n, 0), dtype=np.float64), [], {"factor_levels": {}, "means": {}, "terms": ()}

    # Resolve factor levels & means on training data if schema not given
    if schema is None:
        levels_map: dict[str, list[str]] = {}
        means_map: dict[str, float] = {}
        for term in terms:
            for col in term:
                if col not in df.columns:
                    continue
                if col in factor_cols or df[col].dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean):
                    if col not in levels_map:
                        lvls = [str(x) for x in jasp.factor_levels(df[col])]
                        if not lvls:
                            raw_vals = [v for v in col_to_str_list(df[col]) if v is not None]
                            lvls = list(dict.fromkeys(raw_vals))
                        levels_map[col] = lvls
                else:
                    if col not in means_map:
                        arr = col_to_float_array(df[col])
                        fin = arr[np.isfinite(arr)]
                        means_map[col] = float(np.mean(fin)) if len(fin) > 0 else 0.0
        schema = {"factor_levels": levels_map, "means": means_map, "terms": terms}
    else:
        levels_map = schema["factor_levels"]
        means_map = schema["means"]

    cols_arrays: list[np.ndarray] = []
    col_names: list[str] = []

    def _encode_single(col: str) -> list[tuple[str, np.ndarray]]:
        label = decode_col(data_ref, col)
        if col in levels_map:
            lvls = levels_map[col]
            if len(lvls) < 2:
                return []
            if col in df.columns:
                raw = col_to_str_list(df[col])
            else:
                raw = [lvls[0]] * n
            # Fill missing with reference level lvls[0] and code via jasp_stats.contrast_matrix
            lvl_to_idx = {lv: idx for idx, lv in enumerate(lvls)}
            codes = np.array([lvl_to_idx.get(v, 0) if v is not None else 0 for v in raw], dtype=np.int64)
            cmat = js.contrast_matrix(len(lvls), scheme="treatment", ref=0)
            encoded = cmat[codes]
            return [(f"{label} ({lvl})", encoded[:, j]) for j, lvl in enumerate(lvls[1:])]
        # Continuous covariate
        mean_val = means_map.get(col, 0.0)
        if col in df.columns:
            arr = col_to_float_array(df[col])
            arr = np.where(np.isfinite(arr), arr, mean_val)
        else:
            arr = np.full(n, mean_val, dtype=np.float64)
        return [(label, arr)]

    for term in terms:
        encoded_parts = [_encode_single(col) for col in term]
        if any(len(p) == 0 for p in encoded_parts):
            continue
        # Cartesian product for interactions
        acc: list[tuple[str, np.ndarray]] = encoded_parts[0]
        for nxt in encoded_parts[1:]:
            new_acc: list[tuple[str, np.ndarray]] = []
            for n1, v1 in acc:
                for n2, v2 in nxt:
                    new_acc.append((f"{n1} * {n2}", v1 * v2))
            acc = new_acc
        for cname, vec in acc:
            cols_arrays.append(vec)
            col_names.append(cname)

    if not cols_arrays:
        return np.zeros((n, 0), dtype=np.float64), [], schema

    X = np.column_stack(cols_arrays)
    return X, col_names, schema


# ---------------------------------------------------------------------------
# Stick-Breaking Weights & Mixture Math (Log-Space Precision)
# ---------------------------------------------------------------------------


def _logsumexp_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise logsumexp handling all-(-inf) rows cleanly without NaN warnings."""
    m = np.max(mat, axis=1)
    finite = np.isfinite(m)
    out = m.copy()
    if np.any(finite):
        shifted = mat[finite] - m[finite, None]
        with np.errstate(under="ignore"):
            s = np.sum(np.exp(shifted), axis=1)
        out[finite] = m[finite] + np.log(np.maximum(s, 1e-300))
    return out


def _stick_breaking_log_probs(alpha: np.ndarray) -> np.ndarray:
    """Convert `K-1` unconstrained logits `alpha` to `K` log mixing probabilities."""
    k_minus_1 = len(alpha)
    if k_minus_1 == 0:
        return np.array([0.0], dtype=np.float64)
    a = np.clip(np.asarray(alpha, dtype=np.float64), -35.0, 35.0)
    log_v = -np.logaddexp(0.0, -a)
    log_1mv = -np.logaddexp(0.0, a)
    log_p = np.empty(k_minus_1 + 1, dtype=np.float64)
    cum = 0.0
    for k in range(k_minus_1):
        log_p[k] = cum + log_v[k]
        cum += log_1mv[k]
    log_p[k_minus_1] = cum
    return log_p


def _probs_to_stick_logits(probs: Sequence[float]) -> np.ndarray:
    """Convert `K` mixing probabilities `pi_1..pi_K` to `K-1` stick-breaking logits."""
    p = np.asarray(probs, dtype=np.float64)
    K = len(p)
    if K <= 1:
        return np.zeros(0, dtype=np.float64)
    p = np.maximum(p, 1e-12)
    p = p / np.sum(p)
    logits = np.empty(K - 1, dtype=np.float64)
    rem = 1.0
    for k in range(K - 1):
        v = float(np.clip(p[k] / max(rem, 1e-12), 1e-7, 1.0 - 1e-7))
        logits[k] = math.log(v / (1.0 - v))
        rem = max(rem - p[k], 1e-12)
    return logits


def _unpack_mixture_vector(
    theta: np.ndarray,
    spec: DistSpec,
    components: int,
    n_cov: int,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Unpack full unconstrained vector into `(u_list, alpha, beta_list)`.

    Ordering matches flexsurv / Classic R:
    `[u_1, ..., u_K, alpha_1, ..., alpha_{K-1}, beta_1, ..., beta_K]`.
    """
    n_par = len(spec.pars)
    u_list: list[np.ndarray] = []
    pos = 0
    for _ in range(components):
        u_list.append(theta[pos : pos + n_par].copy())
        pos += n_par
    n_w = components - 1
    alpha = theta[pos : pos + n_w].copy()
    pos += n_w
    beta_list: list[np.ndarray] = []
    for _ in range(components):
        beta_list.append(theta[pos : pos + n_cov].copy())
        pos += n_cov
    return u_list, alpha, beta_list


def _pack_mixture_vector(
    u_list: Sequence[np.ndarray],
    alpha: np.ndarray,
    beta_list: Sequence[np.ndarray],
) -> np.ndarray:
    parts = [*[np.asarray(u, dtype=np.float64) for u in u_list]]
    if len(alpha) > 0:
        parts.append(np.asarray(alpha, dtype=np.float64))
    for b in beta_list:
        if len(b) > 0:
            parts.append(np.asarray(b, dtype=np.float64))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def _u_to_natural_dict(spec: DistSpec, u: np.ndarray) -> dict[str, float]:
    return {
        par: float(unconstrained_to_param(float(u[i]), spec.transforms[i]))
        for i, par in enumerate(spec.pars)
    }


def _natural_dict_to_u(spec: DistSpec, d: Mapping[str, float]) -> np.ndarray:
    return np.array(
        [float(param_to_unconstrained(float(d[par]), spec.transforms[i])) for i, par in enumerate(spec.pars)],
        dtype=np.float64,
    )


def _component_obs_params(
    spec: DistSpec,
    u: np.ndarray,
    beta: np.ndarray,
    X: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Compute per-observation natural parameters for one component."""
    params: dict[str, float | np.ndarray] = {}
    loc_idx = spec.pars.index(spec.location)
    for i, par in enumerate(spec.pars):
        if i == loc_idx and X.shape[1] > 0 and len(beta) > 0:
            eta = float(u[i]) + X @ beta
            params[par] = unconstrained_to_param(eta, spec.transforms[i])
        else:
            params[par] = float(unconstrained_to_param(float(u[i]), spec.transforms[i]))
    return params


_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _fast_censored_ll(
    dist: str,
    params: Mapping[str, float | np.ndarray],
    censoring_type: str,
    *,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
) -> np.ndarray:
    """Zero-overhead vectorized log-likelihood computing only active branches; exact fallback to `_common`."""
    if censoring_type in ("right", "left") and event is not None and dist in (
        "lnorm",
        "weibull",
        "llogis",
        "exp",
        "gamma",
        "gompertz",
        "gengamma",
    ):
        is_right = censoring_type == "right"
        ev = event.astype(bool)
        cens = ~ev
        pos = np.maximum(t1, 1e-300)
        le0 = t1 <= 0.0
        has_le0 = bool(np.any(le0))

        if dist == "lnorm":
            mu = params["meanlog"]
            sd = np.maximum(params["sdlog"], 1e-300)
            lt = np.log(pos)
            z = (lt - mu) / sd
            out = np.empty(len(t1), dtype=np.float64)
            if np.any(ev):
                lt_e = lt[ev]
                z_e = z[ev]
                sd_e = sd[ev] if np.ndim(sd) > 0 else sd
                out[ev] = -lt_e - np.log(sd_e) - _HALF_LOG_2PI - 0.5 * (z_e * z_e)
            if np.any(cens):
                z_c = z[cens]
                out[cens] = special.log_ndtr(-z_c) if is_right else special.log_ndtr(z_c)
            if has_le0:
                out = np.where(le0, np.where(ev, -np.inf, 0.0) if is_right else -np.inf, out)
            return out

        if dist == "weibull":
            sh = np.maximum(params["shape"], 1e-300)
            sc = np.maximum(params["scale"], 1e-300)
            lz = np.log(pos) - np.log(sc)
            zsh = np.exp(np.clip(sh * lz, -500.0, 500.0))
            out = np.empty(len(t1), dtype=np.float64)
            if np.any(ev):
                sh_e = sh[ev] if np.ndim(sh) > 0 else sh
                sc_e = sc[ev] if np.ndim(sc) > 0 else sc
                out[ev] = np.log(sh_e) - np.log(sc_e) + (sh_e - 1.0) * lz[ev] - zsh[ev]
            if np.any(cens):
                ls_c = -zsh[cens]
                if is_right:
                    out[cens] = ls_c
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        out[cens] = np.where(
                            ls_c < -math.log(2.0),
                            np.log1p(-np.exp(ls_c)),
                            np.log(np.maximum(-np.expm1(ls_c), 1e-300)),
                        )
            if has_le0:
                lt0 = t1 < 0.0
                eq0 = t1 == 0.0
                if np.any(lt0):
                    out = np.where(lt0, np.where(ev, -np.inf, 0.0) if is_right else -np.inf, out)
                if np.any(eq0):
                    lp0 = np.where(sh < 1.0, np.inf, np.where(sh == 1.0, -np.log(sc), -np.inf))
                    out = np.where(eq0, np.where(ev, lp0, 0.0 if is_right else -np.inf), out)
            return out

        if dist == "llogis":
            sh = np.maximum(params["shape"], 1e-300)
            sc = np.maximum(params["scale"], 1e-300)
            lz = np.log(pos) - np.log(sc)
            u = sh * lz
            abs_u = np.abs(u)
            with np.errstate(under="ignore"):
                log1p_neg = np.log1p(np.exp(-abs_u))
            out = np.empty(len(t1), dtype=np.float64)
            if np.any(ev):
                sh_e = sh[ev] if np.ndim(sh) > 0 else sh
                sc_e = sc[ev] if np.ndim(sc) > 0 else sc
                out[ev] = np.log(sh_e) - np.log(sc_e) - lz[ev] - abs_u[ev] - 2.0 * log1p_neg[ev]
            if np.any(cens):
                u_c = u[cens]
                l1p_c = log1p_neg[cens]
                out[cens] = (-np.maximum(u_c, 0.0) - l1p_c) if is_right else (np.minimum(u_c, 0.0) - l1p_c)
            if has_le0:
                lt0 = t1 < 0.0
                eq0 = t1 == 0.0
                if np.any(lt0):
                    out = np.where(lt0, np.where(ev, -np.inf, 0.0) if is_right else -np.inf, out)
                if np.any(eq0):
                    lp0 = np.where(sh < 1.0, np.inf, np.where(sh == 1.0, -np.log(sc), -np.inf))
                    out = np.where(eq0, np.where(ev, lp0, 0.0 if is_right else -np.inf), out)
            return out

        if dist == "exp":
            rate = np.maximum(params["rate"], 1e-300)
            t_nn = np.maximum(t1, 0.0)
            rt = rate * t_nn
            out = np.empty(len(t1), dtype=np.float64)
            if np.any(ev):
                r_e = rate[ev] if np.ndim(rate) > 0 else rate
                out[ev] = np.log(r_e) - rt[ev]
            if np.any(cens):
                ls_c = -rt[cens]
                if is_right:
                    out[cens] = ls_c
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        out[cens] = np.where(
                            ls_c < -math.log(2.0),
                            np.log1p(-np.exp(ls_c)),
                            np.log(np.maximum(-np.expm1(ls_c), 1e-300)),
                        )
            if has_le0:
                lt0 = t1 < 0.0
                if np.any(lt0):
                    out = np.where(lt0, np.where(ev, -np.inf, 0.0) if is_right else -np.inf, out)
                if not is_right:
                    eq0 = t1 == 0.0
                    if np.any(eq0):
                        out = np.where(eq0 & cens, -np.inf, out)
            return out

        if dist == "gamma":
            sh = np.maximum(params["shape"], 1e-300)
            rt = np.maximum(params["rate"], 1e-300)
            sh_vec = np.ndim(sh) > 0
            rt_vec = np.ndim(rt) > 0
            out = np.empty(len(t1), dtype=np.float64)
            if np.any(ev):
                pos_e = pos[ev]
                sh_e = sh[ev] if sh_vec else sh
                rt_e = rt[ev] if rt_vec else rt
                out[ev] = (
                    sh_e * np.log(rt_e)
                    + (sh_e - 1.0) * np.log(pos_e)
                    - rt_e * pos_e
                    - special.gammaln(sh_e)
                )
            if np.any(cens):
                pos_c = pos[cens]
                sh_c = sh[cens] if sh_vec else sh
                rt_c = rt[cens] if rt_vec else rt
                z_c = rt_c * pos_c
                upper = z_c > sh_c
                c_out = np.empty(len(pos_c), dtype=np.float64)
                with np.errstate(divide="ignore"):
                    if np.any(upper):
                        a_hi = sh_c[upper] if sh_vec else sh_c
                        q_hi = special.gammaincc(a_hi, z_c[upper])
                        c_out[upper] = np.log(q_hi) if is_right else np.log1p(-q_hi)
                    if np.any(~upper):
                        lo = ~upper
                        a_lo = sh_c[lo] if sh_vec else sh_c
                        p_lo = special.gammainc(a_lo, z_c[lo])
                        c_out[lo] = np.log1p(-p_lo) if is_right else np.log(p_lo)
                out[cens] = c_out
            if has_le0:
                lt0 = t1 < 0.0
                eq0 = t1 == 0.0
                if np.any(lt0):
                    out = np.where(lt0, np.where(ev, -np.inf, 0.0) if is_right else -np.inf, out)
                if np.any(eq0):
                    lp0 = np.where(sh < 1.0, np.inf, np.where(sh == 1.0, np.log(rt), -np.inf))
                    out = np.where(eq0, np.where(ev, lp0, 0.0 if is_right else -np.inf), out)
            return out

        if dist == "gompertz":
            a = params["shape"]
            b = np.maximum(params["rate"], 1e-300)
            a_vec = np.ndim(a) > 0
            b_vec = np.ndim(b) > 0
            t_nn = np.maximum(t1, 0.0)
            at = np.clip(a * t_nn, -500.0, 500.0)
            near_zero = np.abs(a) < 1e-8
            if np.ndim(near_zero) == 0:
                H = (b * t_nn) if near_zero else np.maximum((b / a) * np.expm1(at), 0.0)
            else:
                H = np.maximum(np.where(near_zero, b * t_nn, (b / np.where(near_zero, 1.0, a)) * np.expm1(at)), 0.0)
            out = np.empty(len(t1), dtype=np.float64)
            if np.any(ev):
                b_e = b[ev] if b_vec else b
                out[ev] = np.log(b_e) + at[ev] - H[ev]
            if np.any(cens):
                ls_c = -H[cens]
                if is_right:
                    out[cens] = ls_c
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        out[cens] = np.where(
                            ls_c < -math.log(2.0),
                            np.log1p(-np.exp(ls_c)),
                            np.log(np.maximum(-np.expm1(ls_c), 1e-300)),
                        )
            if has_le0:
                lt0 = t1 < 0.0
                if np.any(lt0):
                    out = np.where(lt0, np.where(ev, -np.inf, 0.0) if is_right else -np.inf, out)
                if not is_right:
                    eq0 = t1 == 0.0
                    if np.any(eq0):
                        out = np.where(eq0 & cens, -np.inf, out)
            return out

        if dist == "gengamma":
            mu = params["mu"]
            sd = np.maximum(params["sigma"], 1e-300)
            q_p = params["Q"]
            if np.ndim(q_p) == 0 and not has_le0:
                qv = float(q_p)
                lt = np.log(pos)
                w = (lt - mu) / sd
                out = np.empty(len(t1), dtype=np.float64)
                if abs(qv) < 1e-6:
                    if np.any(ev):
                        sd_e = sd[ev] if np.ndim(sd) > 0 else sd
                        out[ev] = -lt[ev] - np.log(sd_e) - _HALF_LOG_2PI - 0.5 * (w[ev] ** 2)
                    if np.any(cens):
                        w_c = w[cens]
                        out[cens] = special.log_ndtr(-w_c) if is_right else special.log_ndtr(w_c)
                    return out
                k = 1.0 / (qv * qv)
                log_k = math.log(k)
                gammaln_k = float(special.gammaln(k))
                if np.any(ev):
                    qw_e = np.clip(qv * w[ev], -500.0, 500.0)
                    u_e = np.exp(np.clip(log_k + qw_e, -500.0, 500.0))
                    sd_e = sd[ev] if np.ndim(sd) > 0 else sd
                    out[ev] = (
                        math.log(abs(qv))
                        + k * log_k
                        + k * qw_e
                        - u_e
                        - gammaln_k
                        - lt[ev]
                        - np.log(sd_e)
                    )
                if np.any(cens):
                    qw_c = np.clip(qv * w[cens], -500.0, 500.0)
                    u_c = np.exp(np.clip(log_k + qw_c, -500.0, 500.0))
                    want_upper = (is_right and qv > 0.0) or ((not is_right) and qv < 0.0)
                    val_c = special.gammaincc(k, u_c) if want_upper else special.gammainc(k, u_c)
                    out[cens] = np.log(np.clip(val_c, 1e-300, 1.0))
                return out

    return censored_loglik_per_obs(dist, params, censoring_type, t1=t1, t2=t2, event=event)


_ANALYTIC_GRAD_DISTS: frozenset[str] = frozenset({"exp", "lnorm", "weibull", "llogis", "gamma"})


def _gamma_censored_logprob(
    a_scalar: float,
    z_c: np.ndarray,
    is_right: bool,
) -> np.ndarray:
    """Pure-`scipy.special` log survival (right) or log CDF (left) for Gamma(a, 1) at `z_c > 0`."""
    upper = z_c > a_scalar
    out_c = np.empty(len(z_c), dtype=np.float64)
    with np.errstate(divide="ignore"):
        if np.any(upper):
            q_hi = special.gammaincc(a_scalar, z_c[upper])
            out_c[upper] = np.log(q_hi) if is_right else np.log1p(-q_hi)
        if np.any(~upper):
            lo = ~upper
            p_lo = special.gammainc(a_scalar, z_c[lo])
            out_c[lo] = np.log1p(-p_lo) if is_right else np.log(p_lo)
    return out_c


def _component_ll_and_grad(
    dist: str,
    u: np.ndarray,
    beta: np.ndarray,
    X: np.ndarray,
    *,
    is_right: bool,
    t1: np.ndarray,
    lt: np.ndarray,
    ev_b: np.ndarray,
    cens_b: np.ndarray,
    has_ev: bool,
    has_cens: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-observation log-likelihood and gradient w.r.t. link params `(n, n_par)` for `t1 > 0`."""
    n = len(t1)
    has_cov = X.shape[1] > 0 and len(beta) > 0
    xb = (X @ beta) if has_cov else None

    if dist == "exp":
        u0 = (float(u[0]) + xb) if has_cov else float(u[0])
        lam = np.exp(np.clip(u0, -50.0, 50.0))
        z = lam * t1
        ll = np.empty(n, dtype=np.float64)
        g = np.empty((n, 1), dtype=np.float64)
        if has_ev:
            u0_e = u0[ev_b] if has_cov else u0
            z_e = z[ev_b]
            ll[ev_b] = u0_e - z_e
            g[ev_b, 0] = 1.0 - z_e
        if has_cens:
            z_c = z[cens_b]
            if is_right:
                ll[cens_b] = -z_c
                g[cens_b, 0] = -z_c
            else:
                ls = -z_c
                with np.errstate(divide="ignore", invalid="ignore"):
                    lc = np.where(
                        ls < -math.log(2.0),
                        np.log1p(-np.exp(ls)),
                        np.log(np.maximum(-np.expm1(ls), 1e-300)),
                    )
                ll[cens_b] = lc
                g[cens_b, 0] = z_c * np.exp(np.clip(ls - lc, -500.0, 500.0))
        return ll, g

    if dist == "lnorm":
        mu = (float(u[0]) + xb) if has_cov else float(u[0])
        u1 = float(u[1])
        sd = math.exp(min(max(u1, -50.0), 50.0))
        inv_sd = 1.0 / sd
        z = (lt - mu) * inv_sd
        ll = np.empty(n, dtype=np.float64)
        g = np.empty((n, 2), dtype=np.float64)
        if has_ev:
            z_e = z[ev_b]
            ll[ev_b] = -lt[ev_b] - u1 - _HALF_LOG_2PI - 0.5 * (z_e * z_e)
            g[ev_b, 0] = z_e * inv_sd
            g[ev_b, 1] = z_e * z_e - 1.0
        if has_cens:
            z_c = z[cens_b]
            sgn = -1.0 if is_right else 1.0
            lc = special.log_ndtr(sgn * z_c)
            ll[cens_b] = lc
            r = np.exp(np.clip(-_HALF_LOG_2PI - 0.5 * (z_c * z_c) - lc, -500.0, 500.0))
            g[cens_b, 0] = (-sgn) * r * inv_sd
            g[cens_b, 1] = (-sgn) * r * z_c
        return ll, g

    if dist == "weibull":
        u0 = float(u[0])
        a = math.exp(min(max(u0, -50.0), 50.0))
        u1 = (float(u[1]) + xb) if has_cov else float(u[1])
        y = lt - u1
        w = np.clip(a * y, -500.0, 500.0)
        v = np.exp(w)
        ll = np.empty(n, dtype=np.float64)
        g = np.empty((n, 2), dtype=np.float64)
        if has_ev:
            u1_e = u1[ev_b] if has_cov else u1
            w_e = w[ev_b]
            v_e = v[ev_b]
            omv = 1.0 - v_e
            ll[ev_b] = u0 - u1_e + (a - 1.0) * y[ev_b] - v_e
            g[ev_b, 0] = 1.0 + w_e * omv
            g[ev_b, 1] = -a * omv
        if has_cens:
            v_c = v[cens_b]
            w_c = w[cens_b]
            if is_right:
                ll[cens_b] = -v_c
                g[cens_b, 0] = -v_c * w_c
                g[cens_b, 1] = a * v_c
            else:
                ls = -v_c
                with np.errstate(divide="ignore", invalid="ignore"):
                    lc = np.where(
                        ls < -math.log(2.0),
                        np.log1p(-np.exp(ls)),
                        np.log(np.maximum(-np.expm1(ls), 1e-300)),
                    )
                ll[cens_b] = lc
                fac = v_c * np.exp(np.clip(ls - lc, -500.0, 500.0))
                g[cens_b, 0] = fac * w_c
                g[cens_b, 1] = -a * fac
        return ll, g

    if dist == "llogis":
        u0 = float(u[0])
        a = math.exp(min(max(u0, -50.0), 50.0))
        u1 = (float(u[1]) + xb) if has_cov else float(u[1])
        y = lt - u1
        w = a * y
        abs_w = np.abs(w)
        with np.errstate(under="ignore"):
            l1p = np.log1p(np.exp(-abs_w))
        p = special.expit(w)
        ll = np.empty(n, dtype=np.float64)
        g = np.empty((n, 2), dtype=np.float64)
        if has_ev:
            u1_e = u1[ev_b] if has_cov else u1
            w_e = w[ev_b]
            om2p = 1.0 - 2.0 * p[ev_b]
            ll[ev_b] = u0 - u1_e - y[ev_b] - abs_w[ev_b] - 2.0 * l1p[ev_b]
            g[ev_b, 0] = 1.0 + w_e * om2p
            g[ev_b, 1] = -a * om2p
        if has_cens:
            w_c = w[cens_b]
            p_c = p[cens_b]
            l1p_c = l1p[cens_b]
            if is_right:
                ll[cens_b] = -np.maximum(w_c, 0.0) - l1p_c
                g[cens_b, 0] = -p_c * w_c
                g[cens_b, 1] = a * p_c
            else:
                ll[cens_b] = np.minimum(w_c, 0.0) - l1p_c
                om_p = 1.0 - p_c
                g[cens_b, 0] = om_p * w_c
                g[cens_b, 1] = -a * om_p
        return ll, g

    # gamma: shape (u0, scalar), rate (u1, location)
    u0 = float(u[0])
    a = math.exp(min(max(u0, -50.0), 50.0))
    u1 = (float(u[1]) + xb) if has_cov else float(u[1])
    b = np.exp(np.clip(u1, -50.0, 50.0))
    z = b * t1
    gln_a = float(special.gammaln(a))
    ll = np.empty(n, dtype=np.float64)
    g = np.empty((n, 2), dtype=np.float64)
    if has_ev:
        u1_e = u1[ev_b] if has_cov else u1
        lt_e = lt[ev_b]
        z_e = z[ev_b]
        psi_a = float(special.digamma(a))
        ll[ev_b] = a * u1_e + (a - 1.0) * lt_e - z_e - gln_a
        g[ev_b, 0] = a * (u1_e + lt_e - psi_a)
        g[ev_b, 1] = a - z_e
    if has_cens:
        z_c = z[cens_b]
        lc = _gamma_censored_logprob(a, z_c, is_right)
        ll[cens_b] = lc
        log_dQ_du1 = a * np.log(np.maximum(z_c, 1e-300)) - z_c - gln_a
        sgn = -1.0 if is_right else 1.0
        g[cens_b, 1] = sgn * np.exp(np.clip(log_dQ_du1 - lc, -500.0, 500.0))
        h = 1e-6
        lp_h = _gamma_censored_logprob(a * math.exp(h), z_c, is_right)
        lm_h = _gamma_censored_logprob(a * math.exp(-h), z_c, is_right)
        with np.errstate(invalid="ignore"):
            dg0 = (lp_h - lm_h) / (2.0 * h)
        g[cens_b, 0] = np.where(np.isfinite(dg0), dg0, 0.0)
    return ll, g


def _mixture_component_loglik_matrix(
    dist: str,
    obs_params_list: Sequence[Mapping[str, float | np.ndarray]],
    censoring_type: str,
    *,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    include_truncation: bool = False,
) -> np.ndarray:
    """Return `(n, K)` matrix of per-component log-likelihood contributions.

    Note: for `counting` censoring, the true mixture log-likelihood is
    `logsumexp(log_pi + ll_num) - logsumexp(log_pi + logsf(t1))`, so set
    `include_truncation=False` here and subtract the mixture entry survival separately.
    """
    n = len(t1)
    K = len(obs_params_list)
    mat = np.empty((n, K), dtype=np.float64)
    eff_type = "right" if (censoring_type == "counting" and not include_truncation) else censoring_type
    eff_t1 = t2 if (censoring_type == "counting" and not include_truncation and t2 is not None) else t1
    eff_t2 = None if (censoring_type == "counting" and not include_truncation) else t2
    for k, params in enumerate(obs_params_list):
        mat[:, k] = _fast_censored_ll(
            dist,
            params,
            eff_type,
            t1=eff_t1,
            t2=eff_t2,
            event=event,
        )
    return mat


def _mixture_loglik_per_obs(
    dist: str,
    obs_params_list: Sequence[Mapping[str, float | np.ndarray]],
    log_probs: np.ndarray,
    censoring_type: str,
    *,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
) -> np.ndarray:
    """Exact censored mixture log-likelihood per observation in log-space."""
    if len(obs_params_list) == 1:
        return _fast_censored_ll(
            dist, obs_params_list[0], censoring_type, t1=t1, t2=t2, event=event
        )

    ll_mat = _mixture_component_loglik_matrix(
        dist,
        obs_params_list,
        censoring_type,
        t1=t1,
        t2=t2,
        event=event,
        include_truncation=False,
    )
    num = _logsumexp_rows(ll_mat + log_probs[None, :])
    if censoring_type == "counting":
        n = len(t1)
        K = len(obs_params_list)
        entry_sf = np.zeros((n, K), dtype=np.float64)
        pos_entry = t1 > 0.0
        if np.any(pos_entry):
            for k, params in enumerate(obs_params_list):
                sub_p = {
                    pname: (pval[pos_entry] if np.ndim(pval) > 0 else pval)
                    for pname, pval in params.items()
                }
                entry_sf[pos_entry, k] = flexsurv_eval(dist, t1[pos_entry], sub_p)[2]
        denom = _logsumexp_rows(entry_sf + log_probs[None, :])
        return num - denom
    return num


def _mixture_posterior(
    dist: str,
    obs_params_list: Sequence[Mapping[str, float | np.ndarray]],
    log_probs: np.ndarray,
    censoring_type: str,
    *,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
) -> np.ndarray:
    """Exact posterior responsibilities `gamma_{ik} = P(Z_i = k | data_i)` in log-space."""
    n = len(t1)
    K = len(obs_params_list)
    if K == 1:
        return np.ones((n, 1), dtype=np.float64)
    # Truncation denominator cancels in Bayes' rule for counting-process data.
    ll_mat = _mixture_component_loglik_matrix(
        dist,
        obs_params_list,
        censoring_type,
        t1=t1,
        t2=t2,
        event=event,
        include_truncation=False,
    )
    joint = ll_mat + log_probs[None, :]
    norm = _logsumexp_rows(joint)
    with np.errstate(under="ignore", invalid="ignore"):
        post = np.exp(joint - norm[:, None])
    # Guard any row whose joint is all -inf (rare extreme trial point)
    bad = ~np.all(np.isfinite(post), axis=1)
    if np.any(bad):
        probs = np.exp(log_probs)
        probs = probs / np.sum(probs)
        post[bad, :] = probs[None, :]
    row_sums = np.sum(post, axis=1, keepdims=True)
    post = post / np.maximum(row_sums, 1e-300)
    return post


def _mixture_eval_curves(
    dist: str,
    t: np.ndarray,
    base_params_list: Sequence[Mapping[str, float]],
    probs: Sequence[float],
) -> dict[str, np.ndarray]:
    """Evaluate exact mixture `pdf, cdf, sf, hazard, cumhaz, logpdf, logsf` at vector `t`."""
    t_arr = np.asarray(t, dtype=np.float64)
    n = len(t_arr)
    K = len(base_params_list)
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 0.0)
    s_p = float(np.sum(p))
    if s_p > 0.0:
        p = p / s_p
    with np.errstate(divide="ignore"):
        log_p = np.where(p > 0.0, np.log(p), -np.inf)

    lp_mat = np.empty((n, K), dtype=np.float64)
    lc_mat = np.empty((n, K), dtype=np.float64)
    ls_mat = np.empty((n, K), dtype=np.float64)
    for k, par in enumerate(base_params_list):
        lp_k, lc_k, ls_k = flexsurv_eval(dist, t_arr, par)
        lp_mat[:, k] = lp_k
        lc_mat[:, k] = lc_k
        ls_mat[:, k] = ls_k

    logpdf = _logsumexp_rows(lp_mat + log_p[None, :])
    logcdf = _logsumexp_rows(lc_mat + log_p[None, :])
    logsf = _logsumexp_rows(ls_mat + log_p[None, :])

    # Stable log-survival centered hazard (matching R `hMixture`)
    active_ls = np.where(p[None, :] > 0.0, ls_mat, -np.inf)
    max_ls = np.max(active_ls, axis=1)
    log_h_k = lp_mat - ls_mat
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        mass = log_p[None, :] + (ls_mat - np.where(np.isfinite(max_ls), max_ls, 0.0)[:, None])
        num = np.where(np.isfinite(mass), mass + log_h_k, -np.inf)
        log_haz = _logsumexp_rows(num) - _logsumexp_rows(mass)
        fallback = ~np.isfinite(log_haz)
        if np.any(fallback):
            log_haz[fallback] = logpdf[fallback] - logsf[fallback]
        haz_raw = np.where(
            np.isposinf(log_haz),
            np.inf,
            np.where(np.isneginf(log_haz), 0.0, np.exp(np.clip(log_haz, -700.0, 700.0))),
        )
        pdf_raw = np.where(
            np.isposinf(logpdf),
            np.inf,
            np.where(np.isneginf(logpdf), 0.0, np.exp(np.clip(logpdf, -700.0, 700.0))),
        )
        hazard = np.where(t_arr >= 0.0, haz_raw, 0.0)
        pdf = np.where(t_arr >= 0.0, pdf_raw, 0.0)
        sf = np.where(t_arr <= 0.0, 1.0, np.exp(np.clip(logsf, -700.0, 0.0)))
        cdf = np.where(t_arr <= 0.0, 0.0, np.exp(np.clip(logcdf, -700.0, 0.0)))
        cumhaz = np.where(t_arr <= 0.0, 0.0, -logsf)

    return {
        "pdf": pdf,
        "cdf": cdf,
        "sf": sf,
        "hazard": hazard,
        "cumhaz": cumhaz,
        "logpdf": logpdf,
        "logsf": logsf,
        "logcdf": logcdf,
    }


def _mixture_mean(
    dist: str,
    base_params_list: Sequence[Mapping[str, float]],
    probs: Sequence[float],
) -> float:
    total = 0.0
    for par, w in zip(base_params_list, probs):
        if w <= 0.0:
            continue
        m = flexsurv_mean(dist, par)
        if not math.isfinite(m):
            return float("inf") if m > 0 else float("nan")
        total += float(w) * float(m)
    return float(total)


def _mixture_rmst(
    dist: str,
    t: float,
    base_params_list: Sequence[Mapping[str, float]],
    probs: Sequence[float],
) -> float:
    if t <= 0.0:
        return 0.0
    if not math.isfinite(t):
        return _mixture_mean(dist, base_params_list, probs)
    total = 0.0
    for par, w in zip(base_params_list, probs):
        if w <= 0.0:
            continue
        total += float(w) * float(flexsurv_rmst(dist, float(t), par))
    return float(total)


_GL5_NODES, _GL5_WEIGHTS = np.polynomial.legendre.leggauss(5)


def _mixture_rmst_grid(
    dist: str,
    times: np.ndarray,
    base_params_list: Sequence[Mapping[str, float]],
    probs: Sequence[float],
) -> np.ndarray:
    """Vectorized 5-point Gauss-Legendre cumulative RMST `int_0^t S_mix(u) du` over `times`."""
    t_arr = np.asarray(times, dtype=np.float64)
    n = len(t_arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n <= 3:
        return np.array([_mixture_rmst(dist, float(tv), base_params_list, probs) for tv in t_arr], dtype=np.float64)

    order = np.argsort(t_arr)
    t_sorted = t_arr[order]
    out_sorted = np.zeros(n, dtype=np.float64)
    pos_mask = np.isfinite(t_sorted) & (t_sorted > 0.0)
    if np.any(pos_mask):
        t_pos = t_sorted[pos_mask]
        edges = np.concatenate([[0.0], t_pos])
        a = edges[:-1]
        b = edges[1:]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        u = mid[:, None] + half[:, None] * _GL5_NODES[None, :]
        sf = _mixture_eval_curves(dist, u.ravel(), base_params_list, probs)["sf"].reshape(len(t_pos), 5)
        seg = half * (sf @ _GL5_WEIGHTS)
        out_sorted[pos_mask] = np.cumsum(seg)
    inf_mask = np.isposinf(t_sorted)
    if np.any(inf_mask):
        out_sorted[inf_mask] = _mixture_mean(dist, base_params_list, probs)
    out = np.empty(n, dtype=np.float64)
    out[order] = out_sorted
    return out


def _mixture_quantile(
    dist: str,
    p: float,
    base_params_list: Sequence[Mapping[str, float]],
    probs: Sequence[float],
) -> float:
    """Exact mixture quantile `F_mix^{-1}(p)` via component-quantile bracketing + `brentq`."""
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        return float("nan")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return float("inf")
    if len(base_params_list) == 1:
        return float(flexsurv_ppf(dist, p, base_params_list[0])[0])

    pi = np.asarray(probs, dtype=np.float64)
    active = [k for k in range(len(base_params_list)) if pi[k] > 0.0]
    if not active:
        return float("nan")
    if len(active) == 1:
        return float(flexsurv_ppf(dist, p, base_params_list[active[0]])[0])

    # Check cure fraction (e.g. negative-shape Gompertz)
    if dist == "gompertz":
        cure = 0.0
        for k in active:
            a = float(base_params_list[k]["shape"])
            b = float(base_params_list[k]["rate"])
            if a < 0.0:
                cure += float(pi[k]) * math.exp(b / a)
        if 1.0 - p <= cure + 1e-15:
            return float("inf")

    comp_q = [float(flexsurv_ppf(dist, p, base_params_list[k])[0]) for k in active]
    fin_q = [q for q in comp_q if math.isfinite(q) and q > 0.0]
    if not fin_q:
        return float("inf")

    lo = min(fin_q)
    hi = max(fin_q)
    if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-15):
        return lo

    def _f_minus_p(log_t: float) -> float:
        t_val = math.exp(log_t)
        if p <= 0.5:
            val = float(_mixture_eval_curves(dist, np.array([t_val]), base_params_list, probs)["cdf"][0])
            return val - p
        else:
            sf_val = float(_mixture_eval_curves(dist, np.array([t_val]), base_params_list, probs)["sf"][0])
            return (1.0 - p) - sf_val

    log_lo = math.log(max(lo, 1e-300))
    log_hi = math.log(max(hi, 1e-300))

    # Expand bracket defensively if any component had infinite quantile or numerical roundoff
    f_lo = _f_minus_p(log_lo)
    f_hi = _f_minus_p(log_hi)
    step = max(1.0, log_hi - log_lo)
    for _ in range(40):
        if f_lo <= 0.0:
            break
        log_lo -= step
        step *= 2.0
        if log_lo < -650.0:
            return 0.0
        f_lo = _f_minus_p(log_lo)
    step = max(1.0, log_hi - log_lo)
    for _ in range(40):
        if f_hi >= 0.0:
            break
        log_hi += step
        step *= 2.0
        if log_hi > 650.0:
            return float("inf")
        f_hi = _f_minus_p(log_hi)

    if f_lo > 0.0 or f_hi < 0.0:
        return float("nan")
    if abs(f_lo) == 0.0:
        return math.exp(log_lo)
    if abs(f_hi) == 0.0:
        return math.exp(log_hi)

    root = optimize.brentq(_f_minus_p, log_lo, log_hi, xtol=1e-12, rtol=1e-12, maxiter=200)
    return float(math.exp(root))


# ---------------------------------------------------------------------------
# Minimum Spread Constraint (Exact parity with parametricmixturesurvival-constraints.R)
# ---------------------------------------------------------------------------


def _gamma_shape_bound(epsilon: float) -> float:
    """Solve `sqrt(trigamma(shape)) == epsilon` in log-shape space."""
    eps = float(epsilon)
    a = -2.0 * math.log(eps)
    b = -math.log(eps)
    lower = max(a, b)
    upper = lower + math.log1p(math.exp(-abs(a - b)))
    if lower == upper:
        return math.exp(lower)

    def _fn(x: float) -> float:
        tg = float(special.polygamma(1, math.exp(x)))
        return math.log(max(tg, 1e-300)) - 2.0 * math.log(eps)

    # Ensure bracket signs
    if _fn(lower) < 0.0:
        while _fn(lower) < 0.0 and lower > -30.0:
            lower -= 1.0
    if _fn(upper) > 0.0:
        while _fn(upper) > 0.0 and upper < 40.0:
            upper += 1.0
    root = optimize.brentq(_fn, lower, upper, xtol=1e-13, rtol=1e-13)
    return float(math.exp(root))


def _dist_log_time_sd(dist: str, params: Mapping[str, float]) -> float:
    if dist == "lnorm":
        return float(params["sdlog"])
    if dist == "weibull":
        return math.pi / (math.sqrt(6.0) * float(params["shape"]))
    if dist == "llogis":
        return math.pi / (math.sqrt(3.0) * float(params["shape"]))
    if dist == "gamma":
        return math.sqrt(float(special.polygamma(1, float(params["shape"]))))
    return float("nan")


def _build_constraint_spec(
    dist: str,
    constrain_spread: bool,
    spread_type: str,
    min_sd: float,
    min_sd_rel: float,
    reference_sd: float | None,
) -> dict[str, Any] | None:
    if not constrain_spread:
        return None
    if dist not in _CONSTRAINT_FAMILIES:
        raise ValueError(
            f"A minimum log-time standard deviation is not available for {FLEXSURV_DISPLAY_NAMES.get(dist, dist)}. "
            "Select log-normal, Weibull, log-logistic, or gamma."
        )
    if spread_type == "relative":
        if reference_sd is None or not math.isfinite(reference_sd) or reference_sd <= 0.0:
            raise ValueError(
                "The one-component reference model did not yield a converged, positive log-time standard deviation. "
                "Try a different distribution or use an absolute minimum log-time standard deviation."
            )
        epsilon = float(min_sd_rel) * float(reference_sd)
    else:
        epsilon = float(min_sd)

    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Minimum log-time standard deviation must be positive.")

    if dist == "lnorm":
        natural_bound = epsilon
        param = "sdlog"
        direction = "lower"
    elif dist == "weibull":
        natural_bound = math.pi / (math.sqrt(6.0) * epsilon)
        param = "shape"
        direction = "upper"
    elif dist == "llogis":
        natural_bound = math.pi / (math.sqrt(3.0) * epsilon)
        param = "shape"
        direction = "upper"
    else:  # gamma
        natural_bound = _gamma_shape_bound(epsilon)
        param = "shape"
        direction = "upper"

    return {
        "family": dist,
        "spreadType": spread_type,
        "relativePercent": 100.0 * float(min_sd_rel) if spread_type == "relative" else None,
        "referenceLogTimeSd": reference_sd,
        "minimumLogTimeSd": epsilon,
        "parameter": param,
        "direction": direction,
        "naturalBound": natural_bound,
        "logBound": math.log(natural_bound),
    }


def _apply_constraint_bounds(
    spec: DistSpec,
    components: int,
    n_total: int,
    constraint: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return `(lower, upper, bounded_indices)` in unconstrained parameter space."""
    lower = np.full(n_total, -np.inf, dtype=np.float64)
    upper = np.full(n_total, np.inf, dtype=np.float64)
    bounded_indices: list[int] = []
    if constraint is None:
        return lower, upper, bounded_indices
    n_par = len(spec.pars)
    p_idx = spec.pars.index(constraint["parameter"])
    val = float(constraint["logBound"])
    for k in range(components):
        idx = k * n_par + p_idx
        bounded_indices.append(idx)
        if constraint["direction"] == "lower":
            lower[idx] = val
        else:
            upper[idx] = val
    return lower, upper, bounded_indices


def _project_feasible(
    theta: np.ndarray,
    spec: DistSpec,
    components: int,
    constraint: dict[str, Any] | None,
) -> np.ndarray:
    if constraint is None:
        return theta
    out = theta.copy()
    n_par = len(spec.pars)
    p_idx = spec.pars.index(constraint["parameter"])
    val = float(constraint["logBound"])
    for k in range(components):
        idx = k * n_par + p_idx
        if constraint["direction"] == "lower":
            if out[idx] < val:
                out[idx] = val
        else:
            if out[idx] > val:
                if spec.name == "gamma":
                    # Preserve mean = shape / rate when projecting shape down
                    old_sh = math.exp(np.clip(out[idx], -30.0, 30.0))
                    new_sh = math.exp(val)
                    rate_idx = k * n_par + spec.pars.index("rate")
                    out[rate_idx] += math.log(new_sh / max(old_sh, 1e-300))
                out[idx] = val
    return out


def _check_constraint_status(
    theta: np.ndarray,
    spec: DistSpec,
    components: int,
    constraint: dict[str, Any] | None,
    fixed_indices: set[int],
) -> dict[str, Any] | None:
    if constraint is None:
        return None
    _, _, bounded_indices = _apply_constraint_bounds(spec, components, len(theta), constraint)
    val = float(constraint["logBound"])
    tol_feas = 64.0 * np.finfo(float).eps * max(1.0, abs(val))
    active_params: list[str] = []
    feasible = True
    for comp_i, idx in enumerate(bounded_indices):
        v = float(theta[idx])
        if not math.isfinite(v):
            feasible = False
        elif constraint["direction"] == "lower" and v < val - tol_feas:
            feasible = False
        elif constraint["direction"] == "upper" and v > val + tol_feas:
            feasible = False
        if idx not in fixed_indices and math.isfinite(v) and abs(v - val) <= 1e-6:
            pname = f"{constraint['parameter']}{comp_i + 1}" if components > 1 else constraint["parameter"]
            active_params.append(pname)
    return {
        **constraint,
        "feasible": feasible,
        "active": len(active_params) > 0,
        "boundaryParameters": active_params,
    }


# ---------------------------------------------------------------------------
# Starting Values (Exact parity with parametricmixturesurvival-starts.R)
# ---------------------------------------------------------------------------


def _representative_times(
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(rep_time, is_event)` for starting-value clustering."""
    if censoring_type in ("right", "left"):
        assert event is not None
        return t1.copy(), event.astype(bool)
    if censoring_type == "counting":
        assert t2 is not None and event is not None
        return t2.copy(), event.astype(bool)
    # interval
    assert t2 is not None
    l_fin = np.isfinite(t1)
    r_fin = np.isfinite(t2)
    rep = np.empty_like(t1)
    is_ev = np.zeros(len(t1), dtype=bool)
    exact = l_fin & r_fin & (t1 == t2)
    rc = l_fin & (~r_fin)
    lc = (~l_fin) & r_fin
    ic = l_fin & r_fin & (t1 < t2)
    rep[exact] = t1[exact]
    rep[rc] = t1[rc]
    rep[lc] = 0.5 * t2[lc]
    rep[ic] = 0.5 * (t1[ic] + t2[ic])
    # Exact, left-censored, and interval-censored establish that the event occurred
    is_ev[exact | lc | ic] = True
    return rep, is_ev


def _rank_first(x: np.ndarray) -> np.ndarray:
    """1-based ranks with 'first' tie breaking (matching R `rank(x, ties.method = 'first')`)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    return ranks


def _quantile_membership(log_time: np.ndarray, K: int) -> np.ndarray:
    ranks = _rank_first(log_time)
    n = len(log_time)
    # cut(ranks, K): split [1, n] into K equal-width intervals
    idx = np.floor((ranks - 1.0) * K / max(n, 1)).astype(int)
    return np.clip(idx, 0, K - 1)


def _kmeans_1d_membership(log_time: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    uniq = np.unique(log_time)
    if len(uniq) <= K:
        return _quantile_membership(log_time, K)
    best_sse = float("inf")
    best_labels = _quantile_membership(log_time, K)
    best_centers = np.zeros(K, dtype=np.float64)

    for trial in range(20):
        if trial == 0:
            qs = np.linspace(0.5 / K, 1.0 - 0.5 / K, K)
            centers = np.quantile(log_time, qs)
        else:
            centers = rng.choice(uniq, size=K, replace=False)
        centers = np.sort(centers.astype(np.float64))
        for _ in range(50):
            dists = np.abs(log_time[:, None] - centers[None, :])
            labels = np.argmin(dists, axis=1)
            new_centers = centers.copy()
            empty = False
            for k in range(K):
                mask = labels == k
                if np.any(mask):
                    new_centers[k] = float(np.mean(log_time[mask]))
                else:
                    empty = True
            if empty:
                break
            if np.max(np.abs(new_centers - centers)) < 1e-10:
                centers = new_centers
                break
            centers = new_centers
        sse = float(np.sum((log_time - centers[labels]) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_labels = labels
            best_centers = centers

    order = np.argsort(best_centers)
    inv_order = np.empty(K, dtype=int)
    inv_order[order] = np.arange(K)
    return inv_order[best_labels]


def _tail_shares(K: int) -> list[tuple[float, ...]]:
    if K == 2:
        return [(0.15, 0.85), (0.85, 0.15)]
    if K == 3:
        return [(0.15, 0.70, 0.15)]
    if K == 4:
        return [(0.10, 0.40, 0.40, 0.10)]
    return []


def _tail_membership(log_time: np.ndarray, shares: tuple[float, ...], K: int) -> np.ndarray:
    n = len(log_time)
    ranks = _rank_first(log_time)
    cuts = np.round(np.cumsum(shares) * n)
    cuts[-1] = n
    membership = np.zeros(n, dtype=int)
    for idx_k in range(K - 1, -1, -1):
        lo = 0.0 if idx_k == 0 else cuts[idx_k - 1]
        membership[(ranks > lo) & (ranks <= cuts[idx_k])] = idx_k
    return np.clip(membership, 0, K - 1)


def _random_membership(
    log_time: np.ndarray, is_event: np.ndarray, K: int, rng: np.random.Generator
) -> np.ndarray:
    uniq_all = np.unique(log_time)
    if len(uniq_all) < K:
        return _quantile_membership(log_time, K)
    pool = np.unique(log_time[is_event])
    if len(pool) < K + 1:
        pool = uniq_all
    centers = np.sort(rng.choice(pool, size=K, replace=False))
    dists = np.abs(log_time[:, None] - centers[None, :])
    return np.argmin(dists, axis=1).astype(int)


def _soft_posterior(membership: np.ndarray, K: int, softness: float) -> np.ndarray:
    n = len(membership)
    post = np.full((n, K), softness / max(K - 1, 1), dtype=np.float64)
    post[np.arange(n), membership] = 1.0 - softness
    return post


def _collapse_weighted_posterior(
    post_expanded: np.ndarray, weights_int: np.ndarray
) -> np.ndarray:
    n_obs = len(weights_int)
    K = post_expanded.shape[1]
    out = np.empty((n_obs, K), dtype=np.float64)
    pos = 0
    for i in range(n_obs):
        w = int(weights_int[i])
        out[i, :] = np.mean(post_expanded[pos : pos + w, :], axis=0)
        pos += w
    return out


def _split_posterior(
    dist: str,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    prev_obs_params: list[dict[str, float | np.ndarray]],
    prev_posterior: np.ndarray,
    j: int,
    softness: float,
) -> np.ndarray:
    """Split component `j` of a `(K-1)` solution at its median (exact parity with `.sapmSplitPosterior`)."""
    n = len(t1)
    rep_time, _ = _representative_times(censoring_type, t1, t2, event)
    par_j = prev_obs_params[j]

    # Compute per-observation median of component j
    medians = np.empty(n, dtype=np.float64)
    has_vec = any(np.ndim(v) > 0 for v in par_j.values())
    if not has_vec:
        scalar_p = {k: float(v) for k, v in par_j.items()}
        medians[:] = float(flexsurv_ppf(dist, 0.5, scalar_p)[0])
    else:
        for i in range(n):
            row_p = {k: float(v[i] if np.ndim(v) > 0 else v) for k, v in par_j.items()}
            medians[i] = float(flexsurv_ppf(dist, 0.5, row_p)[0])

    lower = np.where(rep_time <= medians, 1.0 - softness, softness)

    if censoring_type in ("right", "counting"):
        assert event is not None
        cens = ~event.astype(bool)
        t_eval = t2 if (censoring_type == "counting" and t2 is not None) else t1
        if np.any(cens):
            sub_p = {k: (v[cens] if np.ndim(v) > 0 else v) for k, v in par_j.items()}
            sf = np.exp(np.clip(flexsurv_eval(dist, t_eval[cens], sub_p)[2], -700.0, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                prob_lo = np.maximum(0.0, (sf - 0.5) / np.maximum(sf, 1e-300))
            lower[cens] = np.clip(prob_lo, softness, 1.0 - softness)
    elif censoring_type == "left":
        assert event is not None
        cens = ~event.astype(bool)
        if np.any(cens):
            sub_p = {k: (v[cens] if np.ndim(v) > 0 else v) for k, v in par_j.items()}
            cdf = np.exp(np.clip(flexsurv_eval(dist, t1[cens], sub_p)[1], -700.0, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                prob_lo = np.minimum(1.0, 0.5 / np.maximum(cdf, 1e-300))
            lower[cens] = np.clip(prob_lo, softness, 1.0 - softness)
    else:  # interval
        assert t2 is not None
        l_fin = np.isfinite(t1)
        r_fin = np.isfinite(t2)
        rc = l_fin & (~r_fin)
        lc = (~l_fin) & r_fin
        if np.any(rc):
            sub_p = {k: (v[rc] if np.ndim(v) > 0 else v) for k, v in par_j.items()}
            sf = np.exp(np.clip(flexsurv_eval(dist, t1[rc], sub_p)[2], -700.0, 0.0))
            prob_lo = np.maximum(0.0, (sf - 0.5) / np.maximum(sf, 1e-300))
            lower[rc] = np.clip(prob_lo, softness, 1.0 - softness)
        if np.any(lc):
            sub_p = {k: (v[lc] if np.ndim(v) > 0 else v) for k, v in par_j.items()}
            cdf = np.exp(np.clip(flexsurv_eval(dist, t2[lc], sub_p)[1], -700.0, 0.0))
            prob_lo = np.minimum(1.0, 0.5 / np.maximum(cdf, 1e-300))
            lower[lc] = np.clip(prob_lo, softness, 1.0 - softness)

    lower = np.where(np.isfinite(lower), lower, 0.5)

    cols = []
    for k_prev in range(prev_posterior.shape[1]):
        if k_prev == j:
            cols.append(prev_posterior[:, j] * lower)
            cols.append(prev_posterior[:, j] * (1.0 - lower))
        else:
            cols.append(prev_posterior[:, k_prev])
    post = np.column_stack(cols)
    post = np.maximum(post, 1e-12)
    post = post / np.sum(post, axis=1, keepdims=True)
    return post


def _build_starts(
    *,
    dist: str,
    components: int,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    weights: np.ndarray,
    start_kmeans: bool,
    start_quantiles: bool,
    start_tails: bool,
    start_split: bool,
    start_random: bool,
    start_random_count: int,
    start_probs: tuple[float, ...],
    previous_obs_params: list[dict[str, float | np.ndarray]] | None,
    previous_posterior: np.ndarray | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Construct all starting posterior matrices (exact parity with `.sapmStarts`)."""
    rep_time, is_ev = _representative_times(censoring_type, t1, t2, event)
    pos_times = rep_time[rep_time > 0.0]
    min_pos = float(np.min(pos_times)) if len(pos_times) > 0 else 1e-6
    log_time_raw = np.log(np.maximum(rep_time, min_pos))

    has_weights = bool(np.any(weights != 1.0))
    weights_int = np.maximum(np.round(weights).astype(int), 1)
    if has_weights:
        log_time = np.repeat(log_time_raw, weights_int)
        is_ev_exp = np.repeat(is_ev, weights_int)
    else:
        log_time = log_time_raw
        is_ev_exp = is_ev

    softnesses = [round(1.0 - p, 15) for p in start_probs]
    starts: list[dict[str, Any]] = []

    def _add_partition(base_name: str, membership: np.ndarray) -> None:
        for p_idx, soft in enumerate(softnesses):
            post = _soft_posterior(membership, components, soft)
            if has_weights:
                post = _collapse_weighted_posterior(post, weights_int)
            name = base_name if p_idx == 0 else f"{base_name}Probability{p_idx + 1}"
            starts.append({"name": name, "posterior": post})

    if start_kmeans:
        rng_km = np.random.default_rng(seed)
        _add_partition("kmeans", _kmeans_1d_membership(log_time, components, rng_km))

    if start_quantiles:
        _add_partition("quantiles", _quantile_membership(log_time, components))

    if start_tails:
        for t_idx, sh in enumerate(_tail_shares(components), start=1):
            _add_partition(f"tails{t_idx}", _tail_membership(log_time, sh, components))

    if start_split and previous_obs_params is not None and previous_posterior is not None:
        for j in range(components - 1):
            for p_idx, soft in enumerate(softnesses):
                post = _split_posterior(
                    dist, censoring_type, t1, t2, event, previous_obs_params, previous_posterior, j, soft
                )
                name = f"split{j + 1}" if p_idx == 0 else f"split{j + 1}Probability{p_idx + 1}"
                starts.append({"name": name, "posterior": post})

    if start_random:
        rng_rand = np.random.default_rng(seed + 1009)
        for r_idx in range(1, max(1, int(start_random_count)) + 1):
            _add_partition(f"random{r_idx}", _random_membership(log_time, is_ev_exp, components, rng_rand))

    return starts


# ---------------------------------------------------------------------------
# Single-Component MLE, EM Warm-Start, Direct Mixture Polish & Hessian
# ---------------------------------------------------------------------------


def _moment_init_component(
    dist: str,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    weights: np.ndarray,
    constraint: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fast moment/quantile initializer for any of the 10 `flexsurv` families."""
    spec = DIST_SPECS[dist]
    rep, is_ev = _representative_times(censoring_type, t1, t2, event)
    pos = rep[np.isfinite(rep) & (rep > 0.0)]
    min_pos = float(np.min(pos)) if len(pos) > 0 else 1e-4
    t_pos = np.maximum(np.where(np.isfinite(rep), rep, min_pos), min_pos)
    w = np.maximum(weights, 1e-12)
    w_sum = float(np.sum(w))
    lt = np.log(t_pos)

    # Prefer event times when enough effective events exist for scale/dispersion
    ev_w = w * is_ev.astype(np.float64)
    ev_sum = float(np.sum(ev_w))
    if ev_sum > 2.0:
        m_lt = float(np.sum(ev_w * lt) / ev_sum)
        v_lt = float(np.sum(ev_w * ((lt - m_lt) ** 2)) / ev_sum)
        m_t = float(np.sum(ev_w * t_pos) / ev_sum)
        v_t = float(np.sum(ev_w * ((t_pos - m_t) ** 2)) / ev_sum)
    else:
        m_lt = float(np.sum(w * lt) / w_sum)
        v_lt = float(np.sum(w * ((lt - m_lt) ** 2)) / w_sum)
        m_t = float(np.sum(w * t_pos) / w_sum)
        v_t = float(np.sum(w * ((t_pos - m_t) ** 2)) / w_sum)

    s_lt = max(math.sqrt(max(v_lt, 0.0)), 0.1)
    m_t = max(m_t, 1e-6)

    if dist == "exp":
        # Exact right-censored exponential MLE when applicable
        if censoring_type in ("right", "counting") and ev_sum > 0.0:
            exposure = float(np.sum(w * (t2 - t1 if (censoring_type == "counting" and t2 is not None) else t_pos)))
            rate = max(ev_sum / max(exposure, 1e-6), 1e-8)
        else:
            rate = 1.0 / m_t
        nat = {"rate": rate}
    elif dist == "lnorm":
        nat = {"meanlog": m_lt, "sdlog": s_lt}
    elif dist == "weibull":
        shape = float(np.clip(math.pi / (math.sqrt(6.0) * s_lt), 0.15, 20.0))
        scale = math.exp(np.clip(m_lt + 0.5772156649 / shape, -30.0, 30.0))
        nat = {"shape": shape, "scale": scale}
    elif dist == "llogis":
        shape = float(np.clip(math.pi / (math.sqrt(3.0) * s_lt), 0.2, 20.0))
        scale = math.exp(np.clip(m_lt, -30.0, 30.0))
        nat = {"shape": shape, "scale": scale}
    elif dist == "gamma":
        shape = float(np.clip((m_t * m_t) / max(v_t, 1e-6 * m_t * m_t), 0.2, 30.0))
        rate = shape / m_t
        nat = {"shape": shape, "rate": rate}
    elif dist == "gompertz":
        rate = max(ev_sum / max(float(np.sum(w * t_pos)), 1e-6), 1e-8) if ev_sum > 0.0 else 1.0 / m_t
        nat = {"shape": 0.0, "rate": rate}
    elif dist == "gengamma":
        nat = {"mu": m_lt, "sigma": s_lt, "Q": 0.001}
    elif dist == "gengamma.orig":
        shape = float(np.clip(math.pi / (math.sqrt(6.0) * s_lt), 0.2, 10.0))
        nat = {"shape": shape, "scale": math.exp(np.clip(m_lt, -30.0, 30.0)), "k": 1.0}
    elif dist == "genf":
        nat = {"mu": m_lt, "sigma": s_lt, "Q": 0.001, "P": 0.5}
    elif dist == "genf.orig":
        nat = {"mu": m_lt, "sigma": s_lt, "s1": 2.0, "s2": 2.0}
    else:
        raise ValueError(f"Unknown distribution: {dist}")

    u = _natural_dict_to_u(spec, nat)
    if constraint is not None:
        u = _project_feasible(u, spec, 1, constraint)
    return u


def _safe_box_bounds(
    spec: DistSpec,
    components: int,
    n_cov: int,
    constraint: dict[str, Any] | None,
) -> list[tuple[float | None, float | None]]:
    """Construct wide safe L-BFGS-B box bounds respecting any spread constraint."""
    n_par = len(spec.pars)
    n_total = components * n_par + (components - 1) + components * n_cov
    lo_c, hi_c, _ = _apply_constraint_bounds(spec, components, n_total, constraint)
    bounds: list[tuple[float | None, float | None]] = []

    for k in range(components):
        for i, par in enumerate(spec.pars):
            idx = k * n_par + i
            tr = spec.transforms[i]
            if tr == "log":
                b_lo = -22.0
                b_hi = 22.0
            else:
                b_lo = -50.0 if par != "Q" else -12.0
                b_hi = 50.0 if par != "Q" else 12.0
            if np.isfinite(lo_c[idx]):
                b_lo = max(b_lo, float(lo_c[idx]))
            if np.isfinite(hi_c[idx]):
                b_hi = min(b_hi, float(hi_c[idx]))
            bounds.append((b_lo, b_hi))

    # Stick-breaking logits
    for _ in range(components - 1):
        bounds.append((-16.0, 16.0))

    # Regression slopes
    for _ in range(components * n_cov):
        bounds.append((-30.0, 30.0))

    return bounds


def _fast_em_bfgs(
    obj_and_grad: Any,
    z0: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    maxiter: int,
    ftol: float,
) -> tuple[np.ndarray, float, bool]:
    """Lightweight pure-NumPy box-projected BFGS for generalized EM M-steps (zero SciPy wrapper overhead)."""
    d = len(z0)
    lo = np.array([-np.inf if b[0] is None else float(b[0]) for b in bounds], dtype=np.float64)
    hi = np.array([np.inf if b[1] is None else float(b[1]) for b in bounds], dtype=np.float64)
    z = np.clip(z0.astype(np.float64, copy=True), lo, hi)
    f, g = obj_and_grad(z)
    if not math.isfinite(f):
        return z, f, False
    H = np.eye(d, dtype=np.float64)
    for _ in range(maxiter):
        # Projected gradient check
        pg = np.where((z <= lo + 1e-12) & (g > 0.0), 0.0, np.where((z >= hi - 1e-12) & (g < 0.0), 0.0, g))
        if float(np.max(np.abs(pg))) <= 1e-6:
            return z, f, True
        p = -(H @ g)
        if float(np.dot(p, g)) >= 0.0:
            p = -g
            H = np.eye(d, dtype=np.float64)
        # Armijo backtracking with box projection
        alpha = 1.0
        accepted = False
        for _ls in range(12):
            z_new = np.clip(z + alpha * p, lo, hi)
            s = z_new - z
            slope = float(np.dot(g, s))
            if slope >= 0.0:
                if _ls == 0:
                    p = -g
                    H = np.eye(d, dtype=np.float64)
                    continue
                break
            f_new, g_new = obj_and_grad(z_new)
            if math.isfinite(f_new) and f_new <= f + 1e-4 * slope:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return z, f, False
        df = f - f_new
        y = g_new - g
        sy = float(np.dot(s, y))
        z, f, g = z_new, f_new, g_new
        if df <= ftol * max(1.0, abs(f)):
            return z, f, True
        if sy > 1e-12 * float(np.dot(s, s)) ** 0.5 * float(np.dot(y, y)) ** 0.5:
            rho = 1.0 / sy
            Hy = H @ y
            H = H + (sy + float(np.dot(y, Hy))) * (rho * rho) * np.outer(s, s) - rho * (
                np.outer(Hy, s) + np.outer(s, Hy)
            )
    return z, f, True


def _fit_single_component_mle(
    dist: str,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    X: np.ndarray,
    weights: np.ndarray,
    *,
    init_u: np.ndarray | None = None,
    init_beta: np.ndarray | None = None,
    constraint: dict[str, Any] | None = None,
    fixed_dict: Mapping[str, float] | None = None,
    maxiter: int = 500,
    ftol: float = 1e-12,
    polish_bfgs: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Fit a single parametric component with case/EM weights; returns `(u, beta, loglik, converged)`."""
    spec = DIST_SPECS[dist]
    n_par = len(spec.pars)
    n_cov = X.shape[1]

    # Exclude right-censored-at-0 uninformative rows from component fit
    informative = np.ones(len(t1), dtype=bool)
    if censoring_type == "right" and event is not None:
        informative = ~((t1 == 0.0) & (~event.astype(bool)))
    elif censoring_type == "interval" and t2 is not None:
        informative = ~(np.isfinite(t1) & (t1 == 0.0) & (~np.isfinite(t2)))

    t1_f = t1[informative]
    t2_f = t2[informative] if t2 is not None else None
    ev_f = event[informative] if event is not None else None
    X_f = X[informative]
    w_f = np.maximum(weights[informative], 1e-12)
    w_sum = float(np.sum(w_f))

    if init_u is None:
        u0 = _moment_init_component(dist, censoring_type, t1_f, t2_f, ev_f, w_f, constraint)
    else:
        u0 = init_u.copy()
    if init_beta is None:
        b0 = np.zeros(n_cov, dtype=np.float64)
    else:
        b0 = init_beta.copy()

    full0 = np.concatenate([u0, b0])
    fixed_map: dict[int, float] = {}
    if fixed_dict:
        for par, val in fixed_dict.items():
            if par in spec.pars:
                idx = spec.pars.index(par)
                fixed_map[idx] = float(param_to_unconstrained(val, spec.transforms[idx]))
                full0[idx] = fixed_map[idx]

    if constraint is not None:
        full0 = _project_feasible(full0, spec, 1, constraint)
        for idx, fval in fixed_map.items():
            full0[idx] = fval

    free_idx = [i for i in range(n_par + n_cov) if i not in fixed_map]

    def _expand(z: np.ndarray) -> np.ndarray:
        vec = full0.copy()
        if free_idx:
            vec[free_idx] = z
        return vec

    def _eval_ll(vec: np.ndarray) -> float:
        obs_p = _component_obs_params(spec, vec[:n_par], vec[n_par:], X_f)
        ll = _fast_censored_ll(dist, obs_p, censoring_type, t1=t1_f, t2=t2_f, event=ev_f)
        tot = float(np.sum(w_f * ll))
        return tot if math.isfinite(tot) else -1e30

    if not free_idx:
        return full0[:n_par], full0[n_par:], _eval_ll(full0), True

    # Closed-form M-step fast paths when no covariates and no fixed parameters
    if n_cov == 0 and not fixed_map and ev_f is not None:
        ev_b = ev_f.astype(bool)
        if dist == "exp" and censoring_type in ("right", "counting") and constraint is None:
            ev_w = float(np.sum(w_f[ev_b]))
            exposure = float(
                np.sum(w_f * (t2_f - t1_f if (censoring_type == "counting" and t2_f is not None) else np.maximum(t1_f, 0.0)))
            )
            if ev_w > 0.0 and exposure > 0.0:
                u_cf = np.array([math.log(np.clip(ev_w / exposure, 1e-10, 1e10))], dtype=np.float64)
                return u_cf, np.zeros(0, dtype=np.float64), _eval_ll(u_cf), True
        elif dist == "lnorm" and censoring_type in ("right", "left") and bool(np.all(ev_b)) and bool(np.all(t1_f > 0.0)):
            lt = np.log(t1_f)
            mu_cf = float(np.sum(w_f * lt) / w_sum)
            var_cf = float(np.sum(w_f * ((lt - mu_cf) ** 2)) / w_sum)
            sd_cf = max(math.sqrt(max(var_cf, 1e-24)), 1e-10)
            u_cf = np.array([mu_cf, math.log(sd_cf)], dtype=np.float64)
            if constraint is not None:
                u_cf = _project_feasible(u_cf, spec, 1, constraint)
            return u_cf, np.zeros(0, dtype=np.float64), _eval_ll(u_cf), True

    def _obj(z: np.ndarray) -> float:
        ll = _eval_ll(_expand(z))
        return -ll / max(w_sum, 1.0)

    use_analytic_grad = (
        dist in _ANALYTIC_GRAD_DISTS
        and censoring_type in ("right", "left")
        and ev_f is not None
        and len(t1_f) > 0
        and bool(np.all(t1_f > 0.0))
    )
    if use_analytic_grad:
        assert ev_f is not None
        ev_b_f = ev_f.astype(bool)
        cens_b_f = ~ev_b_f
        has_ev_f = bool(np.any(ev_b_f))
        has_cens_f = bool(np.any(cens_b_f))
        is_right_f = censoring_type == "right"
        lt_f = np.log(t1_f)
        loc_idx_f = spec.pars.index(spec.location)
        inv_w = 1.0 / max(w_sum, 1.0)
        free_idx_arr = np.asarray(free_idx, dtype=np.intp)

        def _obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            vec = _expand(z)
            ll_v, g_v = _component_ll_and_grad(
                dist,
                vec[:n_par],
                vec[n_par:],
                X_f,
                is_right=is_right_f,
                t1=t1_f,
                lt=lt_f,
                ev_b=ev_b_f,
                cens_b=cens_b_f,
                has_ev=has_ev_f,
                has_cens=has_cens_f,
            )
            tot = float(np.sum(w_f * ll_v))
            if not math.isfinite(tot):
                return 1e30, np.zeros(len(free_idx), dtype=np.float64)
            g_u = (w_f[:, None] * g_v).sum(axis=0)
            if n_cov > 0:
                g_b = X_f.T @ (w_f * g_v[:, loc_idx_f])
                g_full = np.concatenate([g_u, g_b])
            else:
                g_full = g_u
            g_free = -g_full[free_idx_arr] * inv_w
            if not np.all(np.isfinite(g_free)):
                g_free = np.where(np.isfinite(g_free), g_free, 0.0)
            return -tot * inv_w, g_free

    all_bounds = _safe_box_bounds(spec, 1, n_cov, constraint)
    free_bounds = [all_bounds[i] for i in free_idx]
    z0 = full0[free_idx].copy()
    for pos, (lo_b, hi_b) in enumerate(free_bounds):
        if lo_b is not None and z0[pos] < lo_b:
            z0[pos] = lo_b
        if hi_b is not None and z0[pos] > hi_b:
            z0[pos] = hi_b

    if use_analytic_grad and not polish_bfgs:
        best_z, best_fun, conv = _fast_em_bfgs(
            _obj_and_grad, z0, free_bounds, maxiter=maxiter, ftol=ftol
        )
    else:
        res = optimize.minimize(
            _obj_and_grad if use_analytic_grad else _obj,
            z0,
            method="L-BFGS-B",
            jac=use_analytic_grad,
            bounds=free_bounds,
            options={"maxiter": maxiter, "ftol": ftol, "gtol": 1e-7},
        )
        best_z = res.x.copy()
        best_fun = float(res.fun)
        conv = bool(res.success)

        # Polish with BFGS when unconstrained and not cleanly converged
        if polish_bfgs and constraint is None and (not conv or best_fun > 1e10):
            res2 = optimize.minimize(
                _obj_and_grad if use_analytic_grad else _obj,
                best_z,
                method="BFGS",
                jac=use_analytic_grad,
                options={"maxiter": maxiter, "gtol": 1e-7},
            )
            if math.isfinite(float(res2.fun)) and float(res2.fun) < best_fun:
                best_z = res2.x.copy()
                best_fun = float(res2.fun)
                conv = bool(res2.success)

    vec = _expand(best_z)
    if constraint is not None:
        vec = _project_feasible(vec, spec, 1, constraint)
        for idx, fval in fixed_map.items():
            vec[idx] = fval
    ll_final = _eval_ll(vec)
    return vec[:n_par], vec[n_par:], ll_final, conv


def _component_order(spec: DistSpec, u_list: Sequence[np.ndarray]) -> list[int]:
    """Canonical ascending order by baseline median lifetime (tie-break by natural params)."""
    K = len(u_list)
    keys = []
    for k in range(K):
        nat = _u_to_natural_dict(spec, u_list[k])
        med = float(flexsurv_ppf(spec.name, 0.5, nat)[0])
        if not math.isfinite(med):
            med = float("inf")
        keys.append((med, *[float(nat[p]) for p in spec.pars], k))
    keys.sort()
    return [item[-1] for item in keys]


def _run_em(
    *,
    dist: str,
    components: int,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    X: np.ndarray,
    weights: np.ndarray,
    init_posterior: np.ndarray,
    iterations: int,
    constraint: dict[str, Any] | None,
    fixed_by_comp: list[dict[str, float]],
) -> list[dict[str, Any]]:
    """Generalized EM warm-start returning states after iteration 1 and last valid iteration."""
    spec = DIST_SPECS[dist]
    # For counting censoring, EM runs on untruncated (t2, event) as warm-start (matching R)
    em_type = "right" if censoring_type == "counting" else censoring_type
    em_t1 = t2 if (censoring_type == "counting" and t2 is not None) else t1
    em_t2 = None if censoring_type == "counting" else t2

    w_total = float(np.sum(weights))
    posterior = init_posterior.copy()
    probs = np.sum(posterior * weights[:, None], axis=0) / w_total
    probs = np.clip(probs, 1e-8, 1.0)
    probs = probs / np.sum(probs)

    prev_u: list[np.ndarray] | None = None
    prev_beta: list[np.ndarray] | None = None
    prev_ll_mat: np.ndarray | None = None
    prev_loglik = -float("inf")
    first_state: dict[str, Any] | None = None
    last_state: dict[str, Any] | None = None

    for it in range(1, max(1, int(iterations)) + 1):
        jasp.check_cancelled()
        new_u: list[np.ndarray] = []
        new_beta: list[np.ndarray] = []
        new_obs_params: list[dict[str, float | np.ndarray]] = []
        failed = False

        m_maxiter = 15 if it == 1 else 6
        m_ftol = 1e-6 if it == 1 else 1e-5
        for k in range(components):
            wk = posterior[:, k] * weights
            try:
                uk, bk, _, _ = _fit_single_component_mle(
                    dist,
                    em_type,
                    em_t1,
                    em_t2,
                    event,
                    X,
                    wk,
                    init_u=None if prev_u is None else prev_u[k],
                    init_beta=None if prev_beta is None else prev_beta[k],
                    constraint=constraint,
                    fixed_dict=fixed_by_comp[k],
                    maxiter=m_maxiter,
                    ftol=m_ftol,
                    polish_bfgs=False,
                )
            except Exception:
                failed = True
                break
            if not (np.all(np.isfinite(uk)) and np.all(np.isfinite(bk))):
                failed = True
                break
            new_u.append(uk)
            new_beta.append(bk)
            new_obs_params.append(_component_obs_params(spec, uk, bk, X))

        if failed:
            if prev_u is None:
                return []
            break

        new_ll_mat = _mixture_component_loglik_matrix(
            dist, new_obs_params, em_type, t1=em_t1, t2=em_t2, event=event, include_truncation=False
        )

        # Generalized EM monotonicity guard per component
        if prev_u is not None and prev_beta is not None and prev_ll_mat is not None:
            for k in range(components):
                rel = posterior[:, k] > 0.0
                old_c = float(np.sum(posterior[rel, k] * weights[rel] * prev_ll_mat[rel, k]))
                new_c = float(np.sum(posterior[rel, k] * weights[rel] * new_ll_mat[rel, k]))
                if math.isfinite(old_c) and ((not math.isfinite(new_c)) or new_c < old_c):
                    new_u[k] = prev_u[k]
                    new_beta[k] = prev_beta[k]
                    new_ll_mat[:, k] = prev_ll_mat[:, k]

        log_p = np.log(np.maximum(probs, 1e-300))
        joint = new_ll_mat + log_p[None, :]
        marginal = _logsumexp_rows(joint)
        new_loglik = float(np.sum(weights * marginal))
        if not math.isfinite(new_loglik):
            if prev_u is None:
                return []
            break
        if it > 1 and new_loglik < prev_loglik - 1e-6 * abs(prev_loglik):
            break

        if it > 1 and prev_u is not None:
            max_du = max(float(np.max(np.abs(nu - pu))) for nu, pu in zip(new_u, prev_u))
        else:
            max_du = float("inf")

        prev_u = new_u
        prev_beta = new_beta
        prev_ll_mat = new_ll_mat
        with np.errstate(under="ignore"):
            posterior = np.exp(joint - marginal[:, None])
        posterior = posterior / np.maximum(np.sum(posterior, axis=1, keepdims=True), 1e-300)
        probs = np.sum(posterior * weights[:, None], axis=0) / w_total
        probs = np.clip(probs, 1e-8, 1.0)
        probs = probs / np.sum(probs)

        state = {
            "iteration": it,
            "u_list": [u.copy() for u in prev_u],
            "beta_list": [b.copy() for b in prev_beta],
            "probs": probs.copy(),
        }
        if it == 1:
            first_state = state
        last_state = state

        if (
            math.isfinite(prev_loglik)
            and (
                abs(new_loglik - prev_loglik) < 1e-5 * max(1.0, abs(new_loglik))
                or max_du < 1e-3
            )
        ):
            break
        prev_loglik = new_loglik

    out: list[dict[str, Any]] = []
    if first_state is not None:
        out.append(first_state)
    if last_state is not None and (first_state is None or last_state["iteration"] != first_state["iteration"]):
        out.append(last_state)
    return out


def _numerical_hessian(fn: Any, x: np.ndarray) -> np.ndarray:
    """High-accuracy central-difference Hessian of scalar `fn(x)`."""
    p = len(x)
    H = np.zeros((p, p), dtype=np.float64)
    if p == 0:
        return H
    h = 1e-4 * np.maximum(np.abs(x), 1.0)
    f0 = float(fn(x))
    for i in range(p):
        ei = np.zeros(p, dtype=np.float64)
        ei[i] = h[i]
        f_plus = float(fn(x + ei))
        f_minus = float(fn(x - ei))
        H[i, i] = (f_plus - 2.0 * f0 + f_minus) / (h[i] * h[i])
        for j in range(i + 1, p):
            ej = np.zeros(p, dtype=np.float64)
            ej[j] = h[j]
            f_pp = float(fn(x + ei + ej))
            f_pm = float(fn(x + ei - ej))
            f_mp = float(fn(x - ei + ej))
            f_mm = float(fn(x - ei - ej))
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val
    return 0.5 * (H + H.T)


def _hessian_diagnostics(H: np.ndarray) -> tuple[bool | None, bool, np.ndarray | None]:
    """Return `(is_pd, is_singular, cov_matrix)` from observed negative log-likelihood Hessian."""
    p = H.shape[0]
    if p == 0:
        return True, False, np.zeros((0, 0), dtype=np.float64)
    if not np.all(np.isfinite(H)):
        return None, True, None
    H_sym = 0.5 * (H + H.T)
    try:
        eigs = np.linalg.eigvalsh(H_sym)
    except np.linalg.LinAlgError:
        return None, True, None
    if not np.all(np.isfinite(eigs)):
        return None, True, None

    is_pd = bool(np.min(eigs) > 0.0)
    diag = np.diag(H_sym)
    if np.any(diag <= 0.0):
        return is_pd, True, None
    scales = np.sqrt(diag)
    norm_H = H_sym / np.outer(scales, scales)
    if not np.all(np.isfinite(norm_H)):
        return is_pd, True, None
    try:
        norm_eigs = np.linalg.eigvalsh(norm_H)
    except np.linalg.LinAlgError:
        return is_pd, True, None
    eps = np.finfo(float).eps
    is_singular = bool(np.min(norm_eigs) <= p * eps * max(1.0, float(np.max(np.abs(norm_eigs)))))
    if not is_pd or is_singular:
        return is_pd, is_singular, None
    try:
        cov = np.linalg.inv(H_sym)
        if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) < 0.0):
            return is_pd, True, None
        cov = 0.5 * (cov + cov.T)
        return True, False, cov
    except np.linalg.LinAlgError:
        return is_pd, True, None


def _fit_mixture_core(
    *,
    dist: str,
    components: int,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    X: np.ndarray,
    cov_names: list[str],
    weights: np.ndarray,
    fixed_params: tuple[tuple[int, str, float], ...],
    constrain_spread: bool,
    spread_type: str,
    min_sd: float,
    min_sd_rel: float,
    start_kmeans: bool,
    start_quantiles: bool,
    start_tails: bool,
    start_split: bool,
    start_random: bool,
    start_random_count: int,
    start_probs: tuple[float, ...],
    em_iterations: int,
    seed: int,
    previous_fit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full K-component mixture estimation engine (1-component exact MLE or multi-start EM + L-BFGS-B/BFGS)."""
    spec = DIST_SPECS[dist]
    n_obs = len(t1)
    n_par = len(spec.pars)
    n_cov = X.shape[1]
    n_total = components * n_par + (components - 1) + components * n_cov
    w_total = float(np.sum(weights))
    _, is_ev = _representative_times(censoring_type, t1, t2, event)

    # Map fixed parameters per component and full parameter index
    fixed_by_comp: list[dict[str, float]] = [{} for _ in range(components)]
    fixed_full: dict[int, float] = {}
    for comp_idx, par, val in fixed_params:
        if 0 <= comp_idx < components and par in spec.pars:
            fixed_by_comp[comp_idx][par] = float(val)
            p_i = spec.pars.index(par)
            fixed_full[comp_idx * n_par + p_i] = float(param_to_unconstrained(val, spec.transforms[p_i]))

    # Resolve minimum spread constraint (if enabled)
    reference_sd: float | None = None
    if constrain_spread and spread_type == "relative":
        u_ref, _, _, conv_ref = _fit_single_component_mle(
            dist,
            censoring_type,
            t1,
            t2,
            event,
            X,
            weights,
            constraint=None,
            fixed_dict=fixed_by_comp[0],
        )
        if conv_ref:
            reference_sd = _dist_log_time_sd(dist, _u_to_natural_dict(spec, u_ref))
    constraint = _build_constraint_spec(
        dist, constrain_spread, spread_type, min_sd, min_sd_rel, reference_sd
    )

    # Validate any fixed parameter against active constraint
    if constraint is not None:
        c_par = constraint["parameter"]
        for comp_idx, fdict in enumerate(fixed_by_comp):
            if c_par in fdict:
                fv = fdict[c_par]
                b = constraint["naturalBound"]
                if (constraint["direction"] == "lower" and fv < b - 1e-12) or (
                    constraint["direction"] == "upper" and fv > b + 1e-12
                ):
                    raise ValueError(
                        f"Fixed value for '{c_par}' in component {comp_idx + 1} violates the minimum spread constraint."
                    )

    free_idx = [i for i in range(n_total) if i not in fixed_full]
    fixed_indices = set(fixed_full.keys())
    has_user_fixed = len(fixed_indices) > 0

    def _expand(z: np.ndarray, base_vec: np.ndarray) -> np.ndarray:
        vec = base_vec.copy()
        if free_idx:
            vec[free_idx] = z
        for idx, fval in fixed_full.items():
            vec[idx] = fval
        return vec

    def _eval_full_ll(vec: np.ndarray) -> float:
        u_list, alpha, beta_list = _unpack_mixture_vector(vec, spec, components, n_cov)
        log_p = _stick_breaking_log_probs(alpha)
        obs_p = [_component_obs_params(spec, u_list[k], beta_list[k], X) for k in range(components)]
        ll = _mixture_loglik_per_obs(
            dist, obs_p, log_p, censoring_type, t1=t1, t2=t2, event=event
        )
        tot = float(np.sum(weights * ll))
        return tot if math.isfinite(tot) else -1e30

    # --- Special fast path: K = 1 ---
    if components == 1:
        u1, b1, ll1, conv1 = _fit_single_component_mle(
            dist,
            censoring_type,
            t1,
            t2,
            event,
            X,
            weights,
            constraint=constraint,
            fixed_dict=fixed_by_comp[0],
            maxiter=1000,
        )
        theta = _pack_mixture_vector([u1], np.zeros(0), [b1])
        ll1 = _eval_full_ll(theta)
        c_info = _check_constraint_status(theta, spec, 1, constraint, fixed_indices)
        if c_info is not None and not c_info["feasible"]:
            raise ValueError(
                "The fitted parameters do not satisfy the minimum log-time standard deviation."
            )

        if c_info is not None and c_info["active"]:
            hess_pd, cov_free, hess_warn = None, None, False
        else:
            def _nll_free(z: np.ndarray) -> float:
                return -_eval_full_ll(_expand(z, theta))

            H = _numerical_hessian(_nll_free, theta[free_idx])
            hess_pd, is_sing, cov_free = _hessian_diagnostics(H)
            hess_warn = (not is_true(hess_pd)) or is_sing or cov_free is None

        full_cov = _embed_full_cov(cov_free, free_idx, n_total)
        df = len(free_idx)
        aic = -2.0 * ll1 + 2.0 * df
        bic = -2.0 * ll1 + math.log(max(w_total, 1.0)) * df
        return {
            "dist": dist,
            "components": 1,
            "theta": theta,
            "free_idx": free_idx,
            "fixed_indices": sorted(fixed_indices),
            "cov_free": cov_free,
            "cov_full": full_cov,
            "loglik": ll1,
            "df": df,
            "aic": aic,
            "bic": bic,
            "n_obs": n_obs,
            "n_eff": w_total,
            "converged": conv1,
            "hessian_pd": hess_pd,
            "hessian_warning": hess_warn,
            "constraint": c_info,
            "posterior": np.ones((n_obs, 1), dtype=np.float64),
            "cov_names": cov_names,
            "diagnostics": None,
        }

    # --- K >= 2: Multi-start EM + Direct MLE polish ---
    prev_obs_params: list[dict[str, float | np.ndarray]] | None = None
    prev_post: np.ndarray | None = None
    if start_split:
        if previous_fit is None:
            try:
                previous_fit = _fit_mixture_core(
                    dist=dist,
                    components=components - 1,
                    censoring_type=censoring_type,
                    t1=t1,
                    t2=t2,
                    event=event,
                    X=X,
                    cov_names=cov_names,
                    weights=weights,
                    fixed_params=tuple(fp for fp in fixed_params if fp[0] < components - 1),
                    constrain_spread=constrain_spread,
                    spread_type=spread_type,
                    min_sd=min_sd,
                    min_sd_rel=min_sd_rel,
                    start_kmeans=start_kmeans,
                    start_quantiles=start_quantiles,
                    start_tails=start_tails,
                    start_split=start_split,
                    start_random=start_random,
                    start_random_count=start_random_count,
                    start_probs=start_probs,
                    em_iterations=em_iterations,
                    seed=seed,
                    previous_fit=None,
                )
            except Exception:
                previous_fit = None
        if previous_fit is not None:
            pu_l, _, pb_l = _unpack_mixture_vector(
                previous_fit["theta"], spec, components - 1, n_cov
            )
            prev_obs_params = [_component_obs_params(spec, pu_l[k], pb_l[k], X) for k in range(components - 1)]
            prev_post = previous_fit["posterior"]

    starts = _build_starts(
        dist=dist,
        components=components,
        censoring_type=censoring_type,
        t1=t1,
        t2=t2,
        event=event,
        weights=weights,
        start_kmeans=start_kmeans,
        start_quantiles=start_quantiles,
        start_tails=start_tails,
        start_split=start_split,
        start_random=start_random,
        start_random_count=start_random_count,
        start_probs=start_probs,
        previous_obs_params=prev_obs_params,
        previous_posterior=prev_post,
        seed=seed,
    )
    if not starts:
        raise ValueError("No starting values could be constructed for the mixture model.")

    all_bounds = _safe_box_bounds(spec, components, n_cov, constraint)
    free_bounds = [all_bounds[i] for i in free_idx]
    use_mix_grad = (
        dist in _ANALYTIC_GRAD_DISTS
        and censoring_type in ("right", "left")
        and event is not None
        and n_obs > 0
        and bool(np.all(t1 > 0.0))
    )
    if use_mix_grad:
        assert event is not None
        mix_ev_b = event.astype(bool)
        mix_cens_b = ~mix_ev_b
        mix_has_ev = bool(np.any(mix_ev_b))
        mix_has_cens = bool(np.any(mix_cens_b))
        mix_is_right = censoring_type == "right"
        mix_lt = np.log(t1)
        mix_loc_idx = spec.pars.index(spec.location)
        mix_inv_w = 1.0 / max(w_total, 1.0)
        mix_free_arr = np.asarray(free_idx, dtype=np.intp)
        mix_n_w = components - 1

    candidates: list[dict[str, Any]] = []
    failed_attempts = 0
    succeeded_start_names: set[str] = set()
    em_cache: dict[bytes, list[dict[str, Any]]] = {}
    polish_entries: list[tuple[np.ndarray, np.ndarray, bool]] = []

    def _lookup_polished(z0_vec: np.ndarray) -> tuple[np.ndarray, bool] | None:
        for z_prev, z_opt_prev, conv_prev in polish_entries:
            if float(np.max(np.abs(z0_vec - z_prev))) < 2e-2:
                return z_opt_prev, conv_prev
        return None

    for start in starts:
        jasp.check_cancelled()
        post_key = np.ascontiguousarray(start["posterior"], dtype=np.float64).tobytes()
        if post_key in em_cache:
            states = em_cache[post_key]
        else:
            states = _run_em(
                dist=dist,
                components=components,
                censoring_type=censoring_type,
                t1=t1,
                t2=t2,
                event=event,
                X=X,
                weights=weights,
                init_posterior=start["posterior"],
                iterations=em_iterations,
                constraint=constraint,
                fixed_by_comp=fixed_by_comp,
            )
            em_cache[post_key] = states
        if not states:
            failed_attempts += 1
            continue

        # Polish converged EM basin (`last_state`) first; fall back to `first_state` only if needed
        ordered_states = list(reversed(states))
        for st_pos, state in enumerate(ordered_states):
            jasp.check_cancelled()
            u_list = state["u_list"]
            b_list = state["beta_list"]
            probs = state["probs"]
            if not has_user_fixed:
                ord_idx = _component_order(spec, u_list)
                u_list = [u_list[i] for i in ord_idx]
                b_list = [b_list[i] for i in ord_idx]
                probs = probs[ord_idx]

            alpha0 = _probs_to_stick_logits(probs)
            theta0 = _pack_mixture_vector(u_list, alpha0, b_list)
            if constraint is not None:
                theta0 = _project_feasible(theta0, spec, components, constraint)
            for idx, fval in fixed_full.items():
                theta0[idx] = fval

            z0 = theta0[free_idx].copy()
            for pos, (lo_b, hi_b) in enumerate(free_bounds):
                if lo_b is not None and z0[pos] < lo_b:
                    z0[pos] = lo_b
                if hi_b is not None and z0[pos] > hi_b:
                    z0[pos] = hi_b

            cached = _lookup_polished(z0)
            if cached is not None:
                z_opt, conv = cached
            else:
                def _obj_mix(z: np.ndarray, _base: np.ndarray = theta0) -> float:
                    ll = _eval_full_ll(_expand(z, _base))
                    return -ll / max(w_total, 1.0)

                if use_mix_grad:
                    def _obj_mix_and_grad(
                        z: np.ndarray, _base: np.ndarray = theta0
                    ) -> tuple[float, np.ndarray]:
                        vec = _expand(z, _base)
                        u_l, a_v, b_l = _unpack_mixture_vector(vec, spec, components, n_cov)
                        log_p = _stick_breaking_log_probs(a_v)
                        ll_mat = np.empty((n_obs, components), dtype=np.float64)
                        g_comps: list[np.ndarray] = []
                        for k in range(components):
                            ll_k, g_k = _component_ll_and_grad(
                                dist,
                                u_l[k],
                                b_l[k],
                                X,
                                is_right=mix_is_right,
                                t1=t1,
                                lt=mix_lt,
                                ev_b=mix_ev_b,
                                cens_b=mix_cens_b,
                                has_ev=mix_has_ev,
                                has_cens=mix_has_cens,
                            )
                            ll_mat[:, k] = ll_k
                            g_comps.append(g_k)
                        joint = ll_mat + log_p[None, :]
                        marginal = _logsumexp_rows(joint)
                        tot = float(np.sum(weights * marginal))
                        if not math.isfinite(tot):
                            return 1e30, np.zeros(len(free_idx), dtype=np.float64)
                        with np.errstate(under="ignore", invalid="ignore"):
                            gamma = np.exp(joint - marginal[:, None])
                        w_gamma = weights[:, None] * gamma
                        g_full = np.empty(n_total, dtype=np.float64)
                        pos_g = 0
                        for k in range(components):
                            wg_k = w_gamma[:, k]
                            g_full[pos_g : pos_g + n_par] = (wg_k[:, None] * g_comps[k]).sum(axis=0)
                            pos_g += n_par
                        # Stick-breaking logit gradients
                        W_k = w_gamma.sum(axis=0)
                        v_a = special.expit(np.clip(a_v, -35.0, 35.0))
                        rem_tail = np.cumsum(W_k[::-1])[::-1]
                        g_full[pos_g : pos_g + mix_n_w] = W_k[:-1] * (1.0 - v_a) - rem_tail[1:] * v_a
                        pos_g += mix_n_w
                        if n_cov > 0:
                            for k in range(components):
                                wg_k = w_gamma[:, k]
                                g_full[pos_g : pos_g + n_cov] = X.T @ (wg_k * g_comps[k][:, mix_loc_idx])
                                pos_g += n_cov
                        g_free = -g_full[mix_free_arr] * mix_inv_w
                        if not np.all(np.isfinite(g_free)):
                            g_free = np.where(np.isfinite(g_free), g_free, 0.0)
                        return -tot * mix_inv_w, g_free

                try:
                    res = optimize.minimize(
                        _obj_mix_and_grad if use_mix_grad else _obj_mix,
                        z0,
                        method="L-BFGS-B",
                        jac=use_mix_grad,
                        bounds=free_bounds,
                        options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-8},
                    )
                    z_opt = res.x.copy()
                    f_opt = float(res.fun)
                    conv = bool(res.success)
                    jac_max = float(np.max(np.abs(res.jac))) if res.jac is not None else 1.0

                    # Unconstrained BFGS polish only when L-BFGS-B gradient is not yet tight
                    if constraint is None and ((not conv) or jac_max > 1e-5):
                        res_bfgs = optimize.minimize(
                            _obj_mix_and_grad if use_mix_grad else _obj_mix,
                            z_opt,
                            method="BFGS",
                            jac=use_mix_grad,
                            options={"maxiter": 400, "gtol": 1e-7},
                        )
                        if math.isfinite(float(res_bfgs.fun)) and float(res_bfgs.fun) <= f_opt + 1e-12:
                            z_opt = res_bfgs.x.copy()
                            f_opt = float(res_bfgs.fun)
                            conv = conv or bool(res_bfgs.success)
                    polish_entries.append((z0.copy(), z_opt.copy(), conv))
                except Exception:
                    failed_attempts += 1
                    continue

            theta_opt = _expand(z_opt, theta0)
            if not np.all(np.isfinite(theta_opt)):
                failed_attempts += 1
                continue

            # Canonical ordering after optimization
            u_opt, a_opt, b_opt = _unpack_mixture_vector(theta_opt, spec, components, n_cov)
            log_p_opt = _stick_breaking_log_probs(a_opt)
            probs_opt = np.exp(log_p_opt)
            if not has_user_fixed:
                ord_idx = _component_order(spec, u_opt)
                if ord_idx != list(range(components)):
                    u_opt = [u_opt[i] for i in ord_idx]
                    b_opt = [b_opt[i] for i in ord_idx]
                    probs_opt = probs_opt[ord_idx]
                    a_opt = _probs_to_stick_logits(probs_opt)
                    theta_opt = _pack_mixture_vector(u_opt, a_opt, b_opt)
                    log_p_opt = _stick_breaking_log_probs(a_opt)

            ll_opt = _eval_full_ll(theta_opt)
            if not math.isfinite(ll_opt):
                failed_attempts += 1
                continue

            # Check feasibility when constrained
            if constraint is not None:
                c_stat = _check_constraint_status(theta_opt, spec, components, constraint, fixed_indices)
                if c_stat is None or not c_stat["feasible"]:
                    failed_attempts += 1
                    continue

            obs_p_opt = [_component_obs_params(spec, u_opt[k], b_opt[k], X) for k in range(components)]
            post_opt = _mixture_posterior(
                dist, obs_p_opt, log_p_opt, censoring_type, t1=t1, t2=t2, event=event
            )
            ess = np.sum(post_opt * weights[:, None], axis=0)
            ev_ess = np.sum(post_opt[is_ev, :] * weights[is_ev, None], axis=0) if np.any(is_ev) else np.zeros(components)

            # Candidate degeneracy diagnostics (exact parity with `.sapmCandidateDiagnostics`)
            log_iqrs: list[float] = []
            for k in range(components):
                nat_k = _u_to_natural_dict(spec, u_opt[k])
                q25 = float(flexsurv_ppf(dist, 0.25, nat_k)[0])
                q75 = float(flexsurv_ppf(dist, 0.75, nat_k)[0])
                if math.isfinite(q25) and math.isfinite(q75) and q25 > 0.0 and q75 > q25:
                    log_iqrs.append(math.log(q75) - math.log(q25))
            log_iqr_ratio = (
                min(log_iqrs) / max(log_iqrs)
                if len(log_iqrs) > 1 and max(log_iqrs) > 0.0
                else float("nan")
            )

            # Diverging non-location log-transformed parameters
            diverging = False
            for k in range(components):
                for p_i, pname in enumerate(spec.pars):
                    if spec.transforms[p_i] == "log" and pname != spec.location:
                        if abs(float(u_opt[k][p_i])) > 15.0:
                            diverging = True

            degenerate = (
                (not np.all(np.isfinite(ess)))
                or float(np.min(ess)) < 3.0
                or (math.isfinite(log_iqr_ratio) and log_iqr_ratio < 0.01)
                or diverging
                or (not conv)
            )

            succeeded_start_names.add(start["name"])
            candidates.append(
                {
                    "start": start["name"],
                    "iteration": state["iteration"],
                    "theta": theta_opt,
                    "loglik": ll_opt,
                    "converged": conv,
                    "degenerate": degenerate,
                    "posterior": post_opt,
                    "ess": ess,
                    "ev_ess": ev_ess,
                }
            )
            if st_pos == 0 and conv and not degenerate:
                break

    if not candidates:
        raise ValueError("The mixture model could not be estimated from any starting value.")

    # Candidate finalization loop (matching `.sapmFinalizeCandidates`)
    constrained_flag = constraint is not None
    selected_cand: dict[str, Any] | None = None
    selected_cov: np.ndarray | None = None
    selected_hess_pd: bool | None = None
    selected_hess_warn = False

    while True:
        if constrained_flag:
            elig_indices = [i for i, c in enumerate(candidates) if c["converged"]]
            if not elig_indices:
                raise ValueError(
                    "No constrained candidate converged. Try more starting values, a different distribution, or fewer components."
                )
        else:
            non_deg = [i for i, c in enumerate(candidates) if not c["degenerate"]]
            elig_indices = non_deg if non_deg else list(range(len(candidates)))

        best_idx = max(elig_indices, key=lambda i: candidates[i]["loglik"])
        cand = candidates[best_idx]
        theta_best = cand["theta"]

        c_info = _check_constraint_status(theta_best, spec, components, constraint, fixed_indices)
        if c_info is not None and c_info["active"]:
            selected_cand = cand
            selected_cov = None
            selected_hess_pd = None
            selected_hess_warn = False
            break

        def _nll_best(z: np.ndarray, _base: np.ndarray = theta_best) -> float:
            return -_eval_full_ll(_expand(z, _base))

        H = _numerical_hessian(_nll_best, theta_best[free_idx])
        hess_pd, is_sing, cov_free = _hessian_diagnostics(H)

        if (not constrained_flag) and (not cand["degenerate"]) and is_sing:
            # Mark singular candidate degenerate and try next best (matching R!)
            cand["degenerate"] = True
            continue

        selected_cand = cand
        selected_cov = cov_free
        selected_hess_pd = hess_pd
        selected_hess_warn = (not is_true(hess_pd)) or is_sing or (cov_free is None)
        break

    assert selected_cand is not None
    theta_fin = selected_cand["theta"]
    ll_fin = float(selected_cand["loglik"])
    post_fin = selected_cand["posterior"]
    c_info = _check_constraint_status(theta_fin, spec, components, constraint, fixed_indices)

    # Replication & next-best diagnostics
    comparable = [
        c for c in candidates if (c["converged"] if constrained_flag else (not c["degenerate"]))
    ]
    reached_starts = {c["start"] for c in comparable if c["loglik"] > ll_fin - 0.01}
    distinct_lls = [c["loglik"] for c in comparable if c["loglik"] <= ll_fin - 0.01]
    next_best = max(distinct_lls) if distinct_lls else None
    all_degenerate = all(c["degenerate"] for c in candidates)
    deg_count = sum(1 for c in candidates if c["degenerate"])

    # Collapsed & coinciding component checks
    u_fin, a_fin, b_fin = _unpack_mixture_vector(theta_fin, spec, components, n_cov)
    probs_fin = np.exp(_stick_breaking_log_probs(a_fin))
    obs_p_fin = [_component_obs_params(spec, u_fin[k], b_fin[k], X) for k in range(components)]

    collapsed: list[int] = []
    for k in range(components):
        is_col = probs_fin[k] < 1e-3
        for p_i, pname in enumerate(spec.pars):
            if spec.transforms[p_i] == "log" and pname != spec.location and abs(float(u_fin[k][p_i])) > 15.0:
                is_col = True
        if X.shape[1] > 0 and len(b_fin[k]) > 0:
            lin = X @ b_fin[k]
            if (not np.all(np.isfinite(lin))) or float(np.max(np.abs(lin - np.mean(lin)))) > 15.0:
                is_col = True
        if is_col:
            collapsed.append(k + 1)

    # Duplicated / coinciding components (max |F_j(t) - F_k(t)| < 0.01)
    rep_time, _ = _representative_times(censoring_type, t1, t2, event)
    cdf_mat = np.empty((n_obs, components), dtype=np.float64)
    for k in range(components):
        cdf_mat[:, k] = np.exp(np.clip(flexsurv_eval(dist, rep_time, obs_p_fin[k])[1], -700.0, 0.0))
    duplicated_pairs: list[tuple[int, int]] = []
    for j in range(components):
        for k in range(j + 1, components):
            diff = np.abs(cdf_mat[:, j] - cdf_mat[:, k])
            fin_d = diff[np.isfinite(diff)]
            if len(fin_d) > 0 and float(np.max(fin_d)) < 0.01:
                duplicated_pairs.append((j + 1, k + 1))

    full_cov = _embed_full_cov(selected_cov, free_idx, n_total)
    df = len(free_idx)
    aic = -2.0 * ll_fin + 2.0 * df
    bic = -2.0 * ll_fin + math.log(max(w_total, 1.0)) * df
    all_start_names = {s["name"] for s in starts}
    failed_starts_count = len(all_start_names - succeeded_start_names)

    return {
        "dist": dist,
        "components": components,
        "theta": theta_fin,
        "free_idx": free_idx,
        "fixed_indices": sorted(fixed_indices),
        "cov_free": selected_cov,
        "cov_full": full_cov,
        "loglik": ll_fin,
        "df": df,
        "aic": aic,
        "bic": bic,
        "n_obs": n_obs,
        "n_eff": w_total,
        "converged": bool(selected_cand["converged"]),
        "hessian_pd": selected_hess_pd,
        "hessian_warning": selected_hess_warn,
        "constraint": c_info,
        "posterior": post_fin,
        "cov_names": cov_names,
        "diagnostics": {
            "starts": len(starts),
            "failedStarts": failed_starts_count,
            "failedAttempts": failed_attempts,
            "replication": len(reached_starts),
            "nextBest": next_best,
            "degenerate": deg_count,
            "allDegenerate": all_degenerate,
            "selectedDegenerate": bool(selected_cand["degenerate"]),
            "minEss": float(np.min(selected_cand["ess"])),
            "minEvents": float(np.min(selected_cand["ev_ess"])),
            "collapsed": collapsed,
            "duplicated": duplicated_pairs,
        },
    }


def is_true(val: Any) -> bool:
    return val is True


def _embed_full_cov(
    cov_free: np.ndarray | None, free_idx: list[int], n_total: int
) -> np.ndarray | None:
    if cov_free is None:
        return None
    full = np.zeros((n_total, n_total), dtype=np.float64)
    for r_i, fi in enumerate(free_idx):
        for c_i, fj in enumerate(free_idx):
            full[fi, fj] = cov_free[r_i, c_i]
    return full


# ---------------------------------------------------------------------------
# Cached Step Boundary (Loop OUTSIDE Over Subgroup / Distribution / Model / K)
# ---------------------------------------------------------------------------


def _extract_subgroup_arrays(
    df_full: pl.DataFrame,
    *,
    censoring_type: str,
    time_col: str,
    start_col: str,
    end_col: str,
    event_col: str,
    event_indicator: str,
    weights_col: str,
    subgroup_cols: tuple[str, ...],
    subgroup_key: tuple[str, ...] | None,
    predictor_cols: tuple[str, ...],
    time_unit: str | None = None,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Filter valid rows for `(full dataset or subgroup)` and return arrays + kept 0-based indices."""
    n_orig = df_full.height
    keep = np.ones(n_orig, dtype=bool)

    if subgroup_cols:
        if subgroup_key is not None:
            for sc, sval in zip(subgroup_cols, subgroup_key):
                raw_s = col_to_str_list(df_full[sc])
                keep &= np.array([v == sval for v in raw_s], dtype=bool)
        else:
            for sc in subgroup_cols:
                raw_s = col_to_str_list(df_full[sc])
                keep &= np.array([v is not None for v in raw_s], dtype=bool)

    if censoring_type == "interval":
        t1_all = col_to_float_array(df_full[start_col], duration_unit=time_unit)
        t2_all = col_to_float_array(df_full[end_col], duration_unit=time_unit)
        if np.any(np.isposinf(t1_all)) or np.any(np.isneginf(t2_all)):
            raise ValueError(
                "An open interval may use negative infinity for its start or positive infinity for its end, but not the reverse."
            )
        t1_clean = np.where(np.isfinite(t1_all), t1_all, np.nan)
        t2_clean = np.where(np.isfinite(t2_all), t2_all, np.nan)
        keep &= np.isfinite(t1_clean) | np.isfinite(t2_clean)
        ev_all: np.ndarray | None = None
    elif censoring_type == "counting":
        t1_clean = col_to_float_array(df_full[start_col], duration_unit=time_unit)
        t2_clean = col_to_float_array(df_full[end_col], duration_unit=time_unit)
        ev_all = recode_event_indicator(df_full[event_col], event_indicator)
        keep &= np.isfinite(t1_clean) & np.isfinite(t2_clean) & np.isfinite(ev_all)
    else:
        t1_clean = col_to_float_array(df_full[time_col], duration_unit=time_unit)
        t2_clean = None
        ev_all = recode_event_indicator(df_full[event_col], event_indicator)
        keep &= np.isfinite(t1_clean) & np.isfinite(ev_all)

    if weights_col:
        w_all = col_to_float_array(df_full[weights_col])
        keep &= np.isfinite(w_all)
    else:
        w_all = np.ones(n_orig, dtype=np.float64)

    for pcol in predictor_cols:
        if pcol not in df_full.columns:
            continue
        ser = df_full[pcol]
        if ser.dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean):
            raw_p = col_to_str_list(ser)
            keep &= np.array([v is not None for v in raw_p], dtype=bool)
        else:
            arr_p = col_to_float_array(ser)
            keep &= np.isfinite(arr_p)

    kept_idx = np.nonzero(keep)[0]
    if len(kept_idx) == 0:
        raise ValueError("No observations remain after excluding missing values.")

    df_sub = df_full[kept_idx.tolist()]
    t1 = t1_clean[kept_idx]
    t2 = t2_clean[kept_idx] if t2_clean is not None else None
    ev = ev_all[kept_idx] if ev_all is not None else None
    w = w_all[kept_idx]

    # Validation checks
    if weights_col:
        if not is_whole_number(w):
            raise ValueError("The weights variable must be an integer.")
        if np.any(w < 1.0):
            raise ValueError("The weights variable must be positive.")

    if censoring_type == "interval":
        assert t2 is not None
        if np.any(t1[np.isfinite(t1)] < 0.0) or np.any(t2[np.isfinite(t2)] < 0.0):
            raise ValueError("Survival times must be non-negative.")
        both = np.isfinite(t1) & np.isfinite(t2)
        if np.any(t1[both] > t2[both]):
            raise ValueError("The interval end must be greater than or equal to the interval start.")
    elif censoring_type == "counting":
        assert t2 is not None
        if np.any(t1 < 0.0) or np.any(t2 < 0.0):
            raise ValueError("Survival times must be non-negative.")
        if np.any(t1 >= t2):
            raise ValueError("The end time must be larger than the start time.")
    else:
        if np.any(t1 < 0.0):
            raise ValueError("Survival times must be non-negative.")

    return df_sub, kept_idx, t1, t2, ev, w


@jasp.step(cache="auto")
def _fit_mixture_step(
    view: jasp.DatasetView,
    *,
    censoring_type: str,
    time_col: str,
    start_col: str,
    end_col: str,
    event_col: str,
    event_indicator: str,
    weights_col: str,
    subgroup_cols: tuple[str, ...],
    subgroup_key: tuple[str, ...] | None,
    factor_cols: tuple[str, ...],
    model_terms: tuple[tuple[str, ...], ...],
    dist: str,
    components: int,
    fixed_params: tuple[tuple[int, str, float], ...],
    constrain_spread: bool,
    spread_type: str,
    min_sd: float,
    min_sd_rel: float,
    start_kmeans: bool,
    start_quantiles: bool,
    start_tails: bool,
    start_split: bool,
    start_random: bool,
    start_random_count: int,
    start_probs: tuple[float, ...],
    em_iterations: int,
    seed: int,
    previous_fit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Content-addressed cached step for fitting one `(subgroup, dist, model, K)` mixture cell."""
    df_full = view.to_polars(include_row_id=True)
    predictor_cols = tuple(dict.fromkeys(c for term in model_terms for c in term))
    time_unit = resolve_time_unit_for_columns(
        view,
        df_full,
        *([start_col, end_col] if censoring_type in ("interval", "counting") else [time_col]),
    )
    df_sub, kept_idx, t1, t2, ev, w = _extract_subgroup_arrays(
        df_full,
        censoring_type=censoring_type,
        time_col=time_col,
        start_col=start_col,
        end_col=end_col,
        event_col=event_col,
        event_indicator=event_indicator,
        weights_col=weights_col,
        subgroup_cols=subgroup_cols,
        subgroup_key=subgroup_key,
        predictor_cols=predictor_cols,
        time_unit=time_unit,
    )

    # Check positive event times when K > 1 or minimum spread constraint
    if components > 1 or constrain_spread:
        if censoring_type == "interval":
            assert t2 is not None
            exact = np.isfinite(t1) & np.isfinite(t2) & (t1 == t2)
            ev_times = t1[exact]
        else:
            assert ev is not None
            t_ev = t2 if (censoring_type == "counting" and t2 is not None) else t1
            ev_times = t_ev[ev.astype(bool)]
        if len(ev_times) > 0 and np.any(ev_times <= 0.0):
            raise ValueError("The mixture model requires all event times to be positive.")

    X, cov_names, design_schema = _build_design_matrix(
        df_sub, model_terms, set(factor_cols), data_ref=view
    )

    fit = _fit_mixture_core(
        dist=dist,
        components=components,
        censoring_type=censoring_type,
        t1=t1,
        t2=t2,
        event=ev,
        X=X,
        cov_names=cov_names,
        weights=w,
        fixed_params=fixed_params,
        constrain_spread=constrain_spread,
        spread_type=spread_type,
        min_sd=min_sd,
        min_sd_rel=min_sd_rel,
        start_kmeans=start_kmeans,
        start_quantiles=start_quantiles,
        start_tails=start_tails,
        start_split=start_split,
        start_random=start_random,
        start_random_count=start_random_count,
        start_probs=start_probs,
        em_iterations=em_iterations,
        seed=seed,
        previous_fit=previous_fit,
    )
    fit["kept_indices"] = kept_idx
    fit["missing_count"] = int(df_full.height - len(kept_idx))
    fit["design_schema"] = design_schema
    fit["t1"] = t1
    fit["t2"] = t2
    fit["event"] = ev
    fit["weights"] = w
    fit["X"] = X
    fit["row_ids"] = df_sub["__row_id"].to_list()
    fit["time_unit"] = time_unit
    return fit


# ---------------------------------------------------------------------------
# Delta-Method Inference, CIs & Prediction Engine
# ---------------------------------------------------------------------------


def _bound_critical(level: float, direction: str) -> float:
    if direction in ("lower", "upper"):
        return float(stats.norm.ppf(level))
    return float(stats.norm.ppf(0.5 + 0.5 * level))


def _link_ci(
    est: float, se: float | None, level: float, direction: str, link: str
) -> tuple[float | None, float | None]:
    """Compute link-scale CI (`identity`, `log`, `logit`) respecting twoSided/lower/upper."""
    if se is None or (not math.isfinite(est)) or (not math.isfinite(se)) or se < 0.0:
        return None, None
    z = _bound_critical(level, direction)
    if link == "identity":
        lo = est - z * se
        hi = est + z * se
    elif link == "log":
        if est <= 0.0:
            return None, None
        se_l = se / est
        lo = math.exp(math.log(est) - z * se_l)
        hi = math.exp(math.log(est) + z * se_l)
    elif link == "logit":
        if est <= 0.0 or est >= 1.0:
            return None, None
        se_l = se / (est * (1.0 - est))
        logit_e = math.log(est / (1.0 - est))
        lo = float(special.expit(logit_e - z * se_l))
        hi = float(special.expit(logit_e + z * se_l))
    else:
        lo = est - z * se
        hi = est + z * se

    lo_out = lo if (math.isfinite(lo) and direction != "upper") else None
    hi_out = hi if (math.isfinite(hi) and direction != "lower") else None
    return lo_out, hi_out


def _delta_method_se(
    fn_vec: Any,
    theta: np.ndarray,
    cov_full: np.ndarray | None,
    active_indices: Sequence[int],
) -> np.ndarray:
    """Numerical Jacobian delta-method SE for vector-valued `fn_vec(theta)`."""
    base = np.asarray(fn_vec(theta), dtype=np.float64)
    m = len(base)
    if cov_full is None or len(active_indices) == 0:
        return np.full(m, np.nan, dtype=np.float64)
    J = np.zeros((m, len(theta)), dtype=np.float64)
    for idx in active_indices:
        h = 1e-5 * max(abs(float(theta[idx])), 1.0)
        th_p = theta.copy()
        th_m = theta.copy()
        th_p[idx] += h
        th_m[idx] -= h
        vp = np.asarray(fn_vec(th_p), dtype=np.float64)
        vm = np.asarray(fn_vec(th_m), dtype=np.float64)
        J[:, idx] = (vp - vm) / (2.0 * h)
    with np.errstate(invalid="ignore"):
        var = np.einsum("ij,jk,ik->i", J, cov_full, J)
    se = np.where(np.isfinite(var) & (var >= 0.0), np.sqrt(np.maximum(var, 0.0)), np.nan)
    return se


def _mixing_probs_with_ci(
    fit: dict[str, Any], level: float, direction: str
) -> list[dict[str, float | None]]:
    """Compute mixing probabilities `pi_1..pi_K` with delta-method SE and logit-scale CI."""
    spec = DIST_SPECS[fit["dist"]]
    K = fit["components"]
    n_cov = len(fit["cov_names"])
    theta = fit["theta"]
    cov_full = fit["cov_full"]
    n_par = len(spec.pars)
    w_start = K * n_par
    w_indices = [w_start + j for j in range(K - 1) if (w_start + j) not in set(fit["fixed_indices"])]

    def _probs_fn(th: np.ndarray) -> np.ndarray:
        _, alpha, _ = _unpack_mixture_vector(th, spec, K, n_cov)
        return np.exp(_stick_breaking_log_probs(alpha))

    est = _probs_fn(theta)
    se = _delta_method_se(_probs_fn, theta, cov_full, w_indices)
    out = []
    for k in range(K):
        se_k = safe_float(se[k])
        lo, hi = _link_ci(float(est[k]), se_k, level, direction, "logit")
        out.append({"est": float(est[k]), "se": se_k, "lower": lo, "upper": hi})
    return out


def _fit_params_at_x(
    fit: dict[str, Any], x_row: np.ndarray, theta_override: np.ndarray | None = None
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Evaluate component natural parameters & mixing probs for a single predictor row `x_row`."""
    spec = DIST_SPECS[fit["dist"]]
    K = fit["components"]
    n_cov = len(fit["cov_names"])
    th = fit["theta"] if theta_override is None else theta_override
    u_list, alpha, b_list = _unpack_mixture_vector(th, spec, K, n_cov)
    probs = np.exp(_stick_breaking_log_probs(alpha))
    loc_idx = spec.pars.index(spec.location)
    base_list: list[dict[str, float]] = []
    for k in range(K):
        uk = u_list[k].copy()
        if n_cov > 0 and len(x_row) == n_cov:
            uk[loc_idx] = float(uk[loc_idx]) + float(np.dot(x_row, b_list[k]))
        base_list.append(_u_to_natural_dict(spec, uk))
    return base_list, probs


def _predict_curve_with_ci(
    fit: dict[str, Any],
    times: np.ndarray,
    measure: str,
    x_row: np.ndarray,
    *,
    ci: bool,
    ci_level: float,
    direction: str,
    n_draws: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Predict mixture measure (`survival`, `failure`, `hazard`, `cumhaz`, `density`, `rmst`) + CI."""
    dist = fit["dist"]
    base_list, probs = _fit_params_at_x(fit, x_row)
    t_arr = np.asarray(times, dtype=np.float64)

    def _eval_measure(bl: list[dict[str, float]], pr: np.ndarray) -> np.ndarray:
        if measure == "rmst":
            return _mixture_rmst_grid(dist, t_arr, bl, pr)
        ev = _mixture_eval_curves(dist, t_arr, bl, pr)
        key = {
            "survival": "sf",
            "failure": "cdf",
            "failureProbability": "cdf",
            "density": "pdf",
            "hazard": "hazard",
            "cumhaz": "cumhaz",
            "cumulativeHazard": "cumhaz",
        }[measure]
        return ev[key]

    est = _eval_measure(base_list, probs)
    lcl = np.full(len(t_arr), np.nan, dtype=np.float64)
    ucl = np.full(len(t_arr), np.nan, dtype=np.float64)

    if not ci or fit["cov_free"] is None or len(fit["free_idx"]) == 0:
        return {"time": t_arr, "est": est, "lcl": lcl, "ucl": ucl}

    # For RMST (quadrature), use fast exact delta-method with log link
    if measure == "rmst":
        def _rmst_fn(th: np.ndarray) -> np.ndarray:
            bl, pr = _fit_params_at_x(fit, x_row, theta_override=th)
            return _mixture_rmst_grid(dist, t_arr, bl, pr)

        se = _delta_method_se(_rmst_fn, fit["theta"], fit["cov_full"], fit["free_idx"])
        for i in range(len(t_arr)):
            lo, hi = _link_ci(float(est[i]), safe_float(se[i]), ci_level, direction, "log")
            if lo is not None:
                lcl[i] = lo
            if hi is not None:
                ucl[i] = hi
        return {"time": t_arr, "est": est, "lcl": lcl, "ucl": ucl}

    # Simulation CIs on unconstrained parameter MVN (matching flexsurv `normboot.flexsurvreg`)
    max_b = 400 if len(t_arr) > 30 else 1500
    B = max(200, min(int(n_draws), max_b))
    rng = np.random.default_rng(seed)
    theta_hat = fit["theta"]
    free_idx = fit["free_idx"]
    try:
        draws_free = rng.multivariate_normal(theta_hat[free_idx], fit["cov_free"], size=B)
    except Exception:
        return {"time": t_arr, "est": est, "lcl": lcl, "ucl": ucl}

    sim_mat = np.full((B, len(t_arr)), np.nan, dtype=np.float64)
    if measure == "density" and dist in ("exp", "weibull", "lnorm", "llogis", "gamma"):
        # Vectorized single-branch density over all B simulation draws at once
        spec_ci = DIST_SPECS[dist]
        K_ci = int(fit["components"])
        n_par_ci = len(spec_ci.pars)
        n_cov_ci = len(fit["cov_names"])
        loc_idx_ci = spec_ci.pars.index(spec_ci.location)
        thetas_b = np.broadcast_to(theta_hat, (B, len(theta_hat))).copy()
        thetas_b[:, free_idx] = draws_free
        # Stick-breaking log probs (B, K)
        if K_ci == 1:
            log_pr_b = np.zeros((B, 1), dtype=np.float64)
        else:
            a_start = K_ci * n_par_ci
            a_mat = np.clip(thetas_b[:, a_start : a_start + K_ci - 1], -35.0, 35.0)
            log_v = -np.logaddexp(0.0, -a_mat)
            log_1mv = -np.logaddexp(0.0, a_mat)
            log_pr_b = np.empty((B, K_ci), dtype=np.float64)
            cum = np.zeros(B, dtype=np.float64)
            for k in range(K_ci - 1):
                log_pr_b[:, k] = cum + log_v[:, k]
                cum = cum + log_1mv[:, k]
            log_pr_b[:, K_ci - 1] = cum

        pos_t = np.maximum(t_arr, 1e-300)[None, :]  # (1, T)
        lt_t = np.log(pos_t)
        has_lt0 = bool(np.any(t_arr < 0.0))
        b_start = K_ci * n_par_ci + (K_ci - 1)
        lp_all = np.empty((B, K_ci, len(t_arr)), dtype=np.float64)
        for k in range(K_ci):
            uk_mat = thetas_b[:, k * n_par_ci : (k + 1) * n_par_ci].copy()
            if n_cov_ci > 0 and len(x_row) == n_cov_ci:
                bk_mat = thetas_b[:, b_start + k * n_cov_ci : b_start + (k + 1) * n_cov_ci]
                uk_mat[:, loc_idx_ci] = uk_mat[:, loc_idx_ci] + bk_mat @ x_row
            if dist == "gamma":
                u0 = np.clip(uk_mat[:, 0], -50.0, 50.0)[:, None]
                u1 = np.clip(uk_mat[:, 1], -50.0, 50.0)[:, None]
                sh = np.exp(u0)
                rt = np.exp(u1)
                lp_k = sh * u1 + (sh - 1.0) * lt_t - rt * pos_t - special.gammaln(sh)
            elif dist == "llogis":
                u0 = np.clip(uk_mat[:, 0], -50.0, 50.0)[:, None]
                u1 = np.clip(uk_mat[:, 1], -50.0, 50.0)[:, None]
                sh = np.exp(u0)
                lz = lt_t - u1
                u = sh * lz
                au = np.abs(u)
                with np.errstate(under="ignore"):
                    l1p = np.log1p(np.exp(-au))
                lp_k = u0 - u1 - lz - au - 2.0 * l1p
            elif dist == "weibull":
                u0 = np.clip(uk_mat[:, 0], -50.0, 50.0)[:, None]
                u1 = np.clip(uk_mat[:, 1], -50.0, 50.0)[:, None]
                sh = np.exp(u0)
                lz = lt_t - u1
                lp_k = u0 - u1 + (sh - 1.0) * lz - np.exp(np.clip(sh * lz, -500.0, 500.0))
            elif dist == "lnorm":
                mu = uk_mat[:, 0:1]
                u1 = np.clip(uk_mat[:, 1], -50.0, 50.0)[:, None]
                sd = np.exp(u1)
                z = (lt_t - mu) / sd
                lp_k = -lt_t - u1 - _HALF_LOG_2PI - 0.5 * (z * z)
            else:  # exp
                u0 = np.clip(uk_mat[:, 0], -50.0, 50.0)[:, None]
                rt = np.exp(u0)
                lp_k = u0 - rt * np.maximum(t_arr, 0.0)[None, :]
            if has_lt0:
                lp_k[:, t_arr < 0.0] = -np.inf
            lp_all[:, k, :] = lp_k + log_pr_b[:, k : k + 1]
        m_max = np.max(lp_all, axis=1)
        fin_m = np.isfinite(m_max)
        logpdf_b = m_max.copy()
        if np.any(fin_m):
            with np.errstate(under="ignore"):
                s_exp = np.sum(np.exp(lp_all - np.where(fin_m, m_max, 0.0)[:, None, :]), axis=1)
            logpdf_b = np.where(fin_m, m_max + np.log(np.maximum(s_exp, 1e-300)), m_max)
        with np.errstate(over="ignore", under="ignore"):
            pdf_b = np.where(
                np.isposinf(logpdf_b),
                np.inf,
                np.where(np.isneginf(logpdf_b), 0.0, np.exp(np.clip(logpdf_b, -700.0, 700.0))),
            )
        if has_lt0:
            pdf_b[:, t_arr < 0.0] = 0.0
        sim_mat[:, :] = pdf_b
    else:
        for b in range(B):
            th_b = theta_hat.copy()
            th_b[free_idx] = draws_free[b]
            bl_b, pr_b = _fit_params_at_x(fit, x_row, theta_override=th_b)
            sim_mat[b, :] = _eval_measure(bl_b, pr_b)

    alpha = 1.0 - ci_level
    q_lo = alpha if direction == "lower" else (0.5 * alpha)
    q_hi = 1.0 - alpha if direction == "upper" else (1.0 - 0.5 * alpha)
    for i in range(len(t_arr)):
        col_vals = sim_mat[:, i]
        fin = col_vals[np.isfinite(col_vals)]
        if len(fin) < 10:
            continue
        if direction != "upper":
            lcl[i] = float(np.quantile(fin, q_lo))
        if direction != "lower":
            ucl[i] = float(np.quantile(fin, q_hi))

    return {"time": t_arr, "est": est, "lcl": lcl, "ucl": ucl}


def _predict_lifetime_with_ci(
    fit: dict[str, Any],
    x_row: np.ndarray,
    *,
    quantiles: Sequence[float],
    include_mean: bool,
    include_median: bool,
    ci: bool,
    ci_level: float,
    direction: str,
) -> list[dict[str, Any]]:
    """Predict mixture mean, median, and percentiles at `x_row` with delta-method log-scale CIs."""
    dist = fit["dist"]
    specs_req: list[tuple[str, str, float | None]] = []
    if include_mean:
        specs_req.append(("Mean", "mean", None))
    if include_median:
        specs_req.append(("Median", "quantile", 0.5))
    for pct in quantiles:
        specs_req.append((f"{pct:g}%", "quantile", pct / 100.0))

    if not specs_req:
        return []

    def _eval_vec(th: np.ndarray) -> np.ndarray:
        bl, pr = _fit_params_at_x(fit, x_row, theta_override=th)
        vals = []
        for _, kind, p_val in specs_req:
            if kind == "mean":
                vals.append(_mixture_mean(dist, bl, pr))
            else:
                assert p_val is not None
                vals.append(_mixture_quantile(dist, p_val, bl, pr))
        return np.array(vals, dtype=np.float64)

    ests = _eval_vec(fit["theta"])
    ses = (
        _delta_method_se(_eval_vec, fit["theta"], fit["cov_full"], fit["free_idx"])
        if (ci and fit["cov_full"] is not None)
        else np.full(len(ests), np.nan)
    )
    rows = []
    for i, (label, kind, p_val) in enumerate(specs_req):
        est_i = float(ests[i])
        se_i = safe_float(ses[i])
        lo, hi = _link_ci(est_i, se_i, ci_level, direction, "log") if ci else (None, None)
        rows.append(
            {
                "label": label,
                "kind": kind,
                "p": p_val,
                "est": safe_float(est_i),
                "se": se_i,
                "lcl": lo,
                "ucl": hi,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Prediction Grids & Scenarios (Variables / Manual / Dataset / NEO predictionData)
# ---------------------------------------------------------------------------


def _prediction_time_grid(opts: ParametricMixtureOptions, max_time: float, *, for_table: bool) -> np.ndarray:
    grid_type = opts.predictionsTimeGrid
    mt = max(float(max_time), 1e-6)
    if grid_type == "custom":
        try:
            vals = [v for v in _parse_numeric_list(opts.predictionsTimeValues) if math.isfinite(v) and v >= 0.0]
        except ValueError:
            vals = []
        if vals:
            return np.sort(np.unique(np.asarray(vals, dtype=np.float64)))
    elif grid_type == "percentages":
        try:
            pcts = [v for v in _parse_numeric_list(opts.predictionsTimePercentages) if math.isfinite(v) and v >= 0.0]
        except ValueError:
            pcts = [25.0, 50.0, 75.0]
        if pcts:
            arr = np.sort(np.unique(np.asarray(pcts, dtype=np.float64) * mt / 100.0))
            return np.round(arr) if (for_table and opts.predictionsRoundTimeTableValues) else arr
    elif grid_type == "sequence":
        t_from = jasp.qml.coerce_float(opts.predictionsTimeFrom, 0.0)
        t_to = jasp.qml.coerce_float(opts.predictionsTimeTo, mt)
        t_step = jasp.qml.coerce_float(opts.predictionsTimeStep, (t_to - t_from) / 10.0 if t_to > t_from else 1.0)
        if t_step > 0.0 and t_to >= t_from:
            n_pts = min(int(math.floor((t_to - t_from) / t_step)) + 1, 200)
            arr = t_from + np.arange(n_pts, dtype=np.float64) * t_step
            return np.round(arr) if (for_table and opts.predictionsRoundTimeTableValues) else arr

    intervals = max(1, min(int(opts.predictionsTimeIntervals), 100))
    arr = np.linspace(0.0, mt, intervals + 1) if for_table else np.linspace(max(mt * 1e-4, 1e-6), mt, 120)
    if for_table and opts.predictionsRoundTimeTableValues:
        arr = np.round(arr)
    return arr


def _prediction_percentile_grid(opts: ParametricMixtureOptions) -> list[float]:
    if not opts.predictionsLifetimePercentiles:
        return []
    g = opts.predictionsLifetimePercentilesGrid
    if g == "custom":
        try:
            vals = [v for v in _parse_numeric_list(opts.predictionsLifetimePercentilesValues) if 0.0 < v < 100.0]
        except ValueError:
            vals = [25.0, 50.0, 75.0]
        return sorted(set(vals))
    if g == "sequence":
        p_from = jasp.qml.coerce_float(opts.predictionsLifetimePercentilesFrom, 10.0)
        p_to = jasp.qml.coerce_float(opts.predictionsLifetimePercentilesTo, 90.0)
        p_step = jasp.qml.coerce_float(opts.predictionsLifetimePercentilesStep, 10.0)
        if p_step > 0.0 and p_to >= p_from:
            vals = []
            cur = p_from
            while cur <= p_to + 1e-9 and len(vals) < 100:
                if 0.0 < cur < 100.0:
                    vals.append(round(cur, 6))
                cur += p_step
            return vals
    intervals = max(2, min(int(opts.predictionsLifetimePercentilesIntervals), 100))
    step = 100.0 / intervals
    return [round(i * step, 6) for i in range(1, intervals)]


def _build_prediction_scenarios(
    fit: dict[str, Any],
    opts: ParametricMixtureOptions,
    data: jasp.Dataset,
    pred_data: jasp.Dataset | None,
    model_terms: tuple[tuple[str, ...], ...],
    factor_cols: set[str],
) -> tuple[list[tuple[str, np.ndarray]], list[str], list[int] | None]:
    """Return `(scenarios=[(label, x_row)], warnings, dataset_row_indices)`."""
    n_cov = len(fit["cov_names"])
    schema = fit["design_schema"]
    mode = opts.predictionsPredictFor
    warnings_out: list[str] = []

    if mode == "csv":
        # NEO multi-dataset slot: ZERO disk I/O!
        if pred_data is None:
            warnings_out.append(
                "No prediction dataset is bound to the 'Prediction dataset' input slot."
            )
            return [], warnings_out, None
        needed = list(dict.fromkeys(c for term in model_terms for c in term))
        avail_cols = set(pred_data.columns)
        # Match by raw token OR decoded display name
        rename_map: dict[str, str] = {}
        select_cols: list[str] = []
        for col in needed:
            if col in avail_cols:
                select_cols.append(col)
            else:
                dec = decode_col(data, col)
                matched = next((pc for pc in pred_data.columns if decode_col(pred_data, pc) == dec), None)
                if matched is not None:
                    select_cols.append(matched)
                    rename_map[matched] = col
        if select_cols:
            pdf = pred_data.select(select_cols).to_polars()
            if rename_map:
                pdf = pdf.rename(rename_map)
        else:
            # Intercept-only model with external prediction dataset: preserve row count
            first_col = pred_data.columns[0] if pred_data.columns else None
            n_pred = pred_data.select([first_col]).to_polars().height if first_col else 0
            pdf = pl.DataFrame({"_obs": list(range(n_pred))})
        X_pred, _, _ = _build_design_matrix(pdf, model_terms, factor_cols, data_ref=data, schema=schema)
        scenarios = [(f"Row {i + 1}", X_pred[i]) for i in range(pdf.height)]
        return scenarios, warnings_out, None

    if mode == "manual":
        raw_manual = jasp.qml.unwrap_qml(opts.predictionsManualInput) or []
        predictors = list(dict.fromkeys(c for term in model_terms for c in term))
        if not predictors:
            n_rows = max(1, len(raw_manual)) if isinstance(raw_manual, list) else 1
            return [(f"Observation {i + 1}", np.zeros(0)) for i in range(n_rows)], warnings_out, None
        # Manual input comes as list of columns [{name, values}] or list of dicts [{col: val}]
        row_dicts: list[dict[str, Any]] = []
        if raw_manual and isinstance(raw_manual[0], dict) and "values" in raw_manual[0]:
            # JASP BasicThreeButtonTableView format: one entry per column or row
            cols_raw = raw_manual
            max_len = 0
            parsed_cols: list[list[str]] = []
            for entry in cols_raw:
                vals = entry.get("values", "")
                vlist = vals if isinstance(vals, list) else [str(vals)]
                parsed_cols.append([str(x).strip() for x in vlist])
                max_len = max(max_len, len(vlist))
            for r_i in range(max(1, max_len)):
                rd: dict[str, Any] = {}
                for c_i, pcol in enumerate(predictors):
                    val = parsed_cols[c_i][r_i] if (c_i < len(parsed_cols) and r_i < len(parsed_cols[c_i])) else ""
                    rd[pcol] = val if val != "" else None
                row_dicts.append(rd)
        elif raw_manual and isinstance(raw_manual[0], dict):
            for entry in raw_manual:
                rd = {}
                for pcol in predictors:
                    v = entry.get(pcol, entry.get(decode_col(data, pcol), None))
                    rd[pcol] = None if (v is None or str(v).strip() == "") else v
                row_dicts.append(rd)
        else:
            row_dicts = [{pcol: None for pcol in predictors}]

        # Build Polars frame cleanly with string/float types
        pl_cols: dict[str, list[Any]] = {}
        for pcol in predictors:
            if pcol in schema["factor_levels"]:
                pl_cols[pcol] = [None if rd.get(pcol) is None else str(rd[pcol]) for rd in row_dicts]
            else:
                vals_f = []
                for rd in row_dicts:
                    v = rd.get(pcol)
                    try:
                        vals_f.append(float(v) if v is not None else float("nan"))
                    except (TypeError, ValueError):
                        vals_f.append(float("nan"))
                pl_cols[pcol] = vals_f
        mdf = pl.DataFrame(pl_cols)
        X_m, _, _ = _build_design_matrix(mdf, model_terms, factor_cols, data_ref=data, schema=schema)
        scenarios = [(f"Observation {i + 1}", X_m[i]) for i in range(mdf.height)]
        return scenarios, warnings_out, None

    if mode == "dataset":
        # Rows with missing outcome in primary dataset (or all kept rows if none missing)
        predictors = list(dict.fromkeys(c for term in model_terms for c in term))
        outcome_cols = (
            [opts.intervalStart, opts.intervalEnd]
            if opts.censoringType in ("interval", "counting")
            else [opts.timeToEvent, opts.eventStatus]
        )
        outcome_cols = [c for c in outcome_cols if c]
        sel_cols = list(dict.fromkeys(outcome_cols + predictors))
        df_all = data.select(sel_cols).to_polars(include_row_id=True)
        # Missing outcome mask
        miss_outcome = np.zeros(df_all.height, dtype=bool)
        tu_pred = fit.get("time_unit")
        if opts.censoringType == "interval":
            s1 = col_to_float_array(df_all[opts.intervalStart], duration_unit=tu_pred)
            s2 = col_to_float_array(df_all[opts.intervalEnd], duration_unit=tu_pred)
            miss_outcome = (~np.isfinite(s1)) & (~np.isfinite(s2))
        else:
            for oc in outcome_cols:
                if df_all[oc].dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean):
                    raw_o = col_to_str_list(df_all[oc])
                    miss_outcome |= np.array([v is None for v in raw_o], dtype=bool)
                else:
                    miss_outcome |= ~np.isfinite(col_to_float_array(df_all[oc], duration_unit=tu_pred))
        target_idx = np.nonzero(miss_outcome)[0]
        if len(target_idx) == 0:
            target_idx = np.arange(df_all.height)
        sub_df = df_all[target_idx.tolist()]
        X_d, _, _ = _build_design_matrix(sub_df, model_terms, factor_cols, data_ref=data, schema=schema)
        scenarios = [(f"Row {int(idx) + 1}", X_d[i]) for i, idx in enumerate(target_idx)]
        return scenarios, warnings_out, target_idx.tolist()

    # Default mode: "variables"
    if n_cov == 0:
        return [("Overall", np.zeros(0, dtype=np.float64))], warnings_out, None

    # Build factor level profiles (holding continuous covariates at their means)
    predictors = list(dict.fromkeys(c for term in model_terms for c in term))
    factor_preds = [c for c in predictors if c in schema["factor_levels"]]
    if factor_preds:
        # Cartesian product of factor levels (capped at 12 combinations)
        combos: list[dict[str, str]] = [{}]
        for fcol in factor_preds:
            lvls = schema["factor_levels"][fcol]
            combos = [{**c, fcol: lv} for c in combos for lv in lvls]
            if len(combos) > 12:
                combos = combos[:12]
                break
        pl_data: dict[str, list[Any]] = {}
        for pcol in predictors:
            if pcol in factor_preds:
                pl_data[pcol] = [c[pcol] for c in combos]
            else:
                pl_data[pcol] = [schema["means"].get(pcol, 0.0)] * len(combos)
        vdf = pl.DataFrame(pl_data)
        X_v, _, _ = _build_design_matrix(vdf, model_terms, factor_cols, data_ref=data, schema=schema)
        scenarios = []
        for i, c in enumerate(combos):
            lbl = ", ".join(f"{decode_col(data, k)} = {v}" for k, v in c.items())
            scenarios.append((lbl, X_v[i]))
        return scenarios, warnings_out, None

    # Continuous covariates only -> evaluate at mean (or 25%/50%/75% of first covariate)
    pl_data = {pcol: [schema["means"].get(pcol, 0.0)] for pcol in predictors}
    vdf = pl.DataFrame(pl_data)
    X_v, _, _ = _build_design_matrix(vdf, model_terms, factor_cols, data_ref=data, schema=schema)
    return [("Mean covariates", X_v[0])], warnings_out, None


# ---------------------------------------------------------------------------
# Diagnostic Warnings & Selection Helpers
# ---------------------------------------------------------------------------


def _coinciding_sets(pairs: list[tuple[int, int]], K: int) -> list[list[int]]:
    parent = list(range(K + 1))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for k in range(1, K + 1):
        groups.setdefault(_find(k), []).append(k)
    return [g for g in groups.values() if len(g) > 1]


def _fit_warning_messages(fit: dict[str, Any]) -> list[str]:
    msgs: list[str] = []
    c_info = fit.get("constraint")
    if c_info is not None and c_info.get("active"):
        b_pars = ", ".join(c_info.get("boundaryParameters", []))
        msgs.append(
            f"Minimum spread bound reached at {b_pars}; standard errors and confidence intervals are unavailable."
        )
    diag = fit.get("diagnostics")
    if diag is None:
        if fit.get("hessian_warning"):
            msgs.append(
                "The Hessian or parameter covariance could not be used reliably; standard errors and confidence intervals may be unavailable or unreliable."
            )
        return msgs

    if diag["failedAttempts"] > 0:
        msgs.append(
            f"{diag['failedAttempts']} starting-value or candidate attempt(s) failed and were omitted; "
            f"{diag['failedStarts']} of {diag['starts']} starts produced no usable candidate."
        )
    if (not diag["allDegenerate"]) and diag["replication"] <= 1 and diag["starts"] >= 2:
        msgs.append(
            f"The reported solution was reached by only {diag['replication']} of {diag['starts']} starts; "
            "the estimates might be a local optimum. Consider more random starts."
        )
    if diag["allDegenerate"]:
        msgs.append(
            "All candidate solutions were flagged as degenerate or failed to converge; the reported estimates may be unreliable. "
            "Consider fewer components or more starting values."
        )
    elif c_info is not None and diag["selectedDegenerate"]:
        msgs.append(
            "The selected solution triggered component diagnostics despite satisfying the spread bound. "
            "Inspect the component sizes and dispersion before interpreting the mixture."
        )
    if (not diag["allDegenerate"]) and math.isfinite(diag["minEvents"]) and diag["minEvents"] < 5.0:
        msgs.append(
            f"The smallest component is supported by {diag['minEvents']:.1f} effective events; "
            "such a component is weakly identified. Consider fewer components."
        )
    if diag["collapsed"]:
        cl = ", ".join(str(x) for x in diag["collapsed"])
        msgs.append(
            f"Component(s) {cl} have a negligible weight or diverging parameters; consider fewer components."
        )
    coinc = _coinciding_sets(diag["duplicated"], fit["components"])
    for g in coinc:
        if len(g) == fit["components"]:
            msgs.append(
                "All components coincide; the mixture is not identified and its standard errors are unreliable. Consider fewer components."
            )
        else:
            gl = ", ".join(str(x) for x in g)
            msgs.append(
                f"Components {gl} coincide; the mixture is not identified and its standard errors are unreliable. Consider fewer components."
            )
    if fit.get("hessian_warning") and not diag["duplicated"]:
        msgs.append(
            "The Hessian or parameter covariance could not be used reliably; standard errors and confidence intervals may be unavailable or unreliable."
        )
    return msgs


def _information_criteria_weights(values: Sequence[float | None]) -> list[float | None]:
    fin = [v for v in values if v is not None and math.isfinite(v)]
    if not fin:
        return [None] * len(values)
    min_v = min(fin)
    raw = [math.exp(-0.5 * (v - min_v)) if (v is not None and math.isfinite(v)) else 0.0 for v in values]
    tot = sum(raw)
    if tot <= 0.0:
        return [None] * len(values)
    return [r / tot if (v is not None and math.isfinite(v)) else None for r, v in zip(raw, values)]


def _select_models(records: list[dict[str, Any]], opts: ParametricMixtureOptions) -> list[dict[str, Any]]:
    """Apply `distribution`, `mixtureComponents`, and `interpretModel` selection per subgroup."""
    if not records:
        return []
    dist_sel = opts.distribution in ("bestAic", "bestBic")
    comp_sel = opts.mixtureComponents in ("bestAic", "bestBic")
    mod_sel = opts.interpretModel in ("bestAic", "bestBic")

    # Also handle selecting a specific model by name/title if interpretModel matches one
    if not (dist_sel or comp_sel or mod_sel):
        if opts.interpretModel != "all":
            matched = [r for r in records if r["model_id"] == opts.interpretModel or r["model_title"] == opts.interpretModel]
            if matched:
                return matched
        return records

    by_subgroup: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_subgroup.setdefault(rec["subgroup_label"], []).append(rec)

    selected: list[dict[str, Any]] = []
    for sg_recs in by_subgroup.values():
        valid = [r for r in sg_recs if r.get("fit") is not None]
        if not valid:
            continue

        # Group by dimensions NOT being selected over
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for r in valid:
            key = (
                None if dist_sel else r["dist"],
                None if comp_sel else r["components"],
                None if mod_sel else r["model_id"],
            )
            groups.setdefault(key, []).append(r)

        # Determine criterion (BIC takes precedence if any dimension specifies bestBic)
        use_bic = (
            opts.distribution == "bestBic"
            or opts.mixtureComponents == "bestBic"
            or opts.interpretModel == "bestBic"
        )
        crit = "bic" if use_bic else "aic"
        for grp in groups.values():
            best = min(grp, key=lambda r: float(r["fit"][crit]))
            selected.append(best)

    return selected


# ---------------------------------------------------------------------------
# Theme-Free Vega-Lite v6 Plot Builders (All `clip=True`, Zero Hardcoded Colors)
# ---------------------------------------------------------------------------


def _color_scale(palette: str, domain: Sequence[str] | None = None) -> alt.Scale:
    colors = jg.resolve_palette(palette)
    kwargs: dict[str, Any] = {}
    if domain is not None:
        kwargs["domain"] = list(domain)
    if colors is not None:
        kwargs["range"] = list(colors)
    return alt.Scale(**kwargs)


def _legend_cfg(pos: str, title: str | None = None) -> alt.Legend | None:
    orient = _LEGEND_ORIENT_MAP.get(pos, "right")
    if orient is None:
        return None
    if title is None:
        return alt.Legend(orient=orient)
    return alt.Legend(orient=orient, title=title)


def _adaptive_component_times(
    fit: dict[str, Any], x_row: np.ndarray, log_x: bool
) -> np.ndarray:
    """Build dense time grid resolving every component's peak & tails."""
    dist = fit["dist"]
    K = fit["components"]
    t1 = fit["t1"]
    t2 = fit["t2"]
    finite_t = t1[np.isfinite(t1) & (t1 > 0.0)]
    if t2 is not None:
        finite_t = np.concatenate([finite_t, t2[np.isfinite(t2) & (t2 > 0.0)]])
    if len(finite_t) == 0:
        t_min, t_max = 0.01, 10.0
    else:
        t_min = max(float(np.min(finite_t)) * 0.5, 1e-6)
        t_max = float(np.max(finite_t)) * 1.1
        if t_max <= t_min:
            t_max = t_min * 2.0

    if log_x:
        base_grid = np.exp(np.linspace(math.log(t_min), math.log(t_max), 140))
    else:
        base_grid = np.linspace(max(t_min * 0.1, 1e-6), t_max, 140)

    bl, _ = _fit_params_at_x(fit, x_row)
    qs = np.linspace(0.01, 0.99, 45)
    extra: list[np.ndarray] = [base_grid]
    for k in range(K):
        qk = flexsurv_ppf(dist, qs, bl[k])
        qk = qk[np.isfinite(qk) & (qk >= t_min * 0.5) & (qk <= t_max * 1.05)]
        if len(qk) > 0:
            extra.append(qk)
    grid = np.sort(np.unique(np.concatenate(extra)))
    return grid[grid > 0.0]


def _build_mixture_component_chart(
    records: list[dict[str, Any]],
    opts: ParametricMixtureOptions,
) -> alt.Chart | alt.LayerChart | None:
    """Build theme-free Vega-Lite v6 Mixture Component Plot (weighted density / survival / CDF / hazard / H / RMST)."""
    plot_type = opts.mixtureComponentPlotType
    log_x = opts.mixtureComponentPlotXAxisTransformation == "log"
    log_y = opts.mixtureComponentPlotYAxisTransformation == "log"
    measure_titles = {
        "survival": "Survival Probability",
        "failureProbability": "Failure Probability",
        "density": "Density",
        "hazard": "Hazard",
        "cumulativeHazard": "Cumulative Hazard",
        "restrictedMeanSurvivalTime": "RMST",
    }
    y_title_base = measure_titles.get(plot_type, "Density")
    y_title = f"{y_title_base} (log scale)" if log_y else y_title_base
    tu_mc = records[0]["fit"].get("time_unit") if (records and records[0].get("fit")) else None
    x_title = format_time_label("Time (log scale)" if log_x else "Time", tu_mc)

    multi_dist = len({r["dist"] for r in records}) > 1
    rows_line: list[dict[str, Any]] = []
    rows_ci: list[dict[str, Any]] = []
    series_order: list[str] = []

    for rec in records:
        fit = rec["fit"]
        dist = fit["dist"]
        K = fit["components"]
        n_cov = len(fit["cov_names"])
        x_row = np.zeros(n_cov, dtype=np.float64)
        times = _adaptive_component_times(fit, x_row, log_x)
        bl, probs = _fit_params_at_x(fit, x_row)
        dist_lbl = FLEXSURV_DISPLAY_NAMES.get(dist, dist)

        mix_pred = _predict_curve_with_ci(
            fit,
            times,
            plot_type if plot_type != "restrictedMeanSurvivalTime" else "rmst",
            x_row,
            ci=opts.predictionsDisplayConfidenceIntervals,
            ci_level=opts.predictionsDisplayConfidenceIntervalsLevel,
            direction=opts.confidenceIntervalBounds,
            n_draws=opts.confidenceIntervalSimulationDraws,
            seed=opts.seed if opts.setSeed else 1,
        )
        scale_mult = times if (plot_type == "density" and log_x) else np.ones_like(times)
        mix_label = f"{dist_lbl}: Mixture" if multi_dist else ("Component 1" if K == 1 else "Mixture")
        if mix_label not in series_order:
            series_order.append(mix_label)

        est_m = mix_pred["est"] * scale_mult
        lcl_m = mix_pred["lcl"] * scale_mult
        ucl_m = mix_pred["ucl"] * scale_mult
        for i in range(len(times)):
            y_v = float(est_m[i])
            if not math.isfinite(y_v) or (log_y and y_v <= 0.0):
                continue
            rows_line.append(
                {
                    "time": float(times[i]),
                    "value": y_v,
                    "series": mix_label,
                    "curve_kind": "Mixture",
                }
            )
            lo_v = float(lcl_m[i])
            hi_v = float(ucl_m[i])
            if math.isfinite(lo_v) and math.isfinite(hi_v) and ((not log_y) or (lo_v > 0.0 and hi_v > 0.0)):
                rows_ci.append(
                    {
                        "time": float(times[i]),
                        "lo": lo_v,
                        "hi": hi_v,
                        "series": mix_label,
                    }
                )

        if K > 1:
            for k in range(K):
                comp_lbl = f"{dist_lbl}: Component {k + 1}" if multi_dist else f"Component {k + 1}"
                if comp_lbl not in series_order:
                    series_order.append(comp_lbl)
                if plot_type == "restrictedMeanSurvivalTime":
                    comp_vals = _mixture_rmst_grid(dist, times, [bl[k]], [1.0])
                else:
                    ev_k = _mixture_eval_curves(dist, times, [bl[k]], [1.0])
                    if plot_type == "density":
                        comp_vals = float(probs[k]) * ev_k["pdf"] * scale_mult
                    elif plot_type == "survival":
                        comp_vals = ev_k["sf"]
                    elif plot_type == "failureProbability":
                        comp_vals = ev_k["cdf"]
                    elif plot_type == "hazard":
                        comp_vals = ev_k["hazard"]
                    else:
                        comp_vals = ev_k["cumhaz"]
                for i in range(len(times)):
                    y_v = float(comp_vals[i])
                    if not math.isfinite(y_v) or (log_y and y_v <= 0.0):
                        continue
                    rows_line.append(
                        {
                            "time": float(times[i]),
                            "value": y_v,
                            "series": comp_lbl,
                            "curve_kind": "Component",
                        }
                    )

    if not rows_line:
        return None

    df_line = pl.DataFrame(rows_line)
    x_scale = alt.Scale(type="log") if log_x else alt.Scale(type="linear")
    y_scale = alt.Scale(type="log") if log_y else alt.Scale(type="linear", zero=(plot_type == "density"))
    leg = _legend_cfg(opts.mixtureComponentPlotLegend, "Component" if not multi_dist else "Distribution / Component")
    c_scale = _color_scale(opts.colorPalette, series_order)

    layers: list[alt.Chart] = []
    if rows_ci and opts.predictionsDisplayConfidenceIntervals:
        df_ci = pl.DataFrame(rows_ci)
        ribbon = (
            alt.Chart(df_ci)
            .mark_area(opacity=0.2, clip=True)
            .encode(
                x=alt.X("time:Q", title=x_title, scale=x_scale),
                y=alt.Y("lo:Q", title=y_title, scale=y_scale),
                y2=alt.Y2("hi:Q"),
                color=alt.Color("series:N", scale=c_scale, legend=leg),
            )
        )
        layers.append(ribbon)

    # Dashed component curves drawn beneath solid mixture curve
    dash_scale = alt.Scale(domain=["Mixture", "Component"], range=[[1, 0], [5, 4]])
    lines = (
        alt.Chart(df_line)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("time:Q", title=x_title, scale=x_scale),
            y=alt.Y("value:Q", title=y_title, scale=y_scale),
            color=alt.Color("series:N", scale=c_scale, legend=leg),
            strokeDash=alt.StrokeDash("curve_kind:N", scale=dash_scale, legend=None),
            tooltip=[
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("time:Q", title="Time", format=".4g"),
                alt.Tooltip("value:Q", title=y_title_base, format=".4g"),
            ],
        )
    )
    layers.append(lines)
    chart = alt.layer(*layers) if len(layers) > 1 else layers[0]
    return chart.properties(width=480, height=320)


def _empirical_plotting_positions(
    times: np.ndarray,
    events: np.ndarray,
    weights: np.ndarray,
    row_ids: list[int],
    *,
    rank_adj: str,
    ties: str,
    method: str,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Exact Classic JASP Johnson / KM adjusted ranks & plotting positions."""
    w_int = np.maximum(np.round(weights).astype(int), 1)
    t_exp = np.repeat(times, w_int)
    e_exp = np.repeat(events.astype(bool), w_int)
    r_exp = np.repeat(np.asarray(row_ids, dtype=int), w_int)
    keep = np.isfinite(t_exp) & (t_exp > 0.0)
    t_exp, e_exp, r_exp = t_exp[keep], e_exp[keep], r_exp[keep]
    n = len(t_exp)
    if n == 0 or not np.any(e_exp):
        return np.zeros(0), np.zeros(0), []

    # Order by ascending time, events before censored at ties
    order = np.lexsort((~e_exp, t_exp))
    t_ord = t_exp[order]
    e_ord = e_exp[order]
    r_ord = r_exp[order]

    if rank_adj == "kaplanMeier":
        adj_ranks = []
        prev = 0.0
        for i in range(n):
            if e_ord[i]:
                cur = 1.0 - ((1.0 - prev) * (n - (i + 1)) / (n - i))
            else:
                cur = prev
            adj_ranks.append(cur)
            prev = cur
        ev_mask = e_ord
        fail_t = t_ord[ev_mask]
        fail_r = np.asarray(adj_ranks, dtype=np.float64)[ev_mask]
        fail_id = r_ord[ev_mask]
        if len(fail_r) > 1 and abs(fail_r[-1] - 1.0) < 1e-12:
            fail_r[-1] = 1.0 - (1.0 - fail_r[-2]) / 10.0
        fail_r = fail_r * n
    else:  # johnson
        prev = 0.0
        fail_t_l = []
        fail_r_l = []
        fail_id_l = []
        for i in range(n):
            if not e_ord[i]:
                continue
            rev_rank = n - i
            prev = prev + (n + 1.0 - prev) / (rev_rank + 1.0)
            fail_t_l.append(t_ord[i])
            fail_r_l.append(prev)
            fail_id_l.append(int(r_ord[i]))
        fail_t = np.asarray(fail_t_l, dtype=np.float64)
        fail_r = np.asarray(fail_r_l, dtype=np.float64)
        fail_id = np.asarray(fail_id_l, dtype=int)

    if ties in ("highest", "lowest", "mean") and len(fail_t) > 0:
        uniq_t = np.unique(fail_t)
        new_t, new_r, new_id = [], [], []
        for ut in uniq_t:
            m = fail_t == ut
            rs = fail_r[m]
            if ties == "highest":
                r_val = float(np.max(rs))
            elif ties == "lowest":
                r_val = float(np.min(rs))
            else:
                r_val = 0.5 * (float(np.max(rs)) + float(np.min(rs)))
            new_t.append(float(ut))
            new_r.append(r_val)
            new_id.append(int(fail_id[m][0]))
        fail_t = np.asarray(new_t, dtype=np.float64)
        fail_r = np.asarray(new_r, dtype=np.float64)
        fail_id = np.asarray(new_id, dtype=int)

    # Plotting position formula
    if method == "kaplanMeier":
        prob = fail_r / n
        if len(fail_r) > 0 and abs(fail_r[-1] - n) < 1e-12:
            prob[-1] = len(fail_r) / (n + 0.001)
    elif method == "benard":
        prob = (fail_r - 0.3) / (n + 0.4)
    elif method == "hazen":
        prob = (fail_r - 0.5) / n
    elif method == "mean":
        prob = fail_r / (n + 1.0)
    elif method == "blom":
        prob = (fail_r - 0.375) / (n + 0.25)
    else:  # median (exact Beta median)
        prob = stats.beta.ppf(0.5, np.maximum(fail_r, 1e-8), np.maximum(n - fail_r + 1.0, 1e-8))

    prob = np.clip(prob, 1e-6, 1.0 - 1e-6)
    return fail_t, prob, fail_id.tolist()


def _prob_canvas_spec(canvas: str) -> dict[str, Any]:
    if canvas == "exponential":
        return {
            "label": "exponential",
            "log_x": False,
            "transform": lambda p: -np.log1p(-np.clip(p, 1e-6, 1.0 - 1e-6)),
            "tick_ps": [0.05, 0.2, 0.5, 0.7, 0.85, 0.95, 0.99],
        }
    if canvas == "lognormal":
        return {
            "label": "log-normal",
            "log_x": True,
            "transform": lambda p: stats.norm.ppf(np.clip(p, 1e-6, 1.0 - 1e-6)),
            "tick_ps": [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99],
        }
    if canvas == "loglogistic":
        return {
            "label": "log-logistic",
            "log_x": True,
            "transform": lambda p: np.log(np.clip(p, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1.0 - 1e-6))),
            "tick_ps": [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99],
        }
    return {
        "label": "Weibull",
        "log_x": True,
        "transform": lambda p: np.log(-np.log1p(-np.clip(p, 1e-6, 1.0 - 1e-6))),
        "tick_ps": [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99],
    }


def _build_probability_plot(
    records: list[dict[str, Any]],
    opts: ParametricMixtureOptions,
) -> alt.Chart | alt.LayerChart | None:
    """Theme-free Vega-Lite v6 Mixture Probability Plot with brushing & component/distribution merge."""
    cspec = _prob_canvas_spec(opts.probabilityPlotCanvas)
    tr = cspec["transform"]
    log_x = cspec["log_x"]
    tu_pp = records[0]["fit"].get("time_unit") if (records and records[0].get("fit")) else None
    x_title = format_time_label("Time (log scale)" if log_x else "Time", tu_pp)
    y_title = f"Failure Probability ({cspec['label']} scale)"
    x_scale = alt.Scale(type="log") if log_x else alt.Scale(type="linear")

    # Build exact percentage axis tick labels via Vega-Lite labelExpr
    tick_ps = cspec["tick_ps"]
    tick_vals = [float(tr(np.array([p]))[0]) for p in tick_ps]
    label_expr_parts = []
    for tv, tp in zip(tick_vals, tick_ps):
        pct_str = f"{tp * 100:g}%"
        label_expr_parts.append(f"abs(datum.value - ({tv:.6f})) < 0.02 ? '{pct_str}'")
    label_expr = " : ".join(label_expr_parts) + " : ''"
    y_axis = alt.Axis(values=tick_vals, labelExpr=label_expr, grid=opts.probabilityPlotGrid)

    multi_series = len(records) > 1
    curve_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    emp_rows: list[dict[str, Any]] = []
    cens_rows: list[dict[str, Any]] = []
    series_order: list[str] = []

    for idx_r, rec in enumerate(records):
        fit = rec["fit"]
        dist = fit["dist"]
        K = fit["components"]
        dist_lbl = FLEXSURV_DISPLAY_NAMES.get(dist, dist)
        s_lbl = (
            f"{dist_lbl} ({K} comp.)"
            if multi_series
            else f"{dist_lbl}"
        )
        if s_lbl not in series_order:
            series_order.append(s_lbl)

        # Empirical plotting positions (plot once when all records share the same dataset)
        if opts.probabilityPlotEmpiricalPoints and (idx_r == 0 or opts.probabilityPlotMergePlotsAcrossSubgroups):
            ft, fp, fids = _empirical_plotting_positions(
                fit["t1"],
                fit["event"],
                fit["weights"],
                fit["row_ids"],
                rank_adj=opts.probabilityPlotRankAdjustment,
                ties=opts.probabilityPlotTies,
                method=opts.probabilityPlotPlottingPosition,
            )
            if len(ft) > 0:
                y_emp = tr(fp)
                for i in range(len(ft)):
                    if math.isfinite(float(y_emp[i])):
                        emp_rows.append(
                            {
                                "time": float(ft[i]),
                                "y_tr": float(y_emp[i]),
                                "prob_pct": float(fp[i] * 100.0),
                                "series": s_lbl,
                                "_row_id": int(fids[i]),
                            }
                        )

        if opts.probabilityPlotCensoringEvents and (idx_r == 0 or opts.probabilityPlotMergePlotsAcrossSubgroups):
            ev_b = fit["event"].astype(bool)
            ct = fit["t1"][~ev_b]
            ct = ct[np.isfinite(ct) & (ct > 0.0)]
            for tv in ct:
                cens_rows.append({"time": float(tv), "y_tr": float(tick_vals[0]), "series": s_lbl})

        if opts.probabilityPlotFittedCurve:
            x_row = np.zeros(len(fit["cov_names"]), dtype=np.float64)
            times = _adaptive_component_times(fit, x_row, log_x)
            pred = _predict_curve_with_ci(
                fit,
                times,
                "failure",
                x_row,
                ci=opts.probabilityPlotConfidenceIntervals,
                ci_level=opts.probabilityPlotConfidenceIntervalsLevel,
                direction=opts.confidenceIntervalBounds,
                n_draws=opts.confidenceIntervalSimulationDraws,
                seed=opts.seed if opts.setSeed else 1,
            )
            p_est = np.clip(pred["est"], 1e-6, 1.0 - 1e-6)
            y_est = tr(p_est)
            for i in range(len(times)):
                if math.isfinite(float(y_est[i])):
                    curve_rows.append(
                        {
                            "time": float(times[i]),
                            "y_tr": float(y_est[i]),
                            "prob_pct": float(p_est[i] * 100.0),
                            "series": s_lbl,
                            "curve_kind": "Mixture",
                        }
                    )
            if (not multi_series) and K > 1:
                bl_pp, _ = _fit_params_at_x(fit, x_row)
                for k in range(K):
                    c_lbl = f"Component {k + 1}"
                    if c_lbl not in series_order:
                        series_order.append(c_lbl)
                    ev_k = _mixture_eval_curves(dist, times, [bl_pp[k]], [1.0])
                    pk = np.clip(ev_k["cdf"], 1e-6, 1.0 - 1e-6)
                    yk = tr(pk)
                    for i in range(len(times)):
                        if math.isfinite(float(yk[i])):
                            curve_rows.append(
                                {
                                    "time": float(times[i]),
                                    "y_tr": float(yk[i]),
                                    "prob_pct": float(pk[i] * 100.0),
                                    "series": c_lbl,
                                    "curve_kind": "Component",
                                }
                            )
            if opts.probabilityPlotConfidenceIntervals:
                lo_p = np.where(np.isfinite(pred["lcl"]), np.clip(pred["lcl"], 1e-6, 1.0 - 1e-6), np.nan)
                hi_p = np.where(np.isfinite(pred["ucl"]), np.clip(pred["ucl"], 1e-6, 1.0 - 1e-6), np.nan)
                for i in range(len(times)):
                    if math.isfinite(float(lo_p[i])) and math.isfinite(float(hi_p[i])):
                        ylo = float(tr(np.array([lo_p[i]]))[0])
                        yhi = float(tr(np.array([hi_p[i]]))[0])
                        if math.isfinite(ylo) and math.isfinite(yhi):
                            ci_rows.append(
                                {
                                    "time": float(times[i]),
                                    "lo": min(ylo, yhi),
                                    "hi": max(ylo, yhi),
                                    "series": s_lbl,
                                }
                            )

    if not curve_rows and not emp_rows:
        return None

    has_color_series = multi_series or len(series_order) > 1
    y_domain = [min(tick_vals) - 0.15, max(tick_vals) + 0.15]
    y_scale = alt.Scale(domain=y_domain)
    c_scale = _color_scale(opts.probabilityPlotColorPalette, series_order)
    leg = _legend_cfg(opts.probabilityPlotLegend, "Model" if multi_series else "Component") if has_color_series else None

    layers: list[alt.Chart] = []
    if ci_rows:
        df_ci = pl.DataFrame(ci_rows)
        enc_ci: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale),
            "y": alt.Y("lo:Q", title=y_title, scale=y_scale, axis=y_axis),
            "y2": alt.Y2("hi:Q"),
        }
        if multi_series:
            enc_ci["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
        layers.append(alt.Chart(df_ci).mark_area(opacity=0.2, clip=True).encode(**enc_ci))

    if curve_rows:
        df_c = pl.DataFrame(curve_rows)
        dash_scale = alt.Scale(domain=["Mixture", "Component"], range=[[1, 0], [5, 4]])
        enc_c: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale),
            "y": alt.Y("y_tr:Q", title=y_title, scale=y_scale, axis=y_axis),
            "tooltip": [
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("time:Q", title="Time", format=".4g"),
                alt.Tooltip("prob_pct:Q", title="Failure %", format=".2f"),
            ],
        }
        if has_color_series:
            enc_c["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
        if not multi_series and len(series_order) > 1:
            enc_c["strokeDash"] = alt.StrokeDash("curve_kind:N", scale=dash_scale, legend=None)
        layers.append(alt.Chart(df_c).mark_line(strokeWidth=2.0, clip=True).encode(**enc_c))

    if emp_rows:
        df_e = pl.DataFrame(emp_rows)
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        enc_e: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale),
            "y": alt.Y("y_tr:Q", title=y_title, scale=y_scale, axis=y_axis),
            "opacity": alt.condition(sel, alt.value(0.85), alt.value(0.2)),
            "tooltip": [
                alt.Tooltip("time:Q", title="Time", format=".4g"),
                alt.Tooltip("prob_pct:Q", title="Empirical %", format=".2f"),
            ],
        }
        if multi_series and opts.probabilityPlotMergePlotsAcrossSubgroups:
            enc_e["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
        layers.append(alt.Chart(df_e).mark_circle(size=42, clip=True).encode(**enc_e).add_params(sel))

    if cens_rows:
        df_ce = pl.DataFrame(cens_rows)
        layers.append(
            alt.Chart(df_ce)
            .mark_tick(thickness=1.2, size=10, opacity=0.6, clip=True)
            .encode(
                x=alt.X("time:Q", title=x_title, scale=x_scale),
                y=alt.Y("y_tr:Q", title=y_title, scale=y_scale, axis=y_axis),
            )
        )

    chart = alt.layer(*layers) if len(layers) > 1 else layers[0]
    return chart.properties(width=480, height=340)


def _km_observed_histogram(
    t1: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray,
    *,
    log_x: bool,
    bin_rule: str,
    n_bins: int,
) -> pl.DataFrame | None:
    """Compute KM probability-mass density histogram (exact parity with `.sapmObservedDensity`)."""
    w_int = np.maximum(np.round(weights).astype(int), 1)
    t_exp = np.repeat(t1, w_int)
    if log_x:
        t_exp = t_exp[t_exp > 0.0]
        if len(t_exp) == 0:
            return None
        vals = np.log(t_exp)
    else:
        vals = t_exp[np.isfinite(t_exp)]
    if len(np.unique(vals)) < 2:
        return None

    kind = bin_rule if bin_rule in ("manual", "sturges", "scott", "doane", "fd") else "fd"
    edges, _ = jg.histogram_bin_edges(
        vals,
        bin_width_type=kind,
        manual_bins=max(3, min(int(n_bins), 500)),
        use_pretty=False,
    )
    if len(edges) > 501:
        edges = np.linspace(float(edges[0]), float(edges[-1]), 101, dtype=np.float64)
    if not log_x:
        edges = np.maximum(0.0, edges)
        edges = np.unique(edges)
    if len(edges) < 2:
        return None

    km = kaplan_meier_fit(t1, event, weights=weights)
    km_t = km["time"]
    km_s = km["surv"]
    masses = -np.diff(np.concatenate([[1.0], km_s]))
    km_pos = km_t > 0.0 if log_x else np.isfinite(km_t)
    km_x = np.log(km_t[km_pos]) if log_x else km_t[km_pos]
    masses = masses[km_pos]

    rows = []
    for i in range(len(edges) - 1):
        lo_e, hi_e = float(edges[i]), float(edges[i + 1])
        width = hi_e - lo_e
        if width <= 0.0:
            continue
        if i == 0:
            in_bin = (km_x >= lo_e) & (km_x <= hi_e)
        else:
            in_bin = (km_x > lo_e) & (km_x <= hi_e)
        dens = float(np.sum(masses[in_bin])) / width
        rows.append(
            {
                "bin_start": math.exp(lo_e) if log_x else lo_e,
                "bin_end": math.exp(hi_e) if log_x else hi_e,
                "density": dens,
            }
        )
    return pl.DataFrame(rows) if rows else None


def _build_density_plot(
    records: list[dict[str, Any]],
    opts: ParametricMixtureOptions,
) -> alt.Chart | alt.LayerChart | None:
    """Theme-free Vega-Lite v6 Density / Histogram Plot with pre-binned KM histogram."""
    log_x = opts.densityPlotXAxisTransformation == "log"
    tu_dp = records[0]["fit"].get("time_unit") if (records and records[0].get("fit")) else None
    x_title = format_time_label("Time (log scale)" if log_x else "Time", tu_dp)
    y_title = "Density"
    multi_dist = len(records) > 1

    first_fit = records[0]["fit"]
    hist_df: pl.DataFrame | None = None
    if opts.densityPlotObservedData and opts.censoringType == "right" and first_fit["event"] is not None:
        hist_df = _km_observed_histogram(
            first_fit["t1"],
            first_fit["event"],
            first_fit["weights"],
            log_x=log_x,
            bin_rule=opts.densityPlotObservedDataBinWidthType,
            n_bins=opts.densityPlotObservedDataNumberOfBins,
        )

    curve_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    series_order: list[str] = []
    for rec in records:
        fit = rec["fit"]
        dist = fit["dist"]
        dist_lbl = FLEXSURV_DISPLAY_NAMES.get(dist, dist)
        lbl = f"{dist_lbl} ({fit['components']} comp.)" if multi_dist else "Fitted density"
        if lbl not in series_order:
            series_order.append(lbl)
        x_row = np.zeros(len(fit["cov_names"]), dtype=np.float64)
        times = _adaptive_component_times(fit, x_row, log_x)
        pred = _predict_curve_with_ci(
            fit,
            times,
            "density",
            x_row,
            ci=opts.densityPlotConfidenceIntervals,
            ci_level=opts.densityPlotConfidenceIntervalsLevel,
            direction=opts.confidenceIntervalBounds,
            n_draws=opts.confidenceIntervalSimulationDraws,
            seed=opts.seed if opts.setSeed else 1,
        )
        mult = times if log_x else np.ones_like(times)
        est = pred["est"] * mult
        lcl = pred["lcl"] * mult
        ucl = pred["ucl"] * mult
        for i in range(len(times)):
            if math.isfinite(float(est[i])):
                curve_rows.append({"time": float(times[i]), "density": float(est[i]), "series": lbl})
            if opts.densityPlotConfidenceIntervals and math.isfinite(float(lcl[i])) and math.isfinite(float(ucl[i])):
                ci_rows.append({"time": float(times[i]), "lo": float(lcl[i]), "hi": float(ucl[i]), "series": lbl})

    if not curve_rows:
        return None

    x_vals_all: list[float] = [float(r["time"]) for r in curve_rows if math.isfinite(float(r["time"]))]
    y_vals_all: list[float] = [0.0, *(float(r["density"]) for r in curve_rows if math.isfinite(float(r["density"])))]
    if hist_df is not None and hist_df.height > 0:
        x_vals_all.extend(float(v) for v in hist_df["bin_start"].to_list() if v is not None and math.isfinite(float(v)))
        x_vals_all.extend(float(v) for v in hist_df["bin_end"].to_list() if v is not None and math.isfinite(float(v)))
        y_vals_all.extend(float(v) for v in hist_df["density"].to_list() if v is not None and math.isfinite(float(v)))

    if log_x:
        pos_x = [v for v in x_vals_all if v > 0.0]
        x_dom, x_ticks = nice_log_domain_and_ticks(min(pos_x) if pos_x else 0.1, max(pos_x) if pos_x else 10.0)
        x_scale = alt.Scale(type="log", domain=x_dom, nice=False)
        x_axis = alt.Axis(values=x_ticks, title=x_title)
    else:
        x_hi_lin = max(x_vals_all) if x_vals_all else 1.0
        x_ticks = [float(v) for v in jg.pretty_breaks(0.0, x_hi_lin, n=6)]
        x_dom = [min(0.0, x_ticks[0]), max(x_hi_lin, x_ticks[-1])]
        x_scale = alt.Scale(domain=x_dom, zero=True, nice=False)
        x_axis = alt.Axis(values=x_ticks, title=x_title)

    ci_lo_list = [float(r["lo"]) for r in ci_rows] if ci_rows else None
    ci_hi_list = [float(r["hi"]) for r in ci_rows] if ci_rows else None
    _, y_hi_lim = plot_estimate_range(y_vals_all, ci_lo_list, ci_hi_list, bounded=False)
    if not math.isfinite(y_hi_lim) or y_hi_lim <= 0.0:
        y_hi_lim = 1.0
    y_ticks = [float(v) for v in jg.pretty_breaks(0.0, y_hi_lim, n=5)]
    y_dom = [0.0, max(y_hi_lim, y_ticks[-1])]
    y_scale = alt.Scale(domain=y_dom, zero=True, nice=False)
    y_axis = alt.Axis(values=y_ticks, title=y_title)

    layers: list[alt.Chart] = []
    if hist_df is not None and hist_df.height > 0:
        layers.append(
            alt.Chart(hist_df)
            .mark_bar(opacity=0.35, clip=True)
            .encode(
                x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, scale=x_scale, axis=x_axis),
                x2=alt.X2("bin_end:Q"),
                y=alt.Y("density:Q", title=y_title, scale=y_scale, axis=y_axis),
                tooltip=[
                    alt.Tooltip("bin_start:Q", title="From", format=".4g"),
                    alt.Tooltip("bin_end:Q", title="To", format=".4g"),
                    alt.Tooltip("density:Q", title="Observed density", format=".4g"),
                ],
            )
        )

    c_scale = _color_scale(opts.colorPalette, series_order)
    leg = _legend_cfg(opts.plotLegend, "Distribution") if multi_dist else None
    if ci_rows:
        df_ci = pl.DataFrame(ci_rows)
        enc_dci: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale, axis=x_axis),
            "y": alt.Y("lo:Q", title=y_title, scale=y_scale, axis=y_axis),
            "y2": alt.Y2("hi:Q"),
        }
        if multi_dist:
            enc_dci["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
        layers.append(alt.Chart(df_ci).mark_area(opacity=0.2, clip=True).encode(**enc_dci))

    df_c = pl.DataFrame(curve_rows)
    enc_l: dict[str, Any] = {
        "x": alt.X("time:Q", title=x_title, scale=x_scale, axis=x_axis),
        "y": alt.Y("density:Q", title=y_title, scale=y_scale, axis=y_axis),
        "tooltip": [
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("time:Q", title="Time", format=".4g"),
            alt.Tooltip("density:Q", title="Density", format=".4g"),
        ],
    }
    if multi_dist:
        enc_l["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
    layers.append(alt.Chart(df_c).mark_line(strokeWidth=2.0, clip=True).encode(**enc_l))

    chart = alt.layer(*layers) if len(layers) > 1 else layers[0]
    return chart.properties(width=480, height=320)


def _compute_obs_residuals(
    fit: dict[str, Any], censoring_type: str, res_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-observation `(residuals, fitted_mean)` for Response or Cox-Snell residuals."""
    dist = fit["dist"]
    n = fit["n_obs"]
    X = fit["X"]
    t1 = fit["t1"]
    t2 = fit["t2"]

    if res_type == "coxSnell":
        if censoring_type == "interval":
            raise ValueError("Cox-Snell residuals are not available for interval-censored data.")
        res = np.empty(n, dtype=np.float64)
        for i in range(n):
            bl, pr = _fit_params_at_x(fit, X[i])
            if censoring_type == "counting" and t2 is not None:
                h2 = float(_mixture_eval_curves(dist, np.array([t2[i]]), bl, pr)["cumhaz"][0])
                h1 = float(_mixture_eval_curves(dist, np.array([t1[i]]), bl, pr)["cumhaz"][0]) if t1[i] > 0.0 else 0.0
                res[i] = max(0.0, h2 - h1)
            else:
                res[i] = float(_mixture_eval_curves(dist, np.array([t1[i]]), bl, pr)["cumhaz"][0])
        return res, np.full(n, np.nan)

    # Response residuals: t - E[T | x_i]
    if censoring_type == "interval":
        raise ValueError("Response residuals are not available for interval-censored data.")
    t_obs = t2 if (censoring_type == "counting" and t2 is not None) else t1
    means = np.empty(n, dtype=np.float64)
    if X.shape[1] == 0:
        bl0, pr0 = _fit_params_at_x(fit, np.zeros(0))
        means[:] = _mixture_mean(dist, bl0, pr0)
    else:
        for i in range(n):
            bl, pr = _fit_params_at_x(fit, X[i])
            means[i] = _mixture_mean(dist, bl, pr)
    return t_obs - means, means


def _build_cox_snell_na_plot(
    cs_res: np.ndarray, event: np.ndarray, weights: np.ndarray
) -> alt.LayerChart | None:
    """Cox-Snell `H_mix(t) = -log S_mix(t)` vs. Nelson-Aalen cumulative hazard + 45-degree line."""
    keep = np.isfinite(cs_res) & (cs_res >= 0.0)
    if not np.any(keep):
        return None
    km = kaplan_meier_fit(cs_res[keep], event[keep], weights=weights[keep], estimator="fleming-harrington")
    r_vals = km["time"]
    h_na = km["cumhaz"]
    fin = np.isfinite(r_vals) & np.isfinite(h_na)
    if not np.any(fin):
        return None
    r_vals, h_na = r_vals[fin], h_na[fin]
    max_v = float(max(np.max(r_vals), np.max(h_na), 1e-6))
    df_na = pl.DataFrame({"cs": r_vals, "na": h_na})
    df_ref = pl.DataFrame({"x": [0.0, max_v], "y": [0.0, max_v]})
    x_title = "Cox-Snell Residual"
    y_title = "Nelson-Aalen Cumulative Hazard"

    step_curve = (
        alt.Chart(df_na)
        .mark_line(interpolate="step-after", strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("cs:Q", title=x_title),
            y=alt.Y("na:Q", title=y_title),
            tooltip=[
                alt.Tooltip("cs:Q", title="Cox-Snell residual", format=".4g"),
                alt.Tooltip("na:Q", title="Nelson-Aalen H(r)", format=".4g"),
            ],
        )
    )
    ref_line = (
        alt.Chart(df_ref)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title),
            y=alt.Y("y:Q", title=y_title),
        )
    )
    return alt.layer(ref_line, step_curve).properties(width=460, height=320)


def _build_prebinned_histogram_chart(
    values: np.ndarray, x_title: str, bins: int = 20
) -> alt.Chart | None:
    fin = values[np.isfinite(values)]
    if len(fin) < 2:
        return None
    counts, edges = np.histogram(fin, bins=min(bins, max(5, int(math.sqrt(len(fin))))))
    df_h = pl.DataFrame(
        {
            "bin_start": edges[:-1].astype(float),
            "bin_end": edges[1:].astype(float),
            "count": counts.astype(int),
        }
    )
    return (
        alt.Chart(df_h)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="From", format=".4g"),
                alt.Tooltip("bin_end:Q", title="To", format=".4g"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(width=460, height=300)
    )


def _build_residual_scatter(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    row_ids: list[int],
    x_title: str,
    y_title: str,
    *,
    zero_line: bool = True,
) -> alt.Chart | alt.LayerChart | None:
    keep = np.isfinite(x_vals) & np.isfinite(y_vals)
    if not np.any(keep):
        return None
    df_s = pl.DataFrame(
        {
            "x": x_vals[keep].astype(float),
            "y": y_vals[keep].astype(float),
            "_row_id": [int(row_ids[i]) for i in np.nonzero(keep)[0]],
        }
    )
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    pts = (
        alt.Chart(df_s)
        .mark_circle(size=45, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title),
            y=alt.Y("y:Q", title=y_title),
            opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
            tooltip=[
                alt.Tooltip("x:Q", title=x_title, format=".4g"),
                alt.Tooltip("y:Q", title=y_title, format=".4g"),
            ],
        )
        .add_params(sel)
    )
    if zero_line:
        rule = (
            alt.Chart(pl.DataFrame({"y0": [0.0]}))
            .mark_rule(strokeDash=[4, 4], clip=True)
            .encode(y=alt.Y("y0:Q", title=y_title))
        )
        return alt.layer(rule, pts).properties(width=460, height=300)
    return pts.properties(width=460, height=300)


def _build_prediction_curve_plot(
    plot_series: list[dict[str, Any]],
    *,
    x_title: str,
    y_title: str,
    opts: ParametricMixtureOptions,
    bounded_01: bool = False,
    km_overlay: dict[str, np.ndarray] | None = None,
) -> alt.Chart | alt.LayerChart | None:
    line_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    order: list[str] = []
    for s in plot_series:
        lbl = s["label"]
        if lbl not in order:
            order.append(lbl)
        t_arr = s["time"]
        est = s["est"]
        lcl = s["lcl"]
        ucl = s["ucl"]
        for i in range(len(t_arr)):
            if math.isfinite(float(est[i])):
                line_rows.append({"time": float(t_arr[i]), "value": float(est[i]), "series": lbl})
            if opts.predictionsDisplayConfidenceIntervals and math.isfinite(float(lcl[i])) and math.isfinite(float(ucl[i])):
                ci_rows.append({"time": float(t_arr[i]), "lo": float(lcl[i]), "hi": float(ucl[i]), "series": lbl})

    if not line_rows:
        return None
    multi = len(order) > 1
    c_scale = _color_scale(opts.colorPalette, order)
    leg = _legend_cfg(opts.plotLegend, "Series") if multi else None
    y_scale = alt.Scale(domain=[0.0, 1.0]) if bounded_01 else alt.Scale(type="linear")
    x_scale = alt.Scale(type="log") if opts.predictionsXAxisTransformation == "log" else alt.Scale(type="linear")

    layers: list[alt.Chart] = []
    if ci_rows:
        df_ci = pl.DataFrame(ci_rows)
        enc_pci: dict[str, Any] = {
            "x": alt.X("time:Q", title=x_title, scale=x_scale),
            "y": alt.Y("lo:Q", title=y_title, scale=y_scale),
            "y2": alt.Y2("hi:Q"),
        }
        if multi:
            enc_pci["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
        layers.append(alt.Chart(df_ci).mark_area(opacity=0.2, clip=True).encode(**enc_pci))
    df_l = pl.DataFrame(line_rows)
    enc_l: dict[str, Any] = {
        "x": alt.X("time:Q", title=x_title, scale=x_scale),
        "y": alt.Y("value:Q", title=y_title, scale=y_scale),
        "tooltip": [
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("time:Q", title=x_title, format=".4g"),
            alt.Tooltip("value:Q", title=y_title, format=".4g"),
        ],
    }
    if multi:
        enc_l["color"] = alt.Color("series:N", scale=c_scale, legend=leg)
    layers.append(alt.Chart(df_l).mark_line(strokeWidth=2.0, clip=True).encode(**enc_l))

    if km_overlay is not None and len(km_overlay["time"]) > 0:
        df_km = pl.DataFrame({"time": km_overlay["time"], "surv": km_overlay["surv"]})
        layers.append(
            alt.Chart(df_km)
            .mark_line(interpolate="step-after", strokeDash=[4, 3], strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("time:Q", title=x_title, scale=x_scale),
                y=alt.Y("surv:Q", title=y_title, scale=y_scale),
            )
        )

    chart = alt.layer(*layers) if len(layers) > 1 else layers[0]
    return chart.properties(width=480, height=320)


# ---------------------------------------------------------------------------
# Report Builders (Tables + Plots + Exports)
# ---------------------------------------------------------------------------


def _export_prefix(rec: dict[str, Any], opts: ParametricMixtureOptions, multiple: bool) -> str:
    parts: list[str] = []
    user_p = opts.exportColumnPrefix.strip()
    if user_p:
        parts.append(user_p)
    if multiple:
        code = FLEXSURV_SHORT_CODES.get(rec["dist"], rec["dist"].upper())
        mp = f"{code}-M{rec['model_idx']}-Mix{rec['components']}"
        if opts.subgroup:
            sg_code = "All" if rec["subgroup_key"] is None else f"G-{rec['subgroup_label']}"
            mp = f"{mp}-{sg_code}"
        parts.append(mp)
    return (": ".join(parts) + ": ") if parts else ""


def _col(
    key: str,
    label: str,
    *,
    type: str = "number",
    overtitle: str | None = None,
    combineAbove: bool = False,
) -> jasp.TableColumn:
    return jasp.TableColumn(
        key=key,
        label=label,
        type=type,  # type: ignore[arg-type]
        overtitle=overtitle,
        combineAbove=combineAbove,
    )


def _fn(fn_id: str, text: str) -> jasp.Footnote:
    return jasp.Footnote(id=fn_id, text=text)


def _add_model_info_cols(
    cols: list[jasp.TableColumn],
    *,
    show_subgroup: bool,
    show_dist: bool,
    show_model: bool,
    show_comp: bool,
) -> None:
    if show_subgroup:
        cols.append(_col("subgroup", "Subgroup", type="string", combineAbove=True))
    if show_dist:
        cols.append(_col("distribution", "Distribution", type="string", combineAbove=True))
    if show_model:
        cols.append(_col("model", "Model", type="string", combineAbove=True))
    if show_comp:
        cols.append(_col("components", "Components", type="int", combineAbove=True))


def _row_model_info(
    rec: dict[str, Any],
    *,
    show_subgroup: bool,
    show_dist: bool,
    show_model: bool,
    show_comp: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if show_subgroup:
        out["subgroup"] = rec["subgroup_label"]
    if show_dist:
        out["distribution"] = FLEXSURV_DISPLAY_NAMES.get(rec["dist"], rec["dist"])
    if show_model:
        out["model"] = rec["model_title"]
    if show_comp:
        out["components"] = int(rec["components"])
    return out


# ---------------------------------------------------------------------------
# Main NEO Analysis Entrypoint
# ---------------------------------------------------------------------------


@jasp.analysis("ParametricMixtureSurvivalAnalysis", options_model=ParametricMixtureOptions)
def parametric_mixture_survival_analysis(
    datasets: dict[str, jasp.Dataset],
    opts: ParametricMixtureOptions,
) -> jasp.Report:
    """NEO JASP Parametric Mixture Survival Analysis."""
    report = jasp.Report()
    data = resolve_primary_dataset(datasets)
    pred_data = datasets.get("predictionData") if isinstance(datasets, Mapping) else None

    if data is None:
        return report

    # Readiness check
    ctype = opts.censoringType or "right"
    if ctype == "interval":
        ready = bool(opts.intervalStart and opts.intervalEnd)
    elif ctype == "counting":
        ready = bool(opts.intervalStart and opts.intervalEnd and opts.eventStatus)
    else:
        ready = bool(opts.timeToEvent and opts.eventStatus)

    if not ready:
        return report

    # Resolve target distributions, component counts, models & starting probabilities
    try:
        distributions = _selected_distributions(opts)
        comp_counts = _selected_component_counts(opts)
        models = _extract_models(opts)
        has_mixtures = any(k > 1 for k in comp_counts)
        if has_mixtures:
            if not (
                opts.mixtureStartingValuesKMeans
                or opts.mixtureStartingValuesQuantiles
                or opts.mixtureStartTails
                or opts.mixtureStartingValuesSplitOfThePreviousSolution
                or opts.mixtureStartingValuesRandom
            ):
                raise ValueError("At least one starting value method must be selected.")
            start_probs = _parse_membership_probs(opts.mixtureStartMembershipProbabilities)
        else:
            start_probs = (0.95,)
    except ValueError as exc:
        report.callout("input_error", str(exc), level="error", title="Input Error")
        return report

    # Collect needed columns for single projected read (cache-friendly!)
    all_pred_cols = [c for m in models for term in m["terms"] for c in term]
    needed_cols = list(
        dict.fromkeys(
            c
            for c in [
                opts.timeToEvent if ctype in ("right", "left") else "",
                opts.intervalStart if ctype in ("interval", "counting") else "",
                opts.intervalEnd if ctype in ("interval", "counting") else "",
                opts.eventStatus if ctype != "interval" else "",
                opts.weights,
                *opts.subgroup,
                *all_pred_cols,
            ]
            if c and c in data.columns
        )
    )
    if not needed_cols:
        return report

    view = data.select(needed_cols)
    df_meta = view.to_polars(include_row_id=True)
    raw_row_ids = df_meta["__row_id"].to_list()

    # Resolve eventIndicator default if blank (pick second level or "1")
    event_ind = opts.eventIndicator
    if ctype != "interval" and not event_ind and opts.eventStatus in df_meta.columns:
        lvls_ev = [str(x) for x in jasp.factor_levels(df_meta[opts.eventStatus])]
        if len(lvls_ev) >= 2:
            event_ind = lvls_ev[1]
        elif len(lvls_ev) == 1:
            event_ind = lvls_ev[0]
        else:
            event_ind = "1"

    # Build subgroup keys (preserving exact Arrow Dictionary factor level order!)
    subgroup_cols = tuple(c for c in opts.subgroup if c in df_meta.columns)
    subgroup_specs: list[tuple[tuple[str, ...] | None, str]] = []
    if subgroup_cols:
        if opts.outputFormattingIncludeFullDatasetInSubgroupAnalysis:
            subgroup_specs.append((None, "Full dataset"))
        level_lists = []
        for sc in subgroup_cols:
            lvls = [str(x) for x in jasp.factor_levels(df_meta[sc])]
            if not lvls:
                lvls = list(dict.fromkeys(v for v in col_to_str_list(df_meta[sc]) if v is not None))
            level_lists.append(lvls)
        combos: list[tuple[str, ...]] = [()]
        for lvls in level_lists:
            combos = [(*c, lv) for c in combos for lv in lvls]
        for key in combos:
            lbl = ", ".join(f"{decode_col(data, sc)} = {sv}" for sc, sv in zip(subgroup_cols, key))
            subgroup_specs.append((key, lbl))
    else:
        subgroup_specs.append((None, "Full dataset"))

    # --- 1. Censoring Summary Table ---
    if opts.censoringSummary:
        cs_cols: list[jasp.TableColumn] = []
        if subgroup_cols:
            cs_cols.append(_col("subgroup", "Subgroup", type="string", combineAbove=True))
        cs_cols.extend(
            [
                _col("type", "Type", type="string"),
                _col("count", "Count", type="int"),
            ]
        )
        cs_rows: list[dict[str, Any]] = []
        for sg_key, sg_lbl in subgroup_specs:
            try:
                _, _, t1_s, t2_s, ev_s, w_s = _extract_subgroup_arrays(
                    df_meta,
                    censoring_type=ctype,
                    time_col=opts.timeToEvent,
                    start_col=opts.intervalStart,
                    end_col=opts.intervalEnd,
                    event_col=opts.eventStatus,
                    event_indicator=event_ind,
                    weights_col=opts.weights,
                    subgroup_cols=subgroup_cols,
                    subgroup_key=sg_key,
                    predictor_cols=tuple(dict.fromkeys(all_pred_cols)),
                )
                rows_sg = censoring_summary_rows(
                    ctype, event=ev_s, t_start=t1_s, t_end=t2_s, weights=w_s
                )
                for r in rows_sg:
                    row_d = {"subgroup": sg_lbl, **r} if subgroup_cols else r
                    cs_rows.append(row_d)
            except ValueError:
                pass
        report.table("censoring_summary", "Censoring Summary", columns=cs_cols, rows=cs_rows)

    # --- 2. Fit all (Subgroup, Distribution, Model, K) cells via cached `@jasp.step` ---
    factor_cols_tuple = tuple(c for c in opts.factors if c in df_meta.columns)
    seed_eff = int(opts.seed) if opts.setSeed else 1
    records: list[dict[str, Any]] = []

    for sg_key, sg_lbl in subgroup_specs:
        for dist in distributions:
            for m_idx, model in enumerate(models, start=1):
                prev_fit: dict[str, Any] | None = None
                for K in sorted(comp_counts):
                    jasp.check_cancelled()
                    fixed_p = _extract_fixed_params(opts, dist, K)
                    # Select only columns needed for this specific model & subgroup
                    m_preds = tuple(dict.fromkeys(c for term in model["terms"] for c in term))
                    step_cols = list(
                        dict.fromkeys(
                            c
                            for c in [
                                opts.timeToEvent if ctype in ("right", "left") else "",
                                opts.intervalStart if ctype in ("interval", "counting") else "",
                                opts.intervalEnd if ctype in ("interval", "counting") else "",
                                opts.eventStatus if ctype != "interval" else "",
                                opts.weights,
                                *subgroup_cols,
                                *m_preds,
                            ]
                            if c and c in data.columns
                        )
                    )
                    step_view = data.select(step_cols)
                    fit_obj: dict[str, Any] | None = None
                    err_msg: str | None = None
                    try:
                        fit_obj = _fit_mixture_step(
                            step_view,
                            censoring_type=ctype,
                            time_col=opts.timeToEvent,
                            start_col=opts.intervalStart,
                            end_col=opts.intervalEnd,
                            event_col=opts.eventStatus,
                            event_indicator=event_ind,
                            weights_col=opts.weights,
                            subgroup_cols=subgroup_cols,
                            subgroup_key=sg_key,
                            factor_cols=factor_cols_tuple,
                            model_terms=model["terms"],
                            dist=dist,
                            components=K,
                            fixed_params=fixed_p,
                            constrain_spread=opts.mixtureConstrainMinimumSpread,
                            spread_type=opts.mixtureConstrainMinimumSpreadType,
                            min_sd=opts.mixtureMinimumLogTimeSd,
                            min_sd_rel=opts.mixtureMinimumLogTimeSdRelative,
                            start_kmeans=opts.mixtureStartingValuesKMeans,
                            start_quantiles=opts.mixtureStartingValuesQuantiles,
                            start_tails=opts.mixtureStartTails,
                            start_split=opts.mixtureStartingValuesSplitOfThePreviousSolution,
                            start_random=opts.mixtureStartingValuesRandom,
                            start_random_count=opts.mixtureStartingValuesRandomCount,
                            start_probs=start_probs,
                            em_iterations=opts.mixtureEmIterations,
                            seed=seed_eff,
                            previous_fit=prev_fit if (prev_fit is not None and prev_fit["components"] == K - 1) else None,
                        )
                        prev_fit = fit_obj
                    except Exception as exc:
                        err_msg = str(exc)
                        prev_fit = None

                    records.append(
                        {
                            "subgroup_key": sg_key,
                            "subgroup_label": sg_lbl,
                            "dist": dist,
                            "model_id": model["id"],
                            "model_title": model["title"],
                            "model_idx": m_idx,
                            "model_terms": model["terms"],
                            "components": K,
                            "fit": fit_obj,
                            "error": err_msg,
                        }
                    )

    successful = [r for r in records if r["fit"] is not None]
    if not successful:
        err_text = "; ".join(dict.fromkeys(r["error"] for r in records if r["error"])) or "Model fitting failed."
        report.callout("fit_error", err_text, level="error", title="Estimation Failed")
        return report

    selected = _select_models(records, opts)
    selected_mixtures = [r for r in selected if r["fit"] is not None and r["components"] > 1]

    always_info = opts.outputFormattingAlwaysDisplayModelInformation
    show_sg_all = bool(subgroup_cols)
    show_dist_all = always_info or len(distributions) > 1
    show_model_all = always_info or len(models) > 1
    show_comp_all = always_info or len(comp_counts) > 1

    # --- 3. Model Summary Table(s) ---
    if opts.modelSummary:
        # Group summary tables according to outputFormattingCompareModelsAcross*
        summary_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for rec in records:
            gkey = (
                rec["subgroup_label"],
                None if opts.outputFormattingCompareModelsAcrossDistributions else rec["dist"],
                None if opts.outputFormattingCompareModelsAcrossComponents else rec["components"],
            )
            summary_groups.setdefault(gkey, []).append(rec)

        for g_idx, (gkey, grecs) in enumerate(summary_groups.items()):
            compare_models = len(grecs) > 1 and len({r["subgroup_label"] for r in grecs}) == 1
            show_d = show_dist_all and (opts.outputFormattingCompareModelsAcrossDistributions or always_info)
            show_c = show_comp_all and (opts.outputFormattingCompareModelsAcrossComponents or always_info)
            cols: list[jasp.TableColumn] = []
            _add_model_info_cols(
                cols,
                show_subgroup=show_sg_all and len(summary_groups) == 1,
                show_dist=show_d,
                show_model=show_model_all,
                show_comp=show_c,
            )
            cols.extend(
                [
                    _col("logLik", "Log Lik.", type="number"),
                    _col("df", "df", type="int"),
                    _col("aic", "AIC", type="number"),
                    _col("bic", "BIC", type="number"),
                ]
            )
            if opts.modelSummaryAicWeights and compare_models:
                cols.append(_col("aicWeight", "AIC Weight", type="number"))
            if opts.modelSummaryBicWeights and compare_models:
                cols.append(_col("bicWeight", "BIC Weight", type="number"))
            if opts.modelSummaryRankModels and compare_models:
                cols.append(_col("rank", "Rank", type="int"))

            aic_vals = [r["fit"]["aic"] if r["fit"] is not None else None for r in grecs]
            bic_vals = [r["fit"]["bic"] if r["fit"] is not None else None for r in grecs]
            aic_w = _information_criteria_weights(aic_vals) if (opts.modelSummaryAicWeights and compare_models) else []
            bic_w = _information_criteria_weights(bic_vals) if (opts.modelSummaryBicWeights and compare_models) else []

            rows_s: list[dict[str, Any]] = []
            for i, rec in enumerate(grecs):
                fit = rec["fit"]
                rd = _row_model_info(
                    rec,
                    show_subgroup=show_sg_all and len(summary_groups) == 1,
                    show_dist=show_d,
                    show_model=show_model_all,
                    show_comp=show_c,
                )
                rd["logLik"] = safe_float(fit["loglik"]) if fit is not None else None
                rd["df"] = int(fit["df"]) if fit is not None else None
                rd["aic"] = safe_float(fit["aic"]) if fit is not None else None
                rd["bic"] = safe_float(fit["bic"]) if fit is not None else None
                if opts.modelSummaryAicWeights and compare_models:
                    rd["aicWeight"] = safe_float(aic_w[i])
                if opts.modelSummaryBicWeights and compare_models:
                    rd["bicWeight"] = safe_float(bic_w[i])
                rows_s.append(rd)

            if opts.modelSummaryRankModels and compare_models:
                rank_by = opts.modelSummaryRankModelsBy
                key_name = "logLik" if rank_by == "logLik" else ("bic" if rank_by == "bic" else "aic")
                rev = key_name == "logLik"

                def _rank_key(row: dict[str, Any]) -> tuple[int, float]:
                    v = row.get(key_name)
                    if v is None or not math.isfinite(float(v)):
                        return (1, 0.0)
                    return (0, -float(v) if rev else float(v))

                rows_s.sort(key=_rank_key)
                for r_i, row in enumerate(rows_s, start=1):
                    row["rank"] = r_i if row.get(key_name) is not None else None

            footnotes: list[jasp.Footnote] = []
            fn_i = 0
            # Nested lower-K local optimum check
            by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for rec in grecs:
                if rec["fit"] is not None:
                    by_cell.setdefault((rec["dist"], rec["model_id"]), []).append(rec)
            for cell_recs in by_cell.values():
                cell_recs.sort(key=lambda r: r["components"])
                best_prev_ll = -float("inf")
                best_prev_k = 1
                for rec in cell_recs:
                    ll_c = float(rec["fit"]["loglik"])
                    if rec["components"] > 1 and ll_c < best_prev_ll - 1e-6:
                        fn_i += 1
                        footnotes.append(
                            _fn(
                                f"fn_loc_{g_idx}_{fn_i}",
                                f"{FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])} ({rec['components']} components): "
                                f"The log-likelihood is lower than that of the nested model with {best_prev_k} component(s); "
                                "the reported estimates are a local optimum. Consider more random starts.",
                            )
                        )
                    if ll_c > best_prev_ll:
                        best_prev_ll = ll_c
                        best_prev_k = rec["components"]

            if ctype in ("counting", "interval") and any(r["components"] > 1 and r["fit"] is not None for r in grecs):
                fn_i += 1
                footnotes.append(
                    _fn(
                        f"fn_indep_{g_idx}_{fn_i}",
                        "Each row is treated as an independent observation. Repeated intervals from the same subject are not linked to a common mixture component.",
                    )
                )

            # Spread constraint note
            if opts.mixtureConstrainMinimumSpread:
                c_seen = next((r["fit"]["constraint"] for r in grecs if r["fit"] and r["fit"].get("constraint")), None)
                if c_seen is not None:
                    fn_i += 1
                    footnotes.append(
                        _fn(
                            f"fn_constr_{g_idx}_{fn_i}",
                            f"Minimum component log-time SD constrained to >= {c_seen['minimumLogTimeSd']:.4g} "
                            f"({c_seen['parameter']} {'≥' if c_seen['direction'] == 'lower' else '≤'} {c_seen['naturalBound']:.4g}).",
                        )
                    )

            for rec in grecs:
                if rec["error"]:
                    fn_i += 1
                    footnotes.append(
                        _fn(
                            f"fn_err_{g_idx}_{fn_i}",
                            f"Error ({FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])}, {rec['components']} comp.): {rec['error']}",
                        )
                    )
                elif rec["fit"] is not None:
                    for wm in _fit_warning_messages(rec["fit"]):
                        fn_i += 1
                        footnotes.append(
                            _fn(
                                f"fn_warn_{g_idx}_{fn_i}",
                                f"{FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])} ({rec['components']} comp.): {wm}",
                            )
                        )

            first_valid = next((r["fit"] for r in grecs if r["fit"] is not None), None)
            if first_valid is not None and first_valid["missing_count"] > 0:
                fn_i += 1
                footnotes.append(
                    _fn(
                        f"fn_miss_{g_idx}_{fn_i}",
                        f"{first_valid['missing_count']} observation(s) were excluded due to missing values.",
                    )
                )

            tbl_id = "summary_table" if len(summary_groups) == 1 else slug(f"summary_table_{g_idx + 1}")
            title_parts = ["Model Summary"]
            if len(summary_groups) > 1:
                extras = [str(x) for x in gkey if x is not None and x != "Full dataset"]
                if extras:
                    title_parts.append(f"({', '.join(extras)})")
            report.table(tbl_id, " ".join(title_parts), columns=cols, rows=rows_s, footnotes=footnotes)

    # --- 4. Sequential Model Comparison (LRT) ---
    if opts.sequentialModelComparison and len(models) >= 2:
        lrt_cols: list[jasp.TableColumn] = []
        _add_model_info_cols(
            lrt_cols,
            show_subgroup=show_sg_all,
            show_dist=show_dist_all,
            show_model=False,
            show_comp=show_comp_all,
        )
        lrt_cols.extend(
            [
                _col("model0", "H₀", type="string"),
                _col("model1", "H₁", type="string"),
                _col("chi2", "χ²", type="number"),
                _col("df", "df", type="int"),
                _col("pValue", "p", type="pvalue"),
            ]
        )
        lrt_rows: list[dict[str, Any]] = []
        by_dc: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        for rec in records:
            by_dc.setdefault((rec["subgroup_label"], rec["dist"], rec["components"]), []).append(rec)
        for grp in by_dc.values():
            grp.sort(key=lambda r: r["model_idx"])
            for i in range(len(grp) - 1):
                r0, r1 = grp[i], grp[i + 1]
                f0, f1 = r0["fit"], r1["fit"]
                rd = _row_model_info(
                    r0, show_subgroup=show_sg_all, show_dist=show_dist_all, show_model=False, show_comp=show_comp_all
                )
                rd["model0"] = r0["model_title"]
                rd["model1"] = r1["model_title"]
                if f0 is not None and f1 is not None:
                    ddf = int(f1["df"] - f0["df"])
                    chi2 = max(0.0, 2.0 * (float(f1["loglik"]) - float(f0["loglik"])))
                    active_c = (f0.get("constraint") and f0["constraint"]["active"]) or (
                        f1.get("constraint") and f1["constraint"]["active"]
                    )
                    if ddf > 0 and not active_c:
                        rd["chi2"] = safe_float(chi2)
                        rd["df"] = ddf
                        rd["pValue"] = safe_float(float(stats.chi2.sf(chi2, ddf)))
                    else:
                        rd["chi2"], rd["df"], rd["pValue"] = None, ddf if ddf > 0 else None, None
                else:
                    rd["chi2"], rd["df"], rd["pValue"] = None, None, None
                lrt_rows.append(rd)
        report.table(
            "sequential_model_comparison",
            "Sequential Model Comparison",
            columns=lrt_cols,
            rows=lrt_rows,
            footnotes=[_fn("fn_lrt", "Likelihood ratio test for nested models based on χ² distribution.")],
        )

    # --- 5. Coefficients Summary Table (Mixing Weights + Component Params + Regression Slopes) ---
    show_d_sel = always_info or len({r["dist"] for r in selected}) > 1
    show_m_sel = always_info or len({r["model_id"] for r in selected}) > 1
    show_c_sel = always_info or len({r["components"] for r in selected}) > 1

    if opts.coefficients and selected:
        ci_pct = f"{opts.coefficientsConfidenceIntervalsLevel * 100:g}%"
        bdir = opts.confidenceIntervalBounds
        any_reg = any(len(r["fit"]["cov_names"]) > 0 for r in selected if r["fit"] is not None)
        coef_cols: list[jasp.TableColumn] = []
        _add_model_info_cols(
            coef_cols,
            show_subgroup=show_sg_all,
            show_dist=show_d_sel,
            show_model=show_m_sel,
            show_comp=show_c_sel,
        )
        coef_cols.extend(
            [
                _col("mixtureComponent", "Component", type="int", combineAbove=True),
                _col("coefficient", "Parameter", type="string"),
                _col("est", "Estimate", type="number"),
                _col("se", "Standard Error", type="number"),
            ]
        )
        if opts.coefficientsConfidenceIntervals:
            if bdir != "upper":
                coef_cols.append(_col("lower", "Lower", type="number", overtitle=f"{ci_pct} CI"))
            if bdir != "lower":
                coef_cols.append(_col("upper", "Upper", type="number", overtitle=f"{ci_pct} CI"))
        if any_reg:
            coef_cols.extend(
                [
                    _col("z", "z", type="number"),
                    _col("pValue", "p", type="pvalue"),
                ]
            )

        coef_rows: list[dict[str, Any]] = []
        for rec in selected:
            fit = rec["fit"]
            if fit is None:
                continue
            spec = DIST_SPECS[fit["dist"]]
            K = fit["components"]
            n_par = len(spec.pars)
            n_cov = len(fit["cov_names"])
            theta = fit["theta"]
            cov_full = fit["cov_full"]
            fixed_set = set(fit["fixed_indices"])
            u_list, _, b_list = _unpack_mixture_vector(theta, spec, K, n_cov)
            mix_probs = (
                _mixing_probs_with_ci(fit, opts.coefficientsConfidenceIntervalsLevel, bdir)
                if K > 1
                else []
            )

            for k in range(K):
                first_in_comp = True
                if K > 1:
                    mp = mix_probs[k]
                    rd = _row_model_info(
                        rec,
                        show_subgroup=show_sg_all,
                        show_dist=show_d_sel,
                        show_model=show_m_sel,
                        show_comp=show_c_sel,
                    )
                    rd["mixtureComponent"] = k + 1
                    first_in_comp = False
                    rd["coefficient"] = "mixing probability"
                    rd["est"] = safe_float(mp["est"])
                    rd["se"] = safe_float(mp["se"])
                    if opts.coefficientsConfidenceIntervals:
                        if bdir != "upper":
                            rd["lower"] = safe_float(mp["lower"])
                        if bdir != "lower":
                            rd["upper"] = safe_float(mp["upper"])
                    if any_reg:
                        rd["z"] = None
                        rd["pValue"] = None
                    coef_rows.append(rd)

                # Base distribution parameters for component k
                for p_i, pname in enumerate(spec.pars):
                    full_i = k * n_par + p_i
                    tr = spec.transforms[p_i]
                    u_val = float(u_list[k][p_i])
                    nat_val = float(unconstrained_to_param(u_val, tr))
                    if full_i in fixed_set or cov_full is None:
                        se_nat, lo_nat, hi_nat = None, None, None
                    else:
                        se_u = math.sqrt(max(float(cov_full[full_i, full_i]), 0.0))
                        z = _bound_critical(opts.coefficientsConfidenceIntervalsLevel, bdir)
                        if tr == "log":
                            se_nat = nat_val * se_u
                            lo_nat = math.exp(u_val - z * se_u) if bdir != "upper" else None
                            hi_nat = math.exp(u_val + z * se_u) if bdir != "lower" else None
                        else:
                            se_nat = se_u
                            lo_nat = (u_val - z * se_u) if bdir != "upper" else None
                            hi_nat = (u_val + z * se_u) if bdir != "lower" else None

                    rd = _row_model_info(
                        rec,
                        show_subgroup=show_sg_all,
                        show_dist=show_d_sel,
                        show_model=show_m_sel,
                        show_comp=show_c_sel,
                    )
                    rd["mixtureComponent"] = (k + 1) if first_in_comp else None
                    first_in_comp = False
                    rd["coefficient"] = pname
                    rd["est"] = safe_float(nat_val)
                    rd["se"] = safe_float(se_nat)
                    if opts.coefficientsConfidenceIntervals:
                        if bdir != "upper":
                            rd["lower"] = safe_float(lo_nat)
                        if bdir != "lower":
                            rd["upper"] = safe_float(hi_nat)
                    if any_reg:
                        rd["z"] = None
                        rd["pValue"] = None
                    coef_rows.append(rd)

                # Regression slopes for component k
                beta_offset = K * n_par + (K - 1) + k * n_cov
                for c_i, cname in enumerate(fit["cov_names"]):
                    full_i = beta_offset + c_i
                    b_val = float(b_list[k][c_i])
                    if full_i in fixed_set or cov_full is None:
                        se_b, lo_b, hi_b, z_b, p_b = None, None, None, None, None
                    else:
                        se_b = math.sqrt(max(float(cov_full[full_i, full_i]), 0.0))
                        lo_b, hi_b = _link_ci(b_val, se_b, opts.coefficientsConfidenceIntervalsLevel, bdir, "identity")
                        z_b = b_val / se_b if se_b > 0.0 else None
                        p_b = float(2.0 * stats.norm.sf(abs(z_b))) if z_b is not None else None
                    rd = _row_model_info(
                        rec,
                        show_subgroup=show_sg_all,
                        show_dist=show_d_sel,
                        show_model=show_m_sel,
                        show_comp=show_c_sel,
                    )
                    rd["mixtureComponent"] = (k + 1) if first_in_comp else None
                    first_in_comp = False
                    rd["coefficient"] = cname
                    rd["est"] = safe_float(b_val)
                    rd["se"] = safe_float(se_b)
                    if opts.coefficientsConfidenceIntervals:
                        if bdir != "upper":
                            rd["lower"] = safe_float(lo_b)
                        if bdir != "lower":
                            rd["upper"] = safe_float(hi_b)
                    if any_reg:
                        rd["z"] = safe_float(z_b)
                        rd["pValue"] = safe_float(p_b)
                    coef_rows.append(rd)

        coef_fns: list[jasp.Footnote] = []
        if any_reg:
            coef_fns.append(_fn("fn_coef_wald", "P-values are based on a Wald test."))
        report.table(
            "coefficients_table",
            "Coefficients Summary",
            columns=coef_cols,
            rows=coef_rows,
            footnotes=coef_fns,
        )

    # --- 6. Coefficients Covariance Matrix ---
    if opts.coefficientsCovarianceMatrix and selected:
        for idx_s, rec in enumerate(selected):
            fit = rec["fit"]
            if fit is None:
                continue
            spec = DIST_SPECS[fit["dist"]]
            K = fit["components"]
            p_labels: list[str] = []
            for k in range(K):
                for pname in spec.pars:
                    p_labels.append(f"{pname}{k + 1}" if K > 1 else pname)
            for k in range(K - 1):
                p_labels.append(f"v{k + 1}")
            for k in range(K):
                for cname in fit["cov_names"]:
                    p_labels.append(f"{cname} (C{k + 1})" if K > 1 else cname)

            free_labels = [p_labels[i] for i in fit["free_idx"]]
            cov_f = fit["cov_free"]
            cm_cols = [_col("param", "", type="string")] + [
                _col(slug(f"c_{j}_{lbl}"), lbl, type="number")
                for j, lbl in enumerate(free_labels)
            ]
            cm_rows: list[dict[str, Any]] = []
            for r_i, r_lbl in enumerate(free_labels):
                row_d: dict[str, Any] = {"param": r_lbl}
                for c_i, c_lbl in enumerate(free_labels):
                    col_k = slug(f"c_{c_i}_{c_lbl}")
                    row_d[col_k] = safe_float(cov_f[r_i, c_i]) if cov_f is not None else None
                cm_rows.append(row_d)
            tid = "coefficients_covariance_matrix" if len(selected) == 1 else slug(f"cov_matrix_{idx_s + 1}")
            ttitle = (
                "Coefficients Covariance Matrix"
                if len(selected) == 1
                else f"Coefficients Covariance Matrix ({FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])}, {K} comp.)"
            )
            report.table(tid, ttitle, columns=cm_cols, rows=cm_rows)

    # --- 7. Mixture Mean & Median Table (`mixtureMeanAndMedian`) ---
    if opts.mixtureMeanAndMedian and selected_mixtures:
        ci_pct = f"{opts.coefficientsConfidenceIntervalsLevel * 100:g}%"
        bdir = opts.confidenceIntervalBounds
        mm_cols: list[jasp.TableColumn] = []
        _add_model_info_cols(
            mm_cols,
            show_subgroup=show_sg_all,
            show_dist=show_d_sel,
            show_model=show_m_sel,
            show_comp=show_c_sel,
        )
        mm_cols.extend(
            [
                _col("component", "Component", type="string", combineAbove=True),
                _col("quantity", "Measure", type="string"),
                _col("est", "Estimate", type="number"),
                _col("se", "Standard Error", type="number"),
            ]
        )
        if opts.coefficientsConfidenceIntervals:
            if bdir != "upper":
                mm_cols.append(_col("lower", "Lower", type="number", overtitle=f"{ci_pct} CI"))
            if bdir != "lower":
                mm_cols.append(_col("upper", "Upper", type="number", overtitle=f"{ci_pct} CI"))

        mm_rows: list[dict[str, Any]] = []
        for rec in selected_mixtures:
            fit = rec["fit"]
            spec = DIST_SPECS[fit["dist"]]
            K = fit["components"]
            n_par = len(spec.pars)
            n_cov = len(fit["cov_names"])
            theta = fit["theta"]
            cov_full = fit["cov_full"]
            base_indices = [
                i for i in range(K * n_par + (K - 1)) if i not in set(fit["fixed_indices"])
            ]

            def _quant_fn(th: np.ndarray, _spec: DistSpec = spec, _K: int = K, _nc: int = n_cov) -> np.ndarray:
                u_l, a_v, _ = _unpack_mixture_vector(th, _spec, _K, _nc)
                pr = np.exp(_stick_breaking_log_probs(a_v))
                bl = [_u_to_natural_dict(_spec, u_l[k]) for k in range(_K)]
                vals: list[float] = [
                    _mixture_mean(_spec.name, bl, pr),
                    _mixture_quantile(_spec.name, 0.5, bl, pr),
                ]
                for k in range(_K):
                    vals.append(flexsurv_mean(_spec.name, bl[k]))
                    vals.append(float(flexsurv_ppf(_spec.name, 0.5, bl[k])[0]))
                return np.array(vals, dtype=np.float64)

            ests = _quant_fn(theta)
            ses = _delta_method_se(_quant_fn, theta, cov_full, base_indices)
            labels_seq = [("Mixture", "Mean"), ("Mixture", "Median")]
            for k in range(K):
                labels_seq.append((f"Component {k + 1}", "Mean"))
                labels_seq.append((f"Component {k + 1}", "Median"))

            for idx_q, (comp_lbl, q_lbl) in enumerate(labels_seq):
                e_val = float(ests[idx_q])
                s_val = safe_float(ses[idx_q])
                lo_v, hi_v = _link_ci(e_val, s_val, opts.coefficientsConfidenceIntervalsLevel, bdir, "log")
                rd = _row_model_info(
                    rec,
                    show_subgroup=show_sg_all,
                    show_dist=show_d_sel,
                    show_model=show_m_sel,
                    show_comp=show_c_sel,
                )
                rd["component"] = comp_lbl if q_lbl == "Mean" else ""
                rd["quantity"] = q_lbl
                rd["est"] = safe_float(e_val)
                rd["se"] = s_val
                if opts.coefficientsConfidenceIntervals:
                    if bdir != "upper":
                        rd["lower"] = safe_float(lo_v)
                    if bdir != "lower":
                        rd["upper"] = safe_float(hi_v)
                mm_rows.append(rd)

        report.table(
            "mixture_components_table",
            "Component Mean and Median",
            columns=mm_cols,
            rows=mm_rows,
            footnotes=[
                _fn(
                    "fn_mm_delta",
                    "Standard errors and confidence intervals are based on the delta method. "
                    "Overall mixture mean is Σ π_k E[T_k] and mixture median solves S_mix(t) = 0.5.",
                )
            ],
        )

    # --- 8. Mixture Classification Table (`mixtureClassification`) ---
    if opts.mixtureClassification and selected_mixtures:
        for idx_c, rec in enumerate(selected_mixtures):
            fit = rec["fit"]
            spec = DIST_SPECS[fit["dist"]]
            K = fit["components"]
            post = fit["posterior"]
            w = fit["weights"]
            w_tot = float(np.sum(w))
            _, alpha, _ = _unpack_mixture_vector(fit["theta"], spec, K, len(fit["cov_names"]))
            probs = np.exp(_stick_breaking_log_probs(alpha))
            assigned = np.argmax(post, axis=1)

            cl_cols: list[jasp.TableColumn] = []
            _add_model_info_cols(
                cl_cols,
                show_subgroup=show_sg_all and len(selected_mixtures) == 1,
                show_dist=show_d_sel and len(selected_mixtures) == 1,
                show_model=show_m_sel and len(selected_mixtures) == 1,
                show_comp=show_c_sel and len(selected_mixtures) == 1,
            )
            cl_cols.extend(
                [
                    _col("component", "Component", type="string"),
                    _col("probability", "Mixing probability", type="number"),
                    _col("count", "Count", type="int", overtitle="Classified"),
                    _col("proportion", "Proportion", type="number", overtitle="Classified"),
                    _col(
                        "meanPosterior", "Mean posterior probability", type="number", overtitle="Classified"
                    ),
                ]
            )
            cl_rows: list[dict[str, Any]] = []
            for k in range(K):
                mask = assigned == k
                cnt = float(np.sum(w[mask]))
                mp = float(np.sum(post[mask, k] * w[mask]) / cnt) if cnt > 0.0 else None
                rd = _row_model_info(
                    rec,
                    show_subgroup=show_sg_all and len(selected_mixtures) == 1,
                    show_dist=show_d_sel and len(selected_mixtures) == 1,
                    show_model=show_m_sel and len(selected_mixtures) == 1,
                    show_comp=show_c_sel and len(selected_mixtures) == 1,
                )
                rd.update(
                    {
                        "component": f"Component {k + 1}",
                        "probability": safe_float(float(probs[k])),
                        "count": int(round(cnt)),
                        "proportion": safe_float(cnt / max(w_tot, 1.0)),
                        "meanPosterior": safe_float(mp),
                    }
                )
                cl_rows.append(rd)

            # Relative entropy: 1 - (-sum w_i sum_k gamma_{ik} log gamma_{ik}) / (N * log K)
            with np.errstate(divide="ignore", invalid="ignore"):
                p_log_p = np.where(post > 0.0, post * np.log(np.maximum(post, 1e-300)), 0.0)
            ent_raw = -float(np.sum(w * np.sum(p_log_p, axis=1)))
            rel_ent = 1.0 - ent_raw / (max(w_tot, 1.0) * math.log(K))
            tid = "mixture_classification_table" if len(selected_mixtures) == 1 else slug(f"classification_{idx_c + 1}")
            ttitle = (
                "Mixture Classification"
                if len(selected_mixtures) == 1
                else f"Mixture Classification ({FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])}, {K} comp.)"
            )
            report.table(
                tid,
                ttitle,
                columns=cl_cols,
                rows=cl_rows,
                footnotes=[
                    _fn(
                        f"fn_ent_{idx_c}",
                        f"Observations are classified to the component with the highest posterior probability. "
                        f"The relative entropy of the classification is {rel_ent:.3f} (values close to 1 indicate low uncertainty in the assignments).",
                    )
                ],
            )

    # --- 9. Estimation Diagnostics Table (`mixtureEstimationDiagnostics`) ---
    if opts.mixtureEstimationDiagnostics and selected_mixtures:
        dg_cols: list[jasp.TableColumn] = []
        if show_sg_all:
            dg_cols.append(_col("subgroup", "Subgroup", type="string"))
        dg_cols.extend(
            [
                _col("distribution", "Distribution", type="string"),
                _col("model", "Model", type="string"),
                _col("components", "Components", type="int"),
                _col("starts", "Starts", type="int"),
                _col("failedStarts", "Failed Starts", type="int"),
                _col("replication", "Replications", type="int"),
                _col("logLik", "Log Lik.", type="number"),
                _col("nextBest", "Next Best Log Lik.", type="number"),
                _col("degenerate", "Degenerate Candidates", type="int"),
                _col("minEss", "Min. Component n (ESS)", type="number"),
                _col("minEvents", "Min. Component Events", type="number"),
                _col("converged", "Optimizer Converged", type="string"),
                _col("hessian", "Hessian Positive Definite", type="string"),
            ]
        )
        dg_rows: list[dict[str, Any]] = []
        for rec in selected_mixtures:
            fit = rec["fit"]
            dg = fit["diagnostics"]
            rd: dict[str, Any] = {
                "distribution": FLEXSURV_DISPLAY_NAMES.get(rec["dist"], rec["dist"]),
                "model": rec["model_title"],
                "components": int(rec["components"]),
                "starts": int(dg["starts"]),
                "failedStarts": int(dg["failedStarts"]),
                "replication": int(dg["replication"]),
                "logLik": safe_float(fit["loglik"]),
                "nextBest": safe_float(dg["nextBest"]),
                "degenerate": int(dg["degenerate"]),
                "minEss": safe_float(dg["minEss"]),
                "minEvents": safe_float(dg["minEvents"]),
                "converged": "yes" if fit["converged"] else "no",
                "hessian": None if fit["hessian_pd"] is None else ("yes" if fit["hessian_pd"] else "no"),
            }
            if show_sg_all:
                rd["subgroup"] = rec["subgroup_label"]
            dg_rows.append(rd)
        report.table("mixture_diagnostics_table", "Estimation Diagnostics", columns=dg_cols, rows=dg_rows)

    # --- 10. Fitted Model Equation Table (`fittedModelEquation`) ---
    if opts.fittedModelEquation and selected:
        dec = max(0, min(int(opts.fittedModelEquationDecimals), 10))
        eq_cols: list[jasp.TableColumn] = []
        _add_model_info_cols(
            eq_cols, show_subgroup=show_sg_all, show_dist=show_d_sel, show_model=show_m_sel, show_comp=show_c_sel
        )
        eq_cols.append(_col("equation", "Fitted Equation", type="string"))
        eq_rows: list[dict[str, Any]] = []
        for rec in selected:
            fit = rec["fit"]
            if fit is None:
                continue
            spec = DIST_SPECS[fit["dist"]]
            K = fit["components"]
            u_l, a_v, b_l = _unpack_mixture_vector(fit["theta"], spec, K, len(fit["cov_names"]))
            pr = np.exp(_stick_breaking_log_probs(a_v))
            comp_strs = []
            for k in range(K):
                nat = _u_to_natural_dict(spec, u_l[k])
                p_str = ", ".join(f"{p}={nat[p]:.{dec}f}" for p in spec.pars)
                if fit["cov_names"]:
                    reg_s = " + ".join(f"{b_l[k][j]:.{dec}f}*{cn}" for j, cn in enumerate(fit["cov_names"]))
                    p_str = f"{p_str}; η({spec.location}) += {reg_s}"
                if K > 1:
                    comp_strs.append(f"{pr[k]:.{dec}f}·{spec.display_name}({p_str})")
                else:
                    comp_strs.append(f"{spec.display_name}({p_str})")
            rd = _row_model_info(
                rec, show_subgroup=show_sg_all, show_dist=show_d_sel, show_model=show_m_sel, show_comp=show_c_sel
            )
            rd["equation"] = "S(t) = " + " + ".join(comp_strs)
            eq_rows.append(rd)
        report.table("fitted_model_equation", "Fitted Model Equation", columns=eq_cols, rows=eq_rows)

    # --- 11. Predictions Tables & Plots (`ParametricPredictions.qml`) ---
    time_measures: list[tuple[str, str, bool]] = []
    if opts.predictionsOutcomeSurvivalProbability:
        time_measures.append(("survival", "Survival Probability", True))
    if opts.predictionsOutcomeFailureProbability:
        time_measures.append(("failure", "Failure Probability", True))
    if opts.predictionsOutcomeHazard:
        time_measures.append(("hazard", "Hazard", False))
    if opts.predictionsOutcomeCumulativeHazard:
        time_measures.append(("cumhaz", "Cumulative Hazard", False))
    if opts.predictionsOutcomeRestrictedMeanSurvivalTime:
        time_measures.append(("rmst", "Restricted Mean Survival Time", False))

    want_lifetime = opts.predictionsOutcomeSurvivalTime and (
        opts.predictionsLifetimeMean or opts.predictionsLifetimeMedian or opts.predictionsLifetimePercentiles
    )
    want_any_pred = (bool(time_measures) or want_lifetime) and (
        opts.predictionsOutputTable
        or opts.predictionsOutputPlot
        or (opts.predictionsPredictFor == "dataset" and opts.predictionsOutputExportPredictionsToDataset)
    )

    pred_export_records: list[dict[str, Any]] = []
    if want_any_pred and selected:
        ci_pct = f"{opts.predictionsDisplayConfidenceIntervalsLevel * 100:g}%"
        bdir = opts.confidenceIntervalBounds
        seed_p = int(opts.seed) if opts.setSeed else 1
        pred_warn_emitted = False

        # Group for plot merging if requested
        merge_plot_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for rec in selected:
            gk = (
                None if opts.predictionsMergeSeriesAcrossSubgroups else rec["subgroup_label"],
                None if opts.predictionsMergeSeriesAcrossDistributions else rec["dist"],
                None if opts.predictionsMergeSeriesAcrossComponents else rec["components"],
                rec["model_id"],
            )
            merge_plot_groups.setdefault(gk, []).append(rec)

        for idx_s, rec in enumerate(selected):
            fit = rec["fit"]
            if fit is None:
                continue
            scenarios, s_warns, ds_target_idx = _build_prediction_scenarios(
                fit, opts, data, pred_data, rec["model_terms"], set(factor_cols_tuple)
            )
            if s_warns and not pred_warn_emitted:
                pred_warn_emitted = True
                report.callout("prediction_warning", " ".join(s_warns), level="warning", title="Predictions")
            if not scenarios:
                continue

            fin_t = fit["t1"][np.isfinite(fit["t1"])]
            if fit["t2"] is not None:
                fin_t = np.concatenate([fin_t, fit["t2"][np.isfinite(fit["t2"])]])
            max_t = float(np.max(fin_t)) if len(fin_t) > 0 else 1.0
            t_grid_tbl = _prediction_time_grid(opts, max_t, for_table=True)
            pct_grid = _prediction_percentile_grid(opts)

            # Time-based prediction tables
            tu_pred_t = fit.get("time_unit")
            if opts.predictionsOutputTable and time_measures:
                for m_key, m_title, _ in time_measures:
                    pcols = [_col("time", format_time_label("Time", tu_pred_t), type="number")]
                    if len(scenarios) > 1:
                        pcols.insert(0, _col("scenario", "Scenario", type="string", combineAbove=True))
                    pcols.append(_col("est", "Estimate", type="number"))
                    if opts.predictionsDisplayConfidenceIntervals:
                        if bdir != "upper":
                            pcols.append(_col("lCi", "Lower", type="number", overtitle=f"{ci_pct} CI"))
                        if bdir != "lower":
                            pcols.append(_col("uCi", "Upper", type="number", overtitle=f"{ci_pct} CI"))
                    prows: list[dict[str, Any]] = []
                    for sc_lbl, x_row in scenarios:
                        res_p = _predict_curve_with_ci(
                            fit,
                            t_grid_tbl,
                            m_key,
                            x_row,
                            ci=opts.predictionsDisplayConfidenceIntervals,
                            ci_level=opts.predictionsDisplayConfidenceIntervalsLevel,
                            direction=bdir,
                            n_draws=opts.confidenceIntervalSimulationDraws,
                            seed=seed_p,
                        )
                        for i in range(len(t_grid_tbl)):
                            rd: dict[str, Any] = {
                                "time": safe_float(float(t_grid_tbl[i])),
                                "est": safe_float(float(res_p["est"][i])),
                            }
                            if len(scenarios) > 1:
                                rd["scenario"] = sc_lbl
                            if opts.predictionsDisplayConfidenceIntervals:
                                if bdir != "upper":
                                    rd["lCi"] = safe_float(float(res_p["lcl"][i]))
                                if bdir != "lower":
                                    rd["uCi"] = safe_float(float(res_p["ucl"][i]))
                            prows.append(rd)
                    tid = slug(f"pred_table_{m_key}_{idx_s + 1}")
                    t_label = (
                        f"Predicted {m_title}"
                        if len(selected) == 1
                        else f"Predicted {m_title} ({FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])}, {rec['components']} comp.)"
                    )
                    report.table(tid, t_label, columns=pcols, rows=prows)

            # Lifetime prediction tables (Mean / Median / Percentiles)
            if opts.predictionsOutputTable and want_lifetime:
                lt_cols = [_col("measure", "Measure", type="string")]
                if len(scenarios) > 1:
                    lt_cols.insert(0, _col("scenario", "Scenario", type="string", combineAbove=True))
                lt_cols.append(_col("est", "Estimate", type="number"))
                if opts.predictionsDisplayConfidenceIntervals:
                    if bdir != "upper":
                        lt_cols.append(_col("lCi", "Lower", type="number", overtitle=f"{ci_pct} CI"))
                    if bdir != "lower":
                        lt_cols.append(_col("uCi", "Upper", type="number", overtitle=f"{ci_pct} CI"))
                lt_rows: list[dict[str, Any]] = []
                for sc_lbl, x_row in scenarios:
                    res_lt = _predict_lifetime_with_ci(
                        fit,
                        x_row,
                        quantiles=pct_grid,
                        include_mean=opts.predictionsLifetimeMean,
                        include_median=opts.predictionsLifetimeMedian,
                        ci=opts.predictionsDisplayConfidenceIntervals,
                        ci_level=opts.predictionsDisplayConfidenceIntervalsLevel,
                        direction=bdir,
                    )
                    for item in res_lt:
                        rd = {"measure": item["label"], "est": item["est"]}
                        if len(scenarios) > 1:
                            rd["scenario"] = sc_lbl
                        if opts.predictionsDisplayConfidenceIntervals:
                            if bdir != "upper":
                                rd["lCi"] = item["lcl"]
                            if bdir != "lower":
                                rd["uCi"] = item["ucl"]
                        lt_rows.append(rd)
                tid = slug(f"pred_lifetime_{idx_s + 1}")
                t_label = (
                    "Predicted Survival Time"
                    if len(selected) == 1
                    else f"Predicted Survival Time ({FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])}, {rec['components']} comp.)"
                )
                report.table(tid, t_label, columns=lt_cols, rows=lt_rows)

            # Dataset prediction export (when predictionsPredictFor == "dataset")
            if (
                opts.predictionsPredictFor == "dataset"
                and opts.predictionsOutputExportPredictionsToDataset
                and ds_target_idx is not None
            ):
                p_pref = opts.predictionsOutputExportPredictionsToDatasetColumnPrefix.strip() or "Predicted"
                if want_lifetime and opts.predictionsLifetimeMedian:
                    med_vals = [
                        _mixture_quantile(fit["dist"], 0.5, *_fit_params_at_x(fit, xr))
                        for _, xr in scenarios
                    ]
                    pred_export_records.append(
                        {
                            "name": f"{p_pref}: Median survival time",
                            "values": med_vals,
                            "type": "scale",
                            "kept_indices": ds_target_idx,
                        }
                    )
                if want_lifetime and opts.predictionsLifetimeMean:
                    mean_vals = [
                        _mixture_mean(fit["dist"], *_fit_params_at_x(fit, xr))
                        for _, xr in scenarios
                    ]
                    pred_export_records.append(
                        {
                            "name": f"{p_pref}: Mean survival time",
                            "values": mean_vals,
                            "type": "scale",
                            "kept_indices": ds_target_idx,
                        }
                    )

        # Time-based Prediction Plots
        if opts.predictionsOutputPlot and time_measures:
            for g_idx, grecs in enumerate(merge_plot_groups.values()):
                for m_key, m_title, bounded_01 in time_measures:
                    series_list: list[dict[str, Any]] = []
                    km_ov = None
                    for rec in grecs:
                        fit = rec["fit"]
                        if fit is None:
                            continue
                        scenarios, _, _ = _build_prediction_scenarios(
                            fit, opts, data, pred_data, rec["model_terms"], set(factor_cols_tuple)
                        )
                        if not scenarios:
                            continue
                        fin_t = fit["t1"][np.isfinite(fit["t1"])]
                        if fit["t2"] is not None:
                            fin_t = np.concatenate([fin_t, fit["t2"][np.isfinite(fit["t2"])]])
                        max_t = float(np.max(fin_t)) if len(fin_t) > 0 else 1.0
                        t_grid_p = _prediction_time_grid(opts, max_t, for_table=False)
                        base_lbl = f"{FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])} ({rec['components']} comp.)"
                        for sc_lbl, xr in scenarios[:8]:
                            lbl = base_lbl if len(scenarios) == 1 else f"{base_lbl}: {sc_lbl}"
                            res_p = _predict_curve_with_ci(
                                fit,
                                t_grid_p,
                                m_key,
                                xr,
                                ci=opts.predictionsDisplayConfidenceIntervals,
                                ci_level=opts.predictionsDisplayConfidenceIntervalsLevel,
                                direction=bdir,
                                n_draws=opts.confidenceIntervalSimulationDraws,
                                seed=seed_p,
                            )
                            series_list.append({"label": lbl, **res_p})
                        if (
                            opts.predictionsDisplayKaplanMeier
                            and m_key == "survival"
                            and ctype == "right"
                            and fit["event"] is not None
                            and km_ov is None
                        ):
                            km_ov = kaplan_meier_fit(fit["t1"], fit["event"], weights=fit["weights"])
                    tu_pc = grecs[0]["fit"].get("time_unit") if (grecs and grecs[0].get("fit")) else None
                    ch = _build_prediction_curve_plot(
                        series_list,
                        x_title=format_time_label("Time", tu_pc),
                        y_title=m_title,
                        opts=opts,
                        bounded_01=bounded_01,
                        km_overlay=km_ov,
                    )
                    if ch is not None:
                        pid = slug(f"pred_plot_{m_key}_{g_idx + 1}")
                        report.plot(pid, f"Predicted {m_title}", ch)

    # --- 12. Mixture Component Plot (`mixtureComponentPlot`) ---
    if opts.mixtureComponentPlot and selected:
        if opts.mixtureComponentPlotMergePlotsAcrossDistributions:
            comp_plot_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for rec in selected:
                comp_plot_groups.setdefault(
                    (rec["subgroup_label"], rec["model_id"], rec["components"]), []
                ).append(rec)
            groups_list = list(comp_plot_groups.values())
        else:
            groups_list = [[rec] for rec in selected]

        for idx_p, grecs in enumerate(groups_list):
            valid_g = [r for r in grecs if r["fit"] is not None]
            if not valid_g:
                continue
            ch = _build_mixture_component_chart(valid_g, opts)
            if ch is not None:
                pid = "mixture_component_plot" if len(groups_list) == 1 else slug(f"mixture_component_plot_{idx_p + 1}")
                if len(valid_g) == 1:
                    r0 = valid_g[0]
                    ptitle = (
                        "Mixture Components"
                        if len(groups_list) == 1
                        else f"Mixture Components ({FLEXSURV_DISPLAY_NAMES.get(r0['dist'], r0['dist'])}, {r0['components']} comp.)"
                    )
                else:
                    ptitle = f"Mixture Components ({valid_g[0]['components']} comp.)"
                report.plot(pid, ptitle, ch)

    # --- 13. Mixture Probability Plot (`probabilityPlot`) ---
    if opts.probabilityPlot and selected:
        if ctype != "right":
            report.callout(
                "prob_plot_note",
                "Probability plot is available for right-censored data.",
                level="info",
                title="Probability Plot",
            )
        else:
            merge_d = opts.probabilityPlotMergePlotsAcrossDistributions
            merge_c = opts.probabilityPlotMergePlotsAcrossComponents
            merge_sg = opts.probabilityPlotMergePlotsAcrossSubgroups
            pp_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for rec in selected:
                gk = (
                    None if merge_sg else rec["subgroup_label"],
                    None if merge_d else rec["dist"],
                    None if merge_c else rec["components"],
                    rec["model_id"],
                )
                pp_groups.setdefault(gk, []).append(rec)

            for idx_pp, grecs in enumerate(pp_groups.values()):
                valid_g = [r for r in grecs if r["fit"] is not None]
                if not valid_g:
                    continue
                ch = _build_probability_plot(valid_g, opts)
                if ch is not None:
                    pid = "probability_plot" if len(pp_groups) == 1 else slug(f"probability_plot_{idx_pp + 1}")
                    ptitle = (
                        "Probability Plot"
                        if len(pp_groups) == 1
                        else f"Probability Plot ({FLEXSURV_DISPLAY_NAMES.get(valid_g[0]['dist'], valid_g[0]['dist'])}, {valid_g[0]['components']} comp.)"
                    )
                    report.plot(pid, ptitle, ch)

    # --- 14. Density / Histogram Plot (`densityPlot`) ---
    if opts.densityPlot and selected:
        if opts.densityPlotMergePlotsAcrossDistributions:
            dp_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for rec in selected:
                dp_groups.setdefault((rec["subgroup_label"], rec["model_id"], rec["components"]), []).append(rec)
            d_list = list(dp_groups.values())
        else:
            d_list = [[rec] for rec in selected]

        for idx_dp, grecs in enumerate(d_list):
            valid_g = [r for r in grecs if r["fit"] is not None]
            if not valid_g:
                continue
            ch = _build_density_plot(valid_g, opts)
            if ch is not None:
                pid = "density_plot" if len(d_list) == 1 else slug(f"density_plot_{idx_dp + 1}")
                ptitle = (
                    "Density Plot"
                    if len(d_list) == 1
                    else f"Density Plot ({FLEXSURV_DISPLAY_NAMES.get(valid_g[0]['dist'], valid_g[0]['dist'])}, {valid_g[0]['components']} comp.)"
                )
                report.plot(pid, ptitle, ch)

    # --- 15. Residual Plots (`ParametricResidualPlots.qml`) ---
    want_res_plots = (
        opts.residualPlotResidualVsTime
        or opts.residualPlotResidualVsPredictors
        or opts.residualPlotResidualVsPredicted
        or opts.residualPlotResidualHistogram
    )
    if want_res_plots and selected:
        res_type = opts.residualPlotResidualType
        res_label = "Cox-Snell Residual" if res_type == "coxSnell" else "Response Residual"
        for idx_r, rec in enumerate(selected):
            fit = rec["fit"]
            if fit is None:
                continue
            try:
                res_vals, pred_means = _compute_obs_residuals(fit, ctype, res_type)
            except ValueError as exc:
                report.callout(
                    slug(f"residual_unavailable_{idx_r + 1}"),
                    str(exc),
                    level="warning",
                    title="Residual Plots",
                )
                continue

            suffix = "" if len(selected) == 1 else f"_{idx_r + 1}"
            title_sfx = (
                ""
                if len(selected) == 1
                else f" ({FLEXSURV_DISPLAY_NAMES.get(rec['dist'], rec['dist'])}, {rec['components']} comp.)"
            )

            # Cox-Snell vs Nelson-Aalen cumulative hazard diagnostic
            if res_type == "coxSnell" and fit["event"] is not None:
                ch_cs = _build_cox_snell_na_plot(res_vals, fit["event"], fit["weights"])
                if ch_cs is not None:
                    report.plot(
                        slug(f"cox_snell_na{suffix}"),
                        f"Cox-Snell Residuals vs. Nelson-Aalen{title_sfx}",
                        ch_cs,
                    )

            if opts.residualPlotResidualVsTime and ctype == "right":
                ch_t = _build_residual_scatter(
                    fit["t1"], res_vals, fit["row_ids"], format_time_label("Time", fit.get("time_unit")), res_label, zero_line=(res_type == "response")
                )
                if ch_t is not None:
                    report.plot(slug(f"residuals_vs_time{suffix}"), f"Residuals vs. Time{title_sfx}", ch_t)

            if opts.residualPlotResidualVsPredicted:
                if res_type == "coxSnell":
                    # Compute predicted means for x-axis
                    _, pred_means = _compute_obs_residuals(fit, ctype, "response")
                ch_p = _build_residual_scatter(
                    pred_means,
                    res_vals,
                    fit["row_ids"],
                    format_time_label("Predicted Mean Survival Time", fit.get("time_unit")),
                    res_label,
                    zero_line=(res_type == "response"),
                )
                if ch_p is not None:
                    report.plot(slug(f"residuals_vs_predicted{suffix}"), f"Residuals vs. Predicted{title_sfx}", ch_p)

            if opts.residualPlotResidualVsPredictors and fit["X"].shape[1] > 0:
                for c_i, cname in enumerate(fit["cov_names"]):
                    ch_pr = _build_residual_scatter(
                        fit["X"][:, c_i],
                        res_vals,
                        fit["row_ids"],
                        cname,
                        res_label,
                        zero_line=(res_type == "response"),
                    )
                    if ch_pr is not None:
                        report.plot(
                            slug(f"residuals_vs_pred_{c_i + 1}{suffix}"),
                            f"Residuals vs. {cname}{title_sfx}",
                            ch_pr,
                        )

            if opts.residualPlotResidualHistogram:
                ch_h = _build_prebinned_histogram_chart(res_vals, res_label)
                if ch_h is not None:
                    report.plot(slug(f"residuals_histogram{suffix}"), f"Residuals Histogram{title_sfx}", ch_h)

    # --- 16. NEO `report.output_column(...)` Export (`SurvivalExport.qml`) ---
    want_exports = (
        opts.exportResidualsResponse
        or opts.exportResidualsCoxSnell
        or opts.exportFittedValuesMeanSurvivalTime
        or opts.exportFittedValuesMedianSurvivalTime
        or opts.exportMixtureClassificationComponentProbabilities
        or opts.exportMixtureClassificationComponentIndex
    )
    export_messages: list[str] = []
    if want_exports and selected:
        multi_sel = len(selected) > 1
        residuals_ok = ctype != "interval"

        for rec in selected:
            fit = rec["fit"]
            if fit is None:
                continue
            pref = _export_prefix(rec, opts, multi_sel)
            kept_idx = fit["kept_indices"].tolist()
            n_fit = fit["n_obs"]
            X = fit["X"]
            dist = fit["dist"]
            cols_to_emit: list[dict[str, Any]] = []

            means_arr: np.ndarray | None = None
            if opts.exportFittedValuesMeanSurvivalTime or (opts.exportResidualsResponse and residuals_ok):
                means_arr = np.empty(n_fit, dtype=np.float64)
                if X.shape[1] == 0:
                    bl0, pr0 = _fit_params_at_x(fit, np.zeros(0))
                    means_arr[:] = _mixture_mean(dist, bl0, pr0)
                else:
                    for i in range(n_fit):
                        bl, pr = _fit_params_at_x(fit, X[i])
                        means_arr[i] = _mixture_mean(dist, bl, pr)

            if opts.exportFittedValuesMeanSurvivalTime and means_arr is not None:
                cols_to_emit.append(
                    {"name": f"{pref}Fitted mean survival time", "values": means_arr.tolist(), "type": "scale"}
                )

            if opts.exportResidualsResponse and residuals_ok and means_arr is not None:
                t_obs = fit["t2"] if (ctype == "counting" and fit["t2"] is not None) else fit["t1"]
                cols_to_emit.append(
                    {"name": f"{pref}Response residual", "values": (t_obs - means_arr).tolist(), "type": "scale"}
                )

            if opts.exportFittedValuesMedianSurvivalTime:
                meds = np.empty(n_fit, dtype=np.float64)
                if X.shape[1] == 0:
                    bl0, pr0 = _fit_params_at_x(fit, np.zeros(0))
                    meds[:] = _mixture_quantile(dist, 0.5, bl0, pr0)
                else:
                    for i in range(n_fit):
                        bl, pr = _fit_params_at_x(fit, X[i])
                        meds[i] = _mixture_quantile(dist, 0.5, bl, pr)
                cols_to_emit.append(
                    {"name": f"{pref}Fitted median survival time", "values": meds.tolist(), "type": "scale"}
                )

            if opts.exportResidualsCoxSnell and residuals_ok:
                cs_vals, _ = _compute_obs_residuals(fit, ctype, "coxSnell")
                cols_to_emit.append(
                    {"name": f"{pref}Cox-Snell residual", "values": cs_vals.tolist(), "type": "scale"}
                )

            if opts.exportMixtureClassificationComponentProbabilities or opts.exportMixtureClassificationComponentIndex:
                post = fit["posterior"]
                K_cur = post.shape[1]
                if opts.exportMixtureClassificationComponentProbabilities:
                    for k in range(K_cur):
                        cols_to_emit.append(
                            {
                                "name": f"{pref}Component {k + 1} probability",
                                "values": post[:, k].tolist(),
                                "type": "scale",
                            }
                        )
                if opts.exportMixtureClassificationComponentIndex:
                    comp_idx = (np.argmax(post, axis=1) + 1).tolist()
                    cols_to_emit.append(
                        {"name": f"{pref}Component index", "values": comp_idx, "type": "nominal"}
                    )

            if cols_to_emit:
                export_messages.extend(
                    emit_aligned_output_columns(report, data, raw_row_ids, kept_idx, cols_to_emit)
                )

    for prec in pred_export_records:
        export_messages.extend(
            emit_aligned_output_columns(
                report,
                data,
                raw_row_ids,
                prec["kept_indices"],
                [{"name": prec["name"], "values": prec["values"], "type": prec["type"]}],
            )
        )

    if export_messages:
        uniq_msgs = list(dict.fromkeys(export_messages))
        report.table(
            "export_messages",
            "Export",
            columns=[_col("message", "Message", type="string")],
            rows=[{"message": m} for m in uniq_msgs],
        )

    return report
