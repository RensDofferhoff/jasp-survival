"""Parametric Survival Analysis (`ParametricSurvivalAnalysis`) for NEO JASP Python NG.

Full flexsurv-parity parametric survival modeling supporting:
- Right, left, interval (exact/left/right/interval), and counting (left-truncated) censoring
- Frequency weights & subgroup splitting (preserving Arrow Dictionary factor order)
- All 10 flexsurv distributions (`exp`, `weibull`, `lnorm`, `llogis`, `gamma`, `gompertz`,
  `gengamma`, `gengamma.orig`, `genf`, `genf.orig`), single / `all` / `bestAic` / `bestBic`
- Multiple named models, covariates, factors (treatment/SAS/sum/helmert/poly contrasts),
  interactions, ancillary parameter regression, fixed parameter & regression restrictions,
  and Accelerated Life Testing (ALT) stress transformations (`scale`, `power`/log,
  `customPower`, `arrhenius`, `eyring`, `reciprocal`/`inverse`, `customExponent`, `root`,
  `polynomial`, `naturalSpline`)
- Standardized MLE with multi-start optimization, observed Fisher information covariance,
  delta-method & shared-draw Monte Carlo CIs (two-sided / lower / upper)
- Full tables (Censoring Summary, Model Summary, Sequential LRT, Coefficients, Covariance
  Matrix, Fitted Equations), Predictions (`variables`, `manual`, `dataset`, and NEO
  multi-dataset `predictionData` slot with ZERO host disk I/O), Contour/Heatmap plots,
  Diagnostics (Residuals, Density, Probability Paper Plots), and NEO `output_column` exports.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator as op
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import integrate, interpolate, optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    DIST_SPECS,
    FLEXSURV_DISPLAY_NAMES,
    FLEXSURV_SHORT_CODES,
    QML_TO_FLEXSURV,
    DistSpec,
    censored_loglik_per_obs,
    censoring_summary_rows,
    coerce_ci,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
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
    slug,
    turnbull_fit,
    unconstrained_to_param,
    unwrap_qml,
)

# ---------------------------------------------------------------------------
# Constants & flexsurv Distribution Metadata
# ---------------------------------------------------------------------------

# Exact SI definition of Boltzmann's constant in eV/K (1 / k_B ~= 11604.51812155 K/eV)
BOLTZMANN_EV: float = 1.380649e-23 / 1.602176634e-19

FLEXSURV_TO_QML: dict[str, str] = {
    "exp": "exponential",
    "gamma": "gamma",
    "genf": "generalizedF",
    "gengamma": "generalizedGamma",
    "gompertz": "gompertz",
    "llogis": "logLogistic",
    "lnorm": "logNormal",
    "weibull": "weibull",
    "gengamma.orig": "generalizedGammaOriginal",
    "genf.orig": "generalizedFOriginal",
}

QML_DIST_ORDER: tuple[str, ...] = (
    "exponential",
    "gamma",
    "generalizedF",
    "generalizedGamma",
    "gompertz",
    "logLogistic",
    "logNormal",
    "weibull",
    "generalizedGammaOriginal",
    "generalizedFOriginal",
)

ANCILLARY_SLOTS: dict[str, tuple[str, ...]] = {
    "exp": (),
    "gamma": ("shape",),
    "genf": ("sigma", "Q", "P"),
    "gengamma": ("sigma", "Q"),
    "gompertz": ("shape",),
    "llogis": ("shape",),
    "lnorm": ("sdlog",),
    "weibull": ("shape",),
    "gengamma.orig": ("shape", "k"),
    "genf.orig": ("sigma", "s1", "s2"),
}

# Precomputed Gauss-Legendre nodes/weights on [0, 1] for fast vectorized RMST quadrature
_GL_N = 48
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_N)
_GL_S = 0.5 * (_GL_X + 1.0)  # in (0, 1)
_GL_WS = 0.5 * _GL_W         # sum = 1.0


# ---------------------------------------------------------------------------
# Pydantic Options Model (100% QML parity, zero jasp-check warnings)
# ---------------------------------------------------------------------------


class ParametricSurvivalOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Censoring & Variables
    censoring_type: str = Field(default="right", alias="censoringType")
    censoring_summary: bool = Field(default=False, alias="censoringSummary")
    time_to_event: str = Field(default="", alias="timeToEvent")
    event_status: str = Field(default="", alias="eventStatus")
    event_indicator: str = Field(default="", alias="eventIndicator")
    interval_start: str = Field(default="", alias="intervalStart")
    interval_end: str = Field(default="", alias="intervalEnd")
    covariates: list[str] = Field(default_factory=list, alias="covariates")
    factors: list[str] = Field(default_factory=list, alias="factors")
    weights: str = Field(default="", alias="weights")
    subgroup: list[str] = Field(default_factory=list, alias="subgroup")

    # Distribution & Restrictions
    distribution: str = Field(default="weibull", alias="distribution")
    restrict_parameters: bool = Field(default=False, alias="restrictParameters")
    restrict_parameters_values: list[Any] = Field(default_factory=list, alias="restrictParametersValues")

    selected_parametric_distributions_exponential: bool = Field(default=True, alias="selectedParametricDistributionsExponential")
    selected_parametric_distributions_gamma: bool = Field(default=True, alias="selectedParametricDistributionsGamma")
    selected_parametric_distributions_generalized_f: bool = Field(default=True, alias="selectedParametricDistributionsGeneralizedF")
    selected_parametric_distributions_generalized_f_original: bool = Field(default=False, alias="selectedParametricDistributionsGeneralizedFOriginal")
    selected_parametric_distributions_generalized_gamma: bool = Field(default=True, alias="selectedParametricDistributionsGeneralizedGamma")
    selected_parametric_distributions_generalized_gamma_original: bool = Field(default=False, alias="selectedParametricDistributionsGeneralizedGammaOriginal")
    selected_parametric_distributions_gompertz: bool = Field(default=True, alias="selectedParametricDistributionsGompertz")
    selected_parametric_distributions_log_logistic: bool = Field(default=True, alias="selectedParametricDistributionsLogLogistic")
    selected_parametric_distributions_log_normal: bool = Field(default=True, alias="selectedParametricDistributionsLogNormal")
    selected_parametric_distributions_weibull: bool = Field(default=True, alias="selectedParametricDistributionsWeibull")

    # Models, Advanced Specification & Ancillary Regression
    model_terms: list[Any] = Field(
        default_factory=lambda: [{"components": [], "name": "model1", "title": "Model 1"}],
        alias="modelTerms",
    )
    model_advanced_specification: bool = Field(default=False, alias="modelAdvancedSpecification")
    model_advanced_specification_terms: list[Any] = Field(default_factory=list, alias="modelAdvancedSpecificationTerms")
    model_ancillary_parameter_regression: bool = Field(default=False, alias="modelAncillaryParameterRegression")
    model_ancillary_parameter1_model_terms: list[Any] = Field(
        default_factory=lambda: [{"components": [], "name": "ancillary1model1", "title": "Model 1"}],
        alias="modelAncillaryParameter1ModelTerms",
    )
    model_ancillary_parameter1_advanced_specification: bool = Field(default=False, alias="modelAncillaryParameter1AdvancedSpecification")
    model_ancillary_parameter1_advanced_specification_terms: list[Any] = Field(default_factory=list, alias="modelAncillaryParameter1AdvancedSpecificationTerms")
    model_ancillary_parameter2_model_terms: list[Any] = Field(
        default_factory=lambda: [{"components": [], "name": "ancillary2model1", "title": "Model 1"}],
        alias="modelAncillaryParameter2ModelTerms",
    )
    model_ancillary_parameter2_advanced_specification: bool = Field(default=False, alias="modelAncillaryParameter2AdvancedSpecification")
    model_ancillary_parameter2_advanced_specification_terms: list[Any] = Field(default_factory=list, alias="modelAncillaryParameter2AdvancedSpecificationTerms")
    model_ancillary_parameter3_model_terms: list[Any] = Field(
        default_factory=lambda: [{"components": [], "name": "ancillary3model1", "title": "Model 1"}],
        alias="modelAncillaryParameter3ModelTerms",
    )
    model_ancillary_parameter3_advanced_specification: bool = Field(default=False, alias="modelAncillaryParameter3AdvancedSpecification")
    model_ancillary_parameter3_advanced_specification_terms: list[Any] = Field(default_factory=list, alias="modelAncillaryParameter3AdvancedSpecificationTerms")
    interpret_model: str = Field(default="all", alias="interpretModel")

    # Statistics
    model_summary: bool = Field(default=True, alias="modelSummary")
    model_summary_rank_models: bool = Field(default=False, alias="modelSummaryRankModels")
    model_summary_rank_models_by: str = Field(default="aic", alias="modelSummaryRankModelsBy")
    model_summary_aic_weights: bool = Field(default=False, alias="modelSummaryAicWeights")
    model_summary_bic_weights: bool = Field(default=False, alias="modelSummaryBicWeights")
    coefficients: bool = Field(default=True, alias="coefficients")
    coefficients_confidence_intervals: bool = Field(default=True, alias="coefficientsConfidenceIntervals")
    coefficients_confidence_intervals_level: float = Field(default=0.95, alias="coefficientsConfidenceIntervalsLevel")
    coefficients_covariance_matrix: bool = Field(default=False, alias="coefficientsCovarianceMatrix")
    fitted_model_equation: bool = Field(default=False, alias="fittedModelEquation")
    fitted_model_equation_decimals: int = Field(default=3, alias="fittedModelEquationDecimals")
    sequential_model_comparison: bool = Field(default=False, alias="sequentialModelComparison")

    # Predictions: Outcomes & Input Source
    predictions_outcome_survival_time: bool = Field(default=False, alias="predictionsOutcomeSurvivalTime")
    predictions_outcome_time_ratio: bool = Field(default=False, alias="predictionsOutcomeTimeRatio")
    predictions_outcome_relative_survival_time: bool = Field(default=False, alias="predictionsOutcomeRelativeSurvivalTime")
    predictions_outcome_survival_probability: bool = Field(default=False, alias="predictionsOutcomeSurvivalProbability")
    predictions_outcome_failure_probability: bool = Field(default=False, alias="predictionsOutcomeFailureProbability")
    predictions_outcome_hazard: bool = Field(default=False, alias="predictionsOutcomeHazard")
    predictions_outcome_cumulative_hazard: bool = Field(default=False, alias="predictionsOutcomeCumulativeHazard")
    predictions_outcome_restricted_mean_survival_time: bool = Field(default=False, alias="predictionsOutcomeRestrictedMeanSurvivalTime")
    predictions_predict_for: str = Field(default="variables", alias="predictionsPredictFor")
    predictions_csv_file: str = Field(default="", alias="predictionsCsvFile")  # Legacy option; NEVER read from disk
    predictions_conditional_time: float = Field(default=0.0, alias="predictionsConditionalTime")

    # Predictions: Lifetime & Time Grids
    predictions_lifetime_mean: bool = Field(default=False, alias="predictionsLifetimeMean")
    predictions_lifetime_median: bool = Field(default=False, alias="predictionsLifetimeMedian")
    predictions_lifetime_percentiles: bool = Field(default=True, alias="predictionsLifetimePercentiles")
    predictions_lifetime_percentiles_grid: str = Field(default="quantiles", alias="predictionsLifetimePercentilesGrid")
    predictions_lifetime_percentiles_intervals: int = Field(default=10, alias="predictionsLifetimePercentilesIntervals")
    predictions_lifetime_percentiles_from: str = Field(default="", alias="predictionsLifetimePercentilesFrom")
    predictions_lifetime_percentiles_step: str = Field(default="", alias="predictionsLifetimePercentilesStep")
    predictions_lifetime_percentiles_to: str = Field(default="", alias="predictionsLifetimePercentilesTo")
    predictions_lifetime_percentiles_values: str = Field(default="25, 50, 75", alias="predictionsLifetimePercentilesValues")

    predictions_time_grid: str = Field(default="quantiles", alias="predictionsTimeGrid")
    predictions_time_intervals: int = Field(default=10, alias="predictionsTimeIntervals")
    predictions_time_from: str = Field(default="", alias="predictionsTimeFrom")
    predictions_time_step: str = Field(default="", alias="predictionsTimeStep")
    predictions_time_to: str = Field(default="", alias="predictionsTimeTo")
    predictions_time_percentages: str = Field(default="25, 50, 75", alias="predictionsTimePercentages")
    predictions_time_values: Any = Field(default="", alias="predictionsTimeValues")

    # Predictions: Output, Roles, Manual Input & Conditioning
    predictions_output_plot: bool = Field(default=True, alias="predictionsOutputPlot")
    predictions_output_plot_type: str = Field(default="standard", alias="predictionsOutputPlotType")
    predictions_output_table: bool = Field(default=False, alias="predictionsOutputTable")
    predictions_output_table_format: str = Field(default="wide", alias="predictionsOutputTableFormat")
    predictions_output_export_predictions_to_dataset: bool = Field(default=False, alias="predictionsOutputExportPredictionsToDataset")
    predictions_output_export_predictions_to_dataset_column_prefix: str = Field(default="Predicted", alias="predictionsOutputExportPredictionsToDatasetColumnPrefix")

    predictions_lifetime_time_id: str = Field(default="Lifetime / Time", alias="predictionsLifetimeTimeId")
    predictions_roles_automatic: bool = Field(default=True, alias="predictionsRolesAutomatic")
    predictions_x_axis_variables: list[str] = Field(default_factory=list, alias="predictionsXAxisVariables")
    predictions_separate_lines: list[str] = Field(default_factory=list, alias="predictionsSeparateLines")
    predictions_separate_plots: list[str] = Field(default_factory=list, alias="predictionsSeparatePlots")
    predictions_contour_x_axis: str = Field(default="", alias="predictionsContourXAxis")
    predictions_contour_y_axis: str = Field(default="", alias="predictionsContourYAxis")
    predictions_contour_separate_lines: list[str] = Field(default_factory=list, alias="predictionsContourSeparateLines")
    predictions_contour_separate_plots: list[str] = Field(default_factory=list, alias="predictionsContourSeparatePlots")
    predictions_manual_input: list[Any] = Field(default_factory=list, alias="predictionsManualInput")

    predictions_unassigned_reference_values: str = Field(default="average", alias="predictionsUnassignedReferenceValues")
    predictions_unassigned_reference_values_custom_values: list[Any] = Field(default_factory=list, alias="predictionsUnassignedReferenceValuesCustomValues")
    predictions_assigned_covariate_values: str = Field(default="quantiles", alias="predictionsAssignedCovariateValues")
    predictions_assigned_covariate_values_quantiles: int = Field(default=3, alias="predictionsAssignedCovariateValuesQuantiles")
    predictions_assigned_covariate_values_group_unique_levels: bool = Field(default=True, alias="predictionsAssignedCovariateValuesGroupUniqueLevels")
    predictions_assigned_covariate_values_group_unique_levels_limit: int = Field(default=5, alias="predictionsAssignedCovariateValuesGroupUniqueLevelsLimit")
    predictions_assigned_covariate_values_custom_values: list[Any] = Field(default_factory=list, alias="predictionsAssignedCovariateValuesCustomValues")

    # Predictions: Scales, Contours & Heatmaps
    predictions_survival_time_y_axis_scale: str = Field(default="none", alias="predictionsSurvivalTimeYAxisScale")
    predictions_probability_y_axis_scale: str = Field(default="none", alias="predictionsProbabilityYAxisScale")
    predictions_x_axis_transformation: str = Field(default="none", alias="predictionsXAxisTransformation")
    predictions_covariate_x_axis_settings: list[Any] = Field(default_factory=list, alias="predictionsCovariateXAxisSettings")
    predictions_covariate_x_axis_settings_x_axis_transformation: str = Field(default="none", alias="predictionsCovariateXAxisSettingsXAxisTransformation")
    predictions_covariate_x_axis_settings_x_axis_from: str = Field(default="", alias="predictionsCovariateXAxisSettingsXAxisFrom")
    predictions_covariate_x_axis_settings_x_axis_to: str = Field(default="", alias="predictionsCovariateXAxisSettingsXAxisTo")
    predictions_covariate_x_axis_settings_y_axis_transformation: str = Field(default="none", alias="predictionsCovariateXAxisSettingsYAxisTransformation")
    predictions_covariate_x_axis_settings_y_axis_from: str = Field(default="", alias="predictionsCovariateXAxisSettingsYAxisFrom")
    predictions_covariate_x_axis_settings_y_axis_to: str = Field(default="", alias="predictionsCovariateXAxisSettingsYAxisTo")

    predictions_contours_levels: str = Field(default="number", alias="predictionsContoursLevels")
    predictions_contours_levels_number: int = Field(default=5, alias="predictionsContoursLevelsNumber")
    predictions_contours_common_across_figures: bool = Field(default=False, alias="predictionsContoursCommonAcrossFigures")
    predictions_contours_levels_survival_time: str = Field(default="", alias="predictionsContoursLevelsSurvivalTime")
    predictions_contours_levels_relative_survival_time: str = Field(default="", alias="predictionsContoursLevelsRelativeSurvivalTime")
    predictions_contours_levels_survival_probability: str = Field(default="", alias="predictionsContoursLevelsSurvivalProbability")
    predictions_contours_levels_failure_probability: str = Field(default="", alias="predictionsContoursLevelsFailureProbability")
    predictions_contours_levels_hazard: str = Field(default="", alias="predictionsContoursLevelsHazard")
    predictions_contours_levels_cumulative_hazard: str = Field(default="", alias="predictionsContoursLevelsCumulativeHazard")
    predictions_contours_levels_restricted_mean_survival_time: str = Field(default="", alias="predictionsContoursLevelsRestrictedMeanSurvivalTime")

    predictions_heatmap_scale_survival_time_transformation: str = Field(default="none", alias="predictionsHeatmapScaleSurvivalTimeTransformation")
    predictions_heatmap_scale_survival_time_from: str = Field(default="", alias="predictionsHeatmapScaleSurvivalTimeFrom")
    predictions_heatmap_scale_survival_time_to: str = Field(default="", alias="predictionsHeatmapScaleSurvivalTimeTo")
    predictions_heatmap_scale_relative_survival_time_transformation: str = Field(default="none", alias="predictionsHeatmapScaleRelativeSurvivalTimeTransformation")
    predictions_heatmap_scale_relative_survival_time_from: str = Field(default="", alias="predictionsHeatmapScaleRelativeSurvivalTimeFrom")
    predictions_heatmap_scale_relative_survival_time_to: str = Field(default="", alias="predictionsHeatmapScaleRelativeSurvivalTimeTo")
    predictions_heatmap_scale_survival_probability_transformation: str = Field(default="none", alias="predictionsHeatmapScaleSurvivalProbabilityTransformation")
    predictions_heatmap_scale_survival_probability_from: str = Field(default="", alias="predictionsHeatmapScaleSurvivalProbabilityFrom")
    predictions_heatmap_scale_survival_probability_to: str = Field(default="", alias="predictionsHeatmapScaleSurvivalProbabilityTo")
    predictions_heatmap_scale_failure_probability_transformation: str = Field(default="none", alias="predictionsHeatmapScaleFailureProbabilityTransformation")
    predictions_heatmap_scale_failure_probability_from: str = Field(default="", alias="predictionsHeatmapScaleFailureProbabilityFrom")
    predictions_heatmap_scale_failure_probability_to: str = Field(default="", alias="predictionsHeatmapScaleFailureProbabilityTo")
    predictions_heatmap_scale_hazard_transformation: str = Field(default="none", alias="predictionsHeatmapScaleHazardTransformation")
    predictions_heatmap_scale_hazard_from: str = Field(default="", alias="predictionsHeatmapScaleHazardFrom")
    predictions_heatmap_scale_hazard_to: str = Field(default="", alias="predictionsHeatmapScaleHazardTo")
    predictions_heatmap_scale_cumulative_hazard_transformation: str = Field(default="none", alias="predictionsHeatmapScaleCumulativeHazardTransformation")
    predictions_heatmap_scale_cumulative_hazard_from: str = Field(default="", alias="predictionsHeatmapScaleCumulativeHazardFrom")
    predictions_heatmap_scale_cumulative_hazard_to: str = Field(default="", alias="predictionsHeatmapScaleCumulativeHazardTo")
    predictions_heatmap_scale_restricted_mean_survival_time_transformation: str = Field(default="none", alias="predictionsHeatmapScaleRestrictedMeanSurvivalTimeTransformation")
    predictions_heatmap_scale_restricted_mean_survival_time_from: str = Field(default="", alias="predictionsHeatmapScaleRestrictedMeanSurvivalTimeFrom")
    predictions_heatmap_scale_restricted_mean_survival_time_to: str = Field(default="", alias="predictionsHeatmapScaleRestrictedMeanSurvivalTimeTo")

    predictions_predictor_values_in_table: int = Field(default=10, alias="predictionsPredictorValuesInTable")
    predictions_display_confidence_intervals: bool = Field(default=True, alias="predictionsDisplayConfidenceIntervals")
    predictions_display_confidence_intervals_level: float = Field(default=0.95, alias="predictionsDisplayConfidenceIntervalsLevel")
    predictions_display_prediction_interval: bool = Field(default=False, alias="predictionsDisplayPredictionInterval")
    predictions_display_prediction_interval_level: float = Field(default=0.95, alias="predictionsDisplayPredictionIntervalLevel")
    predictions_display_combine_predictor_plots: bool = Field(default=False, alias="predictionsDisplayCombinePredictorPlots")
    predictions_display_connect_x_axis_levels: bool = Field(default=True, alias="predictionsDisplayConnectXAxisLevels")
    predictions_display_observed_data: bool = Field(default=False, alias="predictionsDisplayObservedData")
    predictions_display_kaplan_meier: bool = Field(default=False, alias="predictionsDisplayKaplanMeier")
    predictions_display_censoring_events: bool = Field(default=False, alias="predictionsDisplayCensoringEvents")
    predictions_merge_series_across_distributions: bool = Field(default=False, alias="predictionsMergeSeriesAcrossDistributions")
    predictions_merge_series_across_subgroups: bool = Field(default=False, alias="predictionsMergeSeriesAcrossSubgroups")
    predictions_merge_series_across_components: bool = Field(default=False, alias="predictionsMergeSeriesAcrossComponents")
    predictions_merge_tables_across_measures: bool = Field(default=False, alias="predictionsMergeTablesAcrossMeasures")
    predictions_round_time_table_values: bool = Field(default=True, alias="predictionsRoundTimeTableValues")

    # Plot Appearance
    plot_legend: str = Field(default="right", alias="plotLegend")
    plot_theme: str = Field(default="jasp", alias="plotTheme")
    color_palette: str = Field(default="colorblind", alias="colorPalette")
    plot_width: int = Field(default=480, alias="plotWidth")
    plot_height: int = Field(default=320, alias="plotHeight")

    # Diagnostics: Residuals, Density, Probability Plot
    residual_plot_residual_vs_time: bool = Field(default=False, alias="residualPlotResidualVsTime")
    residual_plot_residual_vs_predictors: bool = Field(default=False, alias="residualPlotResidualVsPredictors")
    residual_plot_residual_vs_predicted: bool = Field(default=False, alias="residualPlotResidualVsPredicted")
    residual_plot_residual_histogram: bool = Field(default=False, alias="residualPlotResidualHistogram")
    residual_plot_residual_type: str = Field(default="response", alias="residualPlotResidualType")

    density_plot: bool = Field(default=False, alias="densityPlot")
    density_plot_observed_data: bool = Field(default=True, alias="densityPlotObservedData")
    density_plot_observed_data_bin_width_type: str = Field(default="fd", alias="densityPlotObservedDataBinWidthType")
    density_plot_observed_data_number_of_bins: int = Field(default=30, alias="densityPlotObservedDataNumberOfBins")
    density_plot_merge_plots_across_distributions: bool = Field(default=False, alias="densityPlotMergePlotsAcrossDistributions")
    density_plot_confidence_intervals: bool = Field(default=False, alias="densityPlotConfidenceIntervals")
    density_plot_confidence_intervals_level: float = Field(default=0.95, alias="densityPlotConfidenceIntervalsLevel")
    density_plot_x_axis_transformation: str = Field(default="log", alias="densityPlotXAxisTransformation")
    density_plot_stratify_by: bool = Field(default=True, alias="densityPlotStratifyBy")
    density_plot_stratify_by_variables: list[Any] = Field(default_factory=list, alias="densityPlotStratifyByVariables")
    density_plot_stratify_by_quantiles: int = Field(default=3, alias="densityPlotStratifyByQuantiles")
    density_plot_stratify_by_group_unique_levels: bool = Field(default=True, alias="densityPlotStratifyByGroupUniqueLevels")
    density_plot_stratify_by_group_unique_levels_limit: int = Field(default=5, alias="densityPlotStratifyByGroupUniqueLevelsLimit")

    probability_plot: bool = Field(default=False, alias="probabilityPlot")
    probability_plot_canvas: str = Field(default="weibull", alias="probabilityPlotCanvas")
    probability_plot_stratify_by: bool = Field(default=True, alias="probabilityPlotStratifyBy")
    probability_plot_stratify_by_variables: list[Any] = Field(default_factory=list, alias="probabilityPlotStratifyByVariables")
    probability_plot_stratify_by_quantiles: int = Field(default=3, alias="probabilityPlotStratifyByQuantiles")
    probability_plot_stratify_by_group_unique_levels: bool = Field(default=True, alias="probabilityPlotStratifyByGroupUniqueLevels")
    probability_plot_stratify_by_group_unique_levels_limit: int = Field(default=5, alias="probabilityPlotStratifyByGroupUniqueLevelsLimit")
    probability_plot_empirical_points: bool = Field(default=True, alias="probabilityPlotEmpiricalPoints")
    probability_plot_empirical_points_coordinates: bool = Field(default=False, alias="probabilityPlotEmpiricalPointsCoordinates")
    probability_plot_fitted_curve: bool = Field(default=True, alias="probabilityPlotFittedCurve")
    probability_plot_censoring_events: bool = Field(default=False, alias="probabilityPlotCensoringEvents")
    probability_plot_merge_plots_across_distributions: bool = Field(default=False, alias="probabilityPlotMergePlotsAcrossDistributions")
    probability_plot_merge_plots_across_strata: bool = Field(default=True, alias="probabilityPlotMergePlotsAcrossStrata")
    probability_plot_merge_plots_across_subgroups: bool = Field(default=False, alias="probabilityPlotMergePlotsAcrossSubgroups")
    probability_plot_confidence_intervals: bool = Field(default=True, alias="probabilityPlotConfidenceIntervals")
    probability_plot_confidence_intervals_level: float = Field(default=0.90, alias="probabilityPlotConfidenceIntervalsLevel")
    probability_plot_grid: bool = Field(default=True, alias="probabilityPlotGrid")
    probability_plot_plotting_position: str = Field(default="median", alias="probabilityPlotPlottingPosition")
    probability_plot_rank_adjustment: str = Field(default="johnson", alias="probabilityPlotRankAdjustment")
    probability_plot_ties: str = Field(default="none", alias="probabilityPlotTies")
    probability_plot_legend: str = Field(default="right", alias="probabilityPlotLegend")
    probability_plot_color_palette: str = Field(default="colorblind", alias="probabilityPlotColorPalette")
    probability_plot_theme: str = Field(default="jasp", alias="probabilityPlotTheme")

    # Export (SurvivalExport.qml)
    export_column_prefix: str = Field(default="", alias="exportColumnPrefix")
    export_residuals_response: bool = Field(default=False, alias="exportResidualsResponse")
    export_residuals_cox_snell: bool = Field(default=False, alias="exportResidualsCoxSnell")
    export_residuals_martingale: bool = Field(default=False, alias="exportResidualsMartingale")
    export_residuals_deviance: bool = Field(default=False, alias="exportResidualsDeviance")
    export_fitted_values_mean_survival_time: bool = Field(default=False, alias="exportFittedValuesMeanSurvivalTime")
    export_fitted_values_median_survival_time: bool = Field(default=False, alias="exportFittedValuesMedianSurvivalTime")
    export_fitted_values_relative_risk: bool = Field(default=False, alias="exportFittedValuesRelativeRisk")
    export_fitted_values_linear_predictor: bool = Field(default=False, alias="exportFittedValuesLinearPredictor")
    export_mixture_classification_component_index: bool = Field(default=False, alias="exportMixtureClassificationComponentIndex")
    export_mixture_classification_component_probabilities: bool = Field(default=False, alias="exportMixtureClassificationComponentProbabilities")

    # Output Formatting & Simulation
    output_formatting_always_display_model_information: bool = Field(default=False, alias="outputFormattingAlwaysDisplayModelInformation")
    output_formatting_compare_models_across_distributions: bool = Field(default=True, alias="outputFormattingCompareModelsAcrossDistributions")
    output_formatting_include_full_dataset_in_subgroup_analysis: bool = Field(default=False, alias="outputFormattingIncludeFullDatasetInSubgroupAnalysis")
    confidence_interval_bounds: str = Field(default="twoSided", alias="confidenceIntervalBounds")
    confidence_interval_simulation_draws: int = Field(default=10000, alias="confidenceIntervalSimulationDraws")
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=1, alias="seed")

    @field_validator(
        "time_to_event",
        "event_status",
        "event_indicator",
        "interval_start",
        "interval_end",
        "weights",
        "predictions_contour_x_axis",
        "predictions_contour_y_axis",
        mode="before",
    )
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "covariates",
        "factors",
        "subgroup",
        "predictions_x_axis_variables",
        "predictions_separate_lines",
        "predictions_separate_plots",
        "predictions_contour_separate_lines",
        "predictions_contour_separate_plots",
        mode="before",
    )
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "coefficients_confidence_intervals_level",
        "predictions_display_confidence_intervals_level",
        "predictions_display_prediction_interval_level",
        "density_plot_confidence_intervals_level",
        "probability_plot_confidence_intervals_level",
        mode="before",
    )
    @classmethod
    def _coerce_ci_level(cls, v: Any) -> float:
        return coerce_ci(v, 0.95)

    @field_validator(
        "fitted_model_equation_decimals",
        "predictions_lifetime_percentiles_intervals",
        "predictions_time_intervals",
        "predictions_assigned_covariate_values_quantiles",
        "predictions_assigned_covariate_values_group_unique_levels_limit",
        "predictions_contours_levels_number",
        "predictions_predictor_values_in_table",
        "density_plot_observed_data_number_of_bins",
        "density_plot_stratify_by_quantiles",
        "density_plot_stratify_by_group_unique_levels_limit",
        "probability_plot_stratify_by_quantiles",
        "probability_plot_stratify_by_group_unique_levels_limit",
        "confidence_interval_simulation_draws",
        "seed",
        "plot_width",
        "plot_height",
        mode="before",
    )
    @classmethod
    def _coerce_int_fields(cls, v: Any) -> int:
        return coerce_int(v, 0)

    @field_validator("predictions_conditional_time", mode="before")
    @classmethod
    def _coerce_cond_time(cls, v: Any) -> float:
        return max(0.0, coerce_float(v, 0.0))

    @field_validator("predictions_lifetime_percentiles_from", "predictions_lifetime_percentiles_step", "predictions_lifetime_percentiles_to",
                     "predictions_lifetime_percentiles_values", "predictions_time_from", "predictions_time_step", "predictions_time_to",
                     "predictions_time_percentages", "predictions_csv_file", "export_column_prefix",
                     "predictions_output_export_predictions_to_dataset_column_prefix",
                     "predictions_covariate_x_axis_settings_x_axis_from", "predictions_covariate_x_axis_settings_x_axis_to",
                     "predictions_covariate_x_axis_settings_y_axis_from", "predictions_covariate_x_axis_settings_y_axis_to",
                     "predictions_contours_levels_survival_time", "predictions_contours_levels_relative_survival_time",
                     "predictions_contours_levels_survival_probability", "predictions_contours_levels_failure_probability",
                     "predictions_contours_levels_hazard", "predictions_contours_levels_cumulative_hazard",
                     "predictions_contours_levels_restricted_mean_survival_time",
                     "predictions_heatmap_scale_survival_time_from", "predictions_heatmap_scale_survival_time_to",
                     "predictions_heatmap_scale_relative_survival_time_from", "predictions_heatmap_scale_relative_survival_time_to",
                     "predictions_heatmap_scale_survival_probability_from", "predictions_heatmap_scale_survival_probability_to",
                     "predictions_heatmap_scale_failure_probability_from", "predictions_heatmap_scale_failure_probability_to",
                     "predictions_heatmap_scale_hazard_from", "predictions_heatmap_scale_hazard_to",
                     "predictions_heatmap_scale_cumulative_hazard_from", "predictions_heatmap_scale_cumulative_hazard_to",
                     "predictions_heatmap_scale_restricted_mean_survival_time_from", "predictions_heatmap_scale_restricted_mean_survival_time_to",
                     mode="before")
    @classmethod
    def _coerce_str_fields(cls, v: Any) -> str:
        val = unwrap_qml(v)
        return "" if val is None else str(val)


# ---------------------------------------------------------------------------
# Safe Numeric Expression Evaluator & Weighted Statistics Helpers
# ---------------------------------------------------------------------------

_SAFE_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
}

_SAFE_UNARY_OPS = {
    ast.UAdd: op.pos,
    ast.USub: op.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "sign": lambda x: 0.0 if x == 0.0 else (1.0 if x > 0.0 else -1.0),
    "sqrt": math.sqrt,
    "exp": math.exp,
    "expm1": math.expm1,
    "log": lambda x, base=math.e: math.log(x, base),
    "log1p": math.log1p,
    "log2": math.log2,
    "log10": math.log10,
    "round": round,
    "floor": math.floor,
    "ceiling": math.ceil,
    "ceil": math.ceil,
    "trunc": math.trunc,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "min": min,
    "max": max,
    "qnorm": lambda p: float(stats.norm.ppf(p)),
    "pnorm": lambda x: float(stats.norm.cdf(x)),
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "inf": math.inf,
    "Inf": math.inf,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        return float(_SAFE_BIN_OPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError("Unsupported numeric expression")


def eval_numeric_expr(expr: Any) -> float:
    """Safely evaluate a scalar numeric expression (no eval())."""
    val = unwrap_qml(expr)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    text = str(val or "").strip()
    if not text:
        raise ValueError("Empty numeric expression")
    # Convert R caret exponentiation `^` to Python `**`
    py_expr = text.replace("^", "**")
    tree = ast.parse(py_expr, mode="eval")
    res = _eval_ast_node(tree)
    if not math.isfinite(res):
        raise ValueError(f"Non-finite expression: {text}")
    return res


def eval_numeric_list(expr: Any, *, allow_spaces: bool = False) -> list[float]:
    """Safely parse comma/semicolon-separated numeric expressions."""
    val = unwrap_qml(expr)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError("Non-finite numeric value")
        return [f]
    if isinstance(val, list):
        out: list[float] = []
        for item in val:
            out.extend(eval_numeric_list(item, allow_spaces=allow_spaces))
        return out
    text = str(val or "").strip()
    if not text:
        return []
    # Strip optional R c(...) wrapper
    if text.startswith("c(") and text.endswith(")"):
        text = text[2:-1].strip()
    parts = [p.strip() for p in re.split(r"[,;\n\r\t]+", text) if p.strip()]
    try:
        return [eval_numeric_expr(p) for p in parts]
    except Exception:
        if allow_spaces:
            sp_parts = [p.strip() for p in re.split(r"[\s,;\n\r\t]+", text) if p.strip()]
            return [eval_numeric_expr(p) for p in sp_parts]
        raise


def _weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    tw = float(np.sum(w))
    if tw <= 0.0:
        return float(np.mean(x))
    return float(np.sum(w * x) / tw)


def _weighted_sd(x: np.ndarray, w: np.ndarray) -> float:
    tw = float(np.sum(w))
    if tw <= 1.0:
        return 0.0
    m = _weighted_mean(x, w)
    v = float(np.sum(w * ((x - m) ** 2)) / (tw - 1.0))
    return math.sqrt(max(0.0, v))


def _weighted_quantile(x: np.ndarray, w: np.ndarray, probs: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact R type=7 quantile on a frequency-weighted sample (matches .sapFrequencyQuantile)."""
    p_arr = np.asarray(probs, dtype=np.float64)
    if np.all(w == 1.0):
        return np.quantile(x, p_arr, method="linear")
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    cum = np.cumsum(w[order])
    size = float(cum[-1])
    pos = 1.0 + (size - 1.0) * p_arr
    lo = np.floor(pos)
    frac = pos - lo
    lo_idx = np.clip(np.searchsorted(cum, lo, side="left"), 0, len(xs) - 1)
    hi_idx = np.clip(np.searchsorted(cum, np.minimum(lo + 1.0, size), side="left"), 0, len(xs) - 1)
    return (1.0 - frac) * xs[lo_idx] + frac * xs[hi_idx]


def _to_kelvin(val: np.ndarray, unit: str) -> np.ndarray:
    u = str(unit or "celsius").lower()
    if u == "kelvin":
        return val
    if u == "fahrenheit":
        return (val - 32.0) * (5.0 / 9.0) + 273.15
    return val + 273.15


def _temp_unit_label(unit: str) -> str:
    u = str(unit or "celsius").lower()
    if u == "kelvin":
        return "from Kelvin"
    if u == "fahrenheit":
        return "from Fahrenheit"
    return "from Celsius"


# ---------------------------------------------------------------------------
# Factor Contrasts & Covariate Transformations (Exact R parity)
# ---------------------------------------------------------------------------


def _build_contrast_matrix(levels: Sequence[str], coding: str, ref_level: str | None) -> tuple[np.ndarray, list[str]]:
    """Build R-parity factor contrast matrix (k x (k-1)) and column suffixes."""
    k = len(levels)
    if k < 2:
        raise ValueError("Factor requires at least 2 observed levels.")
    c = (coding or "treatment").strip()
    if c in ("treatment", "SAS"):
        if ref_level and ref_level in levels:
            base_idx = list(levels).index(ref_level)
        else:
            base_idx = 0 if c == "treatment" else k - 1
        non_base = [i for i in range(k) if i != base_idx]
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for col_j, lvl_i in enumerate(non_base):
            mat[lvl_i, col_j] = 1.0
        col_names = [levels[i] for i in non_base]
        return mat, col_names
    if c == "sum":
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for j in range(k - 1):
            mat[j, j] = 1.0
            mat[k - 1, j] = -1.0
        return mat, [f"contrast {j + 1} (Sum)" for j in range(k - 1)]
    if c == "helmert":
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for j in range(k - 1):
            mat[: j + 1, j] = -1.0
            mat[j + 1, j] = float(j + 1)
        return mat, [f"contrast {j + 1} (Helmert)" for j in range(k - 1)]
    if c == "poly":
        scores = np.arange(1, k + 1, dtype=np.float64)
        alpha, norm2 = _fit_orth_poly(scores, np.ones(k, dtype=np.float64), k - 1)
        mat = _eval_orth_poly(scores, alpha, norm2)
        return mat, [f"contrast {j + 1} (Orthogonal polynomial)" for j in range(k - 1)]
    # Fallback to treatment
    return _build_contrast_matrix(levels, "treatment", ref_level)


def _fit_orth_poly(x: np.ndarray, w: np.ndarray, degree: int) -> tuple[list[float], list[float]]:
    """Exact R stats::poly(..., raw=FALSE) weighted three-term recurrence."""
    tw = float(np.sum(w))
    n = len(x)
    Z = np.zeros((n, degree + 1), dtype=np.float64)
    Z[:, 0] = 1.0
    norm2: list[float] = [1.0, tw]
    alpha: list[float] = []
    for k in range(1, degree + 1):
        prev = Z[:, k - 1]
        denom = norm2[k]
        a_k = float(np.sum(w * x * (prev ** 2)) / denom)
        alpha.append(a_k)
        prev2 = Z[:, k - 2] if k >= 2 else np.zeros(n, dtype=np.float64)
        z_k = (x - a_k) * prev - (norm2[k] / norm2[k - 1]) * prev2
        Z[:, k] = z_k
        n2 = float(np.sum(w * (z_k ** 2)))
        if n2 <= 0.0 or not math.isfinite(n2):
            raise ValueError("Polynomial basis is rank-deficient (not enough distinct predictor values).")
        norm2.append(n2)
    return alpha, norm2


def _eval_orth_poly(x: np.ndarray, alpha: Sequence[float], norm2: Sequence[float]) -> np.ndarray:
    degree = len(alpha)
    n = len(x)
    Z = np.zeros((n, degree + 1), dtype=np.float64)
    Z[:, 0] = 1.0
    out = np.zeros((n, degree), dtype=np.float64)
    for k in range(1, degree + 1):
        prev = Z[:, k - 1]
        prev2 = Z[:, k - 2] if k >= 2 else np.zeros(n, dtype=np.float64)
        z_k = (x - alpha[k - 1]) * prev - (norm2[k] / norm2[k - 1]) * prev2
        Z[:, k] = z_k
        out[:, k - 1] = z_k / math.sqrt(norm2[k + 1])
    return out


def _fit_natural_spline(x: np.ndarray, w: np.ndarray, df: int) -> dict[str, Any]:
    """Natural cubic spline basis matching R splines::ns(x, df=df, intercept=FALSE)."""
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    if not (math.isfinite(xmin) and math.isfinite(xmax)) or xmax <= xmin:
        raise ValueError("Natural cubic spline requires non-constant predictor values.")
    if df > 1:
        probs = [i / df for i in range(1, df)]
        iknots = np.unique(_weighted_quantile(x, w, probs))
        iknots = iknots[(iknots > xmin) & (iknots < xmax)]
    else:
        iknots = np.array([], dtype=np.float64)
    # Augmented cubic B-spline knot vector: 4 copies of boundary knots + internal knots
    knots = np.concatenate([np.repeat(xmin, 4), iknots, np.repeat(xmax, 4)])
    n_basis = len(knots) - 4
    # Build second-derivative constraint matrix C (2 x (n_basis - 1)) dropping intercept col 0
    # matching R splines::ns(intercept=FALSE): drop first B-spline, impose f''(xmin)=f''(xmax)=0
    C = np.zeros((2, n_basis - 1), dtype=np.float64)
    for j in range(1, n_basis):
        c_vec = np.zeros(n_basis, dtype=np.float64)
        c_vec[j] = 1.0
        bsp = interpolate.BSpline(knots, c_vec, 3)
        d2 = bsp.derivative(2)
        C[0, j - 1] = float(d2(xmin))
        C[1, j - 1] = float(d2(xmax))
    # Nullspace Q_null via QR on C.T (matching R's qr.qty)
    Q_full, _ = np.linalg.qr(C.T, mode="complete")
    Q_null = Q_full[:, 2:]  # shape: (n_basis - 1, df)
    # Precompute boundary values and slopes for linear extrapolation outside [xmin, xmax]
    b_lo = np.zeros(n_basis - 1, dtype=np.float64)
    b_hi = np.zeros(n_basis - 1, dtype=np.float64)
    s_lo = np.zeros(n_basis - 1, dtype=np.float64)
    s_hi = np.zeros(n_basis - 1, dtype=np.float64)
    for j in range(1, n_basis):
        c_vec = np.zeros(n_basis, dtype=np.float64)
        c_vec[j] = 1.0
        bsp = interpolate.BSpline(knots, c_vec, 3)
        d1 = bsp.derivative(1)
        b_lo[j - 1] = float(bsp(xmin))
        b_hi[j - 1] = float(bsp(xmax))
        s_lo[j - 1] = float(d1(xmin))
        s_hi[j - 1] = float(d1(xmax))
    return {
        "xmin": xmin,
        "xmax": xmax,
        "knots": knots.tolist(),
        "q_null": Q_null.tolist(),
        "b_lo": (b_lo @ Q_null).tolist(),
        "b_hi": (b_hi @ Q_null).tolist(),
        "s_lo": (s_lo @ Q_null).tolist(),
        "s_hi": (s_hi @ Q_null).tolist(),
        "df": int(Q_null.shape[1]),
    }


def _eval_natural_spline(x: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    knots = np.asarray(spec["knots"], dtype=np.float64)
    q_null = np.asarray(spec["q_null"], dtype=np.float64)
    xmin = float(spec["xmin"])
    xmax = float(spec["xmax"])
    b_lo = np.asarray(spec["b_lo"], dtype=np.float64)
    b_hi = np.asarray(spec["b_hi"], dtype=np.float64)
    s_lo = np.asarray(spec["s_lo"], dtype=np.float64)
    s_hi = np.asarray(spec["s_hi"], dtype=np.float64)
    n_basis = len(knots) - 4
    n = len(x)
    out = np.zeros((n, q_null.shape[1]), dtype=np.float64)
    inside = (x >= xmin) & (x <= xmax)
    if np.any(inside):
        xi = x[inside]
        B = np.zeros((len(xi), n_basis - 1), dtype=np.float64)
        for j in range(1, n_basis):
            c_vec = np.zeros(n_basis, dtype=np.float64)
            c_vec[j] = 1.0
            B[:, j - 1] = interpolate.BSpline(knots, c_vec, 3)(xi)
        out[inside, :] = B @ q_null
    below = x < xmin
    if np.any(below):
        out[below, :] = b_lo[None, :] + (x[below, None] - xmin) * s_lo[None, :]
    above = x > xmax
    if np.any(above):
        out[above, :] = b_hi[None, :] + (x[above, None] - xmax) * s_hi[None, :]
    return out


def _is_odd_integer(val: float) -> bool:
    return math.isfinite(val) and abs(val - round(val)) < 1e-12 and (abs(int(round(val))) % 2 == 1)


def _transform_covariate_fit(
    x: np.ndarray,
    w: np.ndarray,
    spec: Mapping[str, Any] | None,
    var_label: str,
) -> tuple[np.ndarray, dict[str, Any], list[str], list[str]]:
    """Transform covariate on fitting cohort.

    Returns (matrix (n, p), fitted_basis_dict, coef_labels, eq_labels).
    """
    if not spec or spec.get("transformation", "none") == "none":
        return x.reshape(-1, 1), {"transformation": "none"}, [var_label], [var_label]

    t_kind = str(spec["transformation"])
    if t_kind == "inverse":
        t_kind = "reciprocal"
    if t_kind == "log":
        t_kind = "power"

    if np.any(~np.isfinite(x)):
        raise ValueError(f"The transformation of '{var_label}' requires finite numeric values.")

    if t_kind == "scale":
        mu = _weighted_mean(x, w)
        sd = _weighted_sd(x, w)
        if not math.isfinite(sd) or sd <= 0.0:
            raise ValueError(f"Scaling '{var_label}' requires a finite, nonzero standard deviation.")
        vals = (x - mu) / sd
        basis = {"transformation": "scale", "mean": mu, "sd": sd}
        return vals.reshape(-1, 1), basis, [f"Scale({var_label})"], [f"(({var_label} - {mu:.6g}) / {sd:.6g})"]

    if t_kind == "power":
        if np.any(x <= 0.0):
            raise ValueError(f"The logarithmic transformation of '{var_label}' requires strictly positive values.")
        vals = np.log(x)
        return vals.reshape(-1, 1), {"transformation": "power"}, [f"log({var_label})"], [f"log({var_label})"]

    if t_kind == "customPower":
        base = float(spec.get("logBase", 10.0))
        mult = float(spec.get("logMultiplier", 1.0))
        if not (math.isfinite(base) and base > 0.0 and base != 1.0):
            raise ValueError("Custom logarithm base must be positive and not equal to 1.")
        if not (math.isfinite(mult) and mult != 0.0):
            raise ValueError("Custom logarithm multiplier must be finite and nonzero.")
        if np.any(x <= 0.0):
            raise ValueError(f"The logarithmic transformation of '{var_label}' requires strictly positive values.")
        vals = mult * (np.log(x) / math.log(base))
        lbl = f"log({var_label}, base = {base:g})" if mult == 1.0 else f"{mult:g} * log({var_label}, base = {base:g})"
        return vals.reshape(-1, 1), {"transformation": "customPower", "logBase": base, "logMultiplier": mult}, [lbl], [lbl]

    if t_kind == "arrhenius":
        unit = str(spec.get("temperatureUnit", "celsius")).lower()
        tk = _to_kelvin(x, unit)
        if np.any(~np.isfinite(tk) | (tk <= 0.0)):
            raise ValueError(f"Arrhenius transformation of '{var_label}' requires absolute temperatures > 0 K.")
        vals = 1.0 / (BOLTZMANN_EV * tk)
        t_expr = var_label if unit == "kelvin" else (f"({var_label} + 273.15)" if unit == "celsius" else f"(({var_label} - 32) * 5/9 + 273.15)")
        basis = {"transformation": "arrhenius", "temperatureUnit": unit}
        return vals.reshape(-1, 1), basis, [f"Arrhenius({var_label}) [eV]"], [f"(1 / (k_B * {t_expr}))"]

    if t_kind == "eyring":
        unit = str(spec.get("temperatureUnit", "celsius")).lower()
        tk = _to_kelvin(x, unit)
        if np.any(~np.isfinite(tk) | (tk <= 0.0)):
            raise ValueError(f"Eyring transformation of '{var_label}' requires absolute temperatures > 0 K.")
        vals = 1.0 / tk
        t_expr = var_label if unit == "kelvin" else (f"({var_label} + 273.15)" if unit == "celsius" else f"(({var_label} - 32) * 5/9 + 273.15)")
        basis = {"transformation": "eyring", "temperatureUnit": unit}
        return vals.reshape(-1, 1), basis, [f"Eyring({var_label}, {_temp_unit_label(unit)})"], [f"(1 / {t_expr})"]

    if t_kind == "reciprocal":
        if np.any(x == 0.0):
            raise ValueError(f"The reciprocal transformation of '{var_label}' requires nonzero values.")
        vals = 1.0 / x
        return vals.reshape(-1, 1), {"transformation": "reciprocal"}, [f"Reciprocal({var_label})"], [f"(1 / {var_label})"]

    if t_kind == "customExponent":
        exp_val = float(spec.get("powerExponent", 2.0))
        if not math.isfinite(exp_val) or exp_val == 0.0:
            raise ValueError("Exponent must be finite and nonzero.")
        if exp_val < 0.0 and np.any(x == 0.0):
            raise ValueError(f"A negative exponent for '{var_label}' requires nonzero values.")
        if abs(exp_val - round(exp_val)) > 1e-12 and np.any(x < 0.0):
            raise ValueError(f"A fractional exponent for '{var_label}' requires nonnegative values.")
        vals = np.power(x, exp_val)
        if np.any(~np.isfinite(vals)):
            raise ValueError(f"Power-transformed values of '{var_label}' exceed numeric range.")
        exp_txt = str(spec.get("powerExponentExpression", f"{exp_val:g}"))
        return vals.reshape(-1, 1), {"transformation": "customExponent", "powerExponent": exp_val}, [f"Power({var_label}, {exp_txt})"], [f"({var_label} ^ {exp_txt})"]

    if t_kind == "root":
        deg = float(spec.get("rootDegree", 2.0))
        if not math.isfinite(deg) or deg == 0.0:
            raise ValueError("Root degree must be finite and nonzero.")
        p_exp = 1.0 / deg
        odd = _is_odd_integer(deg)
        if p_exp < 0.0 and np.any(x == 0.0):
            raise ValueError(f"A negative root degree for '{var_label}' requires nonzero values.")
        if not odd and np.any(x < 0.0):
            raise ValueError(f"An even/fractional root for '{var_label}' requires nonnegative values.")
        vals = np.sign(x) * np.power(np.abs(x), p_exp) if odd else np.power(x, p_exp)
        if np.any(~np.isfinite(vals)):
            raise ValueError(f"Root-transformed values of '{var_label}' exceed numeric range.")
        deg_txt = str(spec.get("rootDegreeExpression", f"{deg:g}"))
        basis = {"transformation": "root", "rootDegree": deg, "powerExponent": p_exp, "odd": odd}
        return vals.reshape(-1, 1), basis, [f"Root({var_label}, {deg_txt})"], [f"({var_label} ^ (1 / {deg_txt}))"]

    if t_kind == "polynomial":
        deg = max(1, int(spec.get("polynomialDegree", 2)))
        if len(np.unique(x)) <= deg:
            raise ValueError(f"The polynomial transformation of '{var_label}' requires at least {deg + 1} distinct values.")
        alpha, norm2 = _fit_orth_poly(x, w, deg)
        mat = _eval_orth_poly(x, alpha, norm2)
        basis = {"transformation": "polynomial", "polynomialDegree": deg, "alpha": alpha, "norm2": norm2}
        c_lbls = [f"Polynomial({var_label}, {d})" for d in range(1, deg + 1)]
        e_lbls = [f"P[{d}]({var_label})" for d in range(1, deg + 1)]
        return mat, basis, c_lbls, e_lbls

    if t_kind == "naturalSpline":
        df = max(1, int(spec.get("splineDf", 3)))
        if len(np.unique(x)) <= df:
            raise ValueError(f"The natural cubic spline of '{var_label}' requires at least {df + 1} distinct values.")
        sp = _fit_natural_spline(x, w, df)
        mat = _eval_natural_spline(x, sp)
        sp["transformation"] = "naturalSpline"
        c_lbls = [f"Natural cubic spline({var_label}, {d})" for d in range(1, sp["df"] + 1)]
        e_lbls = [f"B[{d}]({var_label})" for d in range(1, sp["df"] + 1)]
        return mat, sp, c_lbls, e_lbls

    return x.reshape(-1, 1), {"transformation": "none"}, [var_label], [var_label]


def _transform_covariate_predict(x: np.ndarray, basis: Mapping[str, Any], var_label: str) -> np.ndarray:
    t_kind = str(basis.get("transformation", "none"))
    if t_kind == "none":
        return x.reshape(-1, 1)
    if t_kind == "scale":
        return ((x - float(basis["mean"])) / float(basis["sd"])).reshape(-1, 1)
    if t_kind == "power":
        if np.any(~np.isfinite(x) | (x <= 0.0)):
            raise ValueError(f"Prediction value of '{var_label}' must be positive for log transformation.")
        return np.log(x).reshape(-1, 1)
    if t_kind == "customPower":
        if np.any(~np.isfinite(x) | (x <= 0.0)):
            raise ValueError(f"Prediction value of '{var_label}' must be positive for log transformation.")
        return (float(basis["logMultiplier"]) * (np.log(x) / math.log(float(basis["logBase"])))).reshape(-1, 1)
    if t_kind == "arrhenius":
        tk = _to_kelvin(x, str(basis["temperatureUnit"]))
        if np.any(~np.isfinite(tk) | (tk <= 0.0)):
            raise ValueError(f"Prediction temperature for '{var_label}' must be > 0 K.")
        return (1.0 / (BOLTZMANN_EV * tk)).reshape(-1, 1)
    if t_kind == "eyring":
        tk = _to_kelvin(x, str(basis["temperatureUnit"]))
        if np.any(~np.isfinite(tk) | (tk <= 0.0)):
            raise ValueError(f"Prediction temperature for '{var_label}' must be > 0 K.")
        return (1.0 / tk).reshape(-1, 1)
    if t_kind == "eyring_log":
        tk = _to_kelvin(x, str(basis["temperatureUnit"]))
        if np.any(~np.isfinite(tk) | (tk <= 0.0)):
            raise ValueError(f"Prediction temperature for '{var_label}' must be > 0 K.")
        return np.log(tk).reshape(-1, 1)
    if t_kind == "reciprocal":
        if np.any(~np.isfinite(x) | (x == 0.0)):
            raise ValueError(f"Prediction value of '{var_label}' must be nonzero for reciprocal transformation.")
        return (1.0 / x).reshape(-1, 1)
    if t_kind == "customExponent":
        p_exp = float(basis["powerExponent"])
        if p_exp < 0.0 and np.any(x == 0.0):
            raise ValueError(f"Prediction value of '{var_label}' must be nonzero.")
        if abs(p_exp - round(p_exp)) > 1e-12 and np.any(x < 0.0):
            raise ValueError(f"Prediction value of '{var_label}' must be nonnegative.")
        return np.power(x, p_exp).reshape(-1, 1)
    if t_kind == "root":
        p_exp = float(basis["powerExponent"])
        odd = bool(basis.get("odd", False))
        if p_exp < 0.0 and np.any(x == 0.0):
            raise ValueError(f"Prediction value of '{var_label}' must be nonzero.")
        if not odd and np.any(x < 0.0):
            raise ValueError(f"Prediction value of '{var_label}' must be nonnegative.")
        return (np.sign(x) * np.power(np.abs(x), p_exp) if odd else np.power(x, p_exp)).reshape(-1, 1)
    if t_kind == "polynomial":
        return _eval_orth_poly(x, basis["alpha"], basis["norm2"])
    if t_kind == "naturalSpline":
        return _eval_natural_spline(x, basis)
    return x.reshape(-1, 1)


# ---------------------------------------------------------------------------
# Parse QML Model Terms, Modifiers, Ancillary Equations & Restrictions
# ---------------------------------------------------------------------------


def _parse_components_list(raw_components: Any) -> list[list[str]]:
    """Normalize QML `modelTerms[i].components` into list of interaction variable tuples."""
    comp = unwrap_qml(raw_components)
    if not comp:
        return []
    if isinstance(comp, dict):
        # Empty dict `{}` from JASP serialization
        return []
    if isinstance(comp, str):
        return [[comp]] if comp.strip() else []
    out: list[list[str]] = []
    for item in comp:
        item = unwrap_qml(item)
        if isinstance(item, str):
            if item.strip():
                out.append([item.strip()])
        elif isinstance(item, list):
            vars_in_term = [coerce_single_str(v) for v in item]
            vars_in_term = [v for v in vars_in_term if v]
            if vars_in_term:
                out.append(vars_in_term)
        elif isinstance(item, dict):
            sub = unwrap_qml(item.get("components", item.get("value", [])))
            if isinstance(sub, str) and sub.strip():
                out.append([sub.strip()])
            elif isinstance(sub, list):
                vars_in_term = [coerce_single_str(v) for v in sub if coerce_single_str(v)]
                if vars_in_term:
                    out.append(vars_in_term)
    return out


def _parse_equation_modifiers(
    model_name: str,
    advanced: bool,
    raw_modifiers: list[Any],
    factors_set: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[float]]]:
    """Extract (transformations, factor_contrasts, reg_restrictions) for one model equation."""
    transformations: dict[str, dict[str, Any]] = {}
    factor_contrasts: dict[str, dict[str, Any]] = {}
    restrictions: dict[str, list[float]] = {}
    if not advanced or not raw_modifiers:
        return transformations, factor_contrasts, restrictions

    for entry in raw_modifiers:
        entry = unwrap_qml(entry)
        if not isinstance(entry, dict):
            continue
        m_key = coerce_single_str(entry.get("model", ""))
        if m_key != model_name:
            continue
        preds = unwrap_qml(entry.get("predictors", []))
        if not isinstance(preds, list):
            continue
        for row in preds:
            row = unwrap_qml(row)
            if not isinstance(row, dict):
                continue
            var = coerce_single_str(row.get("variable", ""))
            if not var:
                continue
            # Parameter restriction on regression coefficients
            pr_raw = str(unwrap_qml(row.get("parameterRestriction", "")) or "").strip()
            if pr_raw:
                restrictions[var] = eval_numeric_list(pr_raw, allow_spaces=True)

            if var in factors_set:
                coding = str(unwrap_qml(row.get("factorContrast", "treatment")) or "treatment").strip()
                ref = coerce_single_str(row.get("factorReference", ""))
                factor_contrasts[var] = {"contrast": coding, "referenceLevel": ref or None}
            else:
                t_val = str(unwrap_qml(row.get("predictorTransformation", "none")) or "none").strip()
                if t_val != "none":
                    spec: dict[str, Any] = {
                        "transformation": t_val,
                        "temperatureUnit": str(unwrap_qml(row.get("predictorTransformationFrom", "celsius")) or "celsius").strip().lower(),
                    }
                    if t_val == "customPower":
                        b_raw = str(unwrap_qml(row.get("predictorTransformationBase", "10")) or "10").strip()
                        m_raw = str(unwrap_qml(row.get("predictorTransformationMultiplier", "1")) or "1").strip()
                        spec["logBase"] = eval_numeric_expr(b_raw)
                        spec["logMultiplier"] = eval_numeric_expr(m_raw)
                    elif t_val == "customExponent":
                        e_raw = str(unwrap_qml(row.get("predictorTransformationExponent", "2")) or "2").strip()
                        spec["powerExponent"] = eval_numeric_expr(e_raw)
                        spec["powerExponentExpression"] = e_raw
                    elif t_val == "root":
                        r_raw = str(unwrap_qml(row.get("predictorTransformationRootDegree", "2")) or "2").strip()
                        spec["rootDegree"] = eval_numeric_expr(r_raw)
                        spec["rootDegreeExpression"] = r_raw
                    elif t_val == "polynomial":
                        spec["polynomialDegree"] = max(1, coerce_int(row.get("predictorTransformationDegree", 2), 2))
                    elif t_val == "naturalSpline":
                        spec["splineDf"] = max(1, coerce_int(row.get("predictorTransformationDegreesOfFreedom", 3), 3))
                    transformations[var] = spec
    return transformations, factor_contrasts, restrictions


def _prepare_model_specs(opts: ParametricSurvivalOptions) -> list[dict[str, Any]]:
    """Build normalized list of model specs (location + ancillary slots 1..3)."""
    factors_set = set(opts.factors)
    raw_models = opts.model_terms if opts.model_terms else [{"components": [], "name": "model1", "title": "Model 1"}]
    anc_lists = [
        (opts.model_ancillary_parameter1_model_terms, opts.model_ancillary_parameter1_advanced_specification, opts.model_ancillary_parameter1_advanced_specification_terms),
        (opts.model_ancillary_parameter2_model_terms, opts.model_ancillary_parameter2_advanced_specification, opts.model_ancillary_parameter2_advanced_specification_terms),
        (opts.model_ancillary_parameter3_model_terms, opts.model_ancillary_parameter3_advanced_specification, opts.model_ancillary_parameter3_advanced_specification_terms),
    ]

    prepared: list[dict[str, Any]] = []
    for idx, raw_m in enumerate(raw_models):
        m = unwrap_qml(raw_m) if isinstance(raw_m, dict) else {}
        m_name = str(m.get("name") or f"model{idx + 1}")
        m_title = str(m.get("title") or f"Model {idx + 1}")
        comps = _parse_components_list(m.get("components", []))
        trans, contr, restr = _parse_equation_modifiers(
            m_name, opts.model_advanced_specification, opts.model_advanced_specification_terms, factors_set
        )
        anc_eqs: dict[int, dict[str, Any]] = {}
        if opts.model_ancillary_parameter_regression:
            for slot_idx, (a_terms, a_adv, a_mods) in enumerate(anc_lists, start=1):
                if idx < len(a_terms):
                    am = unwrap_qml(a_terms[idx]) if isinstance(a_terms[idx], dict) else {}
                    am_name = str(am.get("name") or f"ancillary{slot_idx}{m_name}")
                    a_comps = _parse_components_list(am.get("components", []))
                    a_trans, a_contr, a_restr = _parse_equation_modifiers(am_name, a_adv, a_mods, factors_set)
                    anc_eqs[slot_idx] = {
                        "components": a_comps,
                        "transformations": a_trans,
                        "factorContrasts": a_contr,
                        "restrictions": a_restr,
                    }
        prepared.append({
            "name": m_name,
            "title": m_title,
            "components": comps,
            "transformations": trans,
            "factorContrasts": contr,
            "restrictions": restr,
            "ancillary": anc_eqs,
        })
    return prepared


def _model_uses_eyring(model_spec: Mapping[str, Any]) -> bool:
    for tr in model_spec.get("transformations", {}).values():
        if tr.get("transformation") == "eyring":
            return True
    return False


def _ancillary_uses_eyring(model_spec: Mapping[str, Any]) -> bool:
    for aeq in model_spec.get("ancillary", {}).values():
        for tr in aeq.get("transformations", {}).values():
            if tr.get("transformation") == "eyring":
                return True
    return False


def _model_variables(model_spec: Mapping[str, Any]) -> list[str]:
    seen: list[str] = []
    for term in model_spec.get("components", []):
        for v in term:
            if v not in seen:
                seen.append(v)
    for aeq in model_spec.get("ancillary", {}).values():
        for term in aeq.get("components", []):
            for v in term:
                if v not in seen:
                    seen.append(v)
    return seen


def _parse_fixed_baseline_params(opts: ParametricSurvivalOptions, dist: str) -> dict[str, float]:
    """Parse user-fixed baseline distribution parameters (`restrictParametersValues`)."""
    if not opts.restrict_parameters or not opts.restrict_parameters_values:
        return {}
    spec = DIST_SPECS[dist]
    qml_key = FLEXSURV_TO_QML[dist]
    target_keys = {f"{qml_key}:1", f"{dist}:1", qml_key, dist}
    fixed: dict[str, float] = {}
    for row in opts.restrict_parameters_values:
        r = unwrap_qml(row)
        if not isinstance(r, dict):
            continue
        rkey = coerce_single_str(r.get("restriction", ""))
        if rkey not in target_keys:
            continue
        for pname, ptrans in zip(spec.pars, spec.transforms):
            raw_v = unwrap_qml(r.get(pname, ""))
            txt = "" if raw_v is None else str(raw_v).strip()
            if not txt:
                continue
            val = eval_numeric_expr(txt)
            if ptrans == "log" and val <= 0.0:
                raise ValueError(f"Fixed value for '{pname}' in {spec.display_name} must be strictly positive.")
            fixed[pname] = val
    return fixed


def _resolve_distributions(opts: ParametricSurvivalOptions, uses_eyring: bool) -> tuple[list[str], list[str]]:
    """Return `(flexsurv_dist_names, warning_notes)` based on distribution selector + checkboxes."""
    notes: list[str] = []
    sel = str(opts.distribution or "weibull").strip()
    if sel not in ("all", "bestAic", "bestBic"):
        if sel not in QML_TO_FLEXSURV:
            raise ValueError(f"Unknown distribution: {sel}")
        d = QML_TO_FLEXSURV[sel]
        if d == "gompertz" and uses_eyring:
            raise ValueError("Gompertz does not support the Eyring specification. Select another distribution or transformation.")
        return [d], notes

    flag_map = {
        "exponential": opts.selected_parametric_distributions_exponential,
        "gamma": opts.selected_parametric_distributions_gamma,
        "generalizedF": opts.selected_parametric_distributions_generalized_f,
        "generalizedGamma": opts.selected_parametric_distributions_generalized_gamma,
        "gompertz": opts.selected_parametric_distributions_gompertz,
        "logLogistic": opts.selected_parametric_distributions_log_logistic,
        "logNormal": opts.selected_parametric_distributions_log_normal,
        "weibull": opts.selected_parametric_distributions_weibull,
        "generalizedGammaOriginal": opts.selected_parametric_distributions_generalized_gamma_original,
        "generalizedFOriginal": opts.selected_parametric_distributions_generalized_f_original,
    }
    dists = [QML_TO_FLEXSURV[k] for k in QML_DIST_ORDER if flag_map.get(k, False)]
    if uses_eyring and "gompertz" in dists:
        dists = [d for d in dists if d != "gompertz"]
        notes.append("Gompertz was omitted because it does not support the Eyring specification.")
    if not dists:
        raise ValueError("No parametric distribution selected. Please select at least one distribution.")
    return dists, notes


# ---------------------------------------------------------------------------
# Design Matrix Compiler for Equations (Fitting & Out-of-Sample Prediction)
# ---------------------------------------------------------------------------


def _compile_equation_design(
    df: pl.DataFrame,
    weights: np.ndarray,
    factors_set: set[str],
    display_map: Mapping[str, str],
    eq_spec: Mapping[str, Any],
    *,
    dist: str,
    param_name: str,
    is_location: bool,
) -> dict[str, Any]:
    """Compile one parameter equation into design matrix `X` (no intercept), basis metadata, labels, fixed slopes."""
    n = df.height
    components: list[list[str]] = list(eq_spec.get("components", []))
    transformations: Mapping[str, Any] = eq_spec.get("transformations", {})
    factor_contrasts: Mapping[str, Any] = eq_spec.get("factorContrasts", {})
    restrictions: Mapping[str, list[float]] = eq_spec.get("restrictions", {})

    # Collect unique variables mentioned in this equation
    eq_vars: list[str] = []
    for term in components:
        for v in term:
            if v not in eq_vars:
                eq_vars.append(v)

    var_blocks: dict[str, np.ndarray] = {}
    var_meta: dict[str, dict[str, Any]] = {}
    var_coef_labels: dict[str, list[str]] = {}
    var_eq_labels: dict[str, list[str]] = {}

    for v in eq_vars:
        v_lbl = display_map.get(v, jg.decode_label(v))
        if v in factors_set:
            levels = jasp.factor_levels(df[v])
            if len(levels) < 2:
                raise ValueError(f"Factor '{v_lbl}' requires at least two observed levels in the fitting data.")
            fc = factor_contrasts.get(v, {"contrast": "treatment", "referenceLevel": None})
            coding = str(fc.get("contrast", "treatment"))
            ref_lvl = fc.get("referenceLevel")
            if coding in ("treatment", "SAS") and ref_lvl is not None and ref_lvl not in levels:
                raise ValueError(
                    f"The selected reference level '{ref_lvl}' for factor '{v_lbl}' is absent from the fitting data."
                )
            cmat, suffixes = _build_contrast_matrix(levels, coding, ref_lvl)
            raw_vals = col_to_str_list(df[v])
            lvl_to_idx = {lv: i for i, lv in enumerate(levels)}
            idx_arr = np.array([lvl_to_idx[val] for val in raw_vals], dtype=np.int64)
            block = cmat[idx_arr, :]
            var_blocks[v] = block
            if coding in ("treatment", "SAS"):
                # Match R Classic JASP display: `sex (2)` for default treatment, `sex = 2` for advanced contrast
                if v in factor_contrasts:
                    c_lbls = [f"{v_lbl} = {s}" for s in suffixes]
                    e_lbls = [f"({v_lbl} = {s})" for s in suffixes]
                else:
                    c_lbls = [f"{v_lbl} ({s})" for s in suffixes]
                    e_lbls = [f"({v_lbl} ({s}))" for s in suffixes]
            else:
                c_lbls = [f"{v_lbl} {s}" for s in suffixes]
                e_lbls = [f"({v_lbl} {s})" for s in suffixes]
            var_coef_labels[v] = c_lbls
            var_eq_labels[v] = e_lbls
            used_ref = ref_lvl if (coding in ("treatment", "SAS") and ref_lvl in levels) else (levels[-1] if coding == "SAS" else levels[0])
            var_meta[v] = {
                "kind": "factor",
                "levels": list(levels),
                "coding": coding,
                "referenceLevel": used_ref,
                "cmat": cmat.tolist(),
            }
        else:
            arr = col_to_float_array(df[v])
            t_spec = transformations.get(v)
            block, basis, c_lbls, e_lbls = _transform_covariate_fit(arr, weights, t_spec, v_lbl)
            var_blocks[v] = block
            var_coef_labels[v] = c_lbls
            var_eq_labels[v] = e_lbls
            var_meta[v] = {"kind": "covariate", "basis": basis}

    # Assemble columns in term order, matching R's model.matrix column order for interactions
    cols_list: list[np.ndarray] = []
    coef_labels: list[str] = []
    eq_labels: list[str] = []
    term_specs: list[dict[str, Any]] = []
    main_effect_col_indices: dict[str, list[int]] = {}
    col_cursor = 0

    for term in components:
        if len(term) == 1:
            v = term[0]
            blk = var_blocks[v]
            k = blk.shape[1]
            cols_list.append(blk)
            coef_labels.extend(var_coef_labels[v])
            eq_labels.extend(var_eq_labels[v])
            idxs = list(range(col_cursor, col_cursor + k))
            main_effect_col_indices[v] = idxs
            term_specs.append({"vars": [v], "col_indices": idxs})
            col_cursor += k
        else:
            # Interaction: R expand.grid order (first variable varies fastest)
            dims = [var_blocks[v].shape[1] for v in term]
            combos = list(itertools.product(*[range(d) for d in reversed(dims)]))
            combos = [tuple(reversed(c)) for c in combos]
            blk_cols = []
            idxs = []
            for combo in combos:
                prod_col = np.ones(n, dtype=np.float64)
                c_parts = []
                e_parts = []
                for v, cj in zip(term, combo):
                    prod_col = prod_col * var_blocks[v][:, cj]
                    c_parts.append(var_coef_labels[v][cj])
                    e_parts.append(var_eq_labels[v][cj])
                blk_cols.append(prod_col)
                coef_labels.append(" * ".join(c_parts))
                eq_labels.append(" * ".join(e_parts))
                idxs.append(col_cursor)
                col_cursor += 1
            cols_list.append(np.column_stack(blk_cols))
            term_specs.append({"vars": list(term), "col_indices": idxs})

    # Add automatic Eyring structural log(T_K) terms on location equation
    structural_fixed: dict[int, float] = {}
    eyring_extra_terms: list[dict[str, Any]] = []
    if is_location:
        for v in eq_vars:
            t_spec = transformations.get(v)
            if t_spec and t_spec.get("transformation") == "eyring":
                if dist == "gompertz":
                    raise ValueError("Gompertz does not support the Eyring specification.")
                unit = str(t_spec.get("temperatureUnit", "celsius")).lower()
                arr = col_to_float_array(df[v])
                tk = _to_kelvin(arr, unit)
                log_tk = np.log(tk).reshape(-1, 1)
                v_lbl = display_map.get(v, jg.decode_label(v))
                t_expr = v_lbl if unit == "kelvin" else (f"({v_lbl} + 273.15)" if unit == "celsius" else f"(({v_lbl} - 32) * 5/9 + 273.15)")
                cols_list.append(log_tk)
                coef_labels.append(f"Eyring log temperature({v_lbl}, {_temp_unit_label(unit)})")
                eq_labels.append(f"log({t_expr})")
                struct_val = 1.0 if dist in ("exp", "gamma") else -1.0
                structural_fixed[col_cursor] = struct_val
                eyring_extra_terms.append({"var": v, "temperatureUnit": unit, "col_index": col_cursor})
                col_cursor += 1

    # Apply user regression restrictions on main-effect columns
    user_fixed: dict[int, float] = {}
    for v, vals in restrictions.items():
        if v not in main_effect_col_indices:
            v_lbl = display_map.get(v, jg.decode_label(v))
            raise ValueError(
                f"No main-effect regression coefficient for '{v_lbl}' is present in this equation. Add its main effect or leave its parameter restriction empty."
            )
        idxs = main_effect_col_indices[v]
        if len(vals) != 1 and len(vals) != len(idxs):
            v_lbl = display_map.get(v, jg.decode_label(v))
            raise ValueError(
                f"Term '{v_lbl}' has {len(idxs)} regression coefficient(s). Supply 1 or {len(idxs)} value(s); {len(vals)} supplied."
            )
        expanded = vals * len(idxs) if len(vals) == 1 else vals
        for c_i, f_val in zip(idxs, expanded):
            user_fixed[c_i] = float(f_val)

    X = np.column_stack(cols_list) if cols_list else np.zeros((n, 0), dtype=np.float64)
    return {
        "param": param_name,
        "X": X,
        "coef_labels": coef_labels,
        "eq_labels": eq_labels,
        "var_meta": var_meta,
        "term_specs": term_specs,
        "eyring_extra_terms": eyring_extra_terms,
        "user_fixed": user_fixed,
        "structural_fixed": structural_fixed,
        "eq_vars": eq_vars,
    }


def _eval_equation_design(
    new_df: pl.DataFrame,
    eq_compiled: Mapping[str, Any],
    display_map: Mapping[str, str],
) -> np.ndarray:
    """Evaluate compiled equation design matrix on new predictor rows using stored fitting bases."""
    n = new_df.height
    term_specs = eq_compiled["term_specs"]
    eyring_extra = eq_compiled["eyring_extra_terms"]
    if not term_specs and not eyring_extra:
        return np.zeros((n, 0), dtype=np.float64)

    var_meta: Mapping[str, dict[str, Any]] = eq_compiled["var_meta"]
    var_blocks: dict[str, np.ndarray] = {}
    for v, meta in var_meta.items():
        v_lbl = display_map.get(v, jg.decode_label(v))
        if meta["kind"] == "factor":
            levels = meta["levels"]
            cmat = np.asarray(meta["cmat"], dtype=np.float64)
            lvl_to_idx = {lv: i for i, lv in enumerate(levels)}
            raw_vals = col_to_str_list(new_df[v])
            idx_arr = np.empty(n, dtype=np.int64)
            for i, rv in enumerate(raw_vals):
                if rv is None or rv not in lvl_to_idx:
                    raise ValueError(f"Factor '{v_lbl}' value '{rv}' is not among fitted levels {levels}.")
                idx_arr[i] = lvl_to_idx[rv]
            var_blocks[v] = cmat[idx_arr, :]
        else:
            arr = col_to_float_array(new_df[v])
            var_blocks[v] = _transform_covariate_predict(arr, meta["basis"], v_lbl)

    cols: list[np.ndarray] = []
    for ts in term_specs:
        vs = ts["vars"]
        if len(vs) == 1:
            cols.append(var_blocks[vs[0]])
        else:
            dims = [var_blocks[v].shape[1] for v in vs]
            combos = list(itertools.product(*[range(d) for d in reversed(dims)]))
            combos = [tuple(reversed(c)) for c in combos]
            blk_cols = []
            for combo in combos:
                prod_col = np.ones(n, dtype=np.float64)
                for v, cj in zip(vs, combo):
                    prod_col = prod_col * var_blocks[v][:, cj]
                blk_cols.append(prod_col)
            cols.append(np.column_stack(blk_cols))

    for ex in eyring_extra:
        v = ex["var"]
        v_lbl = display_map.get(v, jg.decode_label(v))
        arr = col_to_float_array(new_df[v])
        cols.append(_transform_covariate_predict(arr, {"transformation": "eyring_log", "temperatureUnit": ex["temperatureUnit"]}, v_lbl))

    return np.column_stack(cols) if cols else np.zeros((n, 0), dtype=np.float64)


def _check_design_rank(X: np.ndarray, fixed_baseline: bool, fixed_slopes: set[int], coef_labels: Sequence[str], param_name: str) -> None:
    """Verify full column rank of free design columns (including intercept if baseline is free)."""
    n, p = X.shape
    cols: list[np.ndarray] = []
    names: list[str] = []
    if not fixed_baseline:
        cols.append(np.ones(n, dtype=np.float64))
        names.append(param_name)
    for j in range(p):
        if j not in fixed_slopes:
            cols.append(X[:, j])
            names.append(coef_labels[j])
    if not cols:
        return
    M = np.column_stack(cols)
    norms = np.linalg.norm(M, axis=0)
    zero_cols = [names[i] for i, nm in enumerate(norms) if nm == 0.0]
    if zero_cols:
        raise ValueError(
            f"Equation for '{param_name}' cannot be estimated: predictor term(s) {', '.join(zero_cols)} are identically zero."
        )
    Mn = M / norms[None, :]
    rank = int(np.linalg.matrix_rank(Mn))
    if rank < Mn.shape[1]:
        raise ValueError(
            f"Equation for '{param_name}' is rank-deficient (collinear predictors among: {', '.join(names)})."
        )


# ---------------------------------------------------------------------------
# Standardized MLE Engine & Observed Fisher Information (Exact flexsurv Parity)
# ---------------------------------------------------------------------------


def _moment_initial_params(
    dist: str,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    w: np.ndarray,
) -> list[dict[str, float]]:
    """Generate multi-start natural-scale baseline initializations for any of the 10 flexsurv families."""
    if censoring_type == "interval" and t2 is not None:
        l_fin = np.isfinite(t1)
        r_fin = np.isfinite(t2)
        t_rep = np.where(l_fin & r_fin, 0.5 * (t1 + t2), np.where(l_fin, t1, t2))
    elif censoring_type == "counting" and t2 is not None:
        t_rep = t2
    else:
        t_rep = t1

    pos = np.isfinite(t_rep) & (t_rep > 0.0)
    t_pos = t_rep[pos]
    w_pos = w[pos]
    if len(t_pos) == 0:
        t_pos = np.array([1.0], dtype=np.float64)
        w_pos = np.array([1.0], dtype=np.float64)

    mean_t = max(_weighted_mean(t_pos, w_pos), 1e-8)
    sd_t = max(_weighted_sd(t_pos, w_pos), mean_t * 0.25, 1e-8)
    lt = np.log(t_pos)
    mean_lt = _weighted_mean(lt, w_pos)
    sd_lt = max(_weighted_sd(lt, w_pos), 0.15)
    med_t = max(float(_weighted_quantile(t_pos, w_pos, [0.5])[0]), 1e-8)
    q25_t = max(float(_weighted_quantile(t_pos, w_pos, [0.25])[0]), 1e-9)

    # Event-adjusted rate for right censoring
    if censoring_type == "right" and event is not None:
        n_ev = float(np.sum(w * event))
        tot_t = max(float(np.sum(w * np.maximum(t1, 0.0))), 1e-8)
        rate0 = max(n_ev / tot_t, 1e-8) if n_ev > 0 else 1.0 / mean_t
    else:
        rate0 = 1.0 / mean_t

    if dist == "exp":
        return [{"rate": rate0}]
    if dist == "weibull":
        sh1 = float(np.clip(1.64 / max(sd_lt ** 2, 0.05), 0.25, 12.0))
        sc1 = max(math.exp(np.clip(mean_lt + 0.572, -30.0, 30.0)), 1e-8)
        return [
            {"shape": sh1, "scale": sc1},
            {"shape": 1.0, "scale": 1.0 / rate0},
            {"shape": 2.0, "scale": med_t},
        ]
    if dist == "lnorm":
        return [
            {"meanlog": mean_lt, "sdlog": sd_lt},
            {"meanlog": math.log(med_t), "sdlog": max(sd_lt * 0.7, 0.2)},
        ]
    if dist == "llogis":
        ratio = max(q25_t / med_t, 1e-6)
        sh1 = 1.0 / abs(math.log(ratio) / math.log(3.0)) if abs(math.log(ratio)) > 1e-4 else 1.5
        sh1 = float(np.clip(sh1, 0.25, 15.0))
        return [
            {"shape": sh1, "scale": med_t},
            {"shape": 1.5, "scale": mean_t},
        ]
    if dist == "gamma":
        sh1 = float(np.clip((mean_t / sd_t) ** 2, 0.15, 30.0))
        rt1 = float(np.clip(mean_t / (sd_t ** 2), 1e-10, 1e10))
        return [
            {"shape": sh1, "rate": rt1},
            {"shape": 1.0, "rate": rate0},
            {"shape": 2.0, "rate": 2.0 * rate0},
        ]
    if dist == "gompertz":
        # Note: t is scaled to [0, 1] for Gompertz before optimization!
        return [
            {"shape": 0.01, "rate": rate0},
            {"shape": 0.5, "rate": rate0},
            {"shape": -0.2, "rate": rate0},
            {"shape": 1.5, "rate": 0.5 * rate0},
        ]
    if dist == "gengamma":
        return [
            {"mu": mean_lt, "sigma": sd_lt, "Q": 0.0},
            {"mu": mean_lt, "sigma": sd_lt, "Q": 1.0},
            {"mu": mean_lt, "sigma": sd_lt, "Q": -0.5},
            {"mu": mean_lt + 0.3, "sigma": max(sd_lt * 1.2, 0.3), "Q": -1.0},
            {"mu": mean_lt - 0.2, "sigma": max(sd_lt * 0.8, 0.2), "Q": 0.5},
        ]
    if dist == "gengamma.orig":
        sh_w = float(np.clip(1.64 / max(sd_lt ** 2, 0.05), 0.3, 8.0))
        sc_w = max(math.exp(np.clip(mean_lt + 0.572, -25.0, 25.0)), 1e-8)
        sh_g = float(np.clip((mean_t / sd_t) ** 2, 0.25, 10.0))
        return [
            {"shape": 1.0, "scale": 1.0 / rate0, "k": 1.0},
            {"shape": sh_w, "scale": sc_w, "k": 1.0},
            {"shape": 1.0, "scale": mean_t / sh_g, "k": sh_g},
            {"shape": 0.5, "scale": med_t, "k": 2.0},
        ]
    if dist == "genf":
        return [
            {"mu": mean_lt, "sigma": sd_lt, "Q": 0.0, "P": 1.0},
            {"mu": mean_lt, "sigma": sd_lt, "Q": 0.5, "P": 0.5},
            {"mu": mean_lt, "sigma": sd_lt, "Q": -0.5, "P": 0.5},
            {"mu": mean_lt, "sigma": sd_lt, "Q": 1.0, "P": 0.1},
        ]
    if dist == "genf.orig":
        return [
            {"mu": mean_lt, "sigma": sd_lt, "s1": 1.0, "s2": 1.0},
            {"mu": mean_lt, "sigma": sd_lt, "s1": 2.0, "s2": 1.0},
            {"mu": mean_lt, "sigma": sd_lt, "s1": 0.5, "s2": 2.0},
            {"mu": mean_lt, "sigma": max(sd_lt * 0.6, 0.2), "s1": 3.0, "s2": 3.0},
        ]
    raise ValueError(f"Unknown distribution: {dist}")


def _numerical_hessian(fn, x: np.ndarray, step_scale: float = 1e-4) -> np.ndarray:
    """High-accuracy symmetric central finite-difference Hessian."""
    p = len(x)
    H = np.zeros((p, p), dtype=np.float64)
    h = np.maximum(step_scale * np.maximum(np.abs(x), 1.0), 1e-5)
    f0 = float(fn(x))
    for i in range(p):
        ei = np.zeros(p, dtype=np.float64)
        ei[i] = h[i]
        fp = float(fn(x + ei))
        fm = float(fn(x - ei))
        H[i, i] = (fp - 2.0 * f0 + fm) / (h[i] * h[i])
        for j in range(i + 1, p):
            ej = np.zeros(p, dtype=np.float64)
            ej[j] = h[j]
            fpp = float(fn(x + ei + ej))
            fpm = float(fn(x + ei - ej))
            fmp = float(fn(x - ei + ej))
            fmm = float(fn(x - ei - ej))
            val = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val
    return 0.5 * (H + H.T)


def _invert_observed_info(H: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """Invert symmetric positive-definite observed information matrix H cleanly."""
    p = H.shape[0]
    if p == 0:
        return np.zeros((0, 0), dtype=np.float64), None
    if not np.all(np.isfinite(H)):
        return None, "Observed information matrix contains non-finite entries."
    H = 0.5 * (H + H.T)
    diag = np.diag(H)
    if np.any(diag <= 0.0):
        return None, "Observed information matrix is not positive definite."
    # Normalize diagonal before inversion for numerical precision
    d_sqrt = np.sqrt(diag)
    R = H / np.outer(d_sqrt, d_sqrt)
    try:
        eigs = np.linalg.eigvalsh(R)
    except np.linalg.LinAlgError:
        return None, "Eigenvalue decomposition of information matrix failed."
    if not np.all(np.isfinite(eigs)) or float(np.min(eigs)) <= 1e-12:
        return None, "Observed information matrix is singular or not positive definite."
    try:
        R_inv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        return None, "Information matrix inversion failed."
    V = R_inv / np.outer(d_sqrt, d_sqrt)
    V = 0.5 * (V + V.T)
    if not np.all(np.isfinite(V)) or np.any(np.diag(V) <= 0.0):
        return None, "Computed covariance matrix has non-positive variances."
    return V, None


def _fit_single_parametric(
    dist: str,
    censoring_type: str,
    t1: np.ndarray,
    t2: np.ndarray | None,
    event: np.ndarray | None,
    weights: np.ndarray,
    equations: dict[str, dict[str, Any]],
    fixed_baselines: Mapping[str, float],
) -> dict[str, Any]:
    """Exact standardized MLE fit for one (distribution, model, subgroup)."""
    spec = DIST_SPECS[dist]
    pars = spec.pars
    transforms = spec.transforms
    n_base = len(pars)
    n_obs = len(t1)
    total_n = float(np.sum(weights))

    # Build full parameter layout matching flexsurv order:
    # [baseline pars..., location slopes..., ancillary slopes in pars order...]
    eq_order = [spec.location] + [p for p in pars if p != spec.location]
    param_names: list[str] = list(pars)
    is_reg: list[bool] = [False] * n_base
    param_of_coef: list[str] = list(pars)
    slope_indices_by_param: dict[str, list[int]] = {p: [] for p in pars}
    X_by_param: dict[str, np.ndarray] = {}
    fixed_map: dict[int, float] = {}       # index -> link-scale value
    structural_indices: set[int] = set()
    user_fixed_indices: set[int] = set()

    for idx_b, (pname, ptrans) in enumerate(zip(pars, transforms)):
        if pname in fixed_baselines:
            fixed_map[idx_b] = float(param_to_unconstrained(fixed_baselines[pname], ptrans))
            user_fixed_indices.add(idx_b)

    cursor = n_base
    for pname in eq_order:
        eq = equations.get(pname)
        if eq is None or eq["X"].shape[1] == 0:
            X_by_param[pname] = np.zeros((n_obs, 0), dtype=np.float64)
            continue
        X_p = eq["X"]
        X_by_param[pname] = X_p
        _check_design_rank(
            X_p,
            pname in fixed_baselines,
            set(eq["user_fixed"].keys()) | set(eq["structural_fixed"].keys()),
            eq["coef_labels"],
            pname,
        )
        idxs = list(range(cursor, cursor + X_p.shape[1]))
        slope_indices_by_param[pname] = idxs
        for local_j, global_i in enumerate(idxs):
            param_names.append(eq["coef_labels"][local_j])
            is_reg.append(True)
            param_of_coef.append(pname)
            if local_j in eq["user_fixed"]:
                fixed_map[global_i] = float(eq["user_fixed"][local_j])
                user_fixed_indices.add(global_i)
            if local_j in eq["structural_fixed"]:
                fixed_map[global_i] = float(eq["structural_fixed"][local_j])
                structural_indices.add(global_i)
        cursor += X_p.shape[1]

    n_total = len(param_names)
    free_idx = [i for i in range(n_total) if i not in fixed_map]
    fixed_idx = sorted(fixed_map.keys())
    n_free = len(free_idx)

    # ------------------------------------------------------------------
    # Exact Design Standardization + Gompertz Time Scaling
    # (Matches parametricsurvival-standardization.R!)
    # ------------------------------------------------------------------
    w_norm = weights / float(np.sum(weights))
    J = np.eye(n_total, dtype=np.float64)
    G = np.eye(n_total, dtype=np.float64)
    offset = np.zeros(n_total, dtype=np.float64)
    X_std_by_param: dict[str, np.ndarray] = {}

    for pname in pars:
        X_p = X_by_param[pname]
        if X_p.shape[1] == 0:
            X_std_by_param[pname] = X_p
            continue
        base_i = pars.index(pname)
        center_ok = base_i not in fixed_map
        X_s = np.empty_like(X_p)
        for local_j, global_i in enumerate(slope_indices_by_param[pname]):
            col = X_p[:, local_j]
            mu_j = float(np.sum(w_norm * col)) if center_ok else 0.0
            shifted = col - mu_j
            rms = math.sqrt(float(np.sum(w_norm * (shifted ** 2))))
            sc_j = rms if (math.isfinite(rms) and rms > 1e-12) else 1.0
            X_s[:, local_j] = shifted / sc_j
            J[global_i, global_i] = 1.0 / sc_j
            J[base_i, global_i] = -mu_j / sc_j
            G[global_i, global_i] = sc_j
            G[base_i, global_i] = mu_j
        X_std_by_param[pname] = X_s

    time_scale = 1.0
    t1_opt = t1
    t2_opt = t2
    if dist == "gompertz":
        all_t = t1[np.isfinite(t1)]
        if t2 is not None:
            all_t = np.concatenate([all_t, t2[np.isfinite(t2)]])
        ts = float(np.max(np.abs(all_t))) if len(all_t) > 0 else 1.0
        time_scale = ts if (math.isfinite(ts) and ts > 0.0) else 1.0
        t1_opt = t1 / time_scale
        t2_opt = None if t2 is None else t2 / time_scale
        # t* = t / c => shape* = c * shape, log(rate*) = log(rate) + log(c)
        sh_indices = [pars.index("shape")] + slope_indices_by_param["shape"]
        J[:, sh_indices] /= time_scale
        G[sh_indices, :] *= time_scale
        offset[pars.index("rate")] = -math.log(time_scale)

    # Map fixed original values to standardized coordinates
    # Note: gamma = G @ (eta - offset)
    fixed_std_vals: dict[int, float] = {}
    for fi in fixed_idx:
        # For fixed slopes: gamma[fi] = G[fi, fi] * (eta[fi] - offset[fi])
        # For fixed baseline (since center_ok is False when baseline fixed, G[base, slope] == 0):
        fixed_std_vals[fi] = float(G[fi, fi] * (fixed_map[fi] - offset[fi]))

    def _assemble_gamma(free_vec: np.ndarray) -> np.ndarray:
        g = np.empty(n_total, dtype=np.float64)
        for pos, gi in enumerate(free_idx):
            g[gi] = free_vec[pos]
        for fi, fv in fixed_std_vals.items():
            g[fi] = fv
        return g

    def _eval_params_from_gamma(g: np.ndarray) -> dict[str, np.ndarray]:
        out_p: dict[str, np.ndarray] = {}
        for idx_b, (pname, ptrans) in enumerate(zip(pars, transforms)):
            lin = np.full(n_obs, g[idx_b], dtype=np.float64)
            s_idx = slope_indices_by_param[pname]
            if s_idx:
                lin = lin + X_std_by_param[pname] @ g[s_idx]
            if ptrans == "log":
                lin = np.clip(lin, -40.0, 40.0)
                out_p[pname] = np.exp(lin)
            else:
                out_p[pname] = np.clip(lin, -1e6, 1e6)
        return out_p

    def _neg_loglik_std(free_vec: np.ndarray) -> float:
        if not np.all(np.isfinite(free_vec)):
            return 1e300
        g = _assemble_gamma(free_vec)
        p_dict = _eval_params_from_gamma(g)
        try:
            ll_i = censored_loglik_per_obs(
                dist, p_dict, censoring_type, t1=t1_opt, t2=t2_opt, event=event
            )
        except Exception:
            return 1e300
        if not np.all(np.isfinite(ll_i)):
            return 1e300
        nll = -float(np.sum(weights * ll_i))
        return nll if (math.isfinite(nll) and nll < 1e299) else 1e300

    # Exact log-likelihood in original time units: for Gompertz, density scales by 1/time_scale on exact events
    if dist == "gompertz":
        if censoring_type in ("right", "left", "counting") and event is not None:
            n_exact_events = float(np.sum(weights * event))
        elif censoring_type == "interval" and t2 is not None:
            exact_m = np.isfinite(t1) & np.isfinite(t2) & (t1 == t2)
            n_exact_events = float(np.sum(weights[exact_m]))
        else:
            n_exact_events = 0.0
        ll_time_correction = -n_exact_events * math.log(time_scale)
    else:
        ll_time_correction = 0.0

    # Zero free parameters (all fixed)
    if n_free == 0:
        g_opt = _assemble_gamma(np.zeros(0, dtype=np.float64))
        eta_opt = J @ g_opt + offset
        for fi in fixed_idx:
            eta_opt[fi] = fixed_map[fi]
        p_orig = {}
        for idx_b, (pname, ptrans) in enumerate(zip(pars, transforms)):
            lin = np.full(n_obs, eta_opt[idx_b], dtype=np.float64)
            s_idx = slope_indices_by_param[pname]
            if s_idx:
                lin = lin + X_by_param[pname] @ eta_opt[s_idx]
            p_orig[pname] = _inv_link(lin, ptrans)
        ll_i = censored_loglik_per_obs(dist, p_orig, censoring_type, t1=t1, t2=t2, event=event)
        ll_val = float(np.sum(weights * ll_i))
        if not math.isfinite(ll_val):
            raise ValueError(f"Log-likelihood is non-finite at fixed parameter values for {spec.display_name}.")
        return {
            "dist": dist,
            "param_names": param_names,
            "is_reg": is_reg,
            "param_of_coef": param_of_coef,
            "slope_indices_by_param": slope_indices_by_param,
            "eta": eta_opt.tolist(),
            "cov": [],
            "free_idx": [],
            "fixed_idx": fixed_idx,
            "user_fixed_idx": sorted(user_fixed_indices),
            "structural_idx": sorted(structural_indices),
            "loglik": ll_val,
            "logliki": ll_i.tolist(),
            "npars": 0,
            "N": total_n,
            "aic": -2.0 * ll_val,
            "bic": -2.0 * ll_val,
            "converged": True,
            "warnings": [],
            "inference_unavailable": None,
        }

    # Build multi-start candidates in standardized space
    starts_nat = _moment_initial_params(dist, censoring_type, t1_opt, t2_opt, event, weights)

    # Optional OLS slope warm-start on standardized location predictors
    ols_slopes: dict[str, np.ndarray] = {}
    loc_p = spec.location
    if slope_indices_by_param[loc_p]:
        X_loc = X_std_by_param[loc_p]
        if censoring_type == "interval" and t2_opt is not None:
            t_proxy = np.where(np.isfinite(t1_opt) & np.isfinite(t2_opt), 0.5 * (t1_opt + t2_opt), np.where(np.isfinite(t1_opt), t1_opt, t2_opt))
        elif censoring_type == "counting" and t2_opt is not None:
            t_proxy = t2_opt
        else:
            t_proxy = t1_opt
        y_lt = np.log(np.maximum(t_proxy, 1e-8))
        if dist in ("exp", "gamma", "gompertz"):
            y_lt = -y_lt  # rate = 1 / scale
        # Adjust target for structural fixed slopes (e.g. Eyring log(T_K))
        for local_j, global_i in enumerate(slope_indices_by_param[loc_p]):
            if global_i in fixed_std_vals:
                y_lt = y_lt - X_loc[:, local_j] * fixed_std_vals[global_i]
        free_loc_cols = [lj for lj, gi in enumerate(slope_indices_by_param[loc_p]) if gi not in fixed_std_vals]
        if free_loc_cols:
            sw = np.sqrt(w_norm)
            A = np.column_stack([np.ones(n_obs), X_loc[:, free_loc_cols]]) * sw[:, None]
            b = y_lt * sw
            try:
                coef_ols, *_ = np.linalg.lstsq(A, b, rcond=None)
                if np.all(np.isfinite(coef_ols)):
                    s_vec = np.zeros(X_loc.shape[1], dtype=np.float64)
                    for pos, lj in enumerate(free_loc_cols):
                        s_vec[lj] = float(np.clip(coef_ols[pos + 1], -10.0, 10.0))
                    ols_slopes[loc_p] = s_vec
            except Exception:
                pass

    # If regression covariates exist, also run a quick baseline-only fit to get a great baseline seed
    start_vectors: list[np.ndarray] = []
    for nat in starts_nat:
        g0 = np.zeros(n_total, dtype=np.float64)
        for idx_b, (pname, ptrans) in enumerate(zip(pars, transforms)):
            g0[idx_b] = float(param_to_unconstrained(nat[pname], ptrans))
        for fi, fv in fixed_std_vals.items():
            g0[fi] = fv
        start_vectors.append(g0[free_idx].copy())
        if loc_p in ols_slopes:
            g1 = g0.copy()
            for local_j, global_i in enumerate(slope_indices_by_param[loc_p]):
                if global_i not in fixed_std_vals:
                    g1[global_i] = ols_slopes[loc_p][local_j]
            start_vectors.append(g1[free_idx].copy())

    # Reasonable box bounds in standardized coordinates to prevent divergence during search
    bounds: list[tuple[float, float]] = []
    for gi in free_idx:
        if gi < n_base:
            pname = pars[gi]
            ptrans = transforms[gi]
            if ptrans == "log":
                if dist == "genf" and pname == "P":
                    bounds.append((-12.0, 15.0))
                else:
                    bounds.append((-35.0, 35.0))
            else:
                if dist == "gompertz" and pname == "shape":
                    bounds.append((-40.0, 40.0))
                elif pname == "Q":
                    bounds.append((-20.0, 20.0))
                else:
                    bounds.append((-200.0, 200.0))
        else:
            bounds.append((-100.0, 100.0))

    best_x: np.ndarray | None = None
    best_nll = float("inf")
    best_conv = False

    for x0 in start_vectors:
        x0_clipped = np.array([np.clip(v, lo + 1e-4, hi - 1e-4) for v, (lo, hi) in zip(x0, bounds)], dtype=np.float64)
        f_init = _neg_loglik_std(x0_clipped)
        if not math.isfinite(f_init) or f_init >= 1e299:
            continue
        # Primary L-BFGS-B search
        try:
            res = optimize.minimize(
                _neg_loglik_std,
                x0_clipped,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-8},
            )
            if math.isfinite(res.fun) and res.fun < best_nll:
                best_nll = float(res.fun)
                best_x = res.x.copy()
                best_conv = bool(res.success)
        except Exception:
            pass
        # Also try unconstrained BFGS from candidate (matches flexsurv's default BFGS!)
        try:
            res_b = optimize.minimize(
                _neg_loglik_std,
                x0_clipped,
                method="BFGS",
                options={"maxiter": 600, "gtol": 1e-8},
            )
            if math.isfinite(res_b.fun) and res_b.fun < best_nll:
                best_nll = float(res_b.fun)
                best_x = res_b.x.copy()
                best_conv = bool(res_b.success)
        except Exception:
            pass

    if best_x is None or not math.isfinite(best_nll) or best_nll >= 1e299:
        raise ValueError(f"Optimization failed to find finite likelihood for {spec.display_name}.")

    # Final polish with Nelder-Mead + BFGS if needed (crucial for 3- and 4-param gengamma/genf!)
    if (not best_conv) or dist in ("gengamma", "gengamma.orig", "genf", "genf.orig", "gompertz"):
        try:
            res_nm = optimize.minimize(
                _neg_loglik_std,
                best_x,
                method="Nelder-Mead",
                options={"maxiter": 1500, "xatol": 1e-9, "fatol": 1e-11},
            )
            if math.isfinite(res_nm.fun) and res_nm.fun <= best_nll:
                best_nll = float(res_nm.fun)
                best_x = res_nm.x.copy()
        except Exception:
            pass
        try:
            res_p = optimize.minimize(
                _neg_loglik_std,
                best_x,
                method="BFGS",
                options={"maxiter": 800, "gtol": 1e-9},
            )
            if math.isfinite(res_p.fun) and res_p.fun <= best_nll + 1e-10:
                best_nll = float(res_p.fun)
                best_x = res_p.x.copy()
                best_conv = bool(res_p.success)
        except Exception:
            pass

    # Compute Observed Fisher Information Hessian in standardized coordinates
    cov_orig: np.ndarray | None = None
    inf_issue: str | None = None
    for step_sc in (1e-4, 5e-4, 1e-3, 5e-5):
        H_std = _numerical_hessian(_neg_loglik_std, best_x, step_scale=step_sc)
        V_std, issue = _invert_observed_info(H_std)
        if V_std is not None:
            J_ff = J[np.ix_(free_idx, free_idx)]
            V_mapped = J_ff @ V_std @ J_ff.T
            V_mapped = 0.5 * (V_mapped + V_mapped.T)
            if np.all(np.isfinite(V_mapped)) and np.all(np.diag(V_mapped) > 0.0):
                cov_orig = V_mapped
                inf_issue = None
                break
        inf_issue = issue

    # Map optimal parameters back to original link coordinates
    g_opt = _assemble_gamma(best_x)
    eta_opt = J @ g_opt + offset
    for fi in fixed_idx:
        eta_opt[fi] = fixed_map[fi]

    # Per-observation log-likelihood in original units
    p_orig: dict[str, np.ndarray] = {}
    for idx_b, (pname, ptrans) in enumerate(zip(pars, transforms)):
        lin = np.full(n_obs, eta_opt[idx_b], dtype=np.float64)
        s_idx = slope_indices_by_param[pname]
        if s_idx:
            lin = lin + X_by_param[pname] @ eta_opt[s_idx]
        p_orig[pname] = unconstrained_to_param(lin, ptrans)
    ll_i_orig = censored_loglik_per_obs(dist, p_orig, censoring_type, t1=t1, t2=t2, event=event)
    # Use standardized best_nll + exact time_scale correction if original overflows slightly
    ll_val = -best_nll + ll_time_correction
    if np.all(np.isfinite(ll_i_orig)):
        ll_check = float(np.sum(weights * ll_i_orig))
        if abs(ll_check - ll_val) < 1e-4 * (1.0 + abs(ll_val)):
            ll_val = ll_check

    aic = -2.0 * ll_val + 2.0 * n_free
    bic = -2.0 * ll_val + math.log(max(total_n, 1.0)) * n_free

    warnings_list: list[str] = []
    if not best_conv:
        warnings_list.append("Optimizer reached iteration or tolerance limit; verify convergence.")
    if inf_issue is not None:
        warnings_list.append(f"Inference unavailable: {inf_issue}")

    return {
        "dist": dist,
        "param_names": param_names,
        "is_reg": is_reg,
        "param_of_coef": param_of_coef,
        "slope_indices_by_param": slope_indices_by_param,
        "eta": eta_opt.tolist(),
        "cov": cov_orig.tolist() if cov_orig is not None else [],
        "free_idx": free_idx,
        "fixed_idx": fixed_idx,
        "user_fixed_idx": sorted(user_fixed_indices),
        "structural_idx": sorted(structural_indices),
        "loglik": ll_val,
        "logliki": ll_i_orig.tolist(),
        "npars": n_free,
        "N": total_n,
        "aic": aic,
        "bic": bic,
        "converged": best_conv,
        "warnings": warnings_list,
        "inference_unavailable": inf_issue,
    }


# ---------------------------------------------------------------------------
# Cached @jasp.step Wrapper (Loop OUTSIDE the Step for Per-Model CAS!)
# ---------------------------------------------------------------------------


def _serialize_model_spec_for_cache(model_spec: Mapping[str, Any], dist: str) -> dict[str, Any]:
    """Strip UI-only title and irrelevant ancillary slots so CAS hits across UI edits."""
    n_slots = len(ANCILLARY_SLOTS[dist])
    anc_clean = {}
    for s in range(1, n_slots + 1):
        if s in model_spec.get("ancillary", {}):
            aeq = model_spec["ancillary"][s]
            anc_clean[str(s)] = {
                "components": aeq.get("components", []),
                "transformations": aeq.get("transformations", {}),
                "factorContrasts": aeq.get("factorContrasts", {}),
                "restrictions": aeq.get("restrictions", {}),
            }
    return {
        "components": model_spec.get("components", []),
        "transformations": model_spec.get("transformations", {}),
        "factorContrasts": model_spec.get("factorContrasts", {}),
        "restrictions": model_spec.get("restrictions", {}),
        "ancillary": anc_clean,
    }


@jasp.step(cache="auto", max_rows=500_000)
def _fit_parametric_model_step(
    view: jasp.DatasetView,
    dist: str,
    censoring_type: str,
    time_col: str,
    event_col: str,
    event_indicator: str,
    start_col: str,
    end_col: str,
    weights_col: str,
    subgroup_cols: tuple[str, ...],
    subgroup_target: tuple[str, ...] | None,
    factors_tuple: tuple[str, ...],
    display_items: tuple[tuple[str, str], ...],
    model_cache_spec: dict[str, Any],
    fixed_baselines: tuple[tuple[str, float], ...],
) -> dict[str, Any]:
    """Cached per-(subgroup, distribution, model) MLE fitting step."""
    df_raw = view.to_polars(include_row_id=True)
    display_map = dict(display_items)
    factors_set = set(factors_tuple)

    # Filter to subgroup if applicable
    if subgroup_cols and subgroup_target is not None:
        mask = pl.lit(True)
        for scol, sval in zip(subgroup_cols, subgroup_target):
            mask = mask & (pl.col(scol).cast(pl.Utf8) == sval)
        df_sub = df_raw.filter(mask)
    else:
        df_sub = df_raw

    # Determine required columns for complete-case filtering
    req_preds: list[str] = []
    for term in model_cache_spec.get("components", []):
        for v in term:
            if v not in req_preds:
                req_preds.append(v)
    for aeq in model_cache_spec.get("ancillary", {}).values():
        for term in aeq.get("components", []):
            for v in term:
                if v not in req_preds:
                    req_preds.append(v)

    non_time_cols = list(dict.fromkeys(
        ([event_col] if censoring_type != "interval" and event_col else [])
        + ([weights_col] if weights_col else [])
        + list(subgroup_cols)
        + req_preds
    ))

    # Build validity mask
    n_sub = df_sub.height
    valid = np.ones(n_sub, dtype=bool)
    for c in non_time_cols:
        if c not in df_sub.columns:
            continue
        ser = df_sub[c]
        null_mask = ser.is_null().to_numpy()
        valid &= ~null_mask
        if c not in factors_set and c != event_col and c not in subgroup_cols:
            arr = col_to_float_array(ser)
            valid &= np.isfinite(arr)

    time_cols_step = [start_col, end_col] if censoring_type in ("interval", "counting") else [time_col]
    time_unit = resolve_time_unit_for_columns(view, df_sub, *time_cols_step)

    if censoring_type == "interval":
        t1_all = col_to_float_array(df_sub[start_col], duration_unit=time_unit)
        t2_all = col_to_float_array(df_sub[end_col], duration_unit=time_unit)
        if np.any(t1_all == np.inf) or np.any(t2_all == -np.inf):
            raise ValueError("An open interval may use -Inf for start or +Inf for end, not the reverse.")
        t1_all = np.where(np.isinf(t1_all), np.nan, t1_all)
        t2_all = np.where(np.isinf(t2_all), np.nan, t2_all)
        valid &= np.isfinite(t1_all) | np.isfinite(t2_all)
    elif censoring_type == "counting":
        t1_all = col_to_float_array(df_sub[start_col], duration_unit=time_unit)
        t2_all = col_to_float_array(df_sub[end_col], duration_unit=time_unit)
        valid &= np.isfinite(t1_all) & np.isfinite(t2_all)
    else:
        t1_all = col_to_float_array(df_sub[time_col], duration_unit=time_unit)
        t2_all = None
        valid &= np.isfinite(t1_all)

    kept_idx_sub = np.flatnonzero(valid)
    n_omitted = int(n_sub - len(kept_idx_sub))
    if len(kept_idx_sub) == 0:
        raise ValueError("No observations remain after excluding missing values.")

    df_fit = df_sub[kept_idx_sub.tolist()]
    kept_row_ids = df_fit["__row_id"].to_list()

    # Extract survival response arrays
    if censoring_type == "interval":
        t1 = t1_all[kept_idx_sub]
        t2 = t2_all[kept_idx_sub]  # type: ignore[index]
        if np.any(t1[np.isfinite(t1)] < 0.0) or np.any(t2[np.isfinite(t2)] < 0.0):
            raise ValueError("Survival times must be non-negative.")
        both = np.isfinite(t1) & np.isfinite(t2)
        if np.any(t1[both] > t2[both]):
            raise ValueError("Interval end must be greater than or equal to interval start.")
        ev = None
    elif censoring_type == "counting":
        t1 = t1_all[kept_idx_sub]
        t2 = t2_all[kept_idx_sub]  # type: ignore[index]
        if np.any(t1 < 0.0) or np.any(t2 <= 0.0):
            raise ValueError("Start times must be >= 0 and end times must be > 0.")
        if np.any(t1 >= t2):
            raise ValueError("End time must be strictly larger than start time for counting-process data.")
        ev = recode_event_indicator(df_fit[event_col], event_indicator)
    else:
        t1 = t1_all[kept_idx_sub]
        t2 = None
        if np.any(t1 < 0.0):
            raise ValueError("Survival times must be non-negative.")
        ev = recode_event_indicator(df_fit[event_col], event_indicator)

    # Weights validation
    if weights_col:
        w = col_to_float_array(df_fit[weights_col])
        if np.any(~np.isfinite(w)) or not is_whole_number(w):
            raise ValueError("The weights variable must contain positive integer frequencies.")
        if np.any(w < 1.0):
            raise ValueError("The weights variable must be positive.")
    else:
        w = np.ones(df_fit.height, dtype=np.float64)

    # Compile location and ancillary equations
    spec = DIST_SPECS[dist]
    equations: dict[str, dict[str, Any]] = {}
    equations[spec.location] = _compile_equation_design(
        df_fit, w, factors_set, display_map, model_cache_spec,
        dist=dist, param_name=spec.location, is_location=True,
    )
    anc_slots = ANCILLARY_SLOTS[dist]
    for slot_i, anc_par in enumerate(anc_slots, start=1):
        aeq = model_cache_spec.get("ancillary", {}).get(str(slot_i))
        if aeq and aeq.get("components"):
            equations[anc_par] = _compile_equation_design(
                df_fit, w, factors_set, display_map, aeq,
                dist=dist, param_name=anc_par, is_location=False,
            )

    fit = _fit_single_parametric(
        dist=dist,
        censoring_type=censoring_type,
        t1=t1,
        t2=t2,
        event=ev,
        weights=w,
        equations=equations,
        fixed_baselines=dict(fixed_baselines),
    )

    # Serialize equation metadata (without large dense X to keep CAS payload lean)
    eq_meta_out: dict[str, Any] = {}
    for pname, eq in equations.items():
        eq_meta_out[pname] = {
            "param": eq["param"],
            "coef_labels": eq["coef_labels"],
            "eq_labels": eq["eq_labels"],
            "var_meta": eq["var_meta"],
            "term_specs": eq["term_specs"],
            "eyring_extra_terms": eq["eyring_extra_terms"],
            "user_fixed": {str(k): v for k, v in eq["user_fixed"].items()},
            "structural_fixed": {str(k): v for k, v in eq["structural_fixed"].items()},
            "eq_vars": eq["eq_vars"],
        }

    fit["equations_meta"] = eq_meta_out
    fit["kept_row_ids"] = kept_row_ids
    fit["n_omitted"] = n_omitted
    fit["n_rows_fit"] = int(df_fit.height)
    fit["time_unit"] = time_unit
    return fit


# ---------------------------------------------------------------------------
# Vectorized Distribution Evaluation & Shared-Draw Simulation Engine
# ---------------------------------------------------------------------------


def _inv_link(val: float | np.ndarray, transform: str) -> Any:
    """Full float64-range inverse link (avoids clipping extreme ALT scales like 1e-35)."""
    if transform == "log":
        return np.exp(np.clip(val, -700.0, 700.0))
    return val


def _eval_mean_vec(dist: str, params: Mapping[str, np.ndarray]) -> np.ndarray:
    """Vectorized exact E[T] for all 10 flexsurv distributions (handles gengamma Q < 0 when 1 + sigma*Q > 0)."""
    first = next(iter(params.values()))
    arr0 = np.asarray(first, dtype=np.float64)
    shape_out = arr0.shape
    flat = {k: np.broadcast_to(np.asarray(v, dtype=np.float64), shape_out).ravel() for k, v in params.items()}
    m = len(flat[next(iter(flat))])
    out = np.full(m, np.inf, dtype=np.float64)

    if dist == "exp":
        out = 1.0 / np.maximum(flat["rate"], 1e-300)
    elif dist == "weibull":
        out = flat["scale"] * special.gamma(1.0 + 1.0 / np.maximum(flat["shape"], 1e-300))
    elif dist == "lnorm":
        out = np.exp(np.clip(flat["meanlog"] + 0.5 * (flat["sdlog"] ** 2), -500.0, 500.0))
    elif dist == "llogis":
        sh = flat["shape"]
        sc = flat["scale"]
        ok = sh > 1.0
        b = np.where(ok, math.pi / np.where(ok, sh, 2.0), 1.0)
        out = np.where(ok, sc * b / np.sin(b), np.inf)
    elif dist == "gamma":
        out = flat["shape"] / np.maximum(flat["rate"], 1e-300)
    elif dist == "gompertz":
        a = flat["shape"]
        b = np.maximum(flat["rate"], 1e-300)
        out = np.full(m, np.inf, dtype=np.float64)
        near0 = np.abs(a) < 1e-8
        out[near0] = 1.0 / b[near0]
        pos_a = (~near0) & (a > 0.0)
        if np.any(pos_a):
            z = b[pos_a] / a[pos_a]
            # (1/a) * exp(z) * E_1(z); for large z (> 500), asymptotic series exp(z)*E1(z) ~= 1/z - 1/z^2 + 2/z^3 - 6/z^4
            big = z > 500.0
            res_pos = np.empty_like(z)
            if np.any(~big):
                zb = z[~big]
                res_pos[~big] = np.exp(zb) * special.exp1(zb) / a[pos_a][~big]
            if np.any(big):
                zb = z[big]
                asym = (1.0 / zb) * (1.0 - 1.0 / zb + 2.0 / (zb ** 2) - 6.0 / (zb ** 3))
                res_pos[big] = asym / a[pos_a][big]
            out[pos_a] = res_pos
    elif dist == "gengamma":
        mu, sigma, Q = flat["mu"], flat["sigma"], flat["Q"]
        near0 = np.abs(Q) < 1e-6
        if np.any(near0):
            out[near0] = np.exp(np.clip(mu[near0] + 0.5 * (sigma[near0] ** 2), -500.0, 500.0))
        nz = ~near0
        if np.any(nz):
            qn, sn, mun = Q[nz], sigma[nz], mu[nz]
            finite_mask = (1.0 + sn * qn) > 0.0
            res_nz = np.full(len(qn), np.inf, dtype=np.float64)
            if np.any(finite_mask):
                qf, sf, muf = qn[finite_mask], sn[finite_mask], mun[finite_mask]
                k = 1.0 / (qf ** 2)
                log_m = muf + special.gammaln(k + sf / qf) - special.gammaln(k) - (sf / qf) * np.log(k)
                res_nz[finite_mask] = np.exp(np.clip(log_m, -500.0, 500.0))
            out[nz] = res_nz
    elif dist == "gengamma.orig":
        b, a, k = flat["shape"], flat["scale"], flat["k"]
        out = a * np.exp(np.clip(special.gammaln(k + 1.0 / np.maximum(b, 1e-300)) - special.gammaln(k), -500.0, 500.0))
    elif dist == "genf":
        mu, sigma, Q, P = flat["mu"], flat["sigma"], flat["Q"], flat["P"]
        near_gg = P < 1e-7
        if np.any(near_gg):
            out[near_gg] = _eval_mean_vec("gengamma", {"mu": mu[near_gg], "sigma": sigma[near_gg], "Q": Q[near_gg]})
        nz = ~near_gg
        if np.any(nz):
            qn, pn, sn, mun = Q[nz], P[nz], sigma[nz], mu[nz]
            delta = np.sqrt(qn ** 2 + 2.0 * pn)
            s1 = 2.0 / (qn ** 2 + 2.0 * pn + qn * delta)
            s2 = 2.0 / (qn ** 2 + 2.0 * pn - qn * delta)
            sig_o = sn / delta
            ok = s2 > sig_o
            res_nz = np.full(len(qn), np.inf, dtype=np.float64)
            if np.any(ok):
                log_m = mun[ok] + sig_o[ok] * np.log(s2[ok] / s1[ok]) + special.betaln(s1[ok] + sig_o[ok], s2[ok] - sig_o[ok]) - special.betaln(s1[ok], s2[ok])
                res_nz[ok] = np.exp(np.clip(log_m, -500.0, 500.0))
            out[nz] = res_nz
    elif dist == "genf.orig":
        mu, sigma, s1, s2 = flat["mu"], flat["sigma"], flat["s1"], flat["s2"]
        ok = s2 > sigma
        out = np.full(m, np.inf, dtype=np.float64)
        if np.any(ok):
            log_m = mu[ok] + sigma[ok] * np.log(s2[ok] / s1[ok]) + special.betaln(s1[ok] + sigma[ok], s2[ok] - sigma[ok]) - special.betaln(s1[ok], s2[ok])
            out[ok] = np.exp(np.clip(log_m, -500.0, 500.0))
    else:
        for i in range(m):
            out[i] = flexsurv_mean(dist, {k: float(v[i]) for k, v in flat.items()})
    return out.reshape(shape_out)


def _eval_ppf_vec(dist: str, p: np.ndarray, params: Mapping[str, np.ndarray]) -> np.ndarray:
    """Vectorized exact F^{-1}(p) for all 10 flexsurv distributions."""
    p_arr = np.asarray(p, dtype=np.float64)
    first = next(iter(params.values()))
    b_shape = np.broadcast_shapes(p_arr.shape, np.asarray(first).shape)
    pb = np.broadcast_to(p_arr, b_shape).ravel()
    flat = {k: np.broadcast_to(np.asarray(v, dtype=np.float64), b_shape).ravel() for k, v in params.items()}
    out = np.full(len(pb), np.nan, dtype=np.float64)
    zero_m = pb <= 0.0
    one_m = pb >= 1.0
    out[zero_m] = 0.0
    out[one_m] = np.inf
    mid = (~zero_m) & (~one_m) & np.isfinite(pb)
    if not np.any(mid):
        return out.reshape(b_shape)

    pm = np.clip(pb[mid], 1e-15, 1.0 - 1e-15)
    fm = {k: v[mid] for k, v in flat.items()}
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if dist == "exp":
            q = -np.log1p(-pm) / np.maximum(fm["rate"], 1e-300)
        elif dist == "weibull":
            q = fm["scale"] * np.power(-np.log1p(-pm), 1.0 / np.maximum(fm["shape"], 1e-300))
        elif dist == "lnorm":
            q = np.exp(np.clip(fm["meanlog"] + fm["sdlog"] * stats.norm.ppf(pm), -500.0, 500.0))
        elif dist == "llogis":
            q = fm["scale"] * np.power(pm / (1.0 - pm), 1.0 / np.maximum(fm["shape"], 1e-300))
        elif dist == "gamma":
            q = stats.gamma.ppf(pm, a=fm["shape"], scale=1.0 / np.maximum(fm["rate"], 1e-300))
        elif dist == "gompertz":
            a, b = fm["shape"], np.maximum(fm["rate"], 1e-300)
            h = -np.log1p(-pm)
            near0 = np.abs(a) < 1e-8
            arg = 1.0 + (a * h) / b
            q = np.where(near0, h / b, np.where(arg > 0.0, np.log(np.maximum(arg, 1e-300)) / np.where(near0, 1.0, a), np.inf))
        elif dist == "gengamma":
            mu, sigma, Q = fm["mu"], fm["sigma"], fm["Q"]
            q = np.empty_like(pm)
            near0 = np.abs(Q) < 1e-6
            if np.any(near0):
                q[near0] = np.exp(np.clip(mu[near0] + sigma[near0] * stats.norm.ppf(pm[near0]), -500.0, 500.0))
            nz = ~near0
            if np.any(nz):
                qn, sn, mun, pmn = Q[nz], sigma[nz], mu[nz], pm[nz]
                k = 1.0 / (qn ** 2)
                u = np.where(qn > 0.0, special.gammaincinv(k, pmn), special.gammainccinv(k, pmn))
                w = (np.log(np.maximum(u, 1e-300)) - np.log(k)) / qn
                q[nz] = np.exp(np.clip(mun + sn * w, -500.0, 500.0))
        elif dist == "gengamma.orig":
            b, a, k = fm["shape"], fm["scale"], fm["k"]
            u = special.gammaincinv(k, pm)
            q = a * np.power(u, 1.0 / np.maximum(b, 1e-300))
        elif dist == "genf":
            mu, sigma, Q, P = fm["mu"], fm["sigma"], fm["Q"], fm["P"]
            q = np.empty_like(pm)
            near_gg = P < 1e-7
            if np.any(near_gg):
                q[near_gg] = _eval_ppf_vec("gengamma", pm[near_gg], {"mu": mu[near_gg], "sigma": sigma[near_gg], "Q": Q[near_gg]})
            nz = ~near_gg
            if np.any(nz):
                qn, pn, sn, mun, pmn = Q[nz], P[nz], sigma[nz], mu[nz], pm[nz]
                delta = np.sqrt(qn ** 2 + 2.0 * pn)
                s1 = 2.0 / (qn ** 2 + 2.0 * pn + qn * delta)
                s2 = 2.0 / (qn ** 2 + 2.0 * pn - qn * delta)
                z = special.betaincinv(s1, s2, pmn)
                eta = np.log(np.maximum(z, 1e-300) / np.maximum(1.0 - z, 1e-300))
                w = eta - np.log(s1 / s2)
                q[nz] = np.exp(np.clip(mun + (sn / delta) * w, -500.0, 500.0))
        elif dist == "genf.orig":
            mu, sigma, s1, s2 = fm["mu"], fm["sigma"], fm["s1"], fm["s2"]
            z = special.betaincinv(s1, s2, pm)
            eta = np.log(np.maximum(z, 1e-300) / np.maximum(1.0 - z, 1e-300))
            w = eta - np.log(s1 / s2)
            q = np.exp(np.clip(mu + sigma * w, -500.0, 500.0))
        else:
            q = np.array([flexsurv_ppf(dist, float(pm[i]), {k: float(v[i]) for k, v in fm.items()})[0] for i in range(len(pm))])
    out[mid] = q
    return out.reshape(b_shape)


def _eval_rmst_vec(dist: str, t: np.ndarray, params: Mapping[str, np.ndarray], start: float = 0.0) -> np.ndarray:
    """Fast vectorized RMST int_{start}^{t} S(u)/S(start) du via transformed 48-pt Gauss-Legendre."""
    t_arr = np.asarray(t, dtype=np.float64)
    first = next(iter(params.values()))
    b_shape = np.broadcast_shapes(t_arr.shape, np.asarray(first).shape)
    tb = np.broadcast_to(t_arr, b_shape).ravel()
    flat = {k: np.broadcast_to(np.asarray(v, dtype=np.float64), b_shape).ravel() for k, v in params.items()}
    n = len(tb)
    out = np.zeros(n, dtype=np.float64)
    pos = np.isfinite(tb) & (tb > start)
    if not np.any(pos):
        return out.reshape(b_shape)

    tp = tb[pos]
    fp = {k: v[pos] for k, v in flat.items()}
    span = tp - start
    # Substitution u = start + span * s^2 removes integrable singularity at 0 for shape < 1!
    # du = 2 * span * s ds
    u_grid = start + span[:, None] * (_GL_S[None, :] ** 2)  # (n_pos, GL_N)
    p_exp = {k: np.broadcast_to(v[:, None], u_grid.shape).ravel() for k, v in fp.items()}
    _, _, logsf_u = flexsurv_eval(dist, u_grid.ravel(), p_exp)
    logsf_u = logsf_u.reshape(u_grid.shape)
    if start > 0.0:
        _, _, logsf_s = flexsurv_eval(dist, np.full(len(tp), start, dtype=np.float64), fp)
        sf_ratio = np.exp(np.clip(logsf_u - logsf_s[:, None], -700.0, 0.0))
    else:
        sf_ratio = np.exp(np.clip(logsf_u, -700.0, 0.0))
    jac = 2.0 * span[:, None] * _GL_S[None, :]
    out[pos] = np.sum(sf_ratio * jac * _GL_WS[None, :], axis=1)
    return out.reshape(b_shape)


def _eval_measure_vec(
    dist: str,
    measure_type: str,
    at: np.ndarray,
    params: Mapping[str, np.ndarray],
    *,
    start: float = 0.0,
) -> np.ndarray:
    """Evaluate survival/failure/hazard/cumhaz/quantile/median/mean/rmst/density/log_density vectorized."""
    if measure_type == "mean":
        return _eval_mean_vec(dist, params)
    if measure_type == "median":
        if start > 0.0:
            _, lc_s, _ = flexsurv_eval(dist, np.full_like(next(iter(params.values())), start, dtype=np.float64), params)
            p_s = np.exp(np.clip(lc_s, -700.0, 0.0))
            return _eval_ppf_vec(dist, p_s + 0.5 * (1.0 - p_s), params)
        return _eval_ppf_vec(dist, np.array(0.5), params)
    if measure_type == "quantile":
        if start > 0.0:
            _, lc_s, _ = flexsurv_eval(dist, np.full_like(next(iter(params.values())), start, dtype=np.float64), params)
            p_s = np.exp(np.clip(lc_s, -700.0, 0.0))
            return _eval_ppf_vec(dist, p_s + (1.0 - p_s) * at, params)
        return _eval_ppf_vec(dist, at, params)
    if measure_type == "rmst":
        return _eval_rmst_vec(dist, at, params, start=start)

    # Time-based measures via flexsurv_eval
    first = next(iter(params.values()))
    b_shape = np.broadcast_shapes(np.asarray(at).shape, np.asarray(first).shape)
    t_b = np.broadcast_to(np.asarray(at, dtype=np.float64), b_shape).ravel()
    p_b = {k: np.broadcast_to(np.asarray(v, dtype=np.float64), b_shape).ravel() for k, v in params.items()}
    lp, lc, ls = flexsurv_eval(dist, t_b, p_b)
    if start > 0.0:
        _, _, ls_s = flexsurv_eval(dist, np.full_like(t_b, start), p_b)
    else:
        ls_s = np.zeros_like(t_b)

    if measure_type == "survival":
        val = np.where(t_b <= start, 1.0, np.exp(np.clip(ls - ls_s, -700.0, 0.0)))
    elif measure_type == "failure":
        if start > 0.0:
            val = np.where(t_b <= start, 0.0, -np.expm1(np.clip(ls - ls_s, -700.0, 0.0)))
        else:
            val = np.where(t_b <= 0.0, 0.0, np.exp(np.clip(lc, -700.0, 0.0)))
    elif measure_type == "hazard":
        with np.errstate(invalid="ignore"):
            log_h = lp - ls
        h_val = np.where(
            np.isposinf(log_h),
            np.inf,
            np.where(np.isneginf(log_h), 0.0, np.exp(np.clip(log_h, -700.0, 700.0))),
        )
        val = np.where(t_b < start, 0.0, h_val)
    elif measure_type == "cumhaz":
        val = np.where(t_b <= start, 0.0, np.maximum(0.0, -(ls - ls_s)))
    elif measure_type == "density":
        d_val = np.where(
            np.isposinf(lp),
            np.inf,
            np.where(np.isneginf(lp), 0.0, np.exp(np.clip(lp, -700.0, 700.0))),
        )
        val = np.where(t_b < 0.0, 0.0, d_val)
    elif measure_type == "log_density":
        # Density of log(T) is t * f(t)
        val = np.where(t_b <= 0.0, 0.0, np.exp(np.clip(lp + np.log(np.maximum(t_b, 1e-300)), -700.0, 700.0)))
    else:
        raise ValueError(f"Unknown measure_type: {measure_type}")
    return val.reshape(b_shape)


def _draw_joint_coefficients(
    fit: Mapping[str, Any],
    B: int,
    rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    cache_key: str,
) -> np.ndarray | None:
    """Return shared `(B, n_total)` link-scale parameter draw matrix for one fit."""
    if cache_key in draw_cache and draw_cache[cache_key].shape[0] >= B:
        return draw_cache[cache_key][:B]
    cov_list = fit.get("cov") or []
    free_idx: list[int] = fit.get("free_idx") or []
    eta = np.asarray(fit["eta"], dtype=np.float64)
    n_total = len(eta)
    if not free_idx or not cov_list:
        return None
    V = np.asarray(cov_list, dtype=np.float64)
    if V.shape != (len(free_idx), len(free_idx)) or not np.all(np.isfinite(V)):
        return None
    try:
        L = np.linalg.cholesky(0.5 * (V + V.T))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (V + V.T))
        if float(np.min(eigvals)) < -1e-8 * max(float(np.max(eigvals)), 1.0):
            return None
        L = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)))
    z = rng.standard_normal((B, len(free_idx)))
    free_draws = eta[free_idx][None, :] + z @ L.T
    draws = np.broadcast_to(eta[None, :], (B, n_total)).copy()
    draws[:, free_idx] = free_draws
    draw_cache[cache_key] = draws
    return draws


def _project_params(
    fit: Mapping[str, Any],
    X_by_param: Mapping[str, np.ndarray],
    eta_matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    """Project `(B, n_total)` link coeffs onto `(B, n_scenarios)` natural parameter arrays."""
    dist = fit["dist"]
    spec = DIST_SPECS[dist]
    slope_map: Mapping[str, list[int]] = fit["slope_indices_by_param"]
    n_draws = eta_matrix.shape[0]
    first_x = next(iter(X_by_param.values())) if X_by_param else np.zeros((1, 0))
    n_scen = first_x.shape[0]
    out: dict[str, np.ndarray] = {}
    for idx_b, (pname, ptrans) in enumerate(zip(spec.pars, spec.transforms)):
        lin = np.broadcast_to(eta_matrix[:, idx_b : idx_b + 1], (n_draws, n_scen)).copy()
        s_idx = slope_map.get(pname, [])
        if s_idx:
            Xp = X_by_param[pname]  # (n_scen, p_m)
            lin = lin + eta_matrix[:, s_idx] @ Xp.T
        out[pname] = _inv_link(lin, ptrans)
    return out


def _node_id(text: str) -> str:
    """D11-safe, URL/DOM-safe node identifier."""
    s = slug(text)
    s = re.sub(r"[^A-Za-z0-9-]+", "_", s).strip("_")
    return s or "node"


def _ci_quantiles(values: np.ndarray, level: float, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(lower, upper)` bounds along axis=0 across simulation draws (handles +/-Inf cleanly)."""
    n_cols = values.shape[1]
    lo = np.full(n_cols, np.nan, dtype=np.float64)
    hi = np.full(n_cols, np.nan, dtype=np.float64)

    def _safe_q(col: np.ndarray, q: float) -> float:
        if np.any(np.isnan(col)):
            return float("nan")
        s = np.sort(col)
        n = len(s)
        if n == 0:
            return float("nan")
        pos = q * (n - 1)
        i0 = int(math.floor(pos))
        i1 = int(math.ceil(pos))
        v0, v1 = float(s[i0]), float(s[i1])
        if i0 == i1 or v0 == v1:
            return v0
        if not (math.isfinite(v0) and math.isfinite(v1)):
            return v1 if (pos - i0) >= 0.5 else v0
        return v0 + (pos - i0) * (v1 - v0)

    for j in range(n_cols):
        col = values[:, j]
        if np.any(np.isnan(col)):
            continue
        if direction == "twoSided":
            lo[j] = _safe_q(col, (1.0 - level) / 2.0)
            hi[j] = _safe_q(col, (1.0 + level) / 2.0)
        elif direction == "lower":
            lo[j] = _safe_q(col, 1.0 - level)
        else:
            hi[j] = _safe_q(col, level)
    return lo, hi


def _predict_design_scenarios(
    fit: Mapping[str, Any],
    X_by_param: Mapping[str, np.ndarray],
    measure_type: str,
    at: np.ndarray,
    *,
    ci: bool,
    ci_level: float,
    ci_direction: str,
    B: int,
    rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    cache_key: str,
    start: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(est, lcl, ucl)` each of shape `(n_scenarios, n_at)`."""
    dist = fit["dist"]
    eta = np.asarray(fit["eta"], dtype=np.float64).reshape(1, -1)
    n_scen = next(iter(X_by_param.values())).shape[0] if X_by_param else 1
    at_arr = np.asarray(at, dtype=np.float64).ravel()
    n_at = len(at_arr)

    # Point estimate
    p_pt = _project_params(fit, X_by_param, eta)  # each (1, n_scen)
    p_pt_3 = {k: v.reshape(n_scen, 1) for k, v in p_pt.items()}
    est = _eval_measure_vec(dist, measure_type, at_arr.reshape(1, n_at), p_pt_3, start=start)
    if est.shape != (n_scen, n_at):
        est = np.broadcast_to(est, (n_scen, n_at)).copy()

    lcl = np.full((n_scen, n_at), np.nan, dtype=np.float64)
    ucl = np.full((n_scen, n_at), np.nan, dtype=np.float64)
    if not ci:
        return est, lcl, ucl
    if fit["npars"] == 0:
        if ci_direction != "upper":
            lcl = est.copy()
        if ci_direction != "lower":
            ucl = est.copy()
        return est, lcl, ucl

    draws = _draw_joint_coefficients(fit, B, rng, draw_cache, cache_key)
    if draws is None:
        return est, lcl, ucl
    n_draws = draws.shape[0]

    # Evaluate in memory-safe blocks of scenarios
    block = max(1, min(n_scen, int(150_000 // max(n_draws * max(n_at, 1), 1))))
    for s0 in range(0, n_scen, block):
        s1 = min(n_scen, s0 + block)
        sub_X = {k: v[s0:s1, :] for k, v in X_by_param.items()}
        p_d = _project_params(fit, sub_X, draws)  # (n_draws, bs)
        bs = s1 - s0
        p_d3 = {k: v[:, :, None] for k, v in p_d.items()}
        vals = _eval_measure_vec(dist, measure_type, at_arr.reshape(1, 1, n_at), p_d3, start=start)
        if vals.shape != (n_draws, bs, n_at):
            vals = np.broadcast_to(vals, (n_draws, bs, n_at))
        lo_b, hi_b = _ci_quantiles(vals.reshape(n_draws, bs * n_at), ci_level, ci_direction)
        lcl[s0:s1, :] = lo_b.reshape(bs, n_at)
        ucl[s0:s1, :] = hi_b.reshape(bs, n_at)

    return est, lcl, ucl


def _predict_population_scenarios(
    fit: Mapping[str, Any],
    pop_profiles: list[tuple[dict[str, np.ndarray], np.ndarray]],
    measure_type: str,
    at: np.ndarray,
    *,
    ci: bool,
    ci_level: float,
    ci_direction: str,
    B: int,
    rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    cache_key: str,
    start: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact population-averaged survival/hazard/cumhaz/mean/rmst/quantile across observed cohort profiles."""
    dist = fit["dist"]
    eta = np.asarray(fit["eta"], dtype=np.float64).reshape(1, -1)
    n_scen = len(pop_profiles)
    at_arr = np.asarray(at, dtype=np.float64).ravel()
    n_at = len(at_arr)

    def _eval_pop_for_draws(X_map: dict[str, np.ndarray], w_prof: np.ndarray, eta_mat: np.ndarray) -> np.ndarray:
        n_d = eta_mat.shape[0]
        p_d = _project_params(fit, X_map, eta_mat)  # (n_d, n_prof)
        n_prof = len(w_prof)
        if measure_type == "mean":
            m_vals = _eval_mean_vec(dist, p_d)  # (n_d, n_prof)
            avg = m_vals @ w_prof  # (n_d,)
            return np.broadcast_to(avg[:, None], (n_d, n_at)).copy()
        if measure_type in ("quantile", "median"):
            probs = np.array([0.5]) if measure_type == "median" else at_arr
            res = np.full((n_d, len(probs)), np.nan, dtype=np.float64)
            for k_idx, prob in enumerate(probs):
                if prob <= 0.0:
                    res[:, k_idx] = 0.0
                    continue
                if prob >= 1.0:
                    res[:, k_idx] = np.inf
                    continue
                # Bracket using min/max of profile quantiles
                q_prof = _eval_ppf_vec(dist, np.array(prob), p_d)  # (n_d, n_prof)
                for d_i in range(n_d):
                    qp = q_prof[d_i]
                    lo = float(np.nanmin(qp))
                    hi = float(np.nanmax(qp))
                    if not (math.isfinite(lo) and math.isfinite(hi)):
                        continue
                    if abs(hi - lo) <= 1e-12 * max(1.0, abs(hi)):
                        res[d_i, k_idx] = lo
                        continue
                    p_single = {k: v[d_i] for k, v in p_d.items()}
                    target_sf = 1.0 - float(prob)
                    def _obj(t_val: float) -> float:
                        _, _, ls = flexsurv_eval(dist, np.full(n_prof, t_val), p_single)
                        return float(np.sum(w_prof * np.exp(np.clip(ls, -700.0, 0.0)))) - target_sf
                    try:
                        res[d_i, k_idx] = float(optimize.brentq(_obj, lo, hi, xtol=1e-9, rtol=1e-9, maxiter=80))
                    except Exception:
                        res[d_i, k_idx] = float(np.sum(w_prof * qp))
            return res
        # Time-based: survival, failure, hazard, cumhaz, rmst
        res = np.zeros((n_d, n_at), dtype=np.float64)
        for ti, t_val in enumerate(at_arr):
            if measure_type == "rmst":
                r_vals = _eval_rmst_vec(dist, np.full((n_d, n_prof), t_val), p_d, start=start)
                res[:, ti] = r_vals @ w_prof
            else:
                sf_vals = _eval_measure_vec(dist, "survival", np.full((n_d, n_prof), t_val), p_d, start=start)
                s_pop = np.clip(sf_vals @ w_prof, 1e-300, 1.0)
                if measure_type == "survival":
                    res[:, ti] = s_pop
                elif measure_type == "failure":
                    res[:, ti] = 1.0 - s_pop
                elif measure_type == "cumhaz":
                    res[:, ti] = -np.log(s_pop)
                elif measure_type == "hazard":
                    if t_val < start:
                        res[:, ti] = 0.0
                    else:
                        f_vals = _eval_measure_vec(dist, "density", np.full((n_d, n_prof), t_val), p_d, start=start)
                        res[:, ti] = (f_vals @ w_prof) / s_pop
        return res

    est = np.zeros((n_scen, n_at), dtype=np.float64)
    lcl = np.full((n_scen, n_at), np.nan, dtype=np.float64)
    ucl = np.full((n_scen, n_at), np.nan, dtype=np.float64)
    draws = _draw_joint_coefficients(fit, B, rng, draw_cache, cache_key) if (ci and fit["npars"] > 0) else None
    for s_i, (X_map, w_prof) in enumerate(pop_profiles):
        est[s_i, :] = _eval_pop_for_draws(X_map, w_prof, eta)[0, :]
        if ci and fit["npars"] == 0:
            if ci_direction != "upper":
                lcl[s_i, :] = est[s_i, :]
            if ci_direction != "lower":
                ucl[s_i, :] = est[s_i, :]
        elif draws is not None:
            # Cap draws for population quantile root-finding for responsiveness
            d_use = draws[: min(B, 1000)] if measure_type in ("quantile", "median") else draws
            sim_v = _eval_pop_for_draws(X_map, w_prof, d_use)
            lo_s, hi_s = _ci_quantiles(sim_v, ci_level, ci_direction)
            lcl[s_i, :] = lo_s
            ucl[s_i, :] = hi_s
    return est, lcl, ucl


def _predict_ratio_scenarios(
    fit: Mapping[str, Any],
    X_by_param: Mapping[str, np.ndarray],
    X_ref_by_param: Mapping[str, np.ndarray],
    measure_type: str,
    at: np.ndarray,
    *,
    is_time_ratio: bool,
    ci: bool,
    ci_level: float,
    ci_direction: str,
    B: int,
    rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    cache_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared-draw Time Ratio (T_cur / T_ref) or Acceleration Factor (T_ref / T_cur)."""
    dist = fit["dist"]
    eta = np.asarray(fit["eta"], dtype=np.float64).reshape(1, -1)
    n_scen = next(iter(X_by_param.values())).shape[0] if X_by_param else 1
    at_arr = np.asarray(at, dtype=np.float64).ravel()
    n_at = len(at_arr)

    p_cur = {k: v.reshape(n_scen, 1) for k, v in _project_params(fit, X_by_param, eta).items()}
    p_ref = {k: v.reshape(1, 1) for k, v in _project_params(fit, X_ref_by_param, eta).items()}
    t_cur = np.broadcast_to(_eval_measure_vec(dist, measure_type, at_arr.reshape(1, n_at), p_cur), (n_scen, n_at))
    t_ref = np.broadcast_to(_eval_measure_vec(dist, measure_type, at_arr.reshape(1, n_at), p_ref), (1, n_at))
    with np.errstate(divide="ignore", invalid="ignore"):
        est = (t_cur / t_ref) if is_time_ratio else (t_ref / t_cur)

    lcl = np.full((n_scen, n_at), np.nan, dtype=np.float64)
    ucl = np.full((n_scen, n_at), np.nan, dtype=np.float64)
    if not ci:
        return est, lcl, ucl
    if fit["npars"] == 0:
        if ci_direction != "upper":
            lcl = est.copy()
        if ci_direction != "lower":
            ucl = est.copy()
        return est, lcl, ucl

    draws = _draw_joint_coefficients(fit, B, rng, draw_cache, cache_key)
    if draws is None:
        return est, lcl, ucl
    n_draws = draws.shape[0]

    p_ref_d = {k: v[:, :, None] for k, v in _project_params(fit, X_ref_by_param, draws).items()}
    t_ref_d = np.broadcast_to(_eval_measure_vec(dist, measure_type, at_arr.reshape(1, 1, n_at), p_ref_d), (n_draws, 1, n_at))

    block = max(1, min(n_scen, int(150_000 // max(n_draws * max(n_at, 1), 1))))
    for s0 in range(0, n_scen, block):
        s1 = min(n_scen, s0 + block)
        bs = s1 - s0
        sub_X = {k: v[s0:s1, :] for k, v in X_by_param.items()}
        p_cur_d = {k: v[:, :, None] for k, v in _project_params(fit, sub_X, draws).items()}
        t_cur_d = np.broadcast_to(_eval_measure_vec(dist, measure_type, at_arr.reshape(1, 1, n_at), p_cur_d), (n_draws, bs, n_at))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (t_cur_d / t_ref_d) if is_time_ratio else (t_ref_d / t_cur_d)
        lo_b, hi_b = _ci_quantiles(ratios.reshape(n_draws, bs * n_at), ci_level, ci_direction)
        lcl[s0:s1, :] = lo_b.reshape(bs, n_at)
        ucl[s0:s1, :] = hi_b.reshape(bs, n_at)

    return est, lcl, ucl


# ---------------------------------------------------------------------------
# Model Selection, Nested LRT, Equations & Table Builders
# ---------------------------------------------------------------------------


@dataclass
class _FitEntry:
    subgroup_key: str
    subgroup_label: str
    subgroup_tuple: tuple[str, ...] | None
    dist: str
    dist_label: str
    model_idx: int
    model_id: str
    model_title: str
    model_spec: dict[str, Any]
    fit: dict[str, Any] | None
    error: str | None


def _ic_weights(vals: Sequence[float | None]) -> list[float | None]:
    fin = [v for v in vals if v is not None and math.isfinite(v)]
    if not fin:
        return [None] * len(vals)
    m = min(fin)
    raw = [math.exp(-0.5 * (v - m)) if (v is not None and math.isfinite(v)) else 0.0 for v in vals]
    tot = sum(raw)
    if tot <= 0.0:
        return [None] * len(vals)
    return [(r / tot if (v is not None and math.isfinite(v)) else None) for r, v in zip(raw, vals)]


def _select_entries(entries: list[_FitEntry], opts: ParametricSurvivalOptions, *, by_distribution: bool = False) -> list[_FitEntry]:
    """Hierarchical selection matching `.sapSelectIndex` (subgroup -> distribution -> model)."""
    # Group by subgroup preserving order
    sub_order: list[str] = []
    by_sub: dict[str, list[_FitEntry]] = {}
    for e in entries:
        if e.subgroup_key not in by_sub:
            sub_order.append(e.subgroup_key)
            by_sub[e.subgroup_key] = []
        by_sub[e.subgroup_key].append(e)

    selected: list[_FitEntry] = []
    for sk in sub_order:
        grp = by_sub[sk]
        # 1. Distribution selection
        if opts.distribution in ("bestAic", "bestBic"):
            crit = "aic" if opts.distribution == "bestAic" else "bic"
            valid_g = [e for e in grp if e.fit is not None and math.isfinite(e.fit[crit])]
            if valid_g:
                best_dist = min(valid_g, key=lambda e: e.fit[crit]).dist  # type: ignore[index]
                grp = [e for e in grp if e.dist == best_dist]
        # 2. Model selection (within each kept distribution)
        if not by_distribution and len(opts.model_terms) > 1:
            interp = opts.interpret_model
            if interp in ("bestAic", "bestBic"):
                crit = "aic" if interp == "bestAic" else "bic"
                d_order = list(dict.fromkeys(e.dist for e in grp))
                kept_m: list[_FitEntry] = []
                for d in d_order:
                    sub_d = [e for e in grp if e.dist == d]
                    valid_d = [e for e in sub_d if e.fit is not None and math.isfinite(e.fit[crit])]
                    if valid_d:
                        best_e = min(valid_d, key=lambda e: e.fit[crit])  # type: ignore[index]
                        kept_m.append(best_e)
                    else:
                        kept_m.extend(sub_d[:1])
                grp = kept_m
            elif interp != "all":
                matched = [e for e in grp if e.model_id == interp or e.model_title == interp]
                if matched:
                    grp = matched
        selected.extend(grp)
    return selected


def _bound_overtitle(level: float, direction: str) -> str:
    pct = f"{100.0 * level:g}%"
    if direction == "lower":
        return f"{pct} Lower Bound"
    if direction == "upper":
        return f"{pct} Upper Bound"
    return f"{pct} CI"


def _add_bound_columns(cols: list[jasp.TableColumn], level: float, direction: str, *, lower_key: str = "lower", upper_key: str = "upper", overtitle: str | None = None) -> None:
    ot = overtitle or _bound_overtitle(level, direction)
    if direction != "upper":
        cols.append(jasp.TableColumn(key=lower_key, label="Lower", type="number", overtitle=ot))
    if direction != "lower":
        cols.append(jasp.TableColumn(key=upper_key, label="Upper", type="number", overtitle=ot))


def _format_eq_num(val: float, decimals: int) -> str:
    if math.isfinite(val) and val != 0.0 and round(val, decimals) == 0.0:
        return f"{val:.{max(1, decimals)}e}"
    return f"{val:.{decimals}f}"


def _format_parameter_equation(fit: Mapping[str, Any], pname: str, decimals: int) -> str:
    spec = DIST_SPECS[fit["dist"]]
    idx_b = spec.pars.index(pname)
    ptrans = spec.transforms[idx_b]
    eta = fit["eta"]
    slopes: list[int] = fit["slope_indices_by_param"].get(pname, [])
    if not slopes:
        nat_val = float(_inv_link(eta[idx_b], ptrans))
        return f"{pname} = {_format_eq_num(nat_val, decimals)}"
    eq_labels: list[str] = fit["equations_meta"][pname]["eq_labels"]
    rhs = _format_eq_num(float(eta[idx_b]), decimals)
    for g_i, lbl in zip(slopes, eq_labels):
        c_val = float(eta[g_i])
        if c_val == 0.0:
            continue
        sign = "-" if c_val < 0.0 else "+"
        rhs = f"{rhs} {sign} {_format_eq_num(abs(c_val), decimals)} * {lbl}"
    lhs = f"log({pname})" if ptrans == "log" else pname
    return f"{lhs} = {rhs}"


def _models_are_nested(
    e0: _FitEntry,
    e1: _FitEntry,
    df_sub: pl.DataFrame,
    display_map: Mapping[str, str],
) -> bool:
    """Check if model e0 is nested inside e1 via affine design column-space rank (matches .sapModelsNested)."""
    if e0.fit is None or e1.fit is None or e0.dist != e1.dist:
        return False
    if e1.fit["npars"] <= e0.fit["npars"]:
        return False
    spec = DIST_SPECS[e0.dist]
    n = df_sub.height
    for idx_b, pname in enumerate(spec.pars):
        def _space(entry: _FitEntry) -> tuple[np.ndarray, np.ndarray]:
            f = entry.fit
            assert f is not None
            eq_m = f["equations_meta"].get(pname)
            X_slopes = _eval_equation_design(df_sub, eq_m, display_map) if eq_m else np.zeros((n, 0))
            design = np.column_stack([np.ones((n, 1)), X_slopes]) if X_slopes.shape[1] > 0 else np.ones((n, 1))
            g_indices = [idx_b] + list(f["slope_indices_by_param"].get(pname, []))
            fixed_s = set(f["fixed_idx"])
            free_cols = [c for c, gi in enumerate(g_indices) if gi not in fixed_s]
            fix_cols = [c for c, gi in enumerate(g_indices) if gi in fixed_s]
            off = np.zeros(n, dtype=np.float64)
            for c in fix_cols:
                off = off + design[:, c] * float(f["eta"][g_indices[c]])
            return design[:, free_cols] if free_cols else np.zeros((n, 0)), off

        D0, off0 = _space(e0)
        D1, off1 = _space(e1)
        diff = (off0 - off1).reshape(-1, 1)
        def _rk(M: np.ndarray) -> int:
            if M.shape[1] == 0:
                return 0
            norms = np.linalg.norm(M, axis=0)
            nz = norms > 1e-12
            if not np.any(nz):
                return 0
            return int(np.linalg.matrix_rank(M[:, nz] / norms[nz][None, :]))
        if _rk(np.hstack([D1, D0, diff])) != _rk(D1):
            return False
    return True


def _build_censoring_summary_table(
    report: jasp.Report,
    df_all: pl.DataFrame,
    opts: ParametricSurvivalOptions,
    subgroup_cols: list[str],
    subgroup_levels: list[tuple[str, ...]],
    pred_cols: Sequence[str] = (),
    factors_set: set[str] | frozenset[str] = frozenset(),
    event_indicator: str | None = None,
    time_unit: str | None = None,
) -> None:
    cols: list[jasp.TableColumn] = [jasp.TableColumn(key="type", label="", type="string")]
    has_sub = bool(subgroup_cols)
    if has_sub:
        cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
    cols.append(jasp.TableColumn(key="count", label="Count", type="int"))

    eff_ev_ind = opts.event_indicator if event_indicator is None else event_indicator

    # Apply complete-case filtering across response, weights, subgroups, and model predictors
    # (matching Classic R `.saCheckDataset(..., type = "parametric")` and `_fit_parametric_model_step`).
    n_all = df_all.height
    keep_all = np.ones(n_all, dtype=bool)
    non_time_cols = list(dict.fromkeys(
        ([opts.event_status] if opts.censoring_type != "interval" and opts.event_status else [])
        + ([opts.weights] if opts.weights else [])
        + list(subgroup_cols)
        + list(pred_cols)
    ))
    for c in non_time_cols:
        if c not in df_all.columns:
            continue
        ser = df_all[c]
        keep_all &= ~ser.is_null().to_numpy()
        if (
            c not in factors_set
            and c != opts.event_status
            and c not in subgroup_cols
            and ser.dtype not in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean)
        ):
            keep_all &= np.isfinite(col_to_float_array(ser))

    if opts.censoring_type == "interval":
        t1_a = col_to_float_array(df_all[opts.interval_start], duration_unit=time_unit)
        t2_a = col_to_float_array(df_all[opts.interval_end], duration_unit=time_unit)
        t1_a = np.where(np.isinf(t1_a), np.nan, t1_a)
        t2_a = np.where(np.isinf(t2_a), np.nan, t2_a)
        keep_all &= np.isfinite(t1_a) | np.isfinite(t2_a)
    else:
        ev_a = recode_event_indicator(df_all[opts.event_status], eff_ev_ind)
        if opts.censoring_type == "counting":
            t1_a = col_to_float_array(df_all[opts.interval_start], duration_unit=time_unit)
            t2_a = col_to_float_array(df_all[opts.interval_end], duration_unit=time_unit)
            keep_all &= np.isfinite(t1_a) & np.isfinite(t2_a) & np.isfinite(ev_a)
        else:
            t1_a = col_to_float_array(df_all[opts.time_to_event], duration_unit=time_unit)
            keep_all &= np.isfinite(t1_a) & np.isfinite(ev_a)

    df_clean = df_all[np.flatnonzero(keep_all).tolist()]

    def _rows_for(sub_df: pl.DataFrame) -> list[dict[str, Any]]:
        w = col_to_float_array(sub_df[opts.weights]) if opts.weights else None
        if opts.censoring_type == "interval":
            t1 = col_to_float_array(sub_df[opts.interval_start], duration_unit=time_unit)
            t2 = col_to_float_array(sub_df[opts.interval_end], duration_unit=time_unit)
            t1 = np.where(np.isinf(t1), np.nan, t1)
            t2 = np.where(np.isinf(t2), np.nan, t2)
            return censoring_summary_rows("interval", t_start=t1, t_end=t2, weights=w)
        ev = recode_event_indicator(sub_df[opts.event_status], eff_ev_ind)
        return censoring_summary_rows(opts.censoring_type, event=ev, weights=w)

    rows: list[dict[str, Any]] = []
    if has_sub:
        grouped: dict[str, list[dict[str, Any]]] = {}
        type_order: list[str] = []
        for sg in subgroup_levels:
            mask = pl.lit(True)
            for sc, sv in zip(subgroup_cols, sg):
                mask = mask & (pl.col(sc).cast(pl.Utf8) == sv)
            sub_df = df_clean.filter(mask)
            if sub_df.height == 0:
                continue
            sg_label = " / ".join(sg)
            for r in _rows_for(sub_df):
                tp = r["type"]
                if tp not in grouped:
                    grouped[tp] = []
                    type_order.append(tp)
                grouped[tp].append({"type": tp, "subgroup": sg_label, "count": r["count"]})
        for tp in type_order:
            for idx_r, r in enumerate(grouped[tp]):
                rows.append({"type": tp if idx_r == 0 else None, "subgroup": r["subgroup"], "count": r["count"]})
    else:
        rows = _rows_for(df_clean)

    report.table("censoring_summary", "Censoring Summary", columns=cols, rows=rows)


# ---------------------------------------------------------------------------
# Prediction Grids, Scenarios & Plotting Helpers
# ---------------------------------------------------------------------------


def _prediction_percentiles(opts: ParametricSurvivalOptions) -> np.ndarray:
    grid = opts.predictions_lifetime_percentiles_grid
    if grid == "quantiles":
        n_int = max(1, opts.predictions_lifetime_percentiles_intervals)
        return np.linspace(0.0, 1.0, n_int + 1)
    if grid == "sequence":
        p_from = eval_numeric_expr(opts.predictions_lifetime_percentiles_from) if opts.predictions_lifetime_percentiles_from.strip() else 0.0
        p_to = eval_numeric_expr(opts.predictions_lifetime_percentiles_to) if opts.predictions_lifetime_percentiles_to.strip() else 100.0
        p_step = eval_numeric_expr(opts.predictions_lifetime_percentiles_step) if opts.predictions_lifetime_percentiles_step.strip() else 10.0
        if p_from < 0.0 or p_to > 100.0 or p_to <= p_from or p_step <= 0.0:
            raise ValueError("Percentile sequences require 0 <= From < To <= 100 and Step > 0.")
        vals = np.arange(p_from, p_to + 1e-9, p_step)
        vals = vals[vals <= p_to + 1e-9]
        return np.unique(np.clip(vals / 100.0, 0.0, 1.0))
    # custom
    raw = eval_numeric_list(opts.predictions_lifetime_percentiles_values)
    if not raw or any(v < 0.0 or v > 100.0 for v in raw):
        raise ValueError("Lifetime percentiles must be finite numbers between 0 and 100.")
    return np.unique(np.sort(np.asarray(raw, dtype=np.float64)) / 100.0)


def _extract_surv_times(df: pl.DataFrame, opts: ParametricSurvivalOptions, *, time_unit: str | None = None) -> np.ndarray:
    if opts.censoring_type in ("counting", "interval"):
        t1 = col_to_float_array(df[opts.interval_start], duration_unit=time_unit)
        t2 = col_to_float_array(df[opts.interval_end], duration_unit=time_unit)
        all_t = np.concatenate([t1[np.isfinite(t1)], t2[np.isfinite(t2)]])
    else:
        t1 = col_to_float_array(df[opts.time_to_event], duration_unit=time_unit)
        all_t = t1[np.isfinite(t1)]
    return all_t


def _prediction_times(opts: ParametricSurvivalOptions, df_fit: pl.DataFrame, *, for_plot: bool, time_unit: str | None = None) -> np.ndarray:
    times_obs = _extract_surv_times(df_fit, opts, time_unit=time_unit)
    pos_t = times_obs[times_obs > 0.0]
    min_t = float(np.min(pos_t)) if len(pos_t) > 0 else 1e-3
    max_t = float(np.max(times_obs)) if len(times_obs) > 0 else 1.0
    if max_t <= 0.0:
        max_t = 1.0
    log_x = for_plot and opts.predictions_x_axis_transformation == "log"
    n_pts = 101 if for_plot else (max(1, opts.predictions_time_intervals) + 1)
    grid = opts.predictions_time_grid

    if grid == "quantiles":
        if log_x:
            arr = np.exp(np.linspace(math.log(min_t), math.log(max_t), n_pts))
        else:
            arr = np.linspace(0.0, max_t, n_pts)
            if (not for_plot) and opts.predictions_round_time_table_values:
                arr = np.unique(np.round(arr))
        return arr
    if grid == "sequence":
        t_from = eval_numeric_expr(opts.predictions_time_from) if opts.predictions_time_from.strip() else 0.0
        t_to = eval_numeric_expr(opts.predictions_time_to) if opts.predictions_time_to.strip() else max_t
        t_step = eval_numeric_expr(opts.predictions_time_step) if opts.predictions_time_step.strip() else max_t / 10.0
        if t_from < 0.0 or t_to <= t_from or t_step <= 0.0:
            raise ValueError("Time sequences require 0 <= From < To and Step > 0.")
        if log_x and t_from <= 0.0:
            t_from = min_t
        if for_plot:
            return np.exp(np.linspace(math.log(t_from), math.log(t_to), n_pts)) if log_x else np.linspace(t_from, t_to, n_pts)
        arr = np.arange(t_from, t_to + 1e-9, t_step)
        arr = arr[arr <= t_to + 1e-9]
        if (not log_x) and opts.predictions_round_time_table_values:
            arr = np.unique(np.round(arr))
        return arr
    if grid == "customRelative":
        pcts = eval_numeric_list(opts.predictions_time_percentages)
        if not pcts or any(v < 0.0 or v > 100.0 for v in pcts):
            raise ValueError("Follow-up percentages must be between 0 and 100.")
        arr = np.unique(np.sort(np.asarray(pcts, dtype=np.float64))) / 100.0 * max_t
    else:  # customAbsolute
        raw_s = str(unwrap_qml(opts.predictions_time_values) or "").strip()
        if not raw_s or raw_s == "0":
            arr = np.array([0.25, 0.5, 0.75], dtype=np.float64) * max_t
        else:
            vals = eval_numeric_list(raw_s)
            if not vals or any(v < 0.0 for v in vals):
                raise ValueError("Prediction times must be finite non-negative numbers.")
            arr = np.unique(np.sort(np.asarray(vals, dtype=np.float64)))
    if log_x:
        arr = np.where(arr <= 0.0, min_t, arr)
    if for_plot and len(arr) >= 2 and arr[-1] > arr[0]:
        dense = np.exp(np.linspace(math.log(max(arr[0], min_t)), math.log(arr[-1]), n_pts)) if log_x else np.linspace(arr[0], arr[-1], n_pts)
        arr = np.unique(np.concatenate([arr, dense]))
    return arr


def _color_scale(palette_name: str, n_colors: int, domain: list[str] | None = None) -> alt.Scale:
    pal = jg.resolve_palette(palette_name)
    kwargs: dict[str, Any] = {}
    if domain:
        kwargs["domain"] = domain
    if pal:
        kwargs["range"] = [pal[i % len(pal)] for i in range(max(1, n_colors))]
    return alt.Scale(**kwargs)


def _legend_cfg(legend_pos: str, title: str | None) -> alt.Legend | None:
    if legend_pos == "none":
        return None
    orient_map = {"right": "right", "left": "left", "top": "top", "bottom": "bottom"}
    return alt.Legend(title=title, orient=orient_map.get(legend_pos, "right"))


def _compute_marching_squares(
    xs: np.ndarray,
    ys: np.ndarray,
    Z: np.ndarray,
    levels: Sequence[float],
) -> list[dict[str, Any]]:
    """Pure-Python marching squares generating contour segments for Vega-Lite v6 mark_line."""
    ny, nx = Z.shape
    rows: list[dict[str, Any]] = []
    seg_id = 0
    for lv in levels:
        if not math.isfinite(lv):
            continue
        lv_label = f"{lv:.4g}"
        for j in range(ny - 1):
            y0, y1 = float(ys[j]), float(ys[j + 1])
            for i in range(nx - 1):
                z00, z10, z11, z01 = float(Z[j, i]), float(Z[j, i + 1]), float(Z[j + 1, i + 1]), float(Z[j + 1, i])
                if not (math.isfinite(z00) and math.isfinite(z10) and math.isfinite(z11) and math.isfinite(z01)):
                    continue
                x0, x1 = float(xs[i]), float(xs[i + 1])
                pts: list[tuple[float, float]] = []
                # Check 4 edges: bottom, right, top, left
                if (z00 - lv) * (z10 - lv) < 0.0:
                    t = (lv - z00) / (z10 - z00)
                    pts.append((x0 + t * (x1 - x0), y0))
                if (z10 - lv) * (z11 - lv) < 0.0:
                    t = (lv - z10) / (z11 - z10)
                    pts.append((x1, y0 + t * (y1 - y0)))
                if (z01 - lv) * (z11 - lv) < 0.0:
                    t = (lv - z01) / (z11 - z01)
                    pts.append((x0 + t * (x1 - x0), y1))
                if (z00 - lv) * (z01 - lv) < 0.0:
                    t = (lv - z00) / (z01 - z00)
                    pts.append((x0, y0 + t * (y1 - y0)))
                if len(pts) == 2:
                    seg_id += 1
                    rows.append({"x": pts[0][0], "y": pts[0][1], "seg": seg_id, "order": 0, "level": lv_label})
                    rows.append({"x": pts[1][0], "y": pts[1][1], "seg": seg_id, "order": 1, "level": lv_label})
                elif len(pts) == 4:
                    seg_id += 1
                    rows.append({"x": pts[0][0], "y": pts[0][1], "seg": seg_id, "order": 0, "level": lv_label})
                    rows.append({"x": pts[1][0], "y": pts[1][1], "seg": seg_id, "order": 1, "level": lv_label})
                    seg_id += 1
                    rows.append({"x": pts[2][0], "y": pts[2][1], "seg": seg_id, "order": 0, "level": lv_label})
                    rows.append({"x": pts[3][0], "y": pts[3][1], "seg": seg_id, "order": 1, "level": lv_label})
    return rows


def _fit_reference_values(
    fit: Mapping[str, Any],
    df_fit: pl.DataFrame,
    w_fit: np.ndarray,
    variables: Sequence[str],
    factors_set: set[str],
    opts: ParametricSurvivalOptions,
    unassigned_custom: Mapping[str, str],
) -> tuple[dict[str, Any], list[str]]:
    """Compute reference values for unassigned predictors and return `(ref_vals, marginal_factors)`."""
    mode = opts.predictions_unassigned_reference_values
    ref_vals: dict[str, Any] = {}
    marginal_factors: list[str] = []
    for v in variables:
        if v in factors_set:
            levels = jasp.factor_levels(df_fit[v])
            # Determine reference level from compiled equation if available
            eq_ref = levels[0]
            for eq_m in fit["equations_meta"].values():
                vm = eq_m["var_meta"].get(v)
                if vm and vm.get("kind") == "factor" and vm.get("referenceLevel") in levels:
                    eq_ref = vm["referenceLevel"]
                    break
            if mode == "custom" and unassigned_custom.get(v, "").strip():
                cv = unassigned_custom[v].strip()
                if cv not in levels:
                    raise ValueError(f"Custom reference value '{cv}' is not a valid level.")
                ref_vals[v] = cv
            elif mode == "reference":
                ref_vals[v] = eq_ref
            else:
                ref_vals[v] = eq_ref
                marginal_factors.append(v)
        else:
            arr = col_to_float_array(df_fit[v])
            if mode == "reference":
                ref_vals[v] = 0.0
            elif mode == "custom" and unassigned_custom.get(v, "").strip():
                ref_vals[v] = eval_numeric_expr(unassigned_custom[v].strip())
            else:
                ref_vals[v] = _weighted_mean(arr, w_fit)
    return ref_vals, marginal_factors


def _build_conditioned_design_for_df(
    fit: Mapping[str, Any],
    scen_df: pl.DataFrame,
    df_fit: pl.DataFrame,
    marginal_factors: Sequence[str],
    display_map: Mapping[str, str],
) -> dict[str, np.ndarray]:
    """Build per-parameter design matrices averaged equally over marginal (unassigned) factor levels."""
    n_scen = scen_df.height
    spec = DIST_SPECS[fit["dist"]]
    if not marginal_factors:
        out: dict[str, np.ndarray] = {}
        for pname in spec.pars:
            eq_m = fit["equations_meta"].get(pname)
            out[pname] = _eval_equation_design(scen_df, eq_m, display_map) if (eq_m and fit["slope_indices_by_param"].get(pname)) else np.zeros((n_scen, 0))
        return out

    # Expand across Cartesian product of marginal factor levels, evaluate design, and average
    factor_lvls = [jasp.factor_levels(df_fit[fv]) for fv in marginal_factors]
    grid_combos = list(itertools.product(*factor_lvls))
    n_g = len(grid_combos)
    exp_cols: dict[str, list[Any]] = {}
    for col in scen_df.columns:
        vals = scen_df[col].to_list()
        exp_cols[col] = [v for v in vals for _ in range(n_g)]
    for fi, fv in enumerate(marginal_factors):
        exp_cols[fv] = [combo[fi] for _ in range(n_scen) for combo in grid_combos]
    exp_df = pl.DataFrame(exp_cols)

    out = {}
    for pname in spec.pars:
        eq_m = fit["equations_meta"].get(pname)
        if eq_m and fit["slope_indices_by_param"].get(pname):
            X_exp = _eval_equation_design(exp_df, eq_m, display_map)
            out[pname] = X_exp.reshape(n_scen, n_g, -1).mean(axis=1)
        else:
            out[pname] = np.zeros((n_scen, 0))
    return out


def _build_population_profiles(
    fit: Mapping[str, Any],
    scen_df: pl.DataFrame,
    df_fit: pl.DataFrame,
    w_fit: np.ndarray,
    assigned_vars: Sequence[str],
    display_map: Mapping[str, str],
) -> list[tuple[dict[str, np.ndarray], np.ndarray]]:
    """Build weighted unique cohort design profiles per scenario for population standardization."""
    spec = DIST_SPECS[fit["dist"]]
    w_norm = w_fit / float(np.sum(w_fit))
    n_fit = df_fit.height
    profiles: list[tuple[dict[str, np.ndarray], np.ndarray]] = []
    for s_i in range(scen_df.height):
        prof_df = df_fit.clone()
        for av in assigned_vars:
            if av in prof_df.columns and av in scen_df.columns:
                val = scen_df[av][s_i]
                prof_df = prof_df.with_columns(pl.lit(val).cast(prof_df[av].dtype).alias(av))
        X_map: dict[str, np.ndarray] = {}
        for pname in spec.pars:
            eq_m = fit["equations_meta"].get(pname)
            if eq_m and fit["slope_indices_by_param"].get(pname):
                X_map[pname] = _eval_equation_design(prof_df, eq_m, display_map)
            else:
                X_map[pname] = np.zeros((n_fit, 0))
        # Deduplicate identical design rows to accelerate population integration
        stacked = np.hstack([X_map[p] for p in spec.pars if X_map[p].shape[1] > 0]) if any(X_map[p].shape[1] > 0 for p in spec.pars) else np.zeros((n_fit, 1))
        rounded = np.round(stacked, 12)
        _, inv = np.unique(rounded, axis=0, return_inverse=True)
        n_u = int(np.max(inv)) + 1
        first_idx = np.zeros(n_u, dtype=np.int64)
        w_u = np.zeros(n_u, dtype=np.float64)
        for row_i, g_i in enumerate(inv):
            if w_u[g_i] == 0.0:
                first_idx[g_i] = row_i
            w_u[g_i] += w_norm[row_i]
        X_u = {p: X_map[p][first_idx, :] for p in spec.pars}
        profiles.append((X_u, w_u / float(np.sum(w_u))))
    return profiles


def _parse_manual_table_input(raw_table: list[Any], var_names: Sequence[str]) -> list[dict[str, str]]:
    """Parse QML BasicThreeButtonTableView (`[{name, values: [...]}]`) OR list of row dicts."""
    if not raw_table:
        return []
    first = unwrap_qml(raw_table[0])
    # Format B: user/test passed row dicts `[{"age": 50, "sex": "1"}, ...]`
    if isinstance(first, dict) and "values" not in first:
        out_rows: list[dict[str, str]] = []
        for item in raw_table:
            d = unwrap_qml(item)
            if isinstance(d, dict):
                out_rows.append({str(k): ("" if v is None else str(v).strip()) for k, v in d.items()})
        return out_rows
    # Format A: QML column-major `[{"name": "data 1", "values": ["45", "60"]}, ...]`
    cols_vals: list[list[str]] = []
    for item in raw_table:
        d = unwrap_qml(item)
        if not isinstance(d, dict):
            continue
        vals = d.get("values", [])
        if not isinstance(vals, list):
            vals = [vals]
        cols_vals.append(["" if v is None else str(unwrap_qml(v)).strip() for v in vals])
    if not cols_vals:
        return []
    n_rows = len(cols_vals[0])
    out_rows = []
    for r_i in range(n_rows):
        row_d: dict[str, str] = {}
        for c_i, vn in enumerate(var_names):
            row_d[vn] = cols_vals[c_i][r_i] if (c_i < len(cols_vals) and r_i < len(cols_vals[c_i])) else ""
        out_rows.append(row_d)
    return out_rows


def _covariate_group_values(
    arr: np.ndarray,
    w: np.ndarray,
    var_label: str,
    opts: ParametricSurvivalOptions,
    custom_vals: Sequence[float] | None,
) -> tuple[list[float], list[str], list[np.ndarray]]:
    """Group a numeric predictor into unique levels, quantile means, or custom values."""
    if custom_vals is not None and len(custom_vals) > 0:
        vals = list(dict.fromkeys(float(v) for v in custom_vals))
        labels = [f"{var_label} = {v:.4g}" for v in vals]
        masks = [np.isclose(arr, v) for v in vals]
        return vals, labels, masks

    uniq = np.unique(arr[np.isfinite(arr)])
    if opts.predictions_assigned_covariate_values_group_unique_levels and len(uniq) <= opts.predictions_assigned_covariate_values_group_unique_levels_limit:
        vals = [float(v) for v in uniq]
        labels = [f"{var_label} = {v:.4g}" for v in vals]
        masks = [arr == v for v in vals]
        return vals, labels, masks

    n_q = max(1, opts.predictions_assigned_covariate_values_quantiles)
    if n_q == 1:
        m = _weighted_mean(arr, w)
        return [m], [f"{var_label} = {m:.4g}"], [np.ones(len(arr), dtype=bool)]
    probs = [i / n_q for i in range(1, n_q)]
    cuts = np.unique(_weighted_quantile(arr, w, probs))
    bins = np.digitize(arr, cuts, right=True)
    vals: list[float] = []
    labels: list[str] = []
    masks: list[np.ndarray] = []
    for b in sorted(np.unique(bins)):
        bm = bins == b
        if np.any(bm):
            m = _weighted_mean(arr[bm], w[bm])
            vals.append(m)
            labels.append(f"{var_label} = {m:.4g}")
            masks.append(bm)
    return vals, labels, masks


# ---------------------------------------------------------------------------
# Probability Paper Plots (4 Canvases, 6 Plotting Positions, Turnbull & KM)
# ---------------------------------------------------------------------------


def _canvas_spec(canvas_name: str, *, time_unit: str | None = None) -> dict[str, Any]:
    c = (canvas_name or "weibull").lower()
    if c == "exponential":
        return {
            "name": "exponential",
            "label": "exponential",
            "log_x": False,
            "x_title": format_time_label("Time", time_unit),
            "y_title": "Failure Probability (exponential scale)",
            "transform": lambda p: -np.log1p(-np.clip(p, 1e-12, 1.0 - 1e-12)),
            "ticks_p": [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99],
        }
    if c in ("lognormal", "log-normal"):
        return {
            "name": "lognormal",
            "label": "log-normal",
            "log_x": True,
            "x_title": format_time_label("Time (log scale)", time_unit),
            "y_title": "Failure Probability (log-normal scale)",
            "transform": lambda p: stats.norm.ppf(np.clip(p, 1e-12, 1.0 - 1e-12)),
            "ticks_p": [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99],
        }
    if c in ("loglogistic", "log-logistic"):
        return {
            "name": "loglogistic",
            "label": "log-logistic",
            "log_x": True,
            "x_title": format_time_label("Time (log scale)", time_unit),
            "y_title": "Failure Probability (log-logistic scale)",
            "transform": lambda p: np.log(np.clip(p, 1e-12, 1.0 - 1e-12) / (1.0 - np.clip(p, 1e-12, 1.0 - 1e-12))),
            "ticks_p": [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99],
        }
    return {
        "name": "weibull",
        "label": "Weibull",
        "log_x": True,
        "x_title": format_time_label("Time (log scale)", time_unit),
        "y_title": "Failure Probability (Weibull scale)",
        "transform": lambda p: np.log(-np.log1p(-np.clip(p, 1e-12, 1.0 - 1e-12))),
        "ticks_p": [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99],
    }


def _empirical_plotting_positions(
    time: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray,
    *,
    method: str,
    rank_adj: str,
    ties: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Classic JASP Johnson / KM rank-adjusted plotting positions."""
    keep = np.isfinite(time) & (time > 0.0) & np.isfinite(event) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(keep):
        return np.array([]), np.array([])
    t_k = time[keep]
    e_k = event[keep].astype(bool)
    w_k = np.maximum(np.round(weights[keep]).astype(np.int64), 1)
    if np.any(w_k > 1):
        t_k = np.repeat(t_k, w_k)
        e_k = np.repeat(e_k, w_k)
    if not np.any(e_k):
        return np.array([]), np.array([])

    # Sort by time ascending, events before censored at ties (matching R order(time, !event))
    order = np.lexsort((~e_k, t_k))
    t_ord = t_k[order]
    e_ord = e_k[order]
    n = len(t_ord)

    if rank_adj == "kaplanMeier":
        adj_ranks: list[float] = []
        fail_times: list[float] = []
        prev = 0.0
        for i in range(n):
            if e_ord[i]:
                cur = 1.0 - ((1.0 - prev) * (n - i - 1) / (n - i))
                adj_ranks.append(cur)
                fail_times.append(float(t_ord[i]))
                prev = cur
        ranks = np.asarray(adj_ranks, dtype=np.float64)
        if len(ranks) > 1 and abs(ranks[-1] - 1.0) < 1e-12:
            ranks[-1] = 1.0 - (1.0 - ranks[-2]) / 10.0
        ranks = ranks * n
        ft = np.asarray(fail_times, dtype=np.float64)
    else:
        # Herd-Johnson reverse-rank adjustment
        adj_ranks = []
        fail_times = []
        prev = 0.0
        for i in range(n):
            if e_ord[i]:
                rev_rank = n - i
                prev = prev + (n + 1.0 - prev) / (rev_rank + 1.0)
                adj_ranks.append(prev)
                fail_times.append(float(t_ord[i]))
        ranks = np.asarray(adj_ranks, dtype=np.float64)
        ft = np.asarray(fail_times, dtype=np.float64)

    if len(ranks) == 0:
        return np.array([]), np.array([])

    # Ties handling
    if ties in ("highest", "lowest", "mean"):
        uniq_t = np.unique(ft)
        agg_r = np.empty(len(uniq_t), dtype=np.float64)
        for idx_u, ut in enumerate(uniq_t):
            r_sub = ranks[ft == ut]
            if ties == "highest":
                agg_r[idx_u] = float(np.max(r_sub))
            elif ties == "lowest":
                agg_r[idx_u] = float(np.min(r_sub))
            else:
                agg_r[idx_u] = 0.5 * (float(np.max(r_sub)) + float(np.min(r_sub)))
        ft = uniq_t
        ranks = agg_r

    if method == "kaplanMeier":
        probs = ranks / float(n)
        if len(probs) > 0 and abs(ranks[-1] - n) < 1e-9:
            probs[-1] = len(ranks) / (float(n) + 0.001)
    elif method == "benard":
        probs = (ranks - 0.3) / (float(n) + 0.4)
    elif method == "hazen":
        probs = (ranks - 0.5) / float(n)
    elif method == "mean":
        probs = ranks / (float(n) + 1.0)
    elif method == "blom":
        probs = (ranks - 0.375) / (float(n) + 0.25)
    else:  # median (exact Beta inverse median ranks)
        a_p = np.clip(ranks, 1e-6, float(n) + 1.0 - 1e-6)
        b_p = np.clip(float(n) - ranks + 1.0, 1e-6, float(n) + 1.0)
        probs = stats.beta.ppf(0.5, a_p, b_p)

    probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return ft, probs


def _make_prob_paper_y_axis(canvas: Mapping[str, Any], show_grid: bool) -> alt.Axis:
    """Build Vega-Lite v6 axis with transformed tick positions and human-readable percentage labels."""
    ticks_p = canvas["ticks_p"]
    ticks_y = [float(canvas["transform"](np.array([p]))[0]) for p in ticks_p]
    # Build Vega expression mapping tick y-coordinate to crisp percentage label
    expr_parts: list[str] = []
    for yv, pv in zip(ticks_y, ticks_p):
        lbl = f"{pv * 100.0:g}%"
        expr_parts.append(f"abs(datum.value - {yv:.6f}) < 0.05 ? '{lbl}'")
    label_expr = " : ".join(expr_parts) + " : ''"
    return alt.Axis(
        title=canvas["y_title"],
        values=ticks_y,
        labelExpr=label_expr,
        grid=show_grid,
    )


def _compute_histogram_bins(values: np.ndarray, rule: str, manual_bins: int) -> np.ndarray:
    """Compute histogram bin edges supporting Sturges, Scott, Doane, FD, and Manual."""
    vals = values[np.isfinite(values)]
    n = len(vals)
    if n < 2:
        v0 = float(vals[0]) if n == 1 else 0.0
        return np.array([v0 - 0.5, v0 + 0.5], dtype=np.float64)
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax <= vmin:
        return np.array([vmin - 0.5, vmax + 0.5], dtype=np.float64)
    span = vmax - vmin
    r = (rule or "fd").lower()
    if r == "manual":
        nb = max(3, min(manual_bins, 200))
    elif r == "sturges":
        nb = max(3, int(math.ceil(math.log2(n) + 1.0)))
    elif r == "scott":
        sd = float(np.std(vals, ddof=1))
        bw = 3.49 * sd * (n ** (-1.0 / 3.0)) if sd > 0 else span / 10.0
        nb = max(3, min(200, int(math.ceil(span / max(bw, 1e-12)))))
    elif r == "doane":
        sd = float(np.std(vals, ddof=0))
        if n > 2 and sd > 0:
            skew = float(np.mean(((vals - np.mean(vals)) / sd) ** 3))
            se_skew = math.sqrt(6.0 * (n - 2.0) / ((n + 1.0) * (n + 3.0)))
            nb = max(3, int(round(1.0 + math.log2(n) + math.log2(1.0 + abs(skew) / se_skew))))
        else:
            nb = max(3, int(math.ceil(math.log2(n) + 1.0)))
    else:  # fd
        q75, q25 = np.percentile(vals, [75, 25])
        iqr = float(q75 - q25)
        bw = 2.0 * iqr * (n ** (-1.0 / 3.0)) if iqr > 0 else span / max(5.0, math.log2(n) + 1.0)
        nb = max(3, min(200, int(math.ceil(span / max(bw, 1e-12)))))
    return np.linspace(vmin, vmax, nb + 1)


def _compute_residuals_for_fit(
    fit: Mapping[str, Any],
    df_fit: pl.DataFrame,
    opts: ParametricSurvivalOptions,
    display_map: Mapping[str, str],
    res_type: str,
) -> np.ndarray:
    """Compute response (`t - E[T]`) or Cox-Snell (`H(t) - H(t_0)`) residuals on fitting rows."""
    if opts.censoring_type == "interval":
        raise ValueError("Residuals are not available for interval-censored data.")
    spec = DIST_SPECS[fit["dist"]]
    n = df_fit.height
    X_map: dict[str, np.ndarray] = {}
    for pname in spec.pars:
        eq_m = fit["equations_meta"].get(pname)
        X_map[pname] = _eval_equation_design(df_fit, eq_m, display_map) if (eq_m and fit["slope_indices_by_param"].get(pname)) else np.zeros((n, 0))
    eta = np.asarray(fit["eta"], dtype=np.float64).reshape(1, -1)
    params = {k: v.ravel() for k, v in _project_params(fit, X_map, eta).items()}

    tu = fit.get("time_unit")
    if opts.censoring_type == "counting":
        t_stop = col_to_float_array(df_fit[opts.interval_end], duration_unit=tu)
        t_start = col_to_float_array(df_fit[opts.interval_start], duration_unit=tu)
    else:
        t_stop = col_to_float_array(df_fit[opts.time_to_event], duration_unit=tu)
        t_start = np.zeros(n, dtype=np.float64)

    if res_type == "response":
        mean_pred = _eval_mean_vec(fit["dist"], params)
        return t_stop - mean_pred
    # Cox-Snell: H(t_stop) - H(t_start)
    _, _, ls_stop = flexsurv_eval(fit["dist"], t_stop, params)
    if opts.censoring_type == "counting":
        _, _, ls_start = flexsurv_eval(fit["dist"], t_start, params)
        return np.maximum(0.0, -(ls_stop - ls_start))
    return np.maximum(0.0, -ls_stop)


def _compute_fitted_summary_vec(
    fit: Mapping[str, Any],
    df_fit: pl.DataFrame,
    display_map: Mapping[str, str],
    kind: str,
) -> np.ndarray:
    spec = DIST_SPECS[fit["dist"]]
    n = df_fit.height
    X_map: dict[str, np.ndarray] = {}
    for pname in spec.pars:
        eq_m = fit["equations_meta"].get(pname)
        X_map[pname] = _eval_equation_design(df_fit, eq_m, display_map) if (eq_m and fit["slope_indices_by_param"].get(pname)) else np.zeros((n, 0))
    eta = np.asarray(fit["eta"], dtype=np.float64).reshape(1, -1)
    params = {k: v.ravel() for k, v in _project_params(fit, X_map, eta).items()}
    if kind == "mean":
        return _eval_mean_vec(fit["dist"], params)
    return _eval_ppf_vec(fit["dist"], np.array(0.5), params)


# ---------------------------------------------------------------------------
# Main Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("ParametricSurvivalAnalysis", options_model=ParametricSurvivalOptions)
def parametric_survival_analysis(
    datasets: dict[str, jasp.Dataset],
    opts: ParametricSurvivalOptions,
) -> jasp.Report:
    report = jasp.Report()
    data = resolve_primary_dataset(datasets)
    pred_data = datasets.get("predictionData") if isinstance(datasets, Mapping) else None

    if data is None:
        return report

    # Check readiness based on censoring type
    c_type = opts.censoring_type
    if c_type == "interval":
        ready = bool(opts.interval_start and opts.interval_end)
    elif c_type == "counting":
        ready = bool(opts.interval_start and opts.interval_end and opts.event_status)
    else:
        ready = bool(opts.time_to_event and opts.event_status)

    if not ready:
        # Emit empty shell tables matching Classic JASP default state
        if opts.model_summary:
            report.table(
                "model_summary",
                "Model Summary",
                columns=[
                    jasp.TableColumn(key="logLik", label="Log Lik.", type="number"),
                    jasp.TableColumn(key="df", label="df", type="int"),
                    jasp.TableColumn(key="aic", label="AIC", type="number"),
                    jasp.TableColumn(key="bic", label="BIC", type="number"),
                ],
                rows=[],
            )
        return report

    # Prepare model specifications & check Eyring restrictions
    try:
        model_specs = _prepare_model_specs(opts)
        for ms in model_specs:
            if _ancillary_uses_eyring(ms):
                raise ValueError("The Eyring preset is available only for the location equation. Choose another transformation for ancillary parameters.")
        uses_eyring = any(_model_uses_eyring(ms) for ms in model_specs)
        distributions, dist_notes = _resolve_distributions(opts, uses_eyring)
    except Exception as exc:
        report.callout("setup_error", str(exc), level="error", title="Specification Error")
        return report

    # Collect all referenced columns and build display-name map (D11-safe!)
    all_pred_vars: list[str] = []
    for ms in model_specs:
        for v in _model_variables(ms):
            if v not in all_pred_vars:
                all_pred_vars.append(v)

    base_cols: list[str] = []
    for c in (
        [opts.time_to_event, opts.event_status, opts.interval_start, opts.interval_end, opts.weights]
        + list(opts.subgroup)
        + list(opts.covariates)
        + list(opts.factors)
        + all_pred_vars
    ):
        if c and c not in base_cols and c in data.columns:
            base_cols.append(c)

    display_map = {c: decode_col(data, c) for c in data.columns}
    factors_set = set(opts.factors)

    # Load minimal columns to determine original row IDs and subgroup levels (preserving Arrow order!)
    df_base = data.select(base_cols).to_polars(include_row_id=True)
    raw_row_ids: list[int] = df_base["__row_id"].to_list()
    row_id_to_orig_idx = {rid: idx for idx, rid in enumerate(raw_row_ids)}

    subgroup_cols = [c for c in opts.subgroup if c and c in df_base.columns]
    subgroup_targets: list[tuple[str, str, tuple[str, ...] | None]] = []
    subgroup_levels_only: list[tuple[str, ...]] = []

    if subgroup_cols:
        # Preserve exact factor level order for subgroup combinations
        per_col_levels = [jasp.factor_levels(df_base[sc]) for sc in subgroup_cols]
        observed_combos: set[tuple[str, ...]] = set()
        col_strs = [col_to_str_list(df_base[sc]) for sc in subgroup_cols]
        for r_i in range(df_base.height):
            tup = tuple(col_strs[c_i][r_i] for c_i in range(len(subgroup_cols)))
            if all(v is not None for v in tup):
                observed_combos.add(tup)  # type: ignore[arg-type]
        for combo in itertools.product(*per_col_levels):
            if combo in observed_combos:
                subgroup_levels_only.append(combo)
        if opts.output_formatting_include_full_dataset_in_subgroup_analysis:
            subgroup_targets.append(("fullDataset", "Full dataset", None))
        for combo in subgroup_levels_only:
            sg_label = " / ".join(combo)
            subgroup_targets.append((f"subgroup_{sg_label}", sg_label, combo))
    else:
        subgroup_targets.append(("fullDataset", "Full dataset", None))

    # Default event indicator if empty
    eff_event_ind = opts.event_indicator
    if c_type != "interval" and not eff_event_ind and opts.event_status in df_base.columns:
        lvls = jasp.factor_levels(df_base[opts.event_status])
        eff_event_ind = lvls[1] if len(lvls) >= 2 else (lvls[0] if lvls else "1")

    time_unit_all = resolve_time_unit_for_columns(
        data,
        df_base,
        *([opts.interval_start, opts.interval_end] if c_type in ("interval", "counting") else [opts.time_to_event]),
    )

    # Censoring Summary Table
    if opts.censoring_summary:
        _build_censoring_summary_table(
            report,
            df_base,
            opts,
            subgroup_cols,
            subgroup_levels_only,
            pred_cols=all_pred_vars,
            factors_set=factors_set,
            event_indicator=eff_event_ind,
            time_unit=time_unit_all,
        )

    # ------------------------------------------------------------------
    # Fit all (subgroup x distribution x model) via per-model @jasp.step
    # Loop OUTSIDE the step for optimal CAS caching!
    # ------------------------------------------------------------------
    all_entries: list[_FitEntry] = []
    for sg_key, sg_label, sg_tuple in subgroup_targets:
        for dist in distributions:
            try:
                fixed_b = _parse_fixed_baseline_params(opts, dist)
            except Exception as exc:
                for m_idx, ms in enumerate(model_specs):
                    all_entries.append(_FitEntry(
                        sg_key, sg_label, sg_tuple, dist, FLEXSURV_DISPLAY_NAMES[dist],
                        m_idx, ms["name"], ms["title"], ms, None, str(exc),
                    ))
                continue
            fixed_b_tuple = tuple(sorted(fixed_b.items()))
            for m_idx, ms in enumerate(model_specs):
                m_vars = _model_variables(ms)
                step_cols = list(dict.fromkeys(
                    ([opts.time_to_event] if c_type in ("right", "left") and opts.time_to_event else [])
                    + ([opts.interval_start, opts.interval_end] if c_type in ("interval", "counting") else [])
                    + ([opts.event_status] if c_type != "interval" and opts.event_status else [])
                    + ([opts.weights] if opts.weights else [])
                    + subgroup_cols
                    + m_vars
                ))
                step_cols = [c for c in step_cols if c in data.columns]
                view = data.select(step_cols)
                cache_spec = _serialize_model_spec_for_cache(ms, dist)
                disp_items = tuple((c, display_map[c]) for c in step_cols)
                factors_used = tuple(sorted(f for f in factors_set if f in step_cols))
                try:
                    fit_res = _fit_parametric_model_step(
                        view=view,
                        dist=dist,
                        censoring_type=c_type,
                        time_col=opts.time_to_event if c_type in ("right", "left") else "",
                        event_col=opts.event_status if c_type != "interval" else "",
                        event_indicator=eff_event_ind,
                        start_col=opts.interval_start if c_type in ("interval", "counting") else "",
                        end_col=opts.interval_end if c_type in ("interval", "counting") else "",
                        weights_col=opts.weights,
                        subgroup_cols=tuple(subgroup_cols),
                        subgroup_target=sg_tuple,
                        factors_tuple=factors_used,
                        display_items=disp_items,
                        model_cache_spec=cache_spec,
                        fixed_baselines=fixed_b_tuple,
                    )
                    all_entries.append(_FitEntry(
                        sg_key, sg_label, sg_tuple, dist, FLEXSURV_DISPLAY_NAMES[dist],
                        m_idx, ms["name"], ms["title"], ms, fit_res, None,
                    ))
                except Exception as exc:
                    all_entries.append(_FitEntry(
                        sg_key, sg_label, sg_tuple, dist, FLEXSURV_DISPLAY_NAMES[dist],
                        m_idx, ms["name"], ms["title"], ms, None, str(exc),
                    ))

    selected_entries = _select_entries(all_entries, opts)
    multi_dists = len(distributions) > 1
    multi_models = len(model_specs) > 1
    has_subgroups = bool(subgroup_cols)
    always_info = opts.output_formatting_always_display_model_information

    # Helper to reconstruct fitting DataFrame for a given fit entry
    def _df_for_entry(entry: _FitEntry) -> tuple[pl.DataFrame, np.ndarray]:
        assert entry.fit is not None
        rids = entry.fit["kept_row_ids"]
        orig_idxs = [row_id_to_orig_idx[r] for r in rids]
        sub_df = df_base[orig_idxs]
        w = col_to_float_array(sub_df[opts.weights]) if opts.weights else np.ones(sub_df.height, dtype=np.float64)
        return sub_df, w

    # Shared simulation RNG & joint-draw cache across all outputs in this run
    sim_rng = np.random.default_rng(opts.seed if opts.set_seed else 1)
    draw_cache: dict[str, np.ndarray] = {}

    def _draw_key(entry: _FitEntry) -> str:
        return f"{entry.subgroup_key}|{entry.dist}|{entry.model_id}"

    # ------------------------------------------------------------------
    # 1. Model Summary Table
    # ------------------------------------------------------------------
    if opts.model_summary:
        # Group summary rows by subgroup (and optionally by distribution if not comparing across)
        compare_across = opts.output_formatting_compare_models_across_distributions or (not multi_models)
        groups_summary: list[tuple[str, list[_FitEntry]]] = []
        if has_subgroups and (multi_dists or multi_models):
            for sg_key, sg_label, _ in subgroup_targets:
                sg_e = [e for e in all_entries if e.subgroup_key == sg_key]
                if (not compare_across) and multi_dists and multi_models:
                    for d in distributions:
                        groups_summary.append((f"{sg_label} | {FLEXSURV_DISPLAY_NAMES[d]}", [e for e in sg_e if e.dist == d]))
                else:
                    groups_summary.append((sg_label, sg_e))
        elif (not compare_across) and multi_dists and multi_models:
            for d in distributions:
                groups_summary.append((FLEXSURV_DISPLAY_NAMES[d], [e for e in all_entries if e.dist == d]))
        else:
            groups_summary.append(("Model Summary", all_entries))

        for g_idx, (g_title, g_entries) in enumerate(groups_summary):
            compare_models = len(g_entries) > 1 and len({e.subgroup_key for e in g_entries}) == 1
            show_sub = has_subgroups and (not multi_dists and not multi_models or always_info)
            show_dist = always_info or multi_dists
            show_mod = always_info or multi_models

            cols: list[jasp.TableColumn] = []
            if show_sub:
                cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
            if show_dist:
                cols.append(jasp.TableColumn(key="distribution", label="Distribution", type="string"))
            if show_mod:
                cols.append(jasp.TableColumn(key="model", label="Model", type="string"))
            cols.extend([
                jasp.TableColumn(key="logLik", label="Log Lik.", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="aic", label="AIC", type="number"),
                jasp.TableColumn(key="bic", label="BIC", type="number"),
            ])
            if opts.model_summary_aic_weights and compare_models:
                cols.append(jasp.TableColumn(key="deltaAic", label="ΔAIC", type="number"))
                cols.append(jasp.TableColumn(key="aicWeight", label="AIC Weight", type="number"))
            if opts.model_summary_bic_weights and compare_models:
                cols.append(jasp.TableColumn(key="deltaBic", label="ΔBIC", type="number"))
                cols.append(jasp.TableColumn(key="bicWeight", label="BIC Weight", type="number"))
            if opts.model_summary_rank_models and compare_models:
                cols.append(jasp.TableColumn(key="rank", label="Rank", type="int"))

            aics = [e.fit["aic"] if e.fit is not None else None for e in g_entries]
            bics = [e.fit["bic"] if e.fit is not None else None for e in g_entries]
            fin_aics = [v for v in aics if v is not None and math.isfinite(v)]
            fin_bics = [v for v in bics if v is not None and math.isfinite(v)]
            min_aic = min(fin_aics) if fin_aics else None
            min_bic = min(fin_bics) if fin_bics else None
            aic_w = _ic_weights(aics)
            bic_w = _ic_weights(bics)

            rows: list[dict[str, Any]] = []
            for i_e, e in enumerate(g_entries):
                row: dict[str, Any] = {}
                if show_sub:
                    row["subgroup"] = e.subgroup_label
                if show_dist:
                    row["distribution"] = e.dist_label
                if show_mod:
                    row["model"] = e.model_title
                if e.fit is not None:
                    row["logLik"] = safe_float(e.fit["loglik"])
                    row["df"] = int(e.fit["npars"])
                    row["aic"] = safe_float(e.fit["aic"])
                    row["bic"] = safe_float(e.fit["bic"])
                else:
                    row["logLik"] = None
                    row["df"] = None
                    row["aic"] = None
                    row["bic"] = None
                if opts.model_summary_aic_weights and compare_models:
                    row["deltaAic"] = (row["aic"] - min_aic) if (row["aic"] is not None and min_aic is not None) else None
                    row["aicWeight"] = safe_float(aic_w[i_e])
                if opts.model_summary_bic_weights and compare_models:
                    row["deltaBic"] = (row["bic"] - min_bic) if (row["bic"] is not None and min_bic is not None) else None
                    row["bicWeight"] = safe_float(bic_w[i_e])
                rows.append(row)

            if opts.model_summary_rank_models and compare_models:
                rk_by = opts.model_summary_rank_models_by
                rev = rk_by == "logLik"
                def _sort_key(r: dict[str, Any]) -> tuple[int, float]:
                    v = r.get(rk_by)
                    if v is None or not math.isfinite(v):
                        return (1, 0.0)
                    return (0, -v if rev else v)
                rows.sort(key=_sort_key)
                for rk_i, r in enumerate(rows, start=1):
                    r["rank"] = rk_i if (r.get(rk_by) is not None and math.isfinite(r[rk_by])) else None

            fns: list[jasp.Footnote] = []
            for dn_i, dn in enumerate(dist_notes):
                fns.append(jasp.Footnote(id=f"fn_dn_{g_idx}_{dn_i}", text=dn))
            if opts.distribution in ("bestAic", "bestBic") and compare_models and rows:
                crit = "aic" if opts.distribution == "bestAic" else "bic"
                valid_r = [r for r in rows if r.get(crit) is not None]
                if valid_r:
                    best_r = min(valid_r, key=lambda r: r[crit])
                    if "distribution" in best_r:
                        fns.append(jasp.Footnote(
                            id=f"fn_best_{g_idx}",
                            text=f"All following output is based on the best fitting {best_r['distribution']} distribution.",
                        ))
            for err_i, e in enumerate(g_entries):
                if e.error:
                    fns.append(jasp.Footnote(
                        id=f"fn_err_{g_idx}_{err_i}",
                        text=f"Error ({e.dist_label} {e.model_title}): {e.error}",
                    ))
                elif e.fit and e.fit.get("warnings"):
                    for w_i, wm in enumerate(e.fit["warnings"]):
                        fns.append(jasp.Footnote(
                            id=f"fn_warn_{g_idx}_{err_i}_{w_i}",
                            text=f"{e.dist_label} ({e.model_title}): {wm}",
                        ))
            first_ok = next((e for e in g_entries if e.fit is not None), None)
            if first_ok and first_ok.fit and first_ok.fit["n_omitted"] > 0:
                fns.append(jasp.Footnote(
                    id=f"fn_miss_{g_idx}",
                    text=f"{first_ok.fit['n_omitted']} observations omitted due to missing values.",
                ))

            tbl_id = "model_summary" if len(groups_summary) == 1 else _node_id(f"model_summary_{g_idx}_{g_title}")
            tbl_title = "Model Summary" if len(groups_summary) == 1 else f"Model Summary ({g_title})"
            report.table(tbl_id, tbl_title, columns=cols, rows=rows, footnotes=fns)

    # ------------------------------------------------------------------
    # 2. Sequential Model Comparison Table (Likelihood Ratio Test)
    # ------------------------------------------------------------------
    if opts.sequential_model_comparison and multi_models:
        seq_entries = _select_entries(all_entries, opts, by_distribution=True)
        cols = []
        if has_subgroups:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        if multi_dists or always_info:
            cols.append(jasp.TableColumn(key="distribution", label="Distribution", type="string"))
        cols.extend([
            jasp.TableColumn(key="model0", label="H₀", type="string"),
            jasp.TableColumn(key="model1", label="H₁", type="string"),
            jasp.TableColumn(key="chi2", label="χ²", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ])
        rows = []
        any_non_nested = False
        for i_s in range(len(seq_entries) - 1):
            e0, e1 = seq_entries[i_s], seq_entries[i_s + 1]
            if e0.subgroup_key != e1.subgroup_key or e0.dist != e1.dist:
                continue
            r: dict[str, Any] = {"model0": e0.model_title, "model1": e1.model_title}
            if has_subgroups:
                r["subgroup"] = e0.subgroup_label
            if multi_dists or always_info:
                r["distribution"] = e0.dist_label
            if e0.fit is not None and e1.fit is not None:
                df_lrt = int(e1.fit["npars"] - e0.fit["npars"])
                sub_df0, _ = _df_for_entry(e0)
                nested = _models_are_nested(e0, e1, sub_df0, display_map)
                if nested and df_lrt > 0:
                    chi2 = max(0.0, 2.0 * (e1.fit["loglik"] - e0.fit["loglik"]))
                    pval = float(stats.chi2.sf(chi2, df_lrt))
                    r["chi2"], r["df"], r["pValue"] = chi2, df_lrt, pval
                else:
                    any_non_nested = True
                    r["chi2"], r["df"], r["pValue"] = None, df_lrt, None
            else:
                r["chi2"], r["df"], r["pValue"] = None, None, None
            rows.append(r)

        fns = [jasp.Footnote(id="fn_lrt", text="Likelihood ratio test for nested models based on χ² distribution.")]
        if any_non_nested:
            fns.append(jasp.Footnote(
                id="fn_nonnested",
                text="A likelihood-ratio test is reported only when the second model extends the first model. Compare non-nested models using AIC or BIC.",
            ))
        report.table("sequential_model_comparison", "Sequential Model Comparison", columns=cols, rows=rows, footnotes=fns)

    # ------------------------------------------------------------------
    # 3. Coefficients Summary Table
    # ------------------------------------------------------------------
    if opts.coefficients and selected_entries:
        any_reg = any(
            e.fit is not None and any(e.fit["is_reg"]) for e in selected_entries
        )
        show_sub = has_subgroups
        show_dist = always_info or (opts.distribution == "all" and multi_dists)
        show_mod = always_info or (multi_models and opts.interpret_model == "all")

        cols = []
        if show_sub:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        if show_dist:
            cols.append(jasp.TableColumn(key="distribution", label="Distribution", type="string"))
        if show_mod:
            cols.append(jasp.TableColumn(key="model", label="Model", type="string"))
        cols.extend([
            jasp.TableColumn(key="coefficient", label="", type="string"),
            jasp.TableColumn(key="est", label="Estimate", type="number"),
            jasp.TableColumn(key="se", label="Standard Error", type="number"),
        ])
        if opts.coefficients_confidence_intervals:
            _add_bound_columns(
                cols,
                opts.coefficients_confidence_intervals_level,
                opts.confidence_interval_bounds,
            )
        if any_reg:
            cols.append(jasp.TableColumn(key="z", label="z", type="number"))
            cols.append(jasp.TableColumn(key="pValue", label="p", type="pvalue"))
            cols.append(jasp.TableColumn(key="expEst", label="exp(Estimate)", type="number"))

        ci_level = opts.coefficients_confidence_intervals_level
        ci_dir = opts.confidence_interval_bounds
        z_crit = float(stats.norm.ppf((1.0 + ci_level) / 2.0 if ci_dir == "twoSided" else ci_level))

        rows = []
        link_notes: list[str] = []
        any_user_fixed = False
        any_structural = False
        prev_sub, prev_dist, prev_mod = None, None, None

        for e in selected_entries:
            if e.fit is None:
                continue
            f = e.fit
            spec = DIST_SPECS[e.dist]
            eta = np.asarray(f["eta"], dtype=np.float64)
            free_idx: list[int] = f["free_idx"]
            fixed_set = set(f["fixed_idx"])
            if f["user_fixed_idx"]:
                any_user_fixed = True
            if f["structural_idx"]:
                any_structural = True

            # Extract link-scale SEs from covariance diagonal
            se_link = np.full(len(eta), np.nan, dtype=np.float64)
            if f["cov"] and free_idx:
                V = np.asarray(f["cov"], dtype=np.float64)
                if V.shape == (len(free_idx), len(free_idx)):
                    d_v = np.diag(V)
                    for pos, gi in enumerate(free_idx):
                        if d_v[pos] > 0.0 and math.isfinite(d_v[pos]):
                            se_link[gi] = math.sqrt(float(d_v[pos]))

            # Record link footnotes
            for pname, ptrans in zip(spec.pars, spec.transforms):
                if f["slope_indices_by_param"].get(pname):
                    msg = f"Regression coefficients for {pname} act on its {ptrans} link."
                    if msg not in link_notes:
                        link_notes.append(msg)

            for i_p, p_lbl in enumerate(f["param_names"]):
                is_r = bool(f["is_reg"][i_p])
                native_p = f["param_of_coef"][i_p]
                disp_lbl = p_lbl
                if is_r and opts.model_ancillary_parameter_regression:
                    disp_lbl = f"[{native_p}] {p_lbl}"

                if not is_r:
                    ptrans = spec.transforms[i_p]
                    est_val = float(_inv_link(eta[i_p], ptrans))
                    if i_p in fixed_set or not math.isfinite(se_link[i_p]):
                        se_val = None
                        lo_val = None
                        hi_val = None
                    else:
                        if ptrans == "log":
                            se_val = est_val * float(se_link[i_p])
                            lo_val = math.exp(np.clip(eta[i_p] - z_crit * se_link[i_p], -700.0, 700.0)) if ci_dir != "upper" else None
                            hi_val = math.exp(np.clip(eta[i_p] + z_crit * se_link[i_p], -700.0, 700.0)) if ci_dir != "lower" else None
                        else:
                            se_val = float(se_link[i_p])
                            lo_val = float(eta[i_p] - z_crit * se_link[i_p]) if ci_dir != "upper" else None
                            hi_val = float(eta[i_p] + z_crit * se_link[i_p]) if ci_dir != "lower" else None
                    z_val = None
                    p_val = None
                    exp_est = None
                else:
                    est_val = float(eta[i_p])
                    if i_p in fixed_set or not math.isfinite(se_link[i_p]):
                        se_val = None
                        lo_val = None
                        hi_val = None
                        z_val = None
                        p_val = None
                    else:
                        se_val = float(se_link[i_p])
                        lo_val = float(est_val - z_crit * se_val) if ci_dir != "upper" else None
                        hi_val = float(est_val + z_crit * se_val) if ci_dir != "lower" else None
                        z_val = float(est_val / se_val) if se_val > 0.0 else None
                        p_val = float(2.0 * stats.norm.sf(abs(z_val))) if z_val is not None else None
                    if est_val > 709.0:
                        exp_est = float("inf")
                    elif est_val < -745.0:
                        exp_est = 0.0
                    else:
                        exp_est = math.exp(est_val)

                row: dict[str, Any] = {}
                if show_sub:
                    row["subgroup"] = e.subgroup_label if (e.subgroup_label != prev_sub or i_p == 0 and e.subgroup_label != prev_sub) else None
                if show_dist:
                    row["distribution"] = e.dist_label if (i_p == 0) else None
                if show_mod:
                    row["model"] = e.model_title if (i_p == 0) else None
                if i_p == 0:
                    prev_sub, prev_dist, prev_mod = e.subgroup_label, e.dist_label, e.model_title
                row["coefficient"] = disp_lbl
                row["est"] = safe_float(est_val)
                row["se"] = safe_float(se_val)
                if opts.coefficients_confidence_intervals:
                    if ci_dir != "upper":
                        row["lower"] = safe_float(lo_val)
                    if ci_dir != "lower":
                        row["upper"] = safe_float(hi_val)
                if any_reg:
                    row["z"] = safe_float(z_val)
                    row["pValue"] = safe_float(p_val)
                    row["expEst"] = safe_float(exp_est)
                rows.append(row)

        fns = []
        if any_reg:
            fns.append(jasp.Footnote(id="fn_wald", text="P-values are based on a Wald test. exp(Estimate) gives the multiplicative factor on the parameter (Time Ratio for AFT scale/log-location models; Hazard Ratio for rate models)."))
        for li, ln in enumerate(link_notes):
            fns.append(jasp.Footnote(id=f"fn_link_{li}", text=ln))
        if any_user_fixed:
            fns.append(jasp.Footnote(id="fn_fixed", text="Fixed parameters are specified by the user; their standard errors and confidence intervals are not estimated."))
        if any_structural:
            fns.append(jasp.Footnote(id="fn_eyring", text="Eyring log-temperature coefficients are fixed by the preset; their standard errors and confidence intervals are not estimated."))
        if opts.distribution in ("bestAic", "bestBic") and multi_dists and selected_entries:
            fns.append(jasp.Footnote(id="fn_sel_dist", text=f"Results are based on {selected_entries[0].dist_label} distribution which was the best fitting distribution."))

        report.table("coefficients_summary", "Coefficients Summary", columns=cols, rows=rows, footnotes=fns)

    # ------------------------------------------------------------------
    # 4. Coefficients Covariance Matrix Table
    # ------------------------------------------------------------------
    if opts.coefficients_covariance_matrix:
        for idx_e, e in enumerate(selected_entries):
            if e.fit is None:
                continue
            f = e.fit
            p_names: list[str] = f["param_names"]
            n_tot = len(p_names)
            full_cov = np.zeros((n_tot, n_tot), dtype=np.float64)
            free_idx = f["free_idx"]
            if f["cov"] and free_idx:
                V = np.asarray(f["cov"], dtype=np.float64)
                if V.shape == (len(free_idx), len(free_idx)):
                    for r_pos, r_gi in enumerate(free_idx):
                        for c_pos, c_gi in enumerate(free_idx):
                            full_cov[r_gi, c_gi] = V[r_pos, c_pos]
            elif free_idx:
                for r_gi in free_idx:
                    for c_gi in free_idx:
                        full_cov[r_gi, c_gi] = np.nan

            cols = [jasp.TableColumn(key="coefficient", label="", type="string")]
            for c_i, c_lbl in enumerate(p_names):
                cols.append(jasp.TableColumn(key=f"c_{c_i}", label=c_lbl, type="number"))
            rows = []
            for r_i, r_lbl in enumerate(p_names):
                row: dict[str, Any] = {"coefficient": r_lbl}
                for c_i in range(n_tot):
                    row[f"c_{c_i}"] = safe_float(full_cov[r_i, c_i])
                rows.append(row)

            suffix = "" if len(selected_entries) == 1 else f" ({e.dist_label} | {e.model_title})"
            if has_subgroups:
                suffix = f" ({e.subgroup_label}{(' | ' + e.dist_label) if multi_dists else ''})"
            tid = "coefficients_covariance_matrix" if len(selected_entries) == 1 else _node_id(f"cov_{idx_e}_{e.subgroup_key}_{e.dist}_{e.model_id}")
            report.table(
                tid,
                f"Coefficients Covariance Matrix{suffix}",
                columns=cols,
                rows=rows,
                footnotes=[jasp.Footnote(
                    id=_node_id(f"fn_cov_{idx_e}"),
                    text="The covariance matrix uses the estimation scale: positive distribution parameters are log-transformed.",
                )],
            )

    # ------------------------------------------------------------------
    # 5. Fitted Model Equations Table
    # ------------------------------------------------------------------
    if opts.fitted_model_equation and selected_entries:
        dec = max(0, min(15, opts.fitted_model_equation_decimals))
        uniq_dists = list(dict.fromkeys(e.dist for e in selected_entries))
        numbered = len(uniq_dists) > 1
        max_pars = max(len(DIST_SPECS[d].pars) for d in uniq_dists) if uniq_dists else 1
        cols = []
        if has_subgroups:
            cols.append(jasp.TableColumn(key="subgroup", label="Subgroup", type="string"))
        if multi_dists or always_info:
            cols.append(jasp.TableColumn(key="distribution", label="Distribution", type="string"))
        cols.append(jasp.TableColumn(key="model", label="Model", type="string"))
        if numbered:
            for pi in range(1, max_pars + 1):
                cols.append(jasp.TableColumn(key=f"parameter{pi}", label=f"Parameter {pi}", type="string"))
        else:
            for pname in DIST_SPECS[uniq_dists[0]].pars:
                cols.append(jasp.TableColumn(key=pname, label=pname, type="string"))

        rows = []
        for e in selected_entries:
            if e.fit is None:
                continue
            r: dict[str, Any] = {"model": e.model_title}
            if has_subgroups:
                r["subgroup"] = e.subgroup_label
            if multi_dists or always_info:
                r["distribution"] = e.dist_label
            spec = DIST_SPECS[e.dist]
            for pi, pname in enumerate(spec.pars, start=1):
                col_k = f"parameter{pi}" if numbered else pname
                r[col_k] = _format_parameter_equation(e.fit, pname, dec)
            if numbered:
                for pi in range(len(spec.pars) + 1, max_pars + 1):
                    r[f"parameter{pi}"] = None
            rows.append(r)

        report.table("fitted_model_equations", "Fitted Model Equations", columns=cols, rows=rows)

    # ------------------------------------------------------------------
    # 6. Predictions (Variables Grid / Contour / Manual / Dataset / NEO predictionData)
    # ------------------------------------------------------------------
    valid_selected = [e for e in selected_entries if e.fit is not None]
    custom_export_records: list[dict[str, Any]] = []

    if valid_selected:
        _run_predictions(
            report=report,
            entries=valid_selected,
            opts=opts,
            df_base=df_base,
            pred_data=pred_data,
            data_primary=data,
            factors_set=factors_set,
            subgroup_cols=subgroup_cols,
            display_map=display_map,
            df_for_entry=_df_for_entry,
            sim_rng=sim_rng,
            draw_cache=draw_cache,
            draw_key_fn=_draw_key,
            custom_export_records=custom_export_records,
            raw_row_ids=raw_row_ids,
        )

    # ------------------------------------------------------------------
    # 7. Diagnostics (Residuals, Density Plot, Probability Plot)
    # ------------------------------------------------------------------
    if valid_selected:
        _run_diagnostics(
            report=report,
            entries=valid_selected,
            opts=opts,
            factors_set=factors_set,
            display_map=display_map,
            df_for_entry=_df_for_entry,
            sim_rng=sim_rng,
            draw_cache=draw_cache,
            draw_key_fn=_draw_key,
        )

    # ------------------------------------------------------------------
    # 8. NEO `output_column` Exports (SurvivalExport.qml + Custom Dataset Predictions)
    # ------------------------------------------------------------------
    export_specs: list[dict[str, Any]] = []
    any_std_export = (
        opts.export_residuals_response
        or opts.export_residuals_cox_snell
        or opts.export_fitted_values_mean_survival_time
        or opts.export_fitted_values_median_survival_time
    )

    if any_std_export and valid_selected:
        multi_exp = len(valid_selected) > 1
        user_prefix = opts.export_column_prefix.strip()
        for e in valid_selected:
            assert e.fit is not None
            df_fit, _ = _df_for_entry(e)
            kept_orig_idx = [row_id_to_orig_idx[rid] for rid in e.fit["kept_row_ids"]]
            prefix_parts: list[str] = []
            if user_prefix:
                prefix_parts.append(user_prefix)
            if multi_exp:
                code = f"{FLEXSURV_SHORT_CODES[e.dist]}-M{e.model_idx + 1}"
                if has_subgroups:
                    code += "-All" if e.subgroup_tuple is None else f"-G-{e.subgroup_label}"
                prefix_parts.append(code)
            pfx = (": ".join(prefix_parts) + ": ") if prefix_parts else ""

            if opts.export_fitted_values_mean_survival_time:
                vals = _compute_fitted_summary_vec(e.fit, df_fit, display_map, "mean")
                export_specs.append({"name": f"{pfx}Fitted mean survival time", "values": vals.tolist(), "type": "scale", "kept": kept_orig_idx})
            if opts.export_fitted_values_median_survival_time:
                vals = _compute_fitted_summary_vec(e.fit, df_fit, display_map, "median")
                export_specs.append({"name": f"{pfx}Fitted median survival time", "values": vals.tolist(), "type": "scale", "kept": kept_orig_idx})
            if opts.export_residuals_response and c_type != "interval":
                vals = _compute_residuals_for_fit(e.fit, df_fit, opts, display_map, "response")
                export_specs.append({"name": f"{pfx}Response residual", "values": vals.tolist(), "type": "scale", "kept": kept_orig_idx})
            if opts.export_residuals_cox_snell and c_type != "interval":
                vals = _compute_residuals_for_fit(e.fit, df_fit, opts, display_map, "coxSnell")
                export_specs.append({"name": f"{pfx}Cox-Snell residual", "values": vals.tolist(), "type": "scale", "kept": kept_orig_idx})

    export_specs.extend(custom_export_records)
    if export_specs:
        # Emit each export record aligned to original raw_row_ids via _common.emit_aligned_output_columns
        warn_msgs: list[str] = []
        # Group by identical kept index list or emit individually cleanly
        for rec in export_specs:
            msgs = emit_aligned_output_columns(
                report=report,
                target_dataset=data,
                raw_row_ids=raw_row_ids,
                kept_indices=rec["kept"],
                columns=[{"name": rec["name"], "values": rec["values"], "type": rec["type"]}],
            )
            warn_msgs.extend(msgs)
        if warn_msgs:
            report.callout("export_warnings", "\n".join(dict.fromkeys(warn_msgs)), level="warning", title="Export Notice")

    return report


# ---------------------------------------------------------------------------
# Predictions Orchestration (Variables, Contours, Manual, Dataset, predictionData)
# ---------------------------------------------------------------------------


def _selected_prediction_measures(opts: ParametricSurvivalOptions) -> list[tuple[str, str, str]]:
    """Return list of `(measure_id, eval_type, title)` for requested outcomes."""
    out: list[tuple[str, str, str]] = []
    if opts.predictions_outcome_survival_time:
        if opts.predictions_lifetime_percentiles:
            out.append(("survivalTime", "quantile", "Predicted Survival Time"))
        if opts.predictions_lifetime_median:
            out.append(("medianSurvivalTime", "median", "Median Survival Time"))
        if opts.predictions_lifetime_mean:
            out.append(("meanSurvivalTime", "mean", "Mean Survival Time"))
    if opts.predictions_outcome_time_ratio and opts.predictions_predict_for == "variables":
        if opts.predictions_lifetime_percentiles:
            out.append(("timeRatio", "quantile", "Time Ratio"))
        if opts.predictions_lifetime_median:
            out.append(("timeRatioMedian", "median", "Median Time Ratio"))
        if opts.predictions_lifetime_mean:
            out.append(("timeRatioMean", "mean", "Mean Time Ratio"))
    if opts.predictions_outcome_relative_survival_time and opts.predictions_predict_for == "variables":
        if opts.predictions_lifetime_percentiles:
            out.append(("relativeSurvivalTime", "quantile", "Acceleration Factor"))
        if opts.predictions_lifetime_median:
            out.append(("relativeMedianSurvivalTime", "median", "Median Acceleration Factor"))
        if opts.predictions_lifetime_mean:
            out.append(("relativeMeanSurvivalTime", "mean", "Mean Acceleration Factor"))
    if opts.predictions_outcome_survival_probability:
        out.append(("survivalProbability", "survival", "Predicted Survival Probability"))
    if opts.predictions_outcome_failure_probability:
        out.append(("failureProbability", "failure", "Predicted Failure Probability"))
    if opts.predictions_outcome_hazard:
        out.append(("hazard", "hazard", "Predicted Hazard"))
    if opts.predictions_outcome_cumulative_hazard:
        out.append(("cumulativeHazard", "cumhaz", "Predicted Cumulative Hazard"))
    if opts.predictions_outcome_restricted_mean_survival_time:
        out.append(("restrictedMeanSurvivalTime", "rmst", "Predicted Restricted Mean Survival Time"))
    return out


def _is_ratio_measure(mid: str) -> bool:
    return mid in (
        "timeRatio", "timeRatioMedian", "timeRatioMean",
        "relativeSurvivalTime", "relativeMedianSurvivalTime", "relativeMeanSurvivalTime",
    )


def _run_predictions(
    *,
    report: jasp.Report,
    entries: list[_FitEntry],
    opts: ParametricSurvivalOptions,
    df_base: pl.DataFrame,
    pred_data: jasp.Dataset | None,
    data_primary: jasp.Dataset,
    factors_set: set[str],
    subgroup_cols: list[str],
    display_map: Mapping[str, str],
    df_for_entry,
    sim_rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    draw_key_fn,
    custom_export_records: list[dict[str, Any]],
    raw_row_ids: list[int],
) -> None:
    measures = _selected_prediction_measures(opts)
    if not measures:
        return
    need_plot = opts.predictions_output_plot
    need_table = opts.predictions_output_table
    need_export = opts.predictions_predict_for == "dataset" and opts.predictions_output_export_predictions_to_dataset
    if not (need_plot or need_table or need_export):
        return

    mode = opts.predictions_predict_for
    if mode in ("manual", "dataset", "csv"):
        _run_custom_predictions(
            report=report,
            entries=entries,
            measures=measures,
            opts=opts,
            df_base=df_base,
            pred_data=pred_data,
            data_primary=data_primary,
            factors_set=factors_set,
            subgroup_cols=subgroup_cols,
            display_map=display_map,
            df_for_entry=df_for_entry,
            sim_rng=sim_rng,
            draw_cache=draw_cache,
            draw_key_fn=draw_key_fn,
            custom_export_records=custom_export_records,
            raw_row_ids=raw_row_ids,
        )
        return

    # Mode == "variables"
    if opts.predictions_output_plot_type == "contour":
        _run_contour_predictions(
            report=report,
            entries=entries,
            measures=measures,
            opts=opts,
            factors_set=factors_set,
            display_map=display_map,
            df_for_entry=df_for_entry,
            sim_rng=sim_rng,
            draw_cache=draw_cache,
            draw_key_fn=draw_key_fn,
        )
        return

    _run_variable_grid_predictions(
        report=report,
        entries=entries,
        measures=measures,
        opts=opts,
        factors_set=factors_set,
        display_map=display_map,
        df_for_entry=df_for_entry,
        sim_rng=sim_rng,
        draw_cache=draw_cache,
        draw_key_fn=draw_key_fn,
    )


def _run_variable_grid_predictions(
    *,
    report: jasp.Report,
    entries: list[_FitEntry],
    measures: list[tuple[str, str, str]],
    opts: ParametricSurvivalOptions,
    factors_set: set[str],
    display_map: Mapping[str, str],
    df_for_entry,
    sim_rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    draw_key_fn,
) -> None:
    time_id = opts.predictions_lifetime_time_id or "Lifetime / Time"
    x_vars = list(opts.predictions_x_axis_variables)
    line_vars = [v for v in opts.predictions_separate_lines if v != time_id]
    panel_vars = [v for v in opts.predictions_separate_plots if v != time_id]

    # Automatic default roles matching QML ParametricPredictionRoles: x = time, lines = factors
    if not x_vars:
        x_vars = [time_id]
        if opts.predictions_roles_automatic and not line_vars and not panel_vars:
            used_model_vars = list(dict.fromkeys(v for e in entries for v in _model_variables(e.model_spec)))
            line_vars = [v for v in used_model_vars if v in factors_set]

    time_axis = len(x_vars) == 1 and x_vars[0] == time_id
    B = max(100, min(opts.confidence_interval_simulation_draws, 50_000))
    ci_on = opts.predictions_display_confidence_intervals
    ci_lvl = opts.predictions_display_confidence_intervals_level
    ci_dir = opts.confidence_interval_bounds
    start_t = opts.predictions_conditional_time

    # Parse custom unassigned reference values if any
    unassigned_custom: dict[str, str] = {}
    if opts.predictions_unassigned_reference_values == "custom" and opts.predictions_unassigned_reference_values_custom_values:
        all_mv = list(dict.fromkeys(v for e in entries for v in _model_variables(e.model_spec)))
        used_v = set(v for v in x_vars + line_vars + panel_vars if v != time_id)
        unassigned_v = [v for v in all_mv if v not in used_v]
        parsed_u = _parse_manual_table_input(opts.predictions_unassigned_reference_values_custom_values, unassigned_v)
        if parsed_u:
            unassigned_custom = parsed_u[0]

    # Parse custom assigned covariate values if any
    assigned_custom: dict[str, list[float]] = {}
    if opts.predictions_assigned_covariate_values == "custom" and opts.predictions_assigned_covariate_values_custom_values:
        assigned_covs = [v for v in line_vars + panel_vars if v not in factors_set]
        parsed_a = _parse_manual_table_input(opts.predictions_assigned_covariate_values_custom_values, assigned_covs)
        for v in assigned_covs:
            vals_v: list[float] = []
            for row_d in parsed_a:
                txt = row_d.get(v, "").strip()
                if txt:
                    vals_v.append(eval_numeric_expr(txt))
            if vals_v:
                assigned_custom[v] = vals_v

    merge_dists = opts.predictions_merge_series_across_distributions and len({e.dist for e in entries}) > 1
    merge_subs = opts.predictions_merge_series_across_subgroups and len({e.subgroup_key for e in entries}) > 1

    # Group entries for plotting when merging across distributions or subgroups
    if merge_dists or merge_subs:
        plot_groups: list[tuple[str, list[_FitEntry]]] = []
        grp_map: dict[tuple[str, int], list[_FitEntry]] = {}
        grp_order: list[tuple[str, int]] = []
        for e in entries:
            gk = ("" if merge_subs else e.subgroup_key, e.model_idx)
            if gk not in grp_map:
                grp_order.append(gk)
                grp_map[gk] = []
            grp_map[gk].append(e)
        for gk in grp_order:
            ge = grp_map[gk]
            lbl = ge[0].model_title if len({e.model_idx for e in entries}) > 1 else ""
            if not merge_subs and len({e.subgroup_key for e in entries}) > 1:
                lbl = f"{ge[0].subgroup_label} | {lbl}" if lbl else ge[0].subgroup_label
            plot_groups.append((lbl, ge))
    else:
        plot_groups = [
            (
                " | ".join(p for p in [
                    e.subgroup_label if len({x.subgroup_key for x in entries}) > 1 else "",
                    e.dist_label if len({x.dist for x in entries}) > 1 else "",
                    e.model_title if len({x.model_idx for x in entries}) > 1 else "",
                ] if p),
                [e],
            )
            for e in entries
        ]

    def _build_scenarios_for_axis(entry: _FitEntry, axis_var: str, *, for_plot: bool) -> dict[str, Any]:
        assert entry.fit is not None
        df_fit, w_fit = df_for_entry(entry)
        m_vars = _model_variables(entry.model_spec)
        is_t_axis = axis_var == time_id
        used_vars = list(dict.fromkeys(([axis_var] if not is_t_axis else []) + line_vars + panel_vars))
        all_vars = list(dict.fromkeys(m_vars + used_vars))
        ref_vals, marg_factors = _fit_reference_values(
            entry.fit, df_fit, w_fit, all_vars, factors_set, opts, unassigned_custom
        )
        marg_factors = [v for v in marg_factors if v not in used_vars]

        # Build discrete/grid values for each role variable
        role_vars = list(dict.fromkeys(line_vars + panel_vars))
        role_vals: dict[str, list[Any]] = {}
        role_lbls: dict[str, list[str]] = {}
        role_masks: dict[str, list[np.ndarray]] = {}
        for rv in role_vars:
            if rv not in df_fit.columns:
                continue
            v_lbl = display_map.get(rv, jg.decode_label(rv))
            if rv in factors_set:
                lvls = jasp.factor_levels(df_fit[rv])
                role_vals[rv] = lvls
                role_lbls[rv] = [f"{v_lbl} = {lv}" for lv in lvls]
                col_s = col_to_str_list(df_fit[rv])
                role_masks[rv] = [np.array([s == lv for s in col_s], dtype=bool) for lv in lvls]
            else:
                arr = col_to_float_array(df_fit[rv])
                vs, ls, ms = _covariate_group_values(arr, w_fit, v_lbl, opts, assigned_custom.get(rv))
                role_vals[rv] = vs
                role_lbls[rv] = ls
                role_masks[rv] = ms

        if not is_t_axis and axis_var in df_fit.columns:
            if axis_var in factors_set:
                lvls = jasp.factor_levels(df_fit[axis_var])
                x_grid: list[Any] = lvls
                x_is_cat = True
            else:
                arr_x = col_to_float_array(df_fit[axis_var])
                xmin, xmax = float(np.nanmin(arr_x)), float(np.nanmax(arr_x))
                n_grid = 81 if for_plot else max(2, opts.predictions_predictor_values_in_table)
                x_grid = np.linspace(xmin, xmax, n_grid).tolist()
                x_is_cat = False
        else:
            x_grid = [None]
            x_is_cat = False

        # Cross-product of (role_vars..., x_grid)
        active_roles = [rv for rv in role_vars if rv in role_vals]
        axes_lists = [list(range(len(role_vals[rv]))) for rv in active_roles] + [list(range(len(x_grid)))]
        combos = list(itertools.product(*axes_lists))

        scen_cols: dict[str, list[Any]] = {v: [] for v in all_vars}
        line_labels: list[str] = []
        panel_labels: list[str] = []
        x_out: list[Any] = []
        for combo in combos:
            r_idxs = combo[:-1]
            x_i = combo[-1]
            row_map = dict(ref_vals)
            l_parts: list[str] = []
            p_parts: list[str] = []
            for rv, ri in zip(active_roles, r_idxs):
                row_map[rv] = role_vals[rv][ri]
                if rv in line_vars:
                    l_parts.append(role_lbls[rv][ri])
                if rv in panel_vars:
                    p_parts.append(role_lbls[rv][ri])
            if not is_t_axis:
                row_map[axis_var] = x_grid[x_i]
            for v in all_vars:
                scen_cols[v].append(row_map[v])
            line_labels.append(" | ".join(l_parts))
            panel_labels.append(" | ".join(p_parts))
            x_out.append(x_grid[x_i])

        scen_df = pl.DataFrame(scen_cols) if all_vars else pl.DataFrame({"_dummy": [0] * len(combos)})
        # Reference single-row DataFrame for ratios (first combo or reference values)
        ref_df = pl.DataFrame({v: [ref_vals[v]] for v in all_vars}) if all_vars else pl.DataFrame({"_dummy": [0]})
        return {
            "scen_df": scen_df,
            "ref_df": ref_df,
            "line_labels": line_labels,
            "panel_labels": panel_labels,
            "x_vals": x_out,
            "x_is_cat": x_is_cat,
            "is_t_axis": is_t_axis,
            "axis_var": axis_var,
            "used_vars": used_vars,
            "marg_factors": marg_factors,
            "role_masks": role_masks,
            "active_roles": active_roles,
            "df_fit": df_fit,
            "w_fit": w_fit,
        }

    # --- 6A. Plots for each selected measure ---
    if opts.predictions_output_plot:
        for mid, mtype, mtitle in measures:
            is_ratio = _is_ratio_measure(mid)
            if is_ratio and time_axis:
                continue
            for pg_idx, (pg_label, pg_entries) in enumerate(plot_groups):
                for ax_var in x_vars:
                    is_t = ax_var == time_id
                    if is_ratio and is_t:
                        continue
                    plot_rows: list[dict[str, Any]] = []
                    pi_rows: list[dict[str, Any]] = []
                    km_rows: list[dict[str, Any]] = []
                    cens_rows: list[dict[str, Any]] = []
                    obs_rows: list[dict[str, Any]] = []
                    x_is_cat = False
                    x_cat_order: list[str] = []

                    for e in pg_entries:
                        assert e.fit is not None
                        sc = _build_scenarios_for_axis(e, ax_var, for_plot=True)
                        x_is_cat = sc["x_is_cat"]
                        if x_is_cat and not x_cat_order:
                            x_cat_order = list(dict.fromkeys(str(v) for v in sc["x_vals"]))

                        if mtype in ("mean", "median"):
                            at_vals = np.array([0.0])
                        elif mtype == "quantile":
                            at_vals = _prediction_percentiles(opts)
                            if is_t and len(at_vals) >= 2:
                                lo_p = max(1e-4, float(at_vals[0]))
                                hi_p = min(1.0 - 1e-4, float(at_vals[-1]))
                                at_vals = np.unique(np.concatenate([at_vals, np.linspace(lo_p, hi_p, 81)]))
                            at_vals = at_vals[(at_vals > 0.0) & (at_vals < 1.0)]
                            if len(at_vals) == 0:
                                at_vals = np.array([0.25, 0.5, 0.75])
                        else:
                            at_vals = _prediction_times(opts, sc["df_fit"], for_plot=True, time_unit=e.fit.get("time_unit"))

                        pop_mode = opts.predictions_unassigned_reference_values == "population"
                        if is_ratio:
                            X_cur = _build_conditioned_design_for_df(e.fit, sc["scen_df"], sc["df_fit"], sc["marg_factors"], display_map)
                            X_ref = _build_conditioned_design_for_df(e.fit, sc["ref_df"], sc["df_fit"], sc["marg_factors"], display_map)
                            est, lcl, ucl = _predict_ratio_scenarios(
                                e.fit, X_cur, X_ref, mtype, at_vals,
                                is_time_ratio=mid.startswith("timeRatio"),
                                ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                                B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                            )
                        elif pop_mode:
                            pop_prof = _build_population_profiles(e.fit, sc["scen_df"], sc["df_fit"], sc["w_fit"], sc["used_vars"], display_map)
                            est, lcl, ucl = _predict_population_scenarios(
                                e.fit, pop_prof, mtype, at_vals,
                                ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                                B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                                start=start_t,
                            )
                        else:
                            X_cur = _build_conditioned_design_for_df(e.fit, sc["scen_df"], sc["df_fit"], sc["marg_factors"], display_map)
                            est, lcl, ucl = _predict_design_scenarios(
                                e.fit, X_cur, mtype, at_vals,
                                ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                                B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                                start=start_t,
                            )

                        # Prediction interval for survival time when requested
                        pi_lo = pi_hi = None
                        if (
                            opts.predictions_display_prediction_interval
                            and (not is_t)
                            and (not is_ratio)
                            and mtype in ("quantile", "median", "mean")
                        ):
                            pi_lvl = opts.predictions_display_prediction_interval_level
                            p_pair = np.array([(1.0 - pi_lvl) / 2.0, (1.0 + pi_lvl) / 2.0])
                            X_pi = _build_conditioned_design_for_df(e.fit, sc["scen_df"], sc["df_fit"], sc["marg_factors"], display_map)
                            pi_est, _, _ = _predict_design_scenarios(
                                e.fit, X_pi, "quantile", p_pair,
                                ci=False, ci_level=0.95, ci_direction="twoSided",
                                B=100, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                            )
                            pi_lo, pi_hi = pi_est[:, 0], pi_est[:, 1]

                        series_prefix_parts: list[str] = []
                        if merge_dists and len({x.dist for x in pg_entries}) > 1:
                            series_prefix_parts.append(e.dist_label)
                        if merge_subs and len({x.subgroup_key for x in pg_entries}) > 1:
                            series_prefix_parts.append(e.subgroup_label)

                        n_scen = sc["scen_df"].height
                        for s_i in range(n_scen):
                            if pi_lo is not None and pi_hi is not None:
                                xv = str(sc["x_vals"][s_i]) if x_is_cat else float(sc["x_vals"][s_i])
                                if math.isfinite(pi_lo[s_i]) and math.isfinite(pi_hi[s_i]):
                                    pi_rows.append({"x": xv, "pi_lo": float(pi_lo[s_i]), "pi_hi": float(pi_hi[s_i])})
                            for k_i, av in enumerate(at_vals):
                                yv = float(est[s_i, k_i])
                                if not math.isfinite(yv):
                                    continue
                                if is_t:
                                    xv: Any = float(100.0 * av) if mtype == "quantile" else (0.0 if mtype in ("mean", "median") else float(av))
                                    s_parts = list(series_prefix_parts)
                                    if sc["line_labels"][s_i]:
                                        s_parts.append(sc["line_labels"][s_i])
                                else:
                                    xv = str(sc["x_vals"][s_i]) if x_is_cat else float(sc["x_vals"][s_i])
                                    s_parts = list(series_prefix_parts)
                                    if sc["line_labels"][s_i]:
                                        s_parts.append(sc["line_labels"][s_i])
                                    if mtype not in ("mean", "median"):
                                        at_lbl = f"{100.0 * av:g}%" if mtype == "quantile" else f"t = {av:.4g}"
                                        s_parts.append(at_lbl)
                                series_lbl = " | ".join(s_parts) if s_parts else (e.dist_label if merge_dists else "Estimate")
                                lo_v = float(lcl[s_i, k_i]) if math.isfinite(lcl[s_i, k_i]) else None
                                hi_v = float(ucl[s_i, k_i]) if math.isfinite(ucl[s_i, k_i]) else None
                                plot_rows.append({
                                    "x": xv,
                                    "y": yv,
                                    "lcl": lo_v,
                                    "ucl": hi_v,
                                    "series": series_lbl,
                                    "panel": sc["panel_labels"][s_i] or "",
                                })

                        # Optional Kaplan-Meier overlay (right censoring + time axis + survival/failure prob)
                        tu_e = e.fit.get("time_unit")
                        if (
                            opts.predictions_display_kaplan_meier
                            and opts.censoring_type == "right"
                            and is_t
                            and mtype in ("survival", "failure")
                        ):
                            t_obs = col_to_float_array(sc["df_fit"][opts.time_to_event], duration_unit=tu_e)
                            e_obs = recode_event_indicator(sc["df_fit"][opts.event_status], opts.event_indicator)
                            km = kaplan_meier_fit(t_obs, e_obs, weights=sc["w_fit"])
                            t_km = np.concatenate([[0.0], km["time"]])
                            s_km = np.concatenate([[1.0], km["surv"]])
                            y_km = (1.0 - s_km) if mtype == "failure" else s_km
                            km_lbl = f"Kaplan-Meier ({e.subgroup_label})" if merge_subs else "Kaplan-Meier"
                            for tk, yk in zip(t_km, y_km):
                                if math.isfinite(tk) and math.isfinite(yk):
                                    km_rows.append({"x": float(tk), "y": float(yk), "series": km_lbl})

                        # Optional censoring rug marks
                        if opts.predictions_display_censoring_events and opts.censoring_type == "right" and is_t and mtype not in ("quantile", "mean", "median"):
                            t_obs = col_to_float_array(sc["df_fit"][opts.time_to_event], duration_unit=tu_e)
                            e_obs = recode_event_indicator(sc["df_fit"][opts.event_status], opts.event_indicator)
                            c_times = t_obs[(e_obs == 0.0) & np.isfinite(t_obs)]
                            for ct in c_times:
                                cens_rows.append({"x": float(ct), "y": 0.0})

                        # Optional observed event times on predictor plot
                        if opts.predictions_display_observed_data and (not is_t) and opts.censoring_type == "right" and mtype in ("quantile", "mean", "median"):
                            t_obs = col_to_float_array(sc["df_fit"][opts.time_to_event], duration_unit=tu_e)
                            e_obs = recode_event_indicator(sc["df_fit"][opts.event_status], opts.event_indicator)
                            x_obs = col_to_str_list(sc["df_fit"][ax_var]) if x_is_cat else col_to_float_array(sc["df_fit"][ax_var])
                            for oi in range(len(t_obs)):
                                if math.isfinite(t_obs[oi]) and x_obs[oi] is not None:
                                    xv_o = str(x_obs[oi]) if x_is_cat else float(x_obs[oi])
                                    if not x_is_cat and not math.isfinite(xv_o):
                                        continue
                                    obs_rows.append({"x": xv_o, "y": float(t_obs[oi]), "status": "Event" if e_obs[oi] == 1.0 else "Censored"})

                    if not plot_rows:
                        continue

                    # Build clean theme-free Vega-Lite v6 Altair chart
                    tu_pg = pg_entries[0].fit.get("time_unit") if (pg_entries and pg_entries[0].fit is not None) else None
                    x_title = ("Lifetime percentile (%)" if mtype == "quantile" else format_time_label("Time", tu_pg)) if is_t else display_map.get(ax_var, jg.decode_label(ax_var))
                    y_title = mtitle.replace("Predicted ", "")
                    if mtype in ("quantile", "mean", "median", "rmst") and tu_pg:
                        y_title = format_time_label(y_title, tu_pg)
                    y_scale_type = "linear"
                    if mtype in ("quantile", "mean", "median") and opts.predictions_survival_time_y_axis_scale == "log":
                        y_scale_type = "log"
                    elif mtype in ("survival", "failure") and opts.predictions_probability_y_axis_scale == "log":
                        y_scale_type = "log"
                    x_scale_type = "log" if (is_t and opts.predictions_x_axis_transformation == "log" and mtype not in ("mean", "median")) else "linear"

                    # Filter non-positive if log scale
                    if y_scale_type == "log":
                        plot_rows = [r for r in plot_rows if r["y"] > 0.0]
                        for r in plot_rows:
                            if r["lcl"] is not None and r["lcl"] <= 0.0:
                                r["lcl"] = None
                            if r["ucl"] is not None and r["ucl"] <= 0.0:
                                r["ucl"] = None
                    if x_scale_type == "log":
                        plot_rows = [r for r in plot_rows if float(r["x"]) > 0.0]

                    if not plot_rows:
                        continue

                    pdf = pl.DataFrame(plot_rows)
                    series_domain = list(dict.fromkeys(r["series"] for r in plot_rows))
                    has_multi_series = len(series_domain) > 1 or bool(km_rows)
                    x_enc = (
                        alt.X("x:N", title=x_title, sort=x_cat_order)
                        if x_is_cat
                        else alt.X("x:Q", title=x_title, scale=alt.Scale(type=x_scale_type))
                    )
                    y_enc = alt.Y("y:Q", title=y_title, scale=alt.Scale(type=y_scale_type))
                    color_enc = (
                        alt.Color(
                            "series:N",
                            scale=_color_scale(opts.color_palette, len(series_domain), series_domain),
                            legend=_legend_cfg(opts.plot_legend, "Series"),
                        )
                        if has_multi_series
                        else alt.value("#1f77b4")
                    )

                    layers: list[alt.Chart] = []
                    # Prediction interval band
                    if pi_rows and not x_is_cat:
                        pi_df = pl.DataFrame(pi_rows)
                        layers.append(
                            alt.Chart(pi_df)
                            .mark_area(opacity=0.14, clip=True)
                            .encode(
                                x=x_enc,
                                y=alt.Y("pi_lo:Q", title=y_title, scale=alt.Scale(type=y_scale_type)),
                                y2="pi_hi:Q",
                            )
                        )
                    # CI ribbon or one-sided dashed bound
                    if ci_on:
                        if ci_dir == "twoSided":
                            ci_df = pdf.filter(pl.col("lcl").is_not_null() & pl.col("ucl").is_not_null())
                            if ci_df.height > 0:
                                if x_is_cat:
                                    layers.append(
                                        alt.Chart(ci_df)
                                        .mark_errorbar(clip=True)
                                        .encode(
                                            x=x_enc,
                                            y=alt.Y("lcl:Q", title=y_title, scale=alt.Scale(type=y_scale_type)),
                                            y2="ucl:Q",
                                            color=color_enc,
                                        )
                                    )
                                else:
                                    layers.append(
                                        alt.Chart(ci_df)
                                        .mark_area(opacity=0.22, clip=True)
                                        .encode(
                                            x=x_enc,
                                            y=alt.Y("lcl:Q", title=y_title, scale=alt.Scale(type=y_scale_type)),
                                            y2="ucl:Q",
                                            color=color_enc,
                                            detail="series:N",
                                        )
                                    )
                        else:
                            b_col = "lcl" if ci_dir == "lower" else "ucl"
                            ci_df = pdf.filter(pl.col(b_col).is_not_null())
                            if ci_df.height > 0:
                                layers.append(
                                    alt.Chart(ci_df)
                                    .mark_line(strokeDash=[5, 4], opacity=0.75, clip=True)
                                    .encode(
                                        x=x_enc,
                                        y=alt.Y(f"{b_col}:Q", title=y_title, scale=alt.Scale(type=y_scale_type)),
                                        color=color_enc,
                                        detail="series:N",
                                    )
                                )

                    # Main fitted curve / points
                    if x_is_cat:
                        if opts.predictions_display_connect_x_axis_levels:
                            layers.append(
                                alt.Chart(pdf)
                                .mark_line(clip=True)
                                .encode(x=x_enc, y=y_enc, color=color_enc, detail="series:N")
                            )
                        layers.append(
                            alt.Chart(pdf)
                            .mark_point(filled=True, size=65, clip=True)
                            .encode(
                                x=x_enc,
                                y=y_enc,
                                color=color_enc,
                                tooltip=["series:N", "x:N", alt.Tooltip("y:Q", format=".4g")],
                            )
                        )
                    else:
                        layers.append(
                            alt.Chart(pdf)
                            .mark_line(strokeWidth=2.0, clip=True)
                            .encode(
                                x=x_enc,
                                y=y_enc,
                                color=color_enc,
                                detail="series:N",
                                tooltip=["series:N", alt.Tooltip("x:Q", format=".4g"), alt.Tooltip("y:Q", format=".4g")],
                            )
                        )

                    if km_rows:
                        km_df = pl.DataFrame(km_rows)
                        if x_scale_type == "log":
                            km_df = km_df.filter(pl.col("x") > 0.0)
                        if km_df.height > 0:
                            layers.append(
                                alt.Chart(km_df)
                                .mark_line(interpolate="step-after", strokeDash=[4, 3], strokeWidth=1.5, clip=True)
                                .encode(x=x_enc, y=y_enc, detail="series:N")
                            )
                    if cens_rows:
                        c_df = pl.DataFrame(cens_rows)
                        if x_scale_type == "log":
                            c_df = c_df.filter(pl.col("x") > 0.0)
                        if c_df.height > 0:
                            layers.append(
                                alt.Chart(c_df)
                                .mark_tick(thickness=1.2, size=8, opacity=0.6, clip=True)
                                .encode(x=x_enc, y=y_enc)
                            )
                    if obs_rows:
                        o_df = pl.DataFrame(obs_rows)
                        if y_scale_type == "log":
                            o_df = o_df.filter(pl.col("y") > 0.0)
                        if o_df.height > 0:
                            layers.append(
                                alt.Chart(o_df)
                                .mark_circle(size=35, opacity=0.55, clip=True)
                                .encode(x=x_enc, y=y_enc, tooltip=["status:N", alt.Tooltip("y:Q", format=".4g")])
                            )

                    chart = alt.layer(*layers).properties(width=opts.plot_width, height=opts.plot_height)
                    plot_id = _node_id(f"pred_plot_{mid}_{pg_idx}_{ax_var}")
                    p_title = f"{mtitle}" + (f" ({pg_label})" if pg_label else "")
                    if len(x_vars) > 1:
                        p_title += f" vs. {x_title}"
                    report.plot(plot_id, p_title, chart, width=opts.plot_width, height=opts.plot_height)

    # --- 6B. Tables for each selected measure (or merged Life Time Table) ---
    if opts.predictions_output_table:
        merge_tbls = opts.predictions_merge_tables_across_measures
        time_measures = [(mid, mt, mtitle) for (mid, mt, mtitle) in measures if mt in ("survival", "failure", "hazard", "cumhaz", "rmst")]
        life_measures = [(mid, mt, mtitle) for (mid, mt, mtitle) in measures if mt in ("quantile", "median", "mean")]

        # Individual lifetime measure tables
        for mid, mtype, mtitle in life_measures:
            is_ratio = _is_ratio_measure(mid)
            if is_ratio and time_axis:
                continue
            for idx_e, e in enumerate(entries):
                assert e.fit is not None
                ax_var = x_vars[0]
                sc = _build_scenarios_for_axis(e, ax_var, for_plot=False)
                at_vals = np.array([0.0]) if mtype in ("mean", "median") else _prediction_percentiles(opts)
                pop_mode = opts.predictions_unassigned_reference_values == "population"
                if is_ratio:
                    X_cur = _build_conditioned_design_for_df(e.fit, sc["scen_df"], sc["df_fit"], sc["marg_factors"], display_map)
                    X_ref = _build_conditioned_design_for_df(e.fit, sc["ref_df"], sc["df_fit"], sc["marg_factors"], display_map)
                    est, lcl, ucl = _predict_ratio_scenarios(
                        e.fit, X_cur, X_ref, mtype, at_vals,
                        is_time_ratio=mid.startswith("timeRatio"),
                        ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                        B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                    )
                elif pop_mode:
                    pop_prof = _build_population_profiles(e.fit, sc["scen_df"], sc["df_fit"], sc["w_fit"], sc["used_vars"], display_map)
                    est, lcl, ucl = _predict_population_scenarios(
                        e.fit, pop_prof, mtype, at_vals,
                        ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                        B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                        start=start_t,
                    )
                else:
                    X_cur = _build_conditioned_design_for_df(e.fit, sc["scen_df"], sc["df_fit"], sc["marg_factors"], display_map)
                    est, lcl, ucl = _predict_design_scenarios(
                        e.fit, X_cur, mtype, at_vals,
                        ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                        B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                        start=start_t,
                    )
                _emit_prediction_table(
                    report=report,
                    table_id=_node_id(f"pred_tbl_{mid}_{idx_e}_{e.subgroup_key}_{e.dist}_{e.model_id}"),
                    title=mtitle + (f" ({e.dist_label})" if len(entries) > 1 else ""),
                    sc=sc,
                    at_vals=at_vals,
                    measure_results=[(mid, mtype, mtitle.replace("Predicted ", ""), est, lcl, ucl)],
                    opts=opts,
                    display_map=display_map,
                    factors_set=factors_set,
                )

        # Time-based measure tables (merged or individual)
        if time_measures:
            groups_tm = [time_measures] if merge_tbls else [[tm] for tm in time_measures]
            for g_tm in groups_tm:
                for idx_e, e in enumerate(entries):
                    assert e.fit is not None
                    ax_var = x_vars[0]
                    sc = _build_scenarios_for_axis(e, ax_var, for_plot=False)
                    at_vals = _prediction_times(opts, sc["df_fit"], for_plot=False, time_unit=e.fit.get("time_unit"))
                    pop_mode = opts.predictions_unassigned_reference_values == "population"
                    m_res = []
                    for mid, mtype, mtitle in g_tm:
                        if pop_mode:
                            pop_prof = _build_population_profiles(e.fit, sc["scen_df"], sc["df_fit"], sc["w_fit"], sc["used_vars"], display_map)
                            est, lcl, ucl = _predict_population_scenarios(
                                e.fit, pop_prof, mtype, at_vals,
                                ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                                B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                                start=start_t,
                            )
                        else:
                            X_cur = _build_conditioned_design_for_df(e.fit, sc["scen_df"], sc["df_fit"], sc["marg_factors"], display_map)
                            est, lcl, ucl = _predict_design_scenarios(
                                e.fit, X_cur, mtype, at_vals,
                                ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                                B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                                start=start_t,
                            )
                        m_res.append((mid, mtype, mtitle.replace("Predicted ", ""), est, lcl, ucl))
                    tbl_title = "Life Time Table" if len(g_tm) > 1 else g_tm[0][2]
                    if len(entries) > 1:
                        tbl_title += f" ({e.dist_label})"
                    tbl_id = _node_id(f"pred_tbl_{'lifetime' if len(g_tm) > 1 else g_tm[0][0]}_{idx_e}_{e.subgroup_key}_{e.dist}_{e.model_id}")
                    _emit_prediction_table(
                        report=report,
                        table_id=tbl_id,
                        title=tbl_title,
                        sc=sc,
                        at_vals=at_vals,
                        measure_results=m_res,
                        opts=opts,
                        display_map=display_map,
                        factors_set=factors_set,
                        time_unit=e.fit.get("time_unit"),
                    )


def _emit_prediction_table(
    *,
    report: jasp.Report,
    table_id: str,
    title: str,
    sc: Mapping[str, Any],
    at_vals: np.ndarray,
    measure_results: list[tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray]],
    opts: ParametricSurvivalOptions,
    display_map: Mapping[str, str],
    factors_set: set[str],
    time_unit: str | None = None,
) -> None:
    first_type = measure_results[0][1]
    is_scalar = first_type in ("mean", "median")
    wide = opts.predictions_output_table_format == "wide" and (not is_scalar) and (len(at_vals) <= 12)
    ci_on = opts.predictions_display_confidence_intervals
    ci_lvl = opts.predictions_display_confidence_intervals_level
    ci_dir = opts.confidence_interval_bounds
    used_vars = [v for v in sc["used_vars"] if v in sc["scen_df"].columns]

    cols: list[jasp.TableColumn] = []
    for vi, v in enumerate(used_vars):
        cols.append(jasp.TableColumn(
            key=f"var_{vi}",
            label=display_map.get(v, jg.decode_label(v)),
            type="string" if v in factors_set else "number",
            overtitle="Variables",
        ))
    if not wide and not is_scalar:
        cols.append(jasp.TableColumn(
            key="at",
            label="Percentile" if first_type == "quantile" else format_time_label("Time", time_unit),
            type="number",
        ))

    rows: list[dict[str, Any]] = []
    n_scen = sc["scen_df"].height
    if wide:
        for mid, mtype, mlbl, _, _, _ in measure_results:
            for k_i, av in enumerate(at_vals):
                at_disp = f"{100.0 * av:g}" if mtype == "quantile" else f"{av:g}"
                ot = f"{mlbl} ({'Percentile' if mtype == 'quantile' else 'Time'}: {at_disp})"
                pfx = f"{mid}_{k_i}_"
                cols.append(jasp.TableColumn(key=f"{pfx}est", label="Estimate", type="number", overtitle=ot))
                if ci_on:
                    pct = f"{100.0 * ci_lvl:g}%"
                    if ci_dir != "upper":
                        cols.append(jasp.TableColumn(key=f"{pfx}lcl", label=f"Lower {pct}", type="number", overtitle=ot))
                    if ci_dir != "lower":
                        cols.append(jasp.TableColumn(key=f"{pfx}ucl", label=f"Upper {pct}", type="number", overtitle=ot))
        for s_i in range(n_scen):
            r: dict[str, Any] = {}
            for vi, v in enumerate(used_vars):
                val = sc["scen_df"][v][s_i]
                r[f"var_{vi}"] = str(val) if v in factors_set else safe_float(val)
            for mid, _, _, est, lcl, ucl in measure_results:
                for k_i in range(len(at_vals)):
                    pfx = f"{mid}_{k_i}_"
                    r[f"{pfx}est"] = safe_float(est[s_i, k_i])
                    if ci_on:
                        if ci_dir != "upper":
                            r[f"{pfx}lcl"] = safe_float(lcl[s_i, k_i])
                        if ci_dir != "lower":
                            r[f"{pfx}ucl"] = safe_float(ucl[s_i, k_i])
            rows.append(r)
    else:
        for mid, _, mlbl, _, _, _ in measure_results:
            pfx = f"{mid}_" if len(measure_results) > 1 else ""
            cols.append(jasp.TableColumn(key=f"{pfx}est", label=mlbl if len(measure_results) > 1 else "Estimate", type="number"))
            if ci_on:
                _add_bound_columns(cols, ci_lvl, ci_dir, lower_key=f"{pfx}lcl", upper_key=f"{pfx}ucl", overtitle=f"{mlbl} {_bound_overtitle(ci_lvl, ci_dir)}" if len(measure_results) > 1 else None)
        for s_i in range(n_scen):
            for k_i, av in enumerate(at_vals):
                r = {}
                for vi, v in enumerate(used_vars):
                    val = sc["scen_df"][v][s_i]
                    r[f"var_{vi}"] = str(val) if v in factors_set else safe_float(val)
                if not is_scalar:
                    r["at"] = safe_float(100.0 * av if first_type == "quantile" else av)
                for mid, _, _, est, lcl, ucl in measure_results:
                    pfx = f"{mid}_" if len(measure_results) > 1 else ""
                    r[f"{pfx}est"] = safe_float(est[s_i, k_i])
                    if ci_on:
                        if ci_dir != "upper":
                            r[f"{pfx}lcl"] = safe_float(lcl[s_i, k_i])
                        if ci_dir != "lower":
                            r[f"{pfx}ucl"] = safe_float(ucl[s_i, k_i])
                rows.append(r)

    report.table(table_id, title, columns=cols, rows=rows)


def _run_contour_predictions(
    *,
    report: jasp.Report,
    entries: list[_FitEntry],
    measures: list[tuple[str, str, str]],
    opts: ParametricSurvivalOptions,
    factors_set: set[str],
    display_map: Mapping[str, str],
    df_for_entry,
    sim_rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    draw_key_fn,
) -> None:
    xv = opts.predictions_contour_x_axis
    yv = opts.predictions_contour_y_axis
    if not xv or not yv or xv == yv:
        report.callout(
            "contour_setup_notice",
            "Select two distinct numeric predictors for the Contour X-axis and Y-axis.",
            level="info",
            title="Contour Plot",
        )
        return

    x_lbl = display_map.get(xv, jg.decode_label(xv))
    y_lbl = display_map.get(yv, jg.decode_label(yv))
    nx, ny = 36, 36

    for mid, mtype, mtitle in measures:
        for idx_e, e in enumerate(entries):
            assert e.fit is not None
            df_fit, w_fit = df_for_entry(e)
            if xv not in df_fit.columns or yv not in df_fit.columns:
                continue
            x_arr = col_to_float_array(df_fit[xv])
            y_arr = col_to_float_array(df_fit[yv])
            x_min = eval_numeric_expr(opts.predictions_covariate_x_axis_settings_x_axis_from) if opts.predictions_covariate_x_axis_settings_x_axis_from.strip() else float(np.nanmin(x_arr))
            x_max = eval_numeric_expr(opts.predictions_covariate_x_axis_settings_x_axis_to) if opts.predictions_covariate_x_axis_settings_x_axis_to.strip() else float(np.nanmax(x_arr))
            y_min = eval_numeric_expr(opts.predictions_covariate_x_axis_settings_y_axis_from) if opts.predictions_covariate_x_axis_settings_y_axis_from.strip() else float(np.nanmin(y_arr))
            y_max = eval_numeric_expr(opts.predictions_covariate_x_axis_settings_y_axis_to) if opts.predictions_covariate_x_axis_settings_y_axis_to.strip() else float(np.nanmax(y_arr))
            if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > x_min and math.isfinite(y_min) and math.isfinite(y_max) and y_max > y_min):
                continue

            xs = np.linspace(x_min, x_max, nx)
            ys = np.linspace(y_min, y_max, ny)
            dx = (x_max - x_min) / max(nx - 1, 1)
            dy = (y_max - y_min) / max(ny - 1, 1)

            m_vars = _model_variables(e.model_spec)
            all_vars = list(dict.fromkeys(m_vars + [xv, yv]))
            ref_vals, marg_f = _fit_reference_values(e.fit, df_fit, w_fit, all_vars, factors_set, opts, {})
            marg_f = [v for v in marg_f if v not in (xv, yv)]

            gx, gy = np.meshgrid(xs, ys)  # (ny, nx)
            scen_cols: dict[str, Any] = {v: [ref_vals[v]] * (nx * ny) for v in all_vars}
            scen_cols[xv] = gx.ravel().tolist()
            scen_cols[yv] = gy.ravel().tolist()
            scen_df = pl.DataFrame(scen_cols)

            # Pick evaluation point (median/mean=0, first non-endpoint percentile, or median follow-up time)
            if mtype in ("mean", "median"):
                at_val = np.array([0.0])
                at_note = ""
            elif mtype == "quantile":
                ps = _prediction_percentiles(opts)
                ps = ps[(ps > 0.0) & (ps < 1.0)]
                p_use = float(ps[len(ps) // 2]) if len(ps) > 0 else 0.5
                at_val = np.array([p_use])
                at_note = f" (Percentile: {100.0 * p_use:g}%)"
            else:
                ts = _prediction_times(opts, df_fit, for_plot=False, time_unit=e.fit.get("time_unit"))
                ts_pos = ts[ts > 0.0]
                t_use = float(ts_pos[len(ts_pos) // 2]) if len(ts_pos) > 0 else 1.0
                at_val = np.array([t_use])
                at_note = f" (Time: {t_use:.4g})"

            X_cur = _build_conditioned_design_for_df(e.fit, scen_df, df_fit, marg_f, display_map)
            est, _, _ = _predict_design_scenarios(
                e.fit, X_cur, mtype, at_val,
                ci=False, ci_level=0.95, ci_direction="twoSided",
                B=100, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                start=opts.predictions_conditional_time,
            )
            Z = est[:, 0].reshape(ny, nx)
            fin_z = Z[np.isfinite(Z)]
            if len(fin_z) == 0:
                continue

            rect_rows = []
            for j in range(ny):
                for i in range(nx):
                    zv = float(Z[j, i])
                    if math.isfinite(zv):
                        rect_rows.append({
                            "x0": float(xs[i] - 0.5 * dx),
                            "x1": float(xs[i] + 0.5 * dx),
                            "y0": float(ys[j] - 0.5 * dy),
                            "y1": float(ys[j] + 0.5 * dy),
                            "z": zv,
                        })
            rect_df = pl.DataFrame(rect_rows)
            z_title = mtitle.replace("Predicted ", "")
            heat = (
                alt.Chart(rect_df)
                .mark_rect(clip=True)
                .encode(
                    x=alt.X("x0:Q", title=x_lbl, scale=alt.Scale(domain=[x_min, x_max])),
                    x2="x1:Q",
                    y=alt.Y("y0:Q", title=y_lbl, scale=alt.Scale(domain=[y_min, y_max])),
                    y2="y1:Q",
                    color=alt.Color("z:Q", title=z_title, scale=alt.Scale(scheme="viridis")),
                    tooltip=[
                        alt.Tooltip("x0:Q", title=x_lbl, format=".4g"),
                        alt.Tooltip("y0:Q", title=y_lbl, format=".4g"),
                        alt.Tooltip("z:Q", title=z_title, format=".4g"),
                    ],
                )
            )
            layers: list[alt.Chart] = [heat]

            # Contour isolines via marching squares
            n_lvls = max(2, min(opts.predictions_contours_levels_number, 15))
            zmin, zmax = float(np.min(fin_z)), float(np.max(fin_z))
            if zmax > zmin:
                c_levels = np.linspace(zmin, zmax, n_lvls + 2)[1:-1]
                seg_rows = _compute_marching_squares(xs, ys, Z, c_levels)
                if seg_rows:
                    seg_df = pl.DataFrame(seg_rows)
                    layers.append(
                        alt.Chart(seg_df)
                        .mark_line(color="#ffffff", opacity=0.85, strokeWidth=1.2, clip=True)
                        .encode(
                            x=alt.X("x:Q", title=x_lbl, scale=alt.Scale(domain=[x_min, x_max])),
                            y=alt.Y("y:Q", title=y_lbl, scale=alt.Scale(domain=[y_min, y_max])),
                            detail="seg:N",
                            order="order:Q",
                        )
                    )

            if opts.predictions_display_observed_data:
                ok_obs = np.isfinite(x_arr) & np.isfinite(y_arr)
                if np.any(ok_obs):
                    obs_df = pl.DataFrame({"x": x_arr[ok_obs], "y": y_arr[ok_obs]})
                    layers.append(
                        alt.Chart(obs_df)
                        .mark_circle(size=35, color="#111111", stroke="#ffffff", strokeWidth=0.6, opacity=0.75, clip=True)
                        .encode(
                            x=alt.X("x:Q", title=x_lbl, scale=alt.Scale(domain=[x_min, x_max])),
                            y=alt.Y("y:Q", title=y_lbl, scale=alt.Scale(domain=[y_min, y_max])),
                        )
                    )

            chart = alt.layer(*layers).properties(width=opts.plot_width, height=opts.plot_height)
            pid = _node_id(f"contour_{mid}_{idx_e}_{e.subgroup_key}_{e.dist}_{e.model_id}")
            ptitle = f"{mtitle} Contour{at_note}" + (f" ({e.dist_label})" if len(entries) > 1 else "")
            report.plot(pid, ptitle, chart, width=opts.plot_width, height=opts.plot_height)


def _match_external_prediction_columns(
    pred_data: jasp.Dataset,
    required_cols: Sequence[str],
    data_primary: jasp.Dataset,
) -> tuple[dict[str, str], list[str]]:
    """Map primary column tokens -> predictionData column names (D11-safe, ZERO disk I/O)."""
    pred_cols = list(pred_data.columns)
    pred_display = {pc: decode_col(pred_data, pc) for pc in pred_cols}
    mapping: dict[str, str] = {}
    missing: list[str] = []
    for req in required_cols:
        req_disp = decode_col(data_primary, req)
        if req in pred_cols:
            mapping[req] = req
            continue
        found = None
        for pc in pred_cols:
            if pred_display[pc] == req_disp or pc == req_disp:
                found = pc
                break
        if found is not None:
            mapping[req] = found
        else:
            missing.append(req_disp)
    return mapping, missing


def _run_custom_predictions(
    *,
    report: jasp.Report,
    entries: list[_FitEntry],
    measures: list[tuple[str, str, str]],
    opts: ParametricSurvivalOptions,
    df_base: pl.DataFrame,
    pred_data: jasp.Dataset | None,
    data_primary: jasp.Dataset,
    factors_set: set[str],
    subgroup_cols: list[str],
    display_map: Mapping[str, str],
    df_for_entry,
    sim_rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    draw_key_fn,
    custom_export_records: list[dict[str, Any]],
    raw_row_ids: list[int],
) -> None:
    """Custom predictions for `manual`, `dataset` (missing outcomes), and `csv` (NEO `predictionData` slot!)."""
    source = opts.predictions_predict_for
    required_vars = list(dict.fromkeys(
        [v for e in entries for v in _model_variables(e.model_spec)] + subgroup_cols
    ))

    # Build input rows DataFrame (`input_rows`: list of dicts keyed by primary column tokens, plus 1-based `obs_numbers`)
    if source == "csv":
        # ZERO host disk I/O: read strictly from secondary dataset slot `datasets["predictionData"]`!
        if pred_data is None:
            report.callout(
                "prediction_data_missing",
                "Bind an open workspace dataset to the 'Prediction dataset' input slot to predict for external observations.",
                level="warning",
                title="Prediction Dataset Not Bound",
            )
            return
        col_map, missing_cols = _match_external_prediction_columns(pred_data, required_vars, data_primary)
        if missing_cols:
            report.callout(
                "prediction_data_columns_missing",
                f"The bound Prediction dataset is missing required column(s): {', '.join(missing_cols)}.",
                level="error",
                title="Missing Prediction Columns",
            )
            return
        pred_df = pred_data.to_polars()
        if pred_df.height == 0:
            report.callout("prediction_data_empty", "The bound Prediction dataset contains no observations.", level="warning", title="Empty Prediction Dataset")
            return
        raw_input_rows: list[dict[str, Any]] = []
        for r_i in range(pred_df.height):
            d_row: dict[str, Any] = {}
            for req in required_vars:
                val = pred_df[col_map[req]][r_i]
                d_row[req] = "" if val is None else str(val).strip()
            raw_input_rows.append(d_row)
        obs_orig_indices = list(range(pred_df.height))
    elif source == "manual":
        raw_input_rows = _parse_manual_table_input(opts.predictions_manual_input, required_vars)
        if not raw_input_rows:
            report.callout("manual_pred_empty", "Enter at least one observation in the manual prediction table.", level="info", title="Manual Predictions")
            return
        obs_orig_indices = list(range(len(raw_input_rows)))
    else:  # "dataset": rows with missing survival outcome and at least one available predictor
        n_all = df_base.height
        if opts.censoring_type == "interval":
            t1 = col_to_float_array(df_base[opts.interval_start])
            t2 = col_to_float_array(df_base[opts.interval_end])
            outcome_missing = (~np.isfinite(t1)) & (~np.isfinite(t2))
        elif opts.censoring_type == "counting":
            t1 = col_to_float_array(df_base[opts.interval_start])
            t2 = col_to_float_array(df_base[opts.interval_end])
            ev = df_base[opts.event_status].is_null().to_numpy()
            outcome_missing = (~np.isfinite(t1)) | (~np.isfinite(t2)) | ev
        else:
            t1 = col_to_float_array(df_base[opts.time_to_event])
            ev = df_base[opts.event_status].is_null().to_numpy()
            outcome_missing = (~np.isfinite(t1)) | ev

        if required_vars:
            pred_avail = np.zeros(n_all, dtype=bool)
            for rv in required_vars:
                if rv in df_base.columns:
                    pred_avail |= (~df_base[rv].is_null().to_numpy())
        else:
            pred_avail = np.ones(n_all, dtype=bool)

        sel_idx = np.flatnonzero(outcome_missing & pred_avail).tolist()
        if not sel_idx:
            report.callout("dataset_pred_empty", "No rows with missing outcomes and available predictors were found in the dataset.", level="info", title="Predictions")
            return
        raw_input_rows = []
        for idx_r in sel_idx:
            d_row = {}
            for rv in required_vars:
                val = df_base[rv][idx_r] if rv in df_base.columns else None
                d_row[rv] = "" if val is None else str(val).strip()
            raw_input_rows.append(d_row)
        obs_orig_indices = sel_idx

    B = max(100, min(opts.confidence_interval_simulation_draws, 50_000))
    ci_on = opts.predictions_display_confidence_intervals
    ci_lvl = opts.predictions_display_confidence_intervals_level
    ci_dir = opts.confidence_interval_bounds
    start_t = opts.predictions_conditional_time

    for idx_e, e in enumerate(entries):
        assert e.fit is not None
        df_fit, w_fit = df_for_entry(e)
        m_vars = _model_variables(e.model_spec)

        # Filter to subgroup if applicable and parse/validate predictor rows
        valid_rows_data: dict[str, list[Any]] = {v: [] for v in m_vars}
        kept_obs_nums: list[int] = []
        kept_orig_indices: list[int] = []
        omitted_count = 0

        for pos_r, (row_d, orig_idx) in enumerate(zip(raw_input_rows, obs_orig_indices)):
            if e.subgroup_tuple is not None and subgroup_cols:
                match_sg = all(str(row_d.get(sc, "")).strip() == sv for sc, sv in zip(subgroup_cols, e.subgroup_tuple))
                if not match_sg:
                    continue
            parsed_row: dict[str, Any] = {}
            ok = True
            for v in m_vars:
                txt = str(row_d.get(v, "")).strip()
                if v in factors_set:
                    lvls = jasp.factor_levels(df_fit[v])
                    if not txt and source in ("manual", "dataset"):
                        txt = lvls[0]
                    if txt not in lvls:
                        ok = False
                        break
                    parsed_row[v] = txt
                else:
                    if not txt and source in ("manual", "dataset"):
                        parsed_row[v] = _weighted_mean(col_to_float_array(df_fit[v]), w_fit)
                    elif not txt:
                        ok = False
                        break
                    else:
                        try:
                            parsed_row[v] = eval_numeric_expr(txt)
                        except Exception:
                            ok = False
                            break
            if not ok:
                omitted_count += 1
                continue
            for v in m_vars:
                valid_rows_data[v].append(parsed_row[v])
            kept_obs_nums.append(orig_idx + 1)
            kept_orig_indices.append(orig_idx)

        if not kept_obs_nums:
            report.callout(
                _node_id(f"custom_pred_none_{idx_e}_{e.dist}"),
                f"No observations with valid predictor values are available for {e.dist_label} ({e.model_title}).",
                level="warning",
                title="Predictions",
            )
            continue

        new_df = pl.DataFrame(valid_rows_data) if m_vars else pl.DataFrame({"_dummy": [0] * len(kept_obs_nums)})
        # Build design matrix per parameter (catch out-of-domain transform errors cleanly)
        spec = DIST_SPECS[e.dist]
        try:
            X_new: dict[str, np.ndarray] = {}
            for pname in spec.pars:
                eq_m = e.fit["equations_meta"].get(pname)
                X_new[pname] = _eval_equation_design(new_df, eq_m, display_map) if (eq_m and e.fit["slope_indices_by_param"].get(pname)) else np.zeros((new_df.height, 0))
        except Exception as exc:
            report.callout(_node_id(f"custom_pred_err_{idx_e}_{e.dist}"), str(exc), level="error", title="Prediction Domain Error")
            continue

        # Evaluate requested measures
        suffix = f" ({e.dist_label})" if len(entries) > 1 else ""
        for mid, mtype, mtitle in measures:
            if mtype in ("mean", "median"):
                at_vals = np.array([0.0])
            elif mtype == "quantile":
                at_vals = _prediction_percentiles(opts)
            else:
                at_vals = _prediction_times(opts, df_fit, for_plot=False, time_unit=e.fit.get("time_unit"))

            est, lcl, ucl = _predict_design_scenarios(
                e.fit, X_new, mtype, at_vals,
                ci=ci_on, ci_level=ci_lvl, ci_direction=ci_dir,
                B=B, rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                start=start_t,
            )

            # Custom prediction table
            if opts.predictions_output_table:
                is_scalar = mtype in ("mean", "median")
                wide = opts.predictions_output_table_format == "wide" and (not is_scalar) and (len(at_vals) <= 12)
                cols: list[jasp.TableColumn] = [jasp.TableColumn(key="obs", label="Observation", type="int")]
                if (not wide) and (not is_scalar):
                    cols.append(jasp.TableColumn(key="at", label="Percentile" if mtype == "quantile" else format_time_label("Time", e.fit.get("time_unit")), type="number"))
                for vi, v in enumerate(m_vars):
                    cols.append(jasp.TableColumn(
                        key=f"p_{vi}",
                        label=display_map.get(v, jg.decode_label(v)),
                        type="string" if v in factors_set else "number",
                    ))
                rows: list[dict[str, Any]] = []
                if wide:
                    for k_i, av in enumerate(at_vals):
                        at_disp = f"{100.0 * av:g}" if mtype == "quantile" else f"{av:g}"
                        ot = f"{mtitle.replace('Predicted ', '')} ({'Percentile' if mtype == 'quantile' else 'Time'}: {at_disp})"
                        cols.append(jasp.TableColumn(key=f"m_{k_i}_est", label="Estimate", type="number", overtitle=ot))
                        if ci_on:
                            pct = f"{100.0 * ci_lvl:g}%"
                            if ci_dir != "upper":
                                cols.append(jasp.TableColumn(key=f"m_{k_i}_lcl", label=f"Lower {pct}", type="number", overtitle=ot))
                            if ci_dir != "lower":
                                cols.append(jasp.TableColumn(key=f"m_{k_i}_ucl", label=f"Upper {pct}", type="number", overtitle=ot))
                    for r_i, obs_no in enumerate(kept_obs_nums):
                        r: dict[str, Any] = {"obs": obs_no}
                        for vi, v in enumerate(m_vars):
                            r[f"p_{vi}"] = str(new_df[v][r_i]) if v in factors_set else safe_float(new_df[v][r_i])
                        for k_i in range(len(at_vals)):
                            r[f"m_{k_i}_est"] = safe_float(est[r_i, k_i])
                            if ci_on:
                                if ci_dir != "upper":
                                    r[f"m_{k_i}_lcl"] = safe_float(lcl[r_i, k_i])
                                if ci_dir != "lower":
                                    r[f"m_{k_i}_ucl"] = safe_float(ucl[r_i, k_i])
                        rows.append(r)
                else:
                    cols.append(jasp.TableColumn(key="est", label="Estimate", type="number"))
                    if ci_on:
                        _add_bound_columns(cols, ci_lvl, ci_dir, lower_key="lcl", upper_key="ucl")
                    for r_i, obs_no in enumerate(kept_obs_nums):
                        for k_i, av in enumerate(at_vals):
                            r = {"obs": obs_no}
                            if not is_scalar:
                                r["at"] = safe_float(100.0 * av if mtype == "quantile" else av)
                            for vi, v in enumerate(m_vars):
                                r[f"p_{vi}"] = str(new_df[v][r_i]) if v in factors_set else safe_float(new_df[v][r_i])
                            r["est"] = safe_float(est[r_i, k_i])
                            if ci_on:
                                if ci_dir != "upper":
                                    r["lcl"] = safe_float(lcl[r_i, k_i])
                                if ci_dir != "lower":
                                    r["ucl"] = safe_float(ucl[r_i, k_i])
                            rows.append(r)

                fns = []
                if omitted_count > 0:
                    fns.append(jasp.Footnote(id=_node_id(f"fn_omit_{mid}_{idx_e}"), text=f"{omitted_count} observation(s) had missing or unsupported predictor values and were omitted."))
                report.table(
                    _node_id(f"custom_pred_tbl_{mid}_{idx_e}_{e.subgroup_key}_{e.dist}_{e.model_id}"),
                    f"{mtitle}{suffix}",
                    columns=cols,
                    rows=rows,
                    footnotes=fns,
                )

            # Custom prediction plot (observation index on x-axis)
            if opts.predictions_output_plot:
                p_rows = []
                obs_order = [str(o) for o in kept_obs_nums]
                for r_i, obs_no in enumerate(kept_obs_nums):
                    for k_i, av in enumerate(at_vals):
                        yv = float(est[r_i, k_i])
                        if not math.isfinite(yv):
                            continue
                        s_lbl = (
                            mtitle.replace("Predicted ", "")
                            if mtype in ("mean", "median")
                            else (f"{100.0 * av:g}%" if mtype == "quantile" else f"t = {av:.4g}")
                        )
                        lo_v = float(lcl[r_i, k_i]) if math.isfinite(lcl[r_i, k_i]) else None
                        hi_v = float(ucl[r_i, k_i]) if math.isfinite(ucl[r_i, k_i]) else None
                        p_rows.append({"obs": str(obs_no), "y": yv, "lcl": lo_v, "ucl": hi_v, "series": s_lbl})
                if p_rows:
                    pdf = pl.DataFrame(p_rows)
                    y_title = mtitle.replace("Predicted ", "")
                    s_dom = list(dict.fromkeys(r["series"] for r in p_rows))
                    color_enc = (
                        alt.Color("series:N", scale=_color_scale(opts.color_palette, len(s_dom), s_dom), legend=_legend_cfg(opts.plot_legend, "Series"))
                        if len(s_dom) > 1
                        else alt.value("#1f77b4")
                    )
                    layers: list[alt.Chart] = []
                    if ci_on and ci_dir == "twoSided":
                        cdf = pdf.filter(pl.col("lcl").is_not_null() & pl.col("ucl").is_not_null())
                        if cdf.height > 0:
                            layers.append(
                                alt.Chart(cdf)
                                .mark_errorbar(clip=True)
                                .encode(
                                    x=alt.X("obs:N", title="Observation", sort=obs_order),
                                    y=alt.Y("lcl:Q", title=y_title),
                                    y2="ucl:Q",
                                    color=color_enc,
                                )
                            )
                    if len(kept_obs_nums) > 1:
                        layers.append(
                            alt.Chart(pdf)
                            .mark_line(clip=True)
                            .encode(
                                x=alt.X("obs:N", title="Observation", sort=obs_order),
                                y=alt.Y("y:Q", title=y_title),
                                color=color_enc,
                                detail="series:N",
                            )
                        )
                    layers.append(
                        alt.Chart(pdf)
                        .mark_point(filled=True, size=60, clip=True)
                        .encode(
                            x=alt.X("obs:N", title="Observation", sort=obs_order),
                            y=alt.Y("y:Q", title=y_title),
                            color=color_enc,
                            tooltip=["obs:N", "series:N", alt.Tooltip("y:Q", format=".4g")],
                        )
                    )
                    chart = alt.layer(*layers).properties(width=opts.plot_width, height=opts.plot_height)
                    report.plot(
                        _node_id(f"custom_pred_plot_{mid}_{idx_e}_{e.subgroup_key}_{e.dist}_{e.model_id}"),
                        f"{mtitle}{suffix}",
                        chart,
                        width=opts.plot_width,
                        height=opts.plot_height,
                    )

            # Dataset missing-outcome export to NEO `output_column`
            if source == "dataset" and opts.predictions_output_export_predictions_to_dataset:
                pfx = opts.predictions_output_export_predictions_to_dataset_column_prefix.strip()
                if len(entries) > 1:
                    code = f"{FLEXSURV_SHORT_CODES[e.dist]}-M{e.model_idx + 1}"
                    pfx = f"{pfx}: {code}" if pfx else code
                pfx_str = f"{pfx}: " if pfx else ""
                for k_i, av in enumerate(at_vals):
                    if mtype in ("mean", "median"):
                        lbl = mtitle.replace("Predicted ", "")
                    elif mtype == "quantile":
                        lbl = f"Percentile {100.0 * av:g}"
                    else:
                        lbl = f"{mtitle.replace('Predicted ', '')} at {av:g}"
                    custom_export_records.append({
                        "name": f"{pfx_str}{lbl}",
                        "values": est[:, k_i].tolist(),
                        "type": "scale",
                        "kept": kept_orig_indices,
                    })


# ---------------------------------------------------------------------------
# Diagnostics: Residual Plots, Density Plot, Probability Paper Plot
# ---------------------------------------------------------------------------


def _run_diagnostics(
    *,
    report: jasp.Report,
    entries: list[_FitEntry],
    opts: ParametricSurvivalOptions,
    factors_set: set[str],
    display_map: Mapping[str, str],
    df_for_entry,
    sim_rng: np.random.Generator,
    draw_cache: dict[str, np.ndarray],
    draw_key_fn,
) -> None:
    B = max(100, min(opts.confidence_interval_simulation_draws, 25_000))
    # --- 7A. Residual Plots ---
    any_res_plot = (
        opts.residual_plot_residual_vs_time
        or opts.residual_plot_residual_vs_predictors
        or opts.residual_plot_residual_vs_predicted
        or opts.residual_plot_residual_histogram
    )
    if any_res_plot:
        res_type = opts.residual_plot_residual_type
        res_label = "Cox-Snell Residuals" if res_type == "coxSnell" else "Response Residuals"
        if opts.censoring_type == "interval":
            report.callout(
                "residuals_interval_unavail",
                "Residual diagnostic plots are not available for interval-censored data.",
                level="warning",
                title="Residual Plots",
            )
        else:
            for idx_e, e in enumerate(entries):
                assert e.fit is not None
                df_fit, w_fit = df_for_entry(e)
                suffix = f" ({e.dist_label})" if len(entries) > 1 else ""
                res = _compute_residuals_for_fit(e.fit, df_fit, opts, display_map, res_type)
                rids = df_fit["__row_id"].to_list() if "__row_id" in df_fit.columns else list(range(df_fit.height))

                tu_d = e.fit.get("time_unit")
                if opts.residual_plot_residual_vs_time and opts.censoring_type == "right":
                    t_obs = col_to_float_array(df_fit[opts.time_to_event], duration_unit=tu_d)
                    ok = np.isfinite(t_obs) & np.isfinite(res)
                    if np.any(ok):
                        ch = jg.residuals_plot(
                            fitted=t_obs[ok],
                            residuals=res[ok],
                            row_ids=[rids[i] for i in np.flatnonzero(ok)],
                            x_label=format_time_label("Time", tu_d),
                            y_label=res_label,
                            add_smooth=False,
                            zero_line=(res_type == "response"),
                            width=opts.plot_width,
                            height=opts.plot_height,
                        )
                        report.plot(_node_id(f"res_time_{idx_e}_{e.dist}_{e.model_id}"), f"Residuals vs. Time{suffix}", ch, width=opts.plot_width, height=opts.plot_height)

                if opts.residual_plot_residual_vs_predicted:
                    pred_m = _compute_fitted_summary_vec(e.fit, df_fit, display_map, "mean")
                    ok = np.isfinite(pred_m) & np.isfinite(res)
                    if np.any(ok):
                        ch = jg.residuals_plot(
                            fitted=pred_m[ok],
                            residuals=res[ok],
                            row_ids=[rids[i] for i in np.flatnonzero(ok)],
                            x_label=format_time_label("Predicted Mean Survival Time", tu_d),
                            y_label=res_label,
                            add_smooth=False,
                            zero_line=(res_type == "response"),
                            width=opts.plot_width,
                            height=opts.plot_height,
                        )
                        report.plot(_node_id(f"res_pred_{idx_e}_{e.dist}_{e.model_id}"), f"Residuals vs. Predicted Time{suffix}", ch, width=opts.plot_width, height=opts.plot_height)

                if opts.residual_plot_residual_vs_predictors:
                    m_vars = _model_variables(e.model_spec)
                    for pv in m_vars:
                        if pv not in df_fit.columns:
                            continue
                        pv_lbl = display_map.get(pv, jg.decode_label(pv))
                        if pv in factors_set:
                            x_strs = col_to_str_list(df_fit[pv])
                            lvls = jasp.factor_levels(df_fit[pv])
                            ok_idx = [i for i in range(len(res)) if math.isfinite(res[i]) and x_strs[i] is not None]
                            if ok_idx:
                                rdf = pl.DataFrame({
                                    "x": [x_strs[i] for i in ok_idx],
                                    "y": [float(res[i]) for i in ok_idx],
                                    "_row_id": [rids[i] for i in ok_idx],
                                })
                                sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                                ch = (
                                    alt.Chart(rdf)
                                    .mark_circle(size=45, clip=True)
                                    .encode(
                                        x=alt.X("x:N", title=pv_lbl, sort=lvls),
                                        y=alt.Y("y:Q", title=res_label),
                                        opacity=alt.condition(sel, alt.value(0.85), alt.value(0.25)),
                                        tooltip=["x:N", alt.Tooltip("y:Q", format=".4g")],
                                    )
                                    .add_params(sel)
                                    .properties(width=opts.plot_width, height=opts.plot_height)
                                )
                                report.plot(_node_id(f"res_predvar_{idx_e}_{pv}_{e.dist}"), f"Residuals vs. {pv_lbl}{suffix}", ch, width=opts.plot_width, height=opts.plot_height)
                        else:
                            xv = col_to_float_array(df_fit[pv])
                            ok = np.isfinite(xv) & np.isfinite(res)
                            if np.any(ok):
                                ch = jg.residuals_plot(
                                    fitted=xv[ok],
                                    residuals=res[ok],
                                    row_ids=[rids[i] for i in np.flatnonzero(ok)],
                                    x_label=pv_lbl,
                                    y_label=res_label,
                                    add_smooth=False,
                                    zero_line=(res_type == "response"),
                                    width=opts.plot_width,
                                    height=opts.plot_height,
                                )
                                report.plot(_node_id(f"res_predvar_{idx_e}_{pv}_{e.dist}"), f"Residuals vs. {pv_lbl}{suffix}", ch, width=opts.plot_width, height=opts.plot_height)

                if opts.residual_plot_residual_histogram:
                    ok = np.isfinite(res)
                    if np.any(ok):
                        w_int = np.maximum(np.round(w_fit[ok]).astype(np.int64), 1)
                        res_exp = np.repeat(res[ok], w_int)
                        edges = _compute_histogram_bins(res_exp, "fd", 25)
                        counts, _ = np.histogram(res_exp, bins=edges)
                        hdf = pl.DataFrame({
                            "bin_start": edges[:-1].tolist(),
                            "bin_end": edges[1:].tolist(),
                            "count": counts.tolist(),
                        })
                        ch = (
                            alt.Chart(hdf)
                            .mark_bar(clip=True)
                            .encode(
                                x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=res_label),
                                x2=alt.X2("bin_end:Q"),
                                y=alt.Y("count:Q", title="Count"),
                                tooltip=[alt.Tooltip("bin_start:Q", format=".3g"), alt.Tooltip("bin_end:Q", format=".3g"), "count:Q"],
                            )
                            .properties(width=opts.plot_width, height=opts.plot_height)
                        )
                        report.plot(_node_id(f"res_hist_{idx_e}_{e.dist}_{e.model_id}"), f"Residual Histogram{suffix}", ch, width=opts.plot_width, height=opts.plot_height)

                # For Cox-Snell residuals, also emit Nelson-Aalen cumulative hazard vs Cox-Snell Exp(1) diagonal
                if res_type == "coxSnell":
                    ev_obs = recode_event_indicator(df_fit[opts.event_status], opts.event_indicator)
                    ok = np.isfinite(res) & np.isfinite(ev_obs)
                    if np.any(ok) and np.sum(ev_obs[ok]) > 0:
                        km_cs = kaplan_meier_fit(res[ok], ev_obs[ok], weights=w_fit[ok])
                        max_r = float(np.max(km_cs["time"])) if len(km_cs["time"]) > 0 else 1.0
                        cs_df = pl.DataFrame({"cs": km_cs["time"].tolist(), "na": km_cs["cumhaz"].tolist()})
                        ref_df = pl.DataFrame({"cs": [0.0, max_r], "na": [0.0, max_r]})
                        line_na = alt.Chart(cs_df).mark_line(interpolate="step-after", strokeWidth=2.0, clip=True).encode(
                            x=alt.X("cs:Q", title="Cox-Snell Residual"),
                            y=alt.Y("na:Q", title="Nelson-Aalen Cumulative Hazard"),
                        )
                        line_exp = alt.Chart(ref_df).mark_line(strokeDash=[5, 4], opacity=0.7, clip=True).encode(
                            x=alt.X("cs:Q", title="Cox-Snell Residual"),
                            y=alt.Y("na:Q", title="Nelson-Aalen Cumulative Hazard"),
                        )
                        ch = (line_na + line_exp).properties(width=opts.plot_width, height=opts.plot_height)
                        report.plot(_node_id(f"cs_diag_{idx_e}_{e.dist}_{e.model_id}"), f"Cox-Snell Diagnostic (Nelson-Aalen vs. Exp(1)){suffix}", ch, width=opts.plot_width, height=opts.plot_height)

    # --- 7B. Density Plot ---
    if opts.density_plot:
        log_x = opts.density_plot_x_axis_transformation == "log"
        merge_d = opts.density_plot_merge_plots_across_distributions and len({e.dist for e in entries}) > 1
        d_groups: list[tuple[str, list[_FitEntry]]] = [("", entries)] if merge_d else [
            (f"{e.dist_label}" if len(entries) > 1 else "", [e]) for e in entries
        ]
        for dg_idx, (dg_lbl, dg_entries) in enumerate(d_groups):
            tu_dg = dg_entries[0].fit.get("time_unit") if (dg_entries and dg_entries[0].fit is not None) else None
            first_df, first_w = df_for_entry(dg_entries[0])
            times_obs = _extract_surv_times(first_df, opts, time_unit=tu_dg)
            pos_t = times_obs[np.isfinite(times_obs) & (times_obs > 0.0)]
            if len(pos_t) == 0:
                continue
            tmin, tmax = float(np.min(pos_t)), float(np.max(pos_t))
            if tmax <= tmin:
                tmin, tmax = tmin * 0.8, tmax * 1.2
            t_grid = np.exp(np.linspace(math.log(max(tmin, 1e-8)), math.log(tmax), 120)) if log_x else np.linspace(0.0, tmax * 1.05, 120)

            layers: list[alt.Chart] = []
            x_title = format_time_label("Time (log scale)" if log_x else "Time", tu_dg)
            y_title = "Density"
            x_scale = alt.Scale(type="log") if log_x else alt.Scale(type="linear")

            # Optional KM-weighted observed density histogram (matches .sapmObservedDensity!)
            if opts.density_plot_observed_data and opts.censoring_type == "right":
                t_raw = col_to_float_array(first_df[opts.time_to_event], duration_unit=tu_dg)
                e_raw = recode_event_indicator(first_df[opts.event_status], opts.event_indicator)
                ok_h = np.isfinite(t_raw) & (t_raw > 0.0 if log_x else t_raw >= 0.0) & np.isfinite(e_raw)
                if np.sum(ok_h) >= 2:
                    t_vals = np.log(t_raw[ok_h]) if log_x else t_raw[ok_h]
                    w_int = np.maximum(np.round(first_w[ok_h]).astype(np.int64), 1)
                    t_rep = np.repeat(t_vals, w_int)
                    edges = _compute_histogram_bins(t_rep, opts.density_plot_observed_data_bin_width_type, opts.density_plot_observed_data_number_of_bins)
                    if not log_x:
                        edges = np.maximum(edges, 0.0)
                        edges = np.unique(edges)
                    if len(edges) >= 2:
                        km = kaplan_meier_fit(t_raw[ok_h], e_raw[ok_h], weights=first_w[ok_h])
                        km_t = np.log(km["time"]) if log_x else km["time"]
                        masses = -np.diff(np.concatenate([[1.0], km["surv"]]))
                        bin_idx = np.clip(np.digitize(km_t, edges, right=True) - 1, 0, len(edges) - 2)
                        bin_probs = np.zeros(len(edges) - 1, dtype=np.float64)
                        for bi, m_val in zip(bin_idx, masses):
                            bin_probs[bi] += max(0.0, float(m_val))
                        dens_h = bin_probs / np.maximum(np.diff(edges), 1e-12)
                        x0 = np.exp(edges[:-1]) if log_x else edges[:-1]
                        x1 = np.exp(edges[1:]) if log_x else edges[1:]
                        hdf = pl.DataFrame({"bin_start": x0.tolist(), "bin_end": x1.tolist(), "dens": dens_h.tolist()})
                        layers.append(
                            alt.Chart(hdf)
                            .mark_bar(opacity=0.35, clip=True)
                            .encode(
                                x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, scale=x_scale),
                                x2=alt.X2("bin_end:Q"),
                                y=alt.Y("dens:Q", title=y_title),
                            )
                        )

            curve_rows: list[dict[str, Any]] = []
            mtype_d = "log_density" if log_x else "density"
            for e in dg_entries:
                assert e.fit is not None
                df_f, w_f = df_for_entry(e)
                pop_prof = _build_population_profiles(e.fit, pl.DataFrame({"_dummy": [0]}), df_f, w_f, [], display_map)
                X_u, w_u = pop_prof[0]
                eta_pt = np.asarray(e.fit["eta"], dtype=np.float64).reshape(1, -1)
                p_u = _project_params(e.fit, X_u, eta_pt)  # (1, n_u)
                p_u3 = {k: v.reshape(-1, 1) for k, v in p_u.items()}
                f_u = _eval_measure_vec(e.dist, mtype_d, t_grid.reshape(1, -1), p_u3)  # (n_u, nt)
                f_avg = w_u @ f_u
                lo_d = hi_d = np.full(len(t_grid), np.nan)
                if opts.density_plot_confidence_intervals:
                    draws = _draw_joint_coefficients(e.fit, min(B, 1000), sim_rng, draw_cache, draw_key_fn(e))
                    if draws is not None:
                        p_d = _project_params(e.fit, X_u, draws)
                        p_d3 = {k: v[:, :, None] for k, v in p_d.items()}
                        f_d = _eval_measure_vec(e.dist, mtype_d, t_grid.reshape(1, 1, -1), p_d3)
                        f_d_avg = np.tensordot(f_d, w_u, axes=([1], [0]))  # (B, nt)
                        lo_d, hi_d = _ci_quantiles(f_d_avg, opts.density_plot_confidence_intervals_level, opts.confidence_interval_bounds)
                for ti, fv, lv, uv in zip(t_grid, f_avg, lo_d, hi_d):
                    if math.isfinite(fv) and (not log_x or ti > 0.0):
                        curve_rows.append({
                            "x": float(ti),
                            "y": float(fv),
                            "lcl": float(lv) if math.isfinite(lv) else None,
                            "ucl": float(uv) if math.isfinite(uv) else None,
                            "series": e.dist_label,
                        })

            if curve_rows:
                cdf = pl.DataFrame(curve_rows)
                s_dom = list(dict.fromkeys(r["series"] for r in curve_rows))
                col_enc = (
                    alt.Color("series:N", scale=_color_scale(opts.color_palette, len(s_dom), s_dom), legend=_legend_cfg(opts.plot_legend, "Distribution"))
                    if len(s_dom) > 1
                    else alt.value("#1f77b4")
                )
                if opts.density_plot_confidence_intervals:
                    ci_d = cdf.filter(pl.col("lcl").is_not_null() & pl.col("ucl").is_not_null())
                    if ci_d.height > 0:
                        layers.append(
                            alt.Chart(ci_d)
                            .mark_area(opacity=0.2, clip=True)
                            .encode(
                                x=alt.X("x:Q", title=x_title, scale=x_scale),
                                y=alt.Y("lcl:Q", title=y_title),
                                y2="ucl:Q",
                                color=col_enc,
                                detail="series:N",
                            )
                        )
                layers.append(
                    alt.Chart(cdf)
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_title, scale=x_scale),
                        y=alt.Y("y:Q", title=y_title),
                        color=col_enc,
                        detail="series:N",
                    )
                )
            if layers:
                chart = alt.layer(*layers).properties(width=opts.plot_width, height=opts.plot_height)
                report.plot(
                    _node_id(f"density_plot_{dg_idx}_{dg_lbl}"),
                    "Density Plot" + (f" ({dg_lbl})" if dg_lbl else ""),
                    chart,
                    width=opts.plot_width,
                    height=opts.plot_height,
                )

    # --- 7C. Probability Paper Plot ---
    if opts.probability_plot:
        if opts.censoring_type not in ("right", "interval"):
            report.callout(
                "prob_plot_unavail",
                "Probability plots are available for right-censored and interval-censored data.",
                level="info",
                title="Probability Plot",
            )
            return

        tu_pp = entries[0].fit.get("time_unit") if (entries and entries[0].fit is not None) else None
        canvas = _canvas_spec(opts.probability_plot_canvas, time_unit=tu_pp)
        merge_d = opts.probability_plot_merge_plots_across_distributions and len({e.dist for e in entries}) > 1
        merge_sub = opts.probability_plot_merge_plots_across_subgroups and len({e.subgroup_key for e in entries}) > 1
        if merge_d or merge_sub:
            pp_groups: list[tuple[str, list[_FitEntry]]] = [("", entries)]
        else:
            pp_groups = [
                (
                    " | ".join(p for p in [
                        e.subgroup_label if len({x.subgroup_key for x in entries}) > 1 else "",
                        e.dist_label if len({x.dist for x in entries}) > 1 else "",
                        e.model_title if len({x.model_idx for x in entries}) > 1 else "",
                    ] if p),
                    [e],
                )
                for e in entries
            ]

        y_axis = _make_prob_paper_y_axis(canvas, opts.probability_plot_grid)
        y_lims = [float(canvas["transform"](np.array([0.001]))[0]), float(canvas["transform"](np.array([0.999]))[0])]
        x_scale_type = "log" if canvas["log_x"] else "linear"

        for ppg_idx, (ppg_lbl, ppg_entries) in enumerate(pp_groups):
            emp_rows: list[dict[str, Any]] = []
            curve_rows = []
            cens_rows = []
            used_adjusted = False

            for e in ppg_entries:
                assert e.fit is not None
                df_fit, w_fit = df_for_entry(e)
                m_vars = _model_variables(e.model_spec)

                # Determine stratification groups (optional factor strata)
                strata_defs: list[tuple[str, pl.DataFrame, np.ndarray]] = []
                if opts.probability_plot_stratify_by and m_vars:
                    # Parse explicit stratify variables or default to model factors
                    sel_strat: list[str] = []
                    for item in opts.probability_plot_stratify_by_variables:
                        d = unwrap_qml(item)
                        if isinstance(d, dict) and d.get("stratify"):
                            vn = coerce_single_str(d.get("variable", ""))
                            if vn in m_vars and vn in df_fit.columns:
                                sel_strat.append(vn)
                    if not sel_strat:
                        sel_strat = [v for v in m_vars if v in factors_set and v in df_fit.columns]
                    if sel_strat:
                        # Build strata combinations preserving factor level order
                        per_lvls = []
                        for sv in sel_strat:
                            if sv in factors_set:
                                per_lvls.append([(lv, np.array([x == lv for x in col_to_str_list(df_fit[sv])], dtype=bool)) for lv in jasp.factor_levels(df_fit[sv])])
                            else:
                                arr_s = col_to_float_array(df_fit[sv])
                                _, s_lbls, s_ms = _covariate_group_values(arr_s, w_fit, display_map.get(sv, sv), opts, None)
                                per_lvls.append(list(zip(s_lbls, s_ms)))
                        for combo in itertools.product(*per_lvls):
                            m_comb = np.ones(df_fit.height, dtype=bool)
                            lbl_parts = []
                            for (lv_txt, mk), sv in zip(combo, sel_strat):
                                m_comb &= mk
                                lbl_parts.append(f"{display_map.get(sv, sv)} = {lv_txt}" if sv in factors_set else lv_txt)
                            if np.any(m_comb):
                                idx_m = np.flatnonzero(m_comb).tolist()
                                strata_defs.append((" | ".join(lbl_parts), df_fit[idx_m], w_fit[m_comb]))

                if not strata_defs:
                    strata_defs = [("", df_fit, w_fit)]

                for st_lbl, st_df, st_w in strata_defs:
                    series_parts = []
                    if merge_d and len({x.dist for x in ppg_entries}) > 1:
                        series_parts.append(e.dist_label)
                    if merge_sub and len({x.subgroup_key for x in ppg_entries}) > 1:
                        series_parts.append(e.subgroup_label)
                    if st_lbl:
                        series_parts.append(st_lbl)
                    series_name = " | ".join(series_parts) if series_parts else e.dist_label

                    # Reference design for this stratum (weighted average design of stratum)
                    spec = DIST_SPECS[e.dist]
                    n_st = st_df.height
                    X_st: dict[str, np.ndarray] = {}
                    X_ref: dict[str, np.ndarray] = {}
                    w_st_norm = st_w / float(np.sum(st_w))
                    for pname in spec.pars:
                        eq_m = e.fit["equations_meta"].get(pname)
                        if eq_m and e.fit["slope_indices_by_param"].get(pname):
                            Xm = _eval_equation_design(st_df, eq_m, display_map)
                            X_st[pname] = Xm
                            X_ref[pname] = (w_st_norm @ Xm).reshape(1, -1)
                        else:
                            X_st[pname] = np.zeros((n_st, 0))
                            X_ref[pname] = np.zeros((1, 0))

                    # Empirical points (right-censored rank-adjusted or interval-censored Turnbull)
                    tu_st = e.fit.get("time_unit")
                    if opts.censoring_type == "right":
                        t_st = col_to_float_array(st_df[opts.time_to_event], duration_unit=tu_st)
                        ev_st = recode_event_indicator(st_df[opts.event_status], opts.event_indicator)
                        # AFT reference-time adjustment when covariates vary within stratum
                        t_disp = t_st.copy()
                        if any(X_st[p].shape[1] > 0 for p in spec.pars):
                            eta_pt = np.asarray(e.fit["eta"], dtype=np.float64).reshape(1, -1)
                            p_ind = {k: v.ravel() for k, v in _project_params(e.fit, X_st, eta_pt).items()}
                            p_rf = {k: np.full(n_st, float(v.ravel()[0])) for k, v in _project_params(e.fit, X_ref, eta_pt).items()}
                            loc_p = spec.location
                            if np.max(np.abs(p_ind[loc_p] - p_rf[loc_p])) > 1e-10 * max(1.0, float(np.max(np.abs(p_rf[loc_p])))):
                                used_adjusted = True
                                if e.dist != "gompertz":
                                    if loc_p in ("mu", "meanlog"):
                                        off_t = p_rf[loc_p] - p_ind[loc_p]
                                    elif loc_p == "rate":
                                        off_t = np.log(p_ind[loc_p]) - np.log(p_rf[loc_p])
                                    else:
                                        off_t = np.log(p_rf[loc_p]) - np.log(p_ind[loc_p])
                                    t_disp = np.exp(np.log(np.maximum(t_st, 1e-300)) + off_t)
                                else:
                                    _, lc_i, _ = flexsurv_eval(e.dist, t_st, p_ind)
                                    t_disp = _eval_ppf_vec(e.dist, np.exp(np.clip(lc_i, -700.0, 0.0)), p_rf)

                        if opts.probability_plot_empirical_points:
                            ft, fp = _empirical_plotting_positions(
                                t_disp, ev_st, st_w,
                                method=opts.probability_plot_plotting_position,
                                rank_adj=opts.probability_plot_rank_adjustment,
                                ties=opts.probability_plot_ties,
                            )
                            if len(ft) > 0:
                                yt = canvas["transform"](fp)
                                for tv, pv, yv in zip(ft, fp, yt):
                                    if math.isfinite(tv) and tv > 0.0 and math.isfinite(yv):
                                        emp_rows.append({
                                            "time": float(tv),
                                            "y": float(yv),
                                            "prob": float(pv * 100.0),
                                            "coord": f"{tv:.3g}, {pv * 100.0:.3g}%",
                                            "series": series_name,
                                        })
                        if opts.probability_plot_censoring_events:
                            c_ts = t_disp[(ev_st == 0.0) & np.isfinite(t_disp) & (t_disp > 0.0)]
                            for ct in c_ts:
                                cens_rows.append({"time": float(ct), "y": y_lims[0], "series": series_name})
                        pos_times = t_disp[np.isfinite(t_disp) & (t_disp > 0.0)]
                    else:
                        # Interval censoring -> Turnbull NPMLE empirical points
                        t1_st = col_to_float_array(st_df[opts.interval_start], duration_unit=tu_st)
                        t2_st = col_to_float_array(st_df[opts.interval_end], duration_unit=tu_st)
                        tb = turnbull_fit(t1_st, t2_st, weights=st_w)
                        if opts.probability_plot_empirical_points and len(tb["time"]) > 0:
                            fp = np.clip(1.0 - tb["surv"], 1e-6, 1.0 - 1e-6)
                            yt = canvas["transform"](fp)
                            for tv, pv, yv in zip(tb["time"], fp, yt):
                                if math.isfinite(tv) and tv > 0.0 and math.isfinite(yv):
                                    emp_rows.append({
                                        "time": float(tv),
                                        "y": float(yv),
                                        "prob": float(pv * 100.0),
                                        "coord": f"{tv:.3g}, {pv * 100.0:.3g}%",
                                        "series": series_name,
                                    })
                        all_it = np.concatenate([t1_st[np.isfinite(t1_st)], t2_st[np.isfinite(t2_st)]])
                        pos_times = all_it[all_it > 0.0]

                    # Fitted probability curve + CI band
                    if opts.probability_plot_fitted_curve and len(pos_times) > 0:
                        tmin_p, tmax_p = float(np.min(pos_times)), float(np.max(pos_times))
                        if tmax_p <= tmin_p:
                            tmin_p, tmax_p = tmin_p * 0.5, tmax_p * 1.5
                        t_seq = np.exp(np.linspace(math.log(tmin_p), math.log(tmax_p), 90)) if canvas["log_x"] else np.linspace(tmin_p, tmax_p, 90)
                        est_f, lo_f, hi_f = _predict_design_scenarios(
                            e.fit, X_ref, "failure", t_seq,
                            ci=opts.probability_plot_confidence_intervals,
                            ci_level=opts.probability_plot_confidence_intervals_level,
                            ci_direction=opts.confidence_interval_bounds,
                            B=min(B, 2000), rng=sim_rng, draw_cache=draw_cache, cache_key=draw_key_fn(e),
                        )
                        f_p = np.clip(est_f[0], 1e-9, 1.0 - 1e-9)
                        y_c = canvas["transform"](f_p)
                        y_lo = np.where(np.isfinite(lo_f[0]), canvas["transform"](np.clip(lo_f[0], 1e-9, 1.0 - 1e-9)), np.nan)
                        y_hi = np.where(np.isfinite(hi_f[0]), canvas["transform"](np.clip(hi_f[0], 1e-9, 1.0 - 1e-9)), np.nan)
                        for tv, yv, lv, uv, pv in zip(t_seq, y_c, y_lo, y_hi, f_p):
                            if math.isfinite(yv):
                                curve_rows.append({
                                    "time": float(tv),
                                    "y": float(yv),
                                    "lcl": float(lv) if math.isfinite(lv) else None,
                                    "ucl": float(uv) if math.isfinite(uv) else None,
                                    "prob": float(pv * 100.0),
                                    "series": series_name,
                                })

            if not emp_rows and not curve_rows:
                continue

            x_title = ("Adjusted " + canvas["x_title"].lower()) if used_adjusted else canvas["x_title"]
            s_dom = list(dict.fromkeys([r["series"] for r in curve_rows] + [r["series"] for r in emp_rows]))
            has_multi = len(s_dom) > 1
            col_enc = (
                alt.Color("series:N", scale=_color_scale(opts.probability_plot_color_palette, len(s_dom), s_dom), legend=_legend_cfg(opts.probability_plot_legend, "Series"))
                if has_multi
                else alt.value("#1f77b4")
            )
            x_enc = alt.X("time:Q", title=x_title, scale=alt.Scale(type=x_scale_type), axis=alt.Axis(grid=opts.probability_plot_grid))
            y_scale = alt.Scale(domain=y_lims)

            layers = []
            if curve_rows:
                cdf = pl.DataFrame(curve_rows)
                if opts.probability_plot_confidence_intervals:
                    if opts.confidence_interval_bounds == "twoSided":
                        ci_df = cdf.filter(pl.col("lcl").is_not_null() & pl.col("ucl").is_not_null())
                        if ci_df.height > 0:
                            layers.append(
                                alt.Chart(ci_df)
                                .mark_area(opacity=0.2, clip=True)
                                .encode(x=x_enc, y=alt.Y("lcl:Q", axis=y_axis, scale=y_scale), y2="ucl:Q", color=col_enc, detail="series:N")
                            )
                    else:
                        bc = "lcl" if opts.confidence_interval_bounds == "lower" else "ucl"
                        ci_df = cdf.filter(pl.col(bc).is_not_null())
                        if ci_df.height > 0:
                            layers.append(
                                alt.Chart(ci_df)
                                .mark_line(strokeDash=[5, 4], opacity=0.75, clip=True)
                                .encode(x=x_enc, y=alt.Y(f"{bc}:Q", axis=y_axis, scale=y_scale), color=col_enc, detail="series:N")
                            )
                layers.append(
                    alt.Chart(cdf)
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y("y:Q", axis=y_axis, scale=y_scale),
                        color=col_enc,
                        detail="series:N",
                        tooltip=["series:N", alt.Tooltip("time:Q", format=".4g"), alt.Tooltip("prob:Q", title="Failure %", format=".2f")],
                    )
                )

            if emp_rows:
                edf = pl.DataFrame(emp_rows)
                layers.append(
                    alt.Chart(edf)
                    .mark_point(filled=True, size=55, clip=True)
                    .encode(
                        x=x_enc,
                        y=alt.Y("y:Q", axis=y_axis, scale=y_scale),
                        color=col_enc,
                        tooltip=["series:N", alt.Tooltip("time:Q", format=".4g"), alt.Tooltip("prob:Q", title="Empirical %", format=".2f")],
                    )
                )
                if opts.probability_plot_empirical_points_coordinates:
                    layers.append(
                        alt.Chart(edf)
                        .mark_text(align="left", dx=5, dy=-5, fontSize=9, clip=True)
                        .encode(x=x_enc, y=alt.Y("y:Q", axis=y_axis, scale=y_scale), text="coord:N")
                    )

            if cens_rows:
                c_df = pl.DataFrame(cens_rows)
                layers.append(
                    alt.Chart(c_df)
                    .mark_tick(thickness=1.2, size=8, opacity=0.6, clip=True)
                    .encode(x=x_enc, y=alt.Y("y:Q", axis=y_axis, scale=y_scale), color=col_enc)
                )

            chart = alt.layer(*layers).properties(width=max(opts.plot_width, 500), height=max(opts.plot_height, 360))
            report.plot(
                _node_id(f"prob_plot_{ppg_idx}_{ppg_lbl}_{canvas['name']}"),
                "Probability Plot" + (f" ({ppg_lbl})" if ppg_lbl else ""),
                chart,
                width=max(opts.plot_width, 500),
                height=max(opts.plot_height, 360),
            )
