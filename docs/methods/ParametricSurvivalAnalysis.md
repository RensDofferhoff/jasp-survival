# Methods Card: Parametric & Parametric Mixture Survival Analysis (`jaspSurvivalNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, all 10 `flexsurv` parametric survival families, four censoring mechanisms, ancillary parameter regression, Accelerated Life Testing (ALT) covariate transformations, finite $K$ component parametric mixture survival models with EM warm-starts and minimum-spread constraints, predictions (including NEO multi-dataset `predictionData` binding), contour/probability-paper plots, `@jasp.step` caching, and dataset column exports in `jasp-survival` (`src/jasp_survival/parametric.py`, `src/jasp_survival/parametric_mixture.py`, and `src/jasp_survival/_common.py`).

- **Module ID:** `jaspSurvivalNeo` (`jasp_survival`)
- **Analysis ID(s):** `ParametricSurvivalAnalysis`, `ParametricMixtureSurvivalAnalysis`
- **Python Source Files:** `src/jasp_survival/__init__.py`, `_common.py`, `parametric.py`, `parametric_mixture.py`
- **Core `jasp-stats` & Engine Functions:** `jasp_stats.contrast_matrix`, `jasp_stats.r_quantile`, `jasp_stats.safe_std` (see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLMs, Mixed Models & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)), paired with pure NumPy/SciPy survival kernels in `_common.py` (`DIST_SPECS`, `flexsurv_eval`, `flexsurv_ppf`, `flexsurv_mean`, `flexsurv_rmst`, `censored_loglik_per_obs`, `kaplan_meier_fit`, `turnbull_fit`), `parametric.py` (`_fit_single_parametric`, `_fit_parametric_model_step`, `_compile_equation_design`, `_predict_design_scenarios`, `_predict_population_scenarios`, `_predict_ratio_scenarios`, `_compute_marching_squares`), and `parametric_mixture.py` (`_fit_mixture_core`, `_fit_mixture_step`, `_run_em`, `_build_starts`, `_build_constraint_spec`, `_mixture_eval_curves`, `_mixture_quantile`, `_mixture_rmst_grid`, `_predict_curve_with_ci`, `_predict_lifetime_with_ci`).
- **Reference R Implementation:** `jaspSurvival` + `flexsurv` (`flexsurvreg`, `normboot.flexsurvreg`, `summary.flexsurvreg`) + `survival` (`Surv`, `survfit`) + `splines` (`ns`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Supported `flexsurv` Parametric Distributions (`DIST_SPECS`, `flexsurv_eval`)

Both `ParametricSurvivalAnalysis` and `ParametricMixtureSurvivalAnalysis` support all 10 parametric survival distributions defined in `flexsurv`, sharing exact parameterizations, location-parameter designations, link functions (`log` for strictly positive parameters, `identity` for real-valued parameters), and boundary densities at $t = 0$ (`_flexsurv_logpdf_at_zero`):

| Distribution (`flexsurv` code) | Parameters `(links)` | Location | Ancillary Slots | Notes |
|---|---|---|---|---|
| Exponential (`exp`) | `rate` (`log`) | `rate` | — | PH & AFT; $S(t) = e^{-\lambda t}$ |
| Weibull (`weibull`) | `shape` (`log`), `scale` (`log`) | `scale` | `shape` | AFT & PH; $S(t) = \exp(-(t/\sigma)^a)$ |
| Log-normal (`lnorm`) | `meanlog` (`identity`), `sdlog` (`log`) | `meanlog` | `sdlog` | AFT; $\ln T \sim \mathcal{N}(\mu, \sigma^2)$ |
| Log-logistic (`llogis`) | `shape` (`log`), `scale` (`log`) | `scale` | `shape` | AFT & PO; $S(t) = (1 + (t/\sigma)^a)^{-1}$ |
| Gamma (`gamma`) | `shape` (`log`), `rate` (`log`) | `rate` | `shape` | $f(t) = \beta^a t^{a-1} e^{-\beta t} / \Gamma(a)$ |
| Gompertz (`gompertz`) | `shape` (`identity`), `rate` (`log`) | `rate` | `shape` | PH; $h(t) = b e^{a t}$; cure fraction $e^{b/a}$ if $a < 0$ |
| Generalized gamma (`gengamma`) | `mu` (`identity`), `sigma` (`log`), `Q` (`identity`) | `mu` | `sigma`, `Q` | Prentice (1974); $Q \to 0$ limit is log-normal |
| Generalized gamma original (`gengamma.orig`) | `shape` (`log`), `scale` (`log`), `k` (`log`) | `scale` | `shape`, `k` | Stacy (1962); $(T/a)^b \sim \mathrm{Gamma}(k, 1)$ |
| Generalized F (`genf`) | `mu` (`identity`), `sigma` (`log`), `Q` (`identity`), `P` (`log`) | `mu` | `sigma`, `Q`, `P` | Prentice (1975); $P \to 0$ limit is `gengamma` |
| Generalized F original (`genf.orig`) | `mu` (`identity`), `sigma` (`log`), `s1` (`log`), `s2` (`log`) | `mu` | `sigma`, `s1`, `s2` | $\ln T = \mu + \sigma \ln F_{2 s_1, 2 s_2}$ |

For Prentice's generalized gamma (`_gengamma_log_eval`, $|Q| \ge 10^{-6}$), setting $w = (\ln t - \mu)/\sigma$, $k = Q^{-2}$, and $u = k e^{Q w}$ gives density and survival:

```math
f(t) = \frac{|Q|\,k^k}{\sigma t\,\Gamma(k)} \exp\!\bigl(k Q w - u\bigr),
\qquad
S(t) =
\begin{cases}
Q_{\mathrm{inc}}(k, u), & Q > 0, \\
P_{\mathrm{inc}}(k, u), & Q < 0,
\end{cases}
\tag{1}
```

where $P_{\mathrm{inc}}$ and $Q_{\mathrm{inc}} = 1 - P_{\mathrm{inc}}$ are the regularized lower and upper incomplete gamma functions; for $|Q| < 10^{-6}$, the exact log-normal limit is evaluated directly. For Prentice's generalized F (`_genf_log_eval`, $P \ge 10^{-7}$), setting $\delta = \sqrt{Q^2 + 2P}$, $s_1 = 2 / (Q^2 + 2P + Q\delta)$, and $s_2 = 2 / (Q^2 + 2P - Q\delta)$ reduces evaluation to `genf.orig` with $(\mu, \sigma/\delta, s_1, s_2)$ via the stabilized logistic transformation $z = \mathrm{expit}\bigl(\delta(\ln t - \mu)/\sigma + \ln(s_1/s_2)\bigr) \sim \mathrm{Beta}(s_1, s_2)$.

---

### 1.2 Censoring Mechanisms & Log-Likelihood (`censored_loglik_per_obs`)

With integer frequency weights $w_i \ge 1$ (`weights`, defaulting to $w_i = 1$), the weighted log-likelihood $\ell(\theta) = \sum_{i=1}^{n} w_i \ell_i(\theta)$ handles four censoring types:

```math
\ell_i(\theta) =
\begin{cases}
\delta_i \ln f(t_i) + (1 - \delta_i) \ln S(t_i), & \text{right censoring}, \\[4pt]
\delta_i \ln f(t_i) + (1 - \delta_i) \ln F(t_i), & \text{left censoring}, \\[4pt]
\delta_i \ln f(t_{i2}) + (1 - \delta_i) \ln S(t_{i2}) - \ln S(t_{i1}), & \text{counting (left-truncated on } (t_{i1}, t_{i2}]\text{)}, \\[4pt]
\ln f(t_{i1}) \;\text{if } t_{i1} = t_{i2},\;\;
\ln F(t_{i2}) \;\text{if } t_{i1} = -\infty,\;\;
\ln S(t_{i1}) \;\text{if } t_{i2} = +\infty,\;\;
\ln\!\bigl(S(t_{i1}) - S(t_{i2})\bigr) \;\text{if } t_{i1} < t_{i2}, & \text{interval censoring.}
\end{cases}
\tag{2}
```

Interval-censored probability differences are computed in log space using whichever of $S(t_{i1}) - S(t_{i2})$ or $F(t_{i2}) - F(t_{i1})$ avoids catastrophic cancellation.

---

### 1.3 Single-Component Regression, Ancillary Equations & ALT Transformations (`ParametricSurvivalAnalysis`)

For any distribution parameter $p \in \mathcal{P}$ with link function $g_p \in \lbrace \ln, \mathrm{id} \rbrace$, `ParametricSurvivalAnalysis` models observation $i$ as:

```math
g_p(\theta_{ip}) = \eta_{0p} + x_{ip}^{\top} \beta_p,
\tag{3}
```

where the location parameter is always modeled by `modelTerms` and up to three ancillary parameters (`ANCILLARY_SLOTS[dist]`) may optionally carry independent regression equations (`modelAncillaryParameterRegression = True`).

- **Factor Contrasts (`_build_contrast_matrix`):** Delegates to `jasp_stats.contrast_matrix` for `treatment` (first level reference), `SAS` (last level reference), `sum`, `helmert`, and `poly` (orthogonal polynomial), preserving exact `jasp.factor_levels()` order. Interactions follow R `expand.grid` column order (first variable varies fastest).
- **Covariate & ALT Stress Transformations (`_transform_covariate_fit`):** Supports 10 transformations in advanced specification: `scale` (weighted z-score), `power` ($\ln x$), `customPower` ($m \log_b x$), `arrhenius` ($1 / (k_B T_K)$ with exact SI Boltzmann constant $k_B = 1.380649 \times 10^{-23} / 1.602176634 \times 10^{-19}$ eV/K), `eyring` ($1/T_K$ plus an automatically injected structural fixed $\ln T_K$ term on the location equation with fixed slope $+1$ for rate-location `exp`/`gamma` and $-1$ for scale/log-location families; disallowed for `gompertz` and ancillary equations), `reciprocal` ($1/x$), `customExponent` ($x^p$), `root` (signed odd integer roots or nonnegative even/fractional roots $x^{1/d}$), weighted orthogonal `polynomial` (3-term recurrence matching R `stats::poly(..., raw=FALSE)`), and `naturalSpline` (cubic B-spline with QR zero-second-derivative boundary nullspace and linear extrapolation matching R `splines::ns(..., intercept=FALSE)`).
- **Fixed Parameter & Slope Restrictions:** Baseline parameters (`restrictParametersValues`) and main-effect regression slopes (`parameterRestriction`) can be held constant; fixed indices are excluded from optimization, $\mathrm{df}$, and covariance estimation.
- **Standardized MLE & Observed Fisher Information (`_fit_single_parametric`):** Design columns are centered (when the baseline intercept is free) and RMS-scaled via linear transformation $\eta = J \gamma + \text{offset}$, and Gompertz times are scaled by $c = \max |t|$ ($a^{\star} = c a$, $\ln b^{\star} = \ln b + \ln c$, with exact log-likelihood adjustment $-N_{\mathrm{exact}} \ln c$). Optimization evaluates multi-start moment initializations (`_moment_initial_params`) plus optional weighted OLS log-time warm starts across `L-BFGS-B` and unconstrained `BFGS`, with `Nelder-Mead` + `BFGS` polish for non-converged or complex families (`gengamma`, `gengamma.orig`, `genf`, `genf.orig`, `gompertz`). The observed information matrix $H_{\mathrm{std}}$ is computed via symmetric central finite differences (`_numerical_hessian`, trying step scales `1e-4`, `5e-4`, `1e-3`, `5e-5`), inverted after diagonal normalization (`_invert_observed_info`), and mapped back to original link coordinates by $V = J_{\mathrm{ff}} V_{\mathrm{std}} J_{\mathrm{ff}}^{\top}$.
- **Model Selection & Nested LRT:** Computes $\mathrm{AIC} = -2\ell + 2 \mathrm{df}$, $\mathrm{BIC} = -2\ell + \mathrm{df}\ln N_{\mathrm{eff}}$, Akaike/BIC weights $w_m = \exp(-\frac{1}{2}\Delta_m) / \sum_j \exp(-\frac{1}{2}\Delta_j)$, and sequential likelihood-ratio tests $\chi^2 = \max(0, 2(\ell_1 - \ell_0))$ with $\mathrm{df} = \mathrm{df}_1 - \mathrm{df}_0$ only when affine column-space rank testing (`_models_are_nested`) verifies nesting.
- **Predictions, RMST & Shared-Draw Simulation CIs:** Supports conditional survival starting at $t_0 \ge 0$ (`predictionsConditionalTime`), survival/failure probability, hazard, cumulative hazard, mean, median, quantiles, RMST (evaluated via a singularity-removing substitution $u = t_0 + (t - t_0) s^2$ with 48-point Gauss–Legendre quadrature in `_eval_rmst_vec`), Time Ratio $T_{\mathrm{cur}} / T_{\mathrm{ref}}$, and Acceleration Factor $T_{\mathrm{ref}} / T_{\mathrm{cur}}$. Unassigned predictors can be held at `average` (weighted mean for covariates; equal-weight average over factor levels), `reference` ($0$ / reference level), `custom`, or `population` (exact cohort-averaged survival/hazard/RMST/brentq-inverted quantiles). Confidence intervals draw $B$ (`confidenceIntervalSimulationDraws`, default `10000`) shared parameter vectors from $\mathcal{N}(\hat{\eta}_{\mathrm{free}}, \hat{V})$ via Cholesky/eigen decomposition (`_draw_joint_coefficients`), supporting `twoSided`, `lower`, and `upper` bounds.

---

### 1.4 Finite Parametric Mixture Survival Models (`ParametricMixtureSurvivalAnalysis`)

For $K \ge 1$ latent subpopulations sharing one of the 10 `flexsurv` families with mixing probabilities $\pi_1, \dots, \pi_K > 0$ ($\sum_{k=1}^{K} \pi_k = 1$), the mixture survival, density, and hazard functions are:

```math
S_{\mathrm{mix}}(t) = \sum_{k=1}^{K} \pi_k S_k(t),
\qquad
f_{\mathrm{mix}}(t) = \sum_{k=1}^{K} \pi_k f_k(t),
\qquad
h_{\mathrm{mix}}(t) = \frac{\sum_{k=1}^{K} \pi_k S_k(t) h_k(t)}{\sum_{k=1}^{K} \pi_k S_k(t)}.
\tag{4}
```

Mixing weights are parameterized unconstrained via stick-breaking logits $\alpha_1, \dots, \alpha_{K-1}$ ($v_k = \mathrm{expit}(\alpha_k)$, $\pi_k = v_k \prod_{j < k} (1 - v_j)$, $\pi_K = \prod_{j=1}^{K-1}(1 - v_j)$ in log space via `_stick_breaking_log_probs`). Covariates and treatment-coded factors enter each component's location link independently: $g_{\mathrm{loc}}(\theta_{ik,\mathrm{loc}}) = u_{k,\mathrm{loc}} + x_i^{\top}\beta_k$ (parameter vector layout $[u_1, \dots, u_K, \alpha_1, \dots, \alpha_{K-1}, \beta_1, \dots, \beta_K]$). For `counting` censoring, the exact left-truncated mixture log-likelihood is $\ln \sum_k \pi_k L_{ik}^{\mathrm{untrunc}} - \ln \sum_k \pi_k S_k(t_{i1})$ (`_mixture_loglik_per_obs`), while posterior responsibilities $\gamma_{ik} = P(Z_i = k \mid \text{data}_i)$ cancel the truncation denominator (`_mixture_posterior`). Unless parameters are fixed by the user, components are canonically ordered by ascending baseline median lifetime (`_component_order`).

- **Minimum Spread Constraint (`_build_constraint_spec`):** Prevents single-observation likelihood spikes for `lnorm`, `weibull`, `llogis`, and `gamma` by enforcing component log-time standard deviation $\sigma_{\ln T, k} \ge \varepsilon$ (either `relative` $\varepsilon = r \hat{\sigma}_{\ln T, 1}$ against a converged 1-component reference fit, or `absolute` $\varepsilon$ set to `mixtureMinimumLogTimeSd`):

```math
\text{lnorm: } \sigma_k \ge \varepsilon,
\qquad
\text{weibull: } a_k \le \frac{\pi}{\sqrt{6}\,\varepsilon},
\qquad
\text{llogis: } a_k \le \frac{\pi}{\sqrt{3}\,\varepsilon},
\qquad
\text{gamma: } \psi_1(a_k) \ge \varepsilon^2,
\tag{5}
```

where the gamma upper shape bound solves $\ln \psi_1(e^x) = 2 \ln \varepsilon$ via `brentq` (`_gamma_shape_bound`). When a fitted component hits an active bound ($|\hat{u} - u_{\mathrm{bound}}| \le 10^{-6}$), standard errors, CIs, and LRTs are suppressed.

- **Multi-Start EM + Direct MLE Polish (`_build_starts`, `_run_em`, `_fit_mixture_core`):**
  1. Constructs soft posterior initializations across user membership probabilities `mixtureStartMembershipProbabilities` (default `"0.95, 0.99"`) from up to five strategies: 1D $k$ means on $\ln t$ (20 trials), equal-size quantile partitions, asymmetric tail partitions (`tails`), censoring-adjusted median splitting of each component of the $(K - 1)$ solution (`_split_posterior`), and `mixtureStartingValuesRandomCount` (default `10`) random-center partitions.
  2. Runs up to `mixtureEmIterations` (default `10`) generalized EM iterations (`_run_em`) with per-component monotonicity checks, retaining states after iteration 1 and the final iteration.
  3. Polishes each state directly on the exact censored mixture log-likelihood via box-bounded `L-BFGS-B` (plus unconstrained `BFGS` if unconstrained and $|\nabla|_\infty > 10^{-5}$), caching identical starting vectors rounded to 4 decimals.
  4. Flags candidates as degenerate if $\min_k \mathrm{ESS}_k < 3$, $\min_k \mathrm{IQR}_{\ln t, k} / \max_k \mathrm{IQR}_{\ln t, k} < 0.01$, any non-location log parameter satisfies $|u| > 15$, the optimizer fails to converge, or (in unconstrained fits) the observed negative log-likelihood Hessian is singular (`_hessian_diagnostics`). Selects the highest-likelihood eligible candidate, reports replication counts, next-best log-likelihood, collapsed components ($\pi_k < 10^{-3}$ or diverging parameters), and coinciding component pairs ($\max_i |F_j(t_i) - F_k(t_i)| < 0.01$).
- **Mixture Summaries, Entropy & Inference:** Overall mean $\mathbb{E}[T_{\mathrm{mix}}] = \sum_k \pi_k \mathbb{E}[T_k]$, RMST $\int_0^t S_{\mathrm{mix}}(u) du$ via 5-point Gauss–Legendre cumulative segments (`_mixture_rmst_grid`), and mixture quantiles $F_{\mathrm{mix}}^{-1}(p)$ via component-quantile bracketing and `brentq` root-finding in $\ln t$ (`_mixture_quantile`, respecting Gompertz cure fractions). Mixing-weight CIs use logit-scale delta method (`_mixing_probs_with_ci`); lifetime/RMST CIs use log-scale delta method (`_delta_method_se`); curve CIs draw from $\mathcal{N}(\hat{\theta}_{\mathrm{free}}, \hat{V}_{\mathrm{free}})$ (`_predict_curve_with_ci`). Classification relative entropy is:

```math
E_{\mathrm{rel}} = 1 - \frac{-\sum_{i=1}^{n} w_i \sum_{k=1}^{K} \gamma_{ik} \ln \gamma_{ik}}{N_{\mathrm{eff}} \ln K}.
\tag{6}
```

---

### 1.5 Residuals, Density Histograms & Probability Paper Plots

- **Residuals (`_compute_residuals_for_fit`, `_compute_obs_residuals`):** Unavailable for `interval` censoring. Response residuals are $r_i^{\mathrm{resp}} = t_i - \hat{\mathbb{E}}[T \mid x_i]$; Cox–Snell residuals are $r_i^{\mathrm{CS}} = \hat{H}(t_i) - \hat{H}(t_{i0})$ (with $t_{i0} = 0$ outside `counting` censoring), paired with a Nelson–Aalen cumulative hazard vs. unit-exponential $45^{\circ}$ reference plot.
- **Observed Density Histogram:** For right-censored data, Kaplan–Meier probability mass jumps $-\Delta \hat{S}(t_j)$ are accumulated into histogram bins (Freedman–Diaconis, Sturges, Scott, Doane, or manual via `jg.histogram_bin_edges`) on the $t$ or $\ln t$ scale (multiplying fitted densities by $t$ on the $\ln t$ axis).
- **Probability Paper Plots:** Four transformed failure-probability canvases (`weibull` $\ln(-\ln(1 - p))$ vs. $\ln t$, `exponential` $-\ln(1 - p)$ vs. $t$, `lognormal` $\Phi^{-1}(p)$ vs. $\ln t$, `loglogistic` $\ln(p/(1 - p))$ vs. $\ln t$), six plotting positions (`median` Beta median rank, `benard`, `hazen`, `mean`, `blom`, `kaplanMeier`), Herd–Johnson or Kaplan–Meier rank adjustments, ties aggregation (`none`, `highest`, `lowest`, `mean`), AFT reference-time covariate adjustment and interval-censored Turnbull EM NPMLE (`turnbull_fit`) in `ParametricSurvivalAnalysis`.

---

## 2. QML Option Mapping & Defaults

### 2.1 Shared & `ParametricSurvivalAnalysis` Options (`ParametricSurvivalOptions`)

| Section | QML Options | Defaults | Notes |
|---|---|---|---|
| **Variables & Censoring** | `censoringType`, `censoringSummary`, `timeToEvent`, `eventStatus`, `eventIndicator`, `intervalStart`, `intervalEnd`, `covariates`, `factors`, `weights`, `subgroup` | `"right"`, `False`, `""`/`[]` | Censoring $\in$ `right`, `left`, `interval`, `counting` |
| **Distributions** | `distribution`, 10 `selectedParametricDistributions*`, `restrictParameters`, `restrictParametersValues` | `"weibull"`, 8 core `True` (`*Original` `False`), `False`, `[]` | `distribution` accepts any single family, `"all"`, `"bestAic"`, or `"bestBic"` |
| **Models & Ancillary** | `modelTerms`, `modelAdvancedSpecification*`, `modelAncillaryParameterRegression`, `modelAncillaryParameter{1..3}*`, `interpretModel` | 1 null model, `False`, `"all"` | Up to 3 ancillary slots (`ParametricSurvivalAnalysis` only); `interpretModel` $\in$ `all`, `bestAic`, `bestBic`, or model ID |
| **Statistics** | `modelSummary`, `modelSummaryRankModels`, `modelSummaryRankModelsBy`, `modelSummaryAicWeights`, `modelSummaryBicWeights`, `coefficients`, `coefficientsConfidenceIntervals`, `coefficientsConfidenceIntervalsLevel`, `coefficientsCovarianceMatrix`, `fittedModelEquation`, `fittedModelEquationDecimals`, `sequentialModelComparison` | `True`, `False`, `"aic"`, `False`, `False`, `True`, `True`, `0.95`, `False`, `False`, `3`, `False` | `confidenceIntervalBounds` (`"twoSided"`), `confidenceIntervalSimulationDraws` (`10000`), `setSeed` (`False`), `seed` (`1`) |
| **Predictions** | 8 `predictionsOutcome*` (`survivalTime`, `timeRatio`, `relativeSurvivalTime`, `survivalProbability`, `failureProbability`, `hazard`, `cumulativeHazard`, `restrictedMeanSurvivalTime`), `predictionsPredictFor`, `predictionsConditionalTime`, `predictionsOutputPlotType`, `predictionsUnassignedReferenceValues`, `predictionsOutputPlot`, `predictionsOutputTable`, `predictionsOutputTableFormat` | all outcomes `False`, `"variables"`, `0.0`, `"standard"`, `"average"`, `True`, `False`, `"wide"` | `predictionsPredictFor` $\in$ `variables`, `manual`, `dataset`, `csv` (NEO `predictionData` slot); `plotType` $\in$ `standard`, `contour` (`ParametricSurvivalAnalysis`) |
| **Diagnostics & Plots** | `residualPlotResidualVsTime`/`Predictors`/`Predicted`/`Histogram`, `residualPlotResidualType`, `densityPlot*`, `probabilityPlot*` | all `False`, `"response"`, canvas `"weibull"`, CI `0.90`, `"median"`, `"johnson"` | `densityPlotXAxisTransformation` (`"log"`), `binWidthType` (`"fd"`), `plotWidth`/`Height` (`480`/`320`) |
| **Exports** | `exportColumnPrefix`, `exportResidualsResponse`, `exportResidualsCoxSnell`, `exportFittedValuesMeanSurvivalTime`, `exportFittedValuesMedianSurvivalTime` | `""`, all `False` | Dataset predictions export via `predictionsOutputExportPredictionsToDataset` (prefix `"Predicted"`) |

### 2.2 Additional `ParametricMixtureSurvivalAnalysis` Options (`ParametricMixtureOptions`)

| Section | QML Options | Defaults | Notes |
|---|---|---|---|
| **Mixture Structure** | `mixtureComponents`, `mixtureMaximumComponents`, `outputFormattingCompareModelsAcrossComponents` | `"2"`, `4`, `True` | `mixtureComponents` accepts integer $K \in [1, 8]$, `"all"`, `"bestAic"`, or `"bestBic"` |
| **Mixture Tables & Plots** | `mixtureMeanAndMedian`, `mixtureClassification`, `mixtureEstimationDiagnostics`, `mixtureComponentPlot`, `mixtureComponentPlotType`, `mixtureComponentPlotXAxisTransformation`, `mixtureComponentPlotYAxisTransformation` | `False`, `False`, `False`, `False`, `"density"`, `"log"`, `"none"` | Component plot type $\in$ `density`, `survival`, `failureProbability`, `hazard`, `cumulativeHazard`, `restrictedMeanSurvivalTime` |
| **Spread Constraints** | `mixtureConstrainMinimumSpread`, `mixtureConstrainMinimumSpreadType`, `mixtureMinimumLogTimeSdRelative`, `mixtureMinimumLogTimeSd` | `False`, `"relative"`, `0.01`, `0.1` | Restricted to `lnorm`, `weibull`, `llogis`, `gamma` |
| **Starts & EM** | `mixtureStartingValuesKMeans`, `mixtureStartingValuesQuantiles`, `mixtureStartTails`, `mixtureStartingValuesSplitOfThePreviousSolution`, `mixtureStartingValuesRandom`, `mixtureStartingValuesRandomCount`, `mixtureStartMembershipProbabilities`, `mixtureEmIterations` | all 5 `True`, `10`, `"0.95, 0.99"`, `10` | At least one start strategy required when $K > 1$; membership probs must be distinct in $(0.5, 1)$ |
| **Mixture Exports** | `exportMixtureClassificationComponentProbabilities`, `exportMixtureClassificationComponentIndex` | `False`, `False` | Emits `Component k probability` (scale) and `Component index` (nominal, 1-based) |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

- **Complete-Case Filtering & Survival Validation:** Excludes observations missing response, event indicator, weights, subgroup, or active model predictors (reporting omitted counts in Model Summary footnotes). Enforces non-negative survival times, strictly positive integer frequency weights ($w_i \ge 1$), $t_{\mathrm{start}} \le t_{\mathrm{end}}$ for interval censoring (allowing $-\infty$ start or $+\infty$ end only), and $t_{\mathrm{start}} < t_{\mathrm{end}}$ with $t_{\mathrm{end}} > 0$ for counting censoring. `ParametricMixtureSurvivalAnalysis` additionally requires strictly positive event times whenever $K > 1$ or minimum-spread constraints are enabled. `ParametricSurvivalAnalysis` verifies full column rank on free design matrices (`_check_design_rank`) before optimizing.
- **Factor Levels, D11 Decoding & Duration Units:** Preserves exact `jasp.factor_levels()` order for subgroups, contrasts, stratification, and plot axes; decodes D11 tokens via `decode_col` / `data.display_name()` and sanitizes all node IDs via `jasp.slug_node_id`. Resolves Arrow `Duration` / semantic `unit_label` metadata consistently across time columns via `resolve_time_unit_for_columns`.
- **Zero Disk I/O External Predictions:** When `predictionsPredictFor == "csv"`, neither analysis reads a filesystem path; both read strictly from the bound secondary NEO dataset slot `datasets["predictionData"]`, matching required predictor columns by raw token or decoded display name (emitting a warning/error callout if unbound or missing columns).
- **Per-Model Isolated `@jasp.step` Caching:** Both analyses project only required columns per model via `data.select(step_cols)` and loop **outside** `@jasp.step(cache="auto")`:
  - `ParametricSurvivalAnalysis` calls `_fit_parametric_model_step` per `(subgroup, dist, model)` with UI titles and unused ancillary slots stripped (`_serialize_model_spec_for_cache`).
  - `ParametricMixtureSurvivalAnalysis` calls `_fit_mixture_step` per `(subgroup, dist, model, K)` passing the `(K - 1)` cached fit as `previous_fit` for split initialization.

---

## 4. Output Tables, Plots & Footnotes

1. **Common Tables:** *Censoring Summary* (`censoring_summary`), *Model Summary* (with optional ΔAIC/AIC weights, ΔBIC/BIC weights, model ranking, missing-count, constraint, local-optimum, and convergence footnotes), *Sequential Model Comparison* (nested LRT $\chi^2$, $\mathrm{df}$, $p$), *Coefficients Summary* (natural-scale baseline parameters with delta-method SEs and link-transformed CIs, link-scale regression slopes with Wald $z$/$p$ and `exp(Estimate)` in `ParametricSurvivalAnalysis`, plus mixing probabilities per component in `ParametricMixtureSurvivalAnalysis`), *Coefficients Covariance Matrix* (estimation link scale), and *Fitted Model Equations*.
2. **Mixture-Specific Tables (`ParametricMixtureSurvivalAnalysis`):** *Component Mean and Median* (`mixture_components_table`, overall mixture and per-component mean/median with delta-method SEs and CIs), *Mixture Classification* (`mixture_classification_table`, mixing probability, classified count/proportion, mean posterior probability, and relative entropy footnote), and *Estimation Diagnostics* (`mixture_diagnostics_table`, starts, failed starts, replications, log-likelihood, next-best log-likelihood, degenerate count, minimum component ESS and effective events, optimizer convergence, and Hessian positive-definiteness).
3. **Prediction Outputs:** Standard time/predictor curve plots (with CI ribbons or dashed one-sided bounds, optional prediction interval bands, Kaplan–Meier step overlay, censoring ticks, and observed data points), wide or long prediction tables (individual or merged *Life Time Table*), 2D heatmap + marching-squares contour isoline plots (`ParametricSurvivalAnalysis`), and custom observation prediction plots/tables (`manual`, `dataset`, `predictionData`).
4. **Diagnostic Plots & Exports:** Interactive `jasp_select` residual scatter plots (vs. Time, Predicted Mean, Predictors), residual histograms, Cox–Snell vs. Nelson–Aalen $\mathrm{Exp}(1)$ diagnostic plots, pre-binned KM observed density histograms with fitted curves, probability paper plots (with optional `jasp_select` brushing and Turnbull points for interval censoring), and `Mixture Components` density/curve overlays (`ParametricMixtureSurvivalAnalysis`). Dataset exports use `emit_aligned_output_columns` (`report.output_column`) aligned to original `__row_id` values with non-finite entries mapped to missing.

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

- **Optimization Backend vs. `flexsurv::flexsurvreg`:** Both Python analyses implement all 10 `flexsurv` likelihoods, parameterizations, and design standardizations natively in NumPy/SciPy (`L-BFGS-B`, `BFGS`, `Nelder-Mead`) with central finite-difference Hessians rather than calling R `flexsurv::flexsurvreg` / `optim`. Parameter estimates and log-likelihoods agree closely on regular problems; on very flat 3- or 4-parameter (`gengamma`, `genf`) or weakly identified mixture likelihoods, multi-start polish and finite-difference step scaling can produce minor differences in trailing digits or Hessian condition checks.
- **External Prediction Input (`predictionData` vs. CSV File Path):** In `jaspSurvival` R, `predictionsPredictFor = "csv"` reads a local CSV file path (`predictionsCsvFile`). In sandboxed NEO JASP, host disk I/O is forbidden, so `"csv"` reads exclusively from the bound multi-dataset slot `datasets["predictionData"]`.
- **Monte Carlo CI Draws & Start Sampling RNG:** Simulation confidence intervals (`_draw_joint_coefficients`, `_predict_curve_with_ci`) and random/k-means mixture initializations use NumPy's `PCG64` generator rather than R's Mersenne Twister (`flexsurv::normboot.flexsurvreg`), so Monte Carlo CI endpoints and random start trajectories vary slightly for the same integer `seed` while remaining deterministic within Python. Additionally, `parametric_mixture.py` caps curve simulation draws at `400` when evaluating $> 30$ time points (`1500` otherwise) and uses the delta method for mixture RMST and lifetime quantiles for interactive speed.
- **Mixture Regression Equations Scope:** `ParametricMixtureSurvivalAnalysis` implements treatment-coded covariates, factors, and interactions on each component's location link; advanced ALT covariate transformations and ancillary parameter regression equations (`modelAdvancedSpecification*`, `modelAncillaryParameterRegression`) are implemented in `ParametricSurvivalAnalysis` only.
- **Plotting & Exports:** Contour plots use pure-Python marching squares over a $36 \times 36$ grid rendered as Vega-Lite v6 heatmaps + isolines rather than `ggplot2` `geom_contour_filled`, and all plots emit theme-free Vega-Lite v6 specs. Dataset exports write row-aligned NEO `output_column` payloads instead of `jaspBase::createJaspColumn`.
