# Methods Card: Recurrent Event Analysis (`jaspSurvivalNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, NHPP and power-law reliability-growth estimators (Duane, Crow–AMSAA, Log-linear NHPP, Piecewise power-law NHPP), interval/cumulative time handling, mission reliability and rate predictions, five residual diagnostics including Dunn–Smyth randomized quantile residuals, normal/uniform probability plots, `@jasp.step` caching, and dataset column exports in `jasp-survival` (`src/jasp_survival/recurrent_events.py`).

- **Module ID:** `jaspSurvivalNeo` (`jasp_survival`)
- **Analysis ID(s):** `RecurrentEventAnalysis`
- **Python Source Files:** `src/jasp_survival/__init__.py`, `_common.py`, `recurrent_events.py`
- **Core `jasp-stats` & Engine Functions:** Self-contained NumPy/SciPy reliability-growth kernels in `recurrent_events.py` (`_fit_duane_ls`, `_fit_crow_amsaa_ls`, `_fit_crow_amsaa_mle`, `_fit_log_linear_mle`, `_fit_piecewise_nhpp`, `_muggeo_optimize`, `_predict_measure`, `_predict_mission_reliability`, `_compute_residual`, `_quantile_residuals_step`, `_build_prediction_chart`, `_build_probability_chart`) plus `jasp_graphs` (`jg.residuals_plot`, `jg.histogram`) and `_common.py` (`emit_aligned_output_columns`, `resolve_time_unit_for_columns`); shares foundational regression and quantile conventions documented in [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLMs, Mixed Models & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md).
- **Reference R Implementation:** `jaspSurvival` + `ReliaGrowR` (`0.7`; `duane`, `rga`, `predict_rga`) + `segmented` (Muggeo, 2003) + Dunn & Smyth (1996) randomized quantile residuals.

---

## 1. Statistical Models, Estimators & Formulas

Let a single subgroup (or the full sample when `subgroup` is empty) consist of $n \ge 3$ ordered observation intervals with strictly increasing cumulative endpoints $0 < t_1 < t_2 < \dots < t_n = T$ (with $t_0 = 0$), positive integer interval event counts $c_i \ge 1$ ($c_i = 1$ when `eventCount` is unassigned), and cumulative event counts $N_i = \sum_{j=1}^{i} c_j$ with total events $N = N_n$. When `timeType == "interval"`, the input interval durations $\Delta t_i > 0$ are accumulated via $t_i = \sum_{j=1}^{i} \Delta t_j$.

Under a non-homogeneous Poisson process (NHPP) with cumulative mean function $M(t) = \mathbb{E}[N(t)]$ and intensity function $m(t) = dM(t)/dt$, interval counts are independent Poisson random variables with means $\mu_i = M(t_i) - M(t_{i-1})$ ($M(0) = 0$).

### 1.1 Supported Models & Estimators (`_effective_method`)

`RecurrentEventAnalysis` implements four parametric reliability-growth and repairable-systems models (matching `ReliaGrowR` 0.7; nonparametric Nelson–Aalen MCF is not part of this analysis). Effective estimation methods are fixed for `duane` (`LS`), `piecewise` (`LS`), and `logLinear` (`MLE`), while `crowAmsaa` supports both `MLE` (default) and `LS`.

#### 1. Duane Reliability Growth Model (`duane`, LS — `_fit_duane_ls`)

The Duane model relates cumulative mean time between events (MTBF) to cumulative time by $t / M(t) = A t^{\alpha}$ ($A > 0$), equivalently $M(t) = t^{1 - \alpha} / A$ and $m(t) = (1 - \alpha) M(t) / t$. Parameters are estimated by ordinary least squares (`_ols_fit`) on the log-log response $y_i = \ln(t_i / N_i)$ against $x_i = \ln t_i$:

```math
\ln\!\left(\frac{t_i}{N_i}\right) = \beta_0 + \alpha \ln t_i + \varepsilon_i,
\qquad
\hat{A} = e^{\hat{\beta}_0},
\qquad
\hat{M}(t) = \frac{t^{1 - \hat{\alpha}}}{\hat{A}},
\qquad
\hat{m}(t) = \frac{(1 - \hat{\alpha})\,\hat{M}(t)}{t}.
\tag{1}
```

The residual degrees of freedom are $\mathrm{df} = n - 2$ with residual variance $s^2 = \mathrm{RSS} / (n - 2)$. Reported parameter covariance maps the OLS covariance $V_{\beta} = s^2 (X^{\top} X)^{-1}$ to $(\hat{A}, \hat{\alpha})$ via the delta-method Jacobian $J = \mathrm{diag}(\hat{A}, 1)$: $V = J V_{\beta} J^{\top}$. The Gaussian log-scale regression log-likelihood has $\mathrm{df}_{\mathrm{ll}} = 3$ (two regression coefficients plus residual variance), $\ell = -\frac{n}{2}\bigl(\ln(2\pi) + 1 + \ln(\mathrm{RSS}/n)\bigr)$, $\mathrm{AIC} = -2\ell + 2\cdot 3$, and $\mathrm{BIC} = -2\ell + 3\ln n$.

#### 2. Crow–AMSAA Power-Law NHPP (`crowAmsaa`, MLE or LS)

The power-law NHPP has cumulative mean $M(t) = \lambda t^{\beta}$ ($\lambda > 0$, $\beta > 0$) and intensity $m(t) = \lambda \beta t^{\beta - 1}$ (reliability growth when $\beta < 1$, deterioration when $\beta > 1$).

- **Least Squares (`_fit_crow_amsaa_ls`):** Fits OLS to $y_i = \ln N_i = \beta_0 + \beta \ln t_i + \varepsilon_i$ with $\hat{\lambda} = e^{\hat{\beta}_0}$, $\mathrm{df} = n - 2$, Jacobian $J = \mathrm{diag}(\hat{\lambda}, 1)$, and log-scale regression log-likelihood ($\mathrm{df}_{\mathrm{ll}} = 3$).
- **Grouped-Interval Maximum Likelihood (`_fit_crow_amsaa_mle`):** Rescales time to dimensionless coordinates $s_i = t_i / T \in (0, 1]$ ($s_0 = 0$, $s_n = 1$) with $\lambda^{\star} = \lambda T^{\beta}$. Because $\sum_{i=1}^{n} \mu_i = \lambda^{\star} s_n^{\beta} = \lambda^{\star}$, the profile MLE for $\lambda^{\star}$ is $\hat{\lambda}^{\star} = N$ for every $\beta > 0$. Setting $q_i = (s_{i-1}/s_i)^{\beta}$ for $i \ge 2$, the profile log-likelihood and score equation in $\beta$ are:

```math
\ell_{\mathrm{prof}}(\beta) = c_1 \beta \ln s_1 + \sum_{i=2}^{n} c_i \Bigl[\beta \ln s_i + \ln(1 - q_i)\Bigr],
\qquad
\frac{\partial \ell_{\mathrm{prof}}}{\partial \beta}
= c_1 \ln s_1 + \sum_{i=2}^{n} c_i \left[\ln s_i - \frac{q_i}{1 - q_i}\ln\!\left(\frac{s_{i-1}}{s_i}\right)\right] = 0.
\tag{2}
```

The solver evaluates $\ell_{\mathrm{prof}}$ on a 241-point grid over $\ln \beta \in [-8, 8]$, polishes with bounded Brent optimization (`xatol=1e-13`), and runs up to 15 exact Newton–Raphson steps using the analytic second derivative $H_{\beta\beta} = -\partial^2 \ell_{\mathrm{prof}}/\partial \beta^2 = \sum_{i=2}^{n} c_i \bigl(\ln(s_{i-1}/s_i)\bigr)^2 q_i / (1 - q_i)^2$. Solutions hitting the boundary ($\hat{\beta} \le 1.01 \times 10^{-6}$ or $\hat{\lambda}^{\star} \le 1.01 \times 10^{-10}$) are rejected. In dimensionless coordinates $(\beta, \lambda^{\star})$, the observed Fisher information is diagonal, giving $V^{\star} = \mathrm{diag}(H_{\beta\beta}^{-1}, N)$; mapping to $(\hat{\lambda}, \hat{\beta}) = (\hat{\lambda}^{\star} T^{-\hat{\beta}}, \hat{\beta})$ via the $2 \times 2$ Jacobian $J$ with rows $(-\hat{\lambda}\ln T, T^{-\hat{\beta}})$ and $(1, 0)$ yields $V = J V^{\star} J^{\top}$. The reported grouped Poisson log-likelihood is $\ell = \sum_{i=1}^{n} \bigl[c_i \ln \hat{\mu}_i - \hat{\mu}_i - \ln(c_i!)\bigr]$ with $\mathrm{df}_{\mathrm{ll}} = 2$, $\mathrm{AIC} = -2\ell + 4$, and $\mathrm{BIC} = -2\ell + 2\ln n$.

#### 3. Log-Linear NHPP (`logLinear`, MLE — `_fit_log_linear_mle`)

The log-linear (Cox–Lewis) NHPP has intensity $m(t) = \exp(a + b t)$ and interval expected counts $\mu_i = \int_{t_{i-1}}^{t_i} \exp(a + b u) du$. Rescaling to $u_i = t_i / T \in [0, 1]$ with $a^{\star} = a + \ln T$ and $b^{\star} = b T$, the profile intercept is $a^{\star}(b^{\star}) = \ln N - \ln \int_0^1 e^{b^{\star} u} du$. All interval log-integrals $\ln \int_{u_{i-1}}^{u_i} e^{b^{\star} u} du$ are evaluated without catastrophic cancellation in `_log_int_exp` (using a 5-term Taylor series when $|b^{\star} \Delta u_i| < 10^{-6}$), and truncated-exponential interval moments $m_i = \mathbb{E}[U \mid U \in (u_{i-1}, u_i)]$ and $v_i = \mathrm{Var}(U \mid U \in (u_{i-1}, u_i))$ are evaluated in `_trunc_exp_mean_var` (Taylor expansion for $|b^{\star} \Delta u_i| < 10^{-4}$):

```math
\frac{\partial \ell_{\mathrm{prof}}}{\partial b^{\star}} = \sum_{i=1}^{n} c_i m_i - N m_{[0, 1]} = 0,
\qquad
H = \begin{pmatrix}
N & N m_{[0, 1]} \\
N m_{[0, 1]} & N\bigl(v_{[0, 1]} + m_{[0, 1]}^2\bigr) - \sum_{i=1}^{n} c_i v_i
\end{pmatrix}.
\tag{3}
```

The solver searches a 321-point grid on $b^{\star} \in [-40, 40]$, refines via bounded Brent optimization, and finishes with up to 15 exact Newton iterations. Boundary hits ($|b^{\star}| \ge 5 - 10^{-4}$ or $|a^{\star}| \ge 20 - 10^{-4}$) are rejected. Inverting $H$ gives $V^{\star} = H^{-1}$ on $(a^{\star}, b^{\star})$, transformed back to $(\hat{a}, \hat{b}) = (\hat{a}^{\star} - \ln T, \hat{b}^{\star} / T)$ via $V = J V^{\star} J^{\top}$ with $J = \mathrm{diag}(1, 1/T)$. Grouped Poisson log-likelihood has $\mathrm{df}_{\mathrm{ll}} = 2$.

#### 4. Piecewise Power-Law NHPP (`piecewise`, LS — `_fit_piecewise_nhpp`)

The continuous piecewise power-law model fits a segmented log-log regression with $k \ge 1$ log-time breakpoints $\psi_1 < \dots < \psi_k$ (breakpoints in time $t_{\mathrm{cp}, j} = e^{\psi_j}$):

```math
\ln N_i = \beta_0 + \beta_1 \ln t_i + \sum_{j=1}^{k} \delta_j \max(\ln t_i - \psi_j,\, 0) + \varepsilon_i.
\tag{4}
```

Fitting requires $n > 2 + 2k$ (for automatic single-breakpoint detection $k = 1$, $n \ge 5$). Optimization uses Muggeo (2003) iterative linearization (`_muggeo_optimize`) with step-halving and local profile-RSS polish (bounded Brent for $k = 1$, Nelder–Mead for $k \ge 2$). In automatic mode ($k = 1$), the top 5 candidates from an interior grid plus midpoint are refined; in custom mode (`piecewiseStartingBreakpoints = True`), user-supplied positive breakpoints strictly inside $(\min t_i, \max t_i)$ are augmented with 4 deterministic Gaussian-jittered restarts (seeded by `seed` when `setSeed = True`, else `1`).

With residual variance $s^2 = \mathrm{RSS} / (n - 2 - 2k)$, the Gauss–Newton/Muggeo linearized design matrix $Z = \bigl[1, x, (x - \hat{\psi}_1)_{+}, \dots, -\hat{\delta}_1 \mathbb{I}(x > \hat{\psi}_1), \dots\bigr]$ yields $V = s^2 (Z^{\top} Z)^{-1}$ (`df = n - 2 - 2k`, `df_ll = 3 + 2k`). Per-segment parameters for $s = 1, \dots, k + 1$ are derived as:

```math
\hat{\beta}^{(s)} = \hat{\beta}_1 + \sum_{j=1}^{s-1} \hat{\delta}_j,
\qquad
\text{Growth Rate}^{(s)} = 1 - \hat{\beta}^{(s)},
\qquad
\hat{\lambda}^{(s)} = \exp\!\left(\hat{\beta}_0 - \sum_{j=1}^{s-1} \hat{\delta}_j \hat{\psi}_j\right).
\tag{5}
```

---

### 1.2 Parameter Confidence Intervals & Predicted Measures (`_emit_statistics_tables`, `_predict_measure`)

Covariance reliability is verified by checking strict positive definiteness via symmetric eigenvalue decomposition (`_is_cov_pd`: all eigenvalues $> 0$). With critical value $c = t_{\mathrm{df}}$ for LS models and $c = z$ for MLE models (supporting `confidenceIntervalBounds` in `twoSided`, `lower`, `upper`), unconstrained parameters use $\hat{\theta} \pm c \mathrm{SE}(\hat{\theta})$, whereas strictly positive parameters ($A$ in Duane, $\lambda$ in Crow–AMSAA, $\beta$ in Crow–AMSAA MLE) use log-scale intervals:

```math
\mathrm{CI}(\hat{\theta}) = \exp\!\left(\ln \hat{\theta} \pm c\,\frac{\mathrm{SE}(\hat{\theta})}{\hat{\theta}}\right).
\tag{6}
```

All seven prediction outcomes are evaluated at user-selected time grids (`_build_prediction_times`):

```math
\begin{aligned}
\text{Cumulative Events:} & \quad M(t), &
\text{Event Intensity:} & \quad m(t) = \frac{dM(t)}{dt}, \\
\text{Survival Probability:} & \quad S(t) = e^{-M(t)}, &
\text{Failure Probability:} & \quad F(t) = 1 - e^{-M(t)} = -\mathrm{expm1}(-M(t)), \\
\text{Mission Reliability:} & \quad R(t, d) = \exp\!\bigl(-(M(t + d) - M(t))\bigr), &
\text{Cumulative MTBF:} & \quad \frac{t}{M(t)}, \\
\text{Instantaneous MTBF:} & \quad \frac{1}{m(t)}.
\end{aligned}
\tag{7}
```

Delta-method confidence intervals for $M(t)$ and $m(t)$ are formed on the log scale ($\ln \hat{M}(t) \pm c \mathrm{SE}(\ln \hat{M}(t))$) and back-transformed (for Duane and Crow–AMSAA LS, `predict.lm` exact log-scale linear-predictor SEs are used; for `piecewise`, rate-based CIs for $m(t)$ and $1/m(t)$ are unavailable and left blank). Probability bounds invert the $M(t)$ interval monotonically. Mission reliability (`_predict_mission_reliability`) computes the exact delta-method variance of $\ln \Delta M(t, d) = \ln(M(t + d) - M(t))$ using the full parameter covariance matrix to capture covariance between $M(t)$ and $M(t + d)$.

---

### 1.3 Residual Diagnostics & Probability Plots (`_compute_residual`, `_quantile_residuals_step`)

Five residual types are supported:

1. **Regression (`regression`, LS only):** $r_i = y_i - \hat{y}_i$ on the log regression scale.
2. **Response (`response`):** $r_i = c_i - \hat{\mu}_i$.
3. **Pearson (`pearson`, default):** $r_i = (c_i - \hat{\mu}_i) / \sqrt{\hat{\mu}_i}$.
4. **Deviance (`deviance`):** Signed Poisson deviance residual $r_i = \mathrm{sign}(c_i - \hat{\mu}_i) \sqrt{2\bigl(c_i \ln(c_i / \hat{\mu}_i) - (c_i - \hat{\mu}_i)\bigr)}$, evaluated via an 11-term Horner Taylor series when $|\hat{\mu}_i - c_i| < 0.01 c_i$ to avoid cancellation.
5. **Randomized Quantile (`quantile`, Dunn & Smyth 1996):** Draws $U_i \sim \mathrm{Uniform}\bigl(F_{\mathrm{Pois}}(c_i - 1; \hat{\mu}_i), F_{\mathrm{Pois}}(c_i; \hat{\mu}_i)\bigr)$ computed in log-tail space and transforms to $r_i = \Phi^{-1}(U_i)$ via `scipy.special.ndtri_exp` (`_quantile_residuals_step`).

Probability plots (`_build_probability_chart`) plot ordered randomized quantile residuals (normal Q-Q canvas) or ordered $U_{(r)}$ (uniform P-P canvas) against five plotting positions (`median` $\mathrm{Beta}_{0.5}(r, n - r + 1)$, `benard` $(r - 0.3)/(n + 0.4)$, `hazen` $(r - 0.5)/n$, `mean` $r/(n + 1)$, `blom` $(r - 0.375)/(n + 0.25)$) with exact pointwise Beta order-statistic reference envelopes at level `probabilityPlotReferenceEnvelopeLevel` (default `0.90`).

---

## 2. QML Option Mapping & Defaults

| Section | QML Option (`RecurrentEventOptions`) | Default | Notes |
|---|---|---|---|
| **Variables** | `time`, `eventCount`, `subgroup` | `""`, `""`, `[]` | `eventCount` optional (defaults to `1` per interval); `subgroup` splits fits per stratum |
| **Model** | `model`, `estimationMethod`, `timeType` | `"crowAmsaa"`, `"mle"`, `"cumulative"` | `model` $\in$ `duane`, `crowAmsaa`, `logLinear`, `piecewise`; `timeType` $\in$ `cumulative`, `interval` |
| **Statistics** | `modelSummary`, `dataSummary`, `coefficients`, `coefficientsConfidenceIntervals`, `coefficientsConfidenceIntervalsLevel`, `coefficientsCovarianceMatrix` | `True`, `False`, `True`, `True`, `0.95`, `False` | `fittedModelEquation` (`False`), `fittedModelEquationDecimals` (`3`, clamped to $[0, 15]$) |
| **Piecewise** | `piecewiseSegmentEstimates`, `piecewiseChangePoints`, `piecewiseStartingBreakpoints`, `piecewiseStartingBreakpointsValues` | `True`, `True`, `False`, `""` | Custom breakpoints parsed as comma/semicolon/space-separated positive numbers |
| **Advanced** | `confidenceIntervalBounds`, `setSeed`, `seed` | `"twoSided"`, `False`, `1` | Bounds $\in$ `twoSided`, `lower`, `upper`; `seed` governs piecewise jitter restarts and Dunn–Smyth RNG |
| **Predictions** | 7 `predictionsOutcome*` booleans, `predictionsTimeGrid`, `predictionsTimeIntervals`, `predictionsTimeFrom`/`Step`/`To`, `predictionsTimePercentages`, `predictionsTimeValues`, `predictionsMissionDuration` | all `False`, `"quantiles"`, `10`, `""`, `"25, 50, 75"`, `""`, `1.0` | `predictionsTimeGrid` $\in$ `quantiles`, `sequence`, `customRelative`, `customAbsolute` |
| **Pred. Display** | `predictionsOutputPlot`, `predictionsOutputTable`, `predictionsOutputTableFormat`, `predictionsYAxisScale`, `predictionsXAxisTransformation`, `predictionsDisplayConfidenceIntervals`, `predictionsDisplayConfidenceIntervalsLevel`, `predictionsDisplayObservedData`, `predictionsMergeSeriesAcrossSubgroups`, `predictionsMergeTablesAcrossMeasures`, `predictionsRoundTimeTableValues` | `True`, `False`, `"wide"`, `"none"`, `"none"`, `True`, `0.95`, `True`, `False`, `False`, `False` | `plotLegend` (`"right"`), `plotTheme` (`"jasp"`), `colorPalette` (`"colorblind"`) |
| **Diagnostics** | `residualPlotResidualVsTime`, `residualPlotResidualVsPredicted`, `residualPlotResidualHistogram`, `residualPlotResidualType` | all `False`, `"pearson"` | Type $\in$ `regression`, `response`, `pearson`, `deviance`, `quantile` |
| **Prob. Plot** | `probabilityPlot`, `probabilityPlotCanvas`, `probabilityPlotEmpiricalPoints`, `probabilityPlotEmpiricalPointsCoordinates`, `probabilityPlotReferenceLine`, `probabilityPlotMergePlotsAcrossSubgroups`, `probabilityPlotReferenceEnvelope`, `probabilityPlotReferenceEnvelopeLevel`, `probabilityPlotGrid`, `probabilityPlotPlottingPosition` | `False`, `"normal"`, `True`, `False`, `True`, `False`, `True`, `0.90`, `True`, `"median"` | Canvas $\in$ `normal`, `uniform`; positions $\in$ `median`, `benard`, `hazen`, `mean`, `blom` |
| **Exports** | `exportColumnPrefix`, 5 `exportResiduals*`, `exportFittedValuesCumulativeEvents`, `exportFittedValuesIntervalEvents` | `"RecurrentEvents"`, all `False` | Exported as `<prefix>_<Suffix>` aligned to original dataset row IDs |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

- **Strict Missing-Value Policy:** Unlike survival models that drop incomplete rows, `recurrent_event_analysis` rejects *any* missing value in `time`, `eventCount`, or `subgroup` with a `validation_error` callout because omitting interval records silently distorts cumulative exposure.
- **Positivity & Integrality Guardrails:** All times must be finite and strictly positive ($t_i > 0$). When `eventCount` is provided, values must be finite positive integers ($c_i \ge 1$; zero-count intervals are rejected because `ReliaGrowR` requires positive counts in every interval and zero-count records cannot be discarded without biasing exposure). Within each subgroup, cumulative times must be strictly increasing and contain at least $3$ intervals ($n \ge 5$ for auto-detected `piecewise`, $n > 2 + 2k$ for $k$ custom breakpoints).
- **Duration Units & Factor Ordering:** Temporal/duration columns are resolved to a consistent unit via `resolve_time_unit_for_columns` and annotated in axis/column labels via `format_time_label`. Multi-column subgroups (`_extract_subgroups`) iterate in exact `jasp.factor_levels()` order (never alphabetically sorted) and decode D11 column names via `data.display_name()`.
- **Isolated Per-Subgroup Caching (`@jasp.step`):** The analysis projects only `[time, eventCount, *subgroup]` via `data.select(...)` and loops **outside** `@jasp.step(cache="auto")` over each subgroup:
  - `_fit_subgroup_step(sub_time, sub_counts, time_type, model, method, use_breaks, breaks_str, fit_seed)` caches each subgroup's MLE/LS/piecewise fit independently (setting `fit_seed = 0` for non-piecewise models so toggling `seed` never invalidates Duane, Crow–AMSAA, or Log-linear fits).
  - `_quantile_residuals_step(counts, interval_means, sub_seed)` caches Dunn–Smyth draws per subgroup with deterministic per-subgroup seeds derived via `np.random.SeedSequence([abs(effective_seed), idx])`.

---

## 4. Output Tables, Plots & Footnotes

Outputs are emitted in exact `jaspSurvival` section order:

1. **Statistics Tables (`_emit_statistics_tables`):**
   - `dataSummaryTable` (*Data Summary*): Intervals, Events, Follow-up Time, and Cumulative Mean Time Between Events ($T / N$).
   - `summaryTable` (*Model Summary*): `Log Lik.`, `df`, `AIC`, `BIC`; cites `ReliaGrowR (0.7)` and adds a footnote warning that LS log-scale regression information criteria are not comparable with grouped-count MLE criteria, plus per-subgroup fit errors/warnings. Automatically shown if any subgroup hits a fit error or warning.
   - `coefficientsTable` (*Coefficients Summary*): Parameter estimates, standard errors, and two-sided or one-sided confidence bounds (with model-specific footnotes for normal MLE approximations, LS cumulative-dependence caveats, and piecewise log-time change points).
   - `covarianceMatrices` (*Coefficients Covariance Matrix*): Reported on the same scale as coefficient estimates (per-subgroup section when multiple subgroups are present; warning callout if covariance is not positive definite).
   - `segmentEstimatesTable` & `changePointsTable` (when `model == "piecewise"`): Per-segment slope $\hat{\beta}^{(s)}$ with SE, growth rate $1 - \hat{\beta}^{(s)}$, scale $\hat{\lambda}^{(s)}$, and change-point times $e^{\hat{\psi}_j}$ with log-time SEs.
   - `modelEquations` (*Fitted Model Equations*): Formatted equations for $t/M(t)$ (Duane), $M(t)$ (Crow–AMSAA and per-segment Piecewise), or $m(t)$ (Log-linear NHPP).
2. **Prediction Plots & Tables (`_emit_predictions`):** Per-measure sections (`<measure>Plot`) with theme-free Vega-Lite v6 curves, `clip=True` CI ribbons or dashed one-sided bounds, optional observed cumulative points, forecast extrapolation styling, and optional subgroup overlay; plus wide or long tables (`<measure>Table` or merged `predictionsTable`) with NHPP, Duane NHPP-assumption, mission-duration, LS approximation, piecewise rate-CI, and extrapolation footnotes.
3. **Diagnostic & Probability Plots (`_emit_diagnostics`):** Interactive selectable `jg.residuals_plot` scatter plots (`residualsVsTimePlot`, `residualVsPredictedPlot`) and `jg.histogram` (`residualHistogram`), plus `probabilityPlot` (normal Q-Q or uniform P-P with Dunn & Smyth 1996 citation caption, Beta pointwise envelope, reference line, and optional coordinate annotations).
4. **Dataset Exports (`_emit_exports`):** Emits `<exportColumnPrefix>_<Suffix>` scale columns (`RegressionResidual`, `ResponseResidual`, `PearsonResidual`, `DevianceResidual`, `QuantileResidual`, `CumulativeEvents`, `IntervalEvents`) aligned via `emit_aligned_output_columns`; non-finite entries are exported as missing with a warning callout.

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

- **MLE Optimization & Numerical Stability vs. `ReliaGrowR` 0.7:** `recurrent_events.py` replaces general-purpose `optim` calls with dimensionless rescaled profile-likelihood grid + bounded Brent + exact analytic Newton–Raphson solvers for both Crow–AMSAA MLE and Log-linear NHPP MLE, plus Taylor-stabilized log-integrals (`_log_int_exp`), truncated-exponential moments (`_trunc_exp_mean_var`), and Horner-stabilized Poisson deviance residuals. Parameter estimates match `ReliaGrowR` to machine precision on interior optima while eliminating overflow/cancellation on extreme time scales.
- **Piecewise Regression vs. `segmented`:** Instead of calling R `segmented::segmented`, `_muggeo_optimize` implements Muggeo (2003) iterative linearization with step-halving plus local Brent/Nelder–Mead profile-RSS refinement and multi-start jittering. Because `segmented` uses R's PRNG and slightly different stopping tolerances, breakpoints on flat likelihood surfaces can differ slightly in the trailing digits.
- **Randomized Quantile Residuals RNG:** Dunn–Smyth quantile residuals use NumPy `PCG64` seeded via `SeedSequence([abs(effective_seed), idx])` rather than R's Mersenne Twister, so individual randomized draws differ for a given integer `seed` while sharing identical exact Poisson distributions and deterministic reproducibility across runs.
- **Plotting Backend:** All prediction, residual, and probability plots render as theme-free Vega-Lite v6 specifications via Altair/`jasp-graphs` (with interactive `jasp_select` row selection on residual scatter plots) rather than `ggplot2` static images.
