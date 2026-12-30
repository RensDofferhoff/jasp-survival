# Methods Card: Semi-Parametric Survival Analysis — Cox Proportional Hazards (`jaspSurvivalNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, Cox partial likelihood (Efron, Breslow, Exact ties), counting-process left truncation, stratification, Lin–Wei cluster-robust variance, penalized frailty models, Harrell's concordance, `cox.zph` proportional-hazards testing, all 8 residual types, NEO column exports, `@jasp.step` caching, and Vega-Lite v6 diagnostic plots in `jasp-survival` (`src/jasp_survival/semiparametric.py`).

- **Module ID:** `jaspSurvivalNeo` (`jasp_survival`)
- **Analysis ID(s):** `SemiParametricSurvivalAnalysis`
- **Python Source Files:** `src/jasp_survival/__init__.py`, `_common.py`, `semiparametric.py`, `nonparametric.py` (shared plot builder)
- **Core `jasp-stats` & Engine Functions:** `jasp_stats.design` (`contrast_matrix`, `qr_independent_cols`), `jasp_stats.moments` (`safe_std`), `jasp_stats.inference` (`vovk_sellke_mpr`) — see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLM, LMM & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md) — paired with the pure NumPy/SciPy Cox PH engine in `semiparametric.py` (`_cox_eval`, `_exact_dp_group`, `_fit_cox_unpenalized`, `_fit_cox_frailty`, `_compute_concordance`, `_compute_cox_zph`, `_compute_cox_survfit`, `_cox_residuals_step`).
- **Reference R Implementation:** `jaspSurvival` + `survival` (`coxph`, `coxph.fit`, `coxpenal.fit`, `frailty`, `cox.zph`, `residuals.coxph`, `survfit.coxph`, `concordance`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Stratified Cox Partial Likelihood & Tie Handling (`_cox_eval`, `_exact_dp_group`)

For subject $i$ in stratum $s(i)$ with centered covariate vector $x_i$ (leaving binary/indicator columns in $\lbrace -1, 0, 1 \rbrace$ uncentered per `survival::coxph` `nocenter`), frequency weight $w_i \ge 1$, linear predictor $\eta_i = x_i^\top \beta$, and hazard $h_i(t) = h_{0, s(i)}(t)\exp(\eta_i)$, let $\mathcal{R}(t_k)$ be the stratum risk set at distinct event time $t_k$ ($\lbrace i : T_i \ge t_k \rbrace$ for right-censored data, or $\lbrace i : L_i < t_k \le R_i \rbrace$ for counting-process data) and $\mathcal{D}(t_k)$ be the $m_k$ tied events at $t_k$ with total weight $w_d = \sum_{i \in \mathcal{D}(t_k)} w_i$. Define $S_0 = \sum_{i \in \mathcal{R}(t_k)} w_i e^{\eta_i}$ and $D_0 = \sum_{i \in \mathcal{D}(t_k)} w_i e^{\eta_i}$. The partial log-likelihood $\ell(\beta)$ sums over strata and distinct event times:

```math
\ell(\beta) = \sum_{s} \sum_{t_k \in \mathcal{E}_s} \left[ \sum_{i \in \mathcal{D}(t_k)} w_i \eta_i - L_k(\beta) \right],
\tag{1}
```

where the denominator contribution $L_k(\beta)$ depends on `method`:

```math
L_k(\beta) =
\begin{cases}
\displaystyle\frac{w_d}{m_k} \sum_{j=0}^{m_k - 1} \ln\!\left(S_0 - \frac{j}{m_k} D_0\right), & \text{Efron (efron, default)}, \\[10pt]
w_d \ln S_0, & \text{Breslow (breslow)}, \\[10pt]
\ln \displaystyle\sum_{\substack{Q \subseteq \mathcal{R}(t_k) \\ |Q| = m_k}} \exp\!\left(\sum_{i \in Q} \eta_i\right), & \text{Exact (exact, Cox 1972 scaled DP)}.
\end{cases}
\tag{2}
```

Exact ties (`_exact_dp_group`) evaluate the elementary symmetric polynomial $B_{m_k}$ and its exact first and second derivatives via Gail–Lublin–Rubinstein (1981) dynamic programming with periodic log rescaling for overflow safety. Unpenalized estimation (`_fit_cox_unpenalized`) maximizes $\ell(\beta)$ by Newton–Raphson with backtracking step-halving (`max_step = 10`, relative tolerance $10^{-11}$, step tolerance $10^{-9}$), yielding Fisher information $I(\hat{\beta})$ and naive covariance $V_{\mathrm{naive}} = I(\hat{\beta})^{-1}$.

#### Omnibus Tests, Model Criteria & Cluster-Robust Variance

- **Cluster-robust sandwich variance (`cluster` or `id`):** When clustering is specified (and neither frailty nor `exact` ties are active), `_fit_cox_unpenalized` computes subject-level score residuals $L_i$ (`_compute_score_residuals`), forms $\Delta_i = w_i L_i V_{\mathrm{naive}}$, sums $\Delta_c = \sum_{i \in c} \Delta_i$ within each cluster $c$, and computes the Lin–Wei sandwich covariance $V_{\mathrm{rob}} = \sum_c \Delta_c \Delta_c^\top$.
- **Omnibus tests & information criteria:** Score $\chi^2 = U(0)^\top I(0)^{-1} U(0)$, Wald / Robust Wald $\chi^2 = \hat{\beta}^\top V^{-1} \hat{\beta}$, Likelihood Ratio $\chi^2 = 2\bigl(\ell(\hat{\beta}) - \ell(0)\bigr)$ ($\mathrm{df} = p$), and $\mathrm{AIC} = -2\ell + 2\mathrm{df}$, $\mathrm{BIC} = -2\ell + (\ln n_{\mathrm{event}}) \mathrm{df}$ (`_cox_aic_bic`, using event count $n_{\mathrm{event}}$ as `nobs`, matching `survival`).
- **Concordance (`_compute_concordance`):** Exact Harrell's $C = \frac{1}{2}\bigl((C - D)/(C + D + T_x) + 1\bigr)$ across within-stratum comparable pairs with Infinitesimal Jackknife SE (exact vectorized loop for $n_s \le 4000$, exact $O(n_s \log n_s)$ dual-pass Fenwick tree for $n_s > 4000$, aggregated by cluster when robust variance is active).

---

### 1.2 Penalized Frailty Models (`_fit_cox_frailty`, `_solve_frailty_inner`)

Adding a random frailty term $\gamma_{g(i)}$ ($g = 1, \dots, G$ groups) modifies $\eta_i = x_i^\top \beta + \gamma_{g(i)}$ and maximizes the penalized partial log-likelihood $\ell_{\mathrm{pen}}(\beta, \gamma) = \ell(\beta, \gamma) - P_{\theta}(\gamma)$ (`_frailty_penalty`), using a sparse diagonal-block Schur complement when $G > 5$ and dense augmented Hessian when $G \le 5$:

```math
P_{\theta}(\gamma) =
\begin{cases}
-\dfrac{1}{\theta} \displaystyle\sum_{g=1}^{G} \tilde{\gamma}_g \quad \bigl(\tilde{\gamma}_g = \gamma_g - \ln\overline{e^{\gamma}}\bigr), & \text{Gamma (gamma)}, \\[10pt]
\dfrac{1}{2} \displaystyle\sum_{g=1}^{G} \left(\frac{\tilde{\gamma}_g^2}{\theta} + \ln(2\pi\theta)\right) \quad (\tilde{\gamma}_g = \gamma_g - \bar{\gamma}), & \text{Gaussian (gaussian)}, \\[10pt]
\displaystyle\sum_{g=1}^{G} \left[\frac{1}{2}\ln(\pi \nu \sigma) + \frac{\nu + 1}{2}\ln\!\left(1 + \frac{\tilde{\gamma}_g^2}{\nu \sigma}\right) + \ln\frac{\Gamma(\nu/2)}{\Gamma((\nu+1)/2)}\right], & \text{Student } t \text{ (t, } \sigma = \theta\frac{\nu - 2}{\nu},\; \nu > 2\text{)}.
\end{cases}
\tag{3}
```

Outer estimation of frailty variance $\theta$ follows Therneau & Grambsch (`survival`): Gamma EM (`frailty.controlgam` with exact integrated log-likelihood correction `_frailty_gammacon` and parabolic `_frailty_brent`), Gaussian REML (`frailty.controlgauss` solving $\sum \gamma_g^2 / (G - \mathrm{tr}(H)/\theta) = \theta$), AIC (`frailty.controlaic` maximizing $\ell_{\mathrm{cox}} - \mathrm{df}_{\mathrm{frail}}$), fixed $\theta$, or fixed effective degrees of freedom $\mathrm{df}_{\mathrm{frail}} = G - \sum_g A_{gg} P''_{\theta}(\gamma_g)$ via bisection.

---

### 1.3 Adjusted Survival Curves, Residuals & `cox.zph` PH Test

1. **Adjusted Baseline Survival (`_compute_cox_survfit`):** Evaluates stratum cumulative hazard $\hat{H}_0(t) = \sum_{t_k \le t} \Delta \hat{H}_k$ (Efron or Breslow tie increments), $\hat{S}_0(t) = \exp(-\hat{H}_0(t))$, and variance $\mathrm{Var}(\hat{H}_0(t)) = \sum_{t_k \le t} \Delta V_{\mathrm{base}, k} + \bigl(\sum_{t_k \le t} \bar{x}_k \Delta \hat{H}_k\bigr)^\top V \bigl(\sum_{t_k \le t} \bar{x}_k \Delta \hat{H}_k\bigr)$ to construct log-scale 95% bands $\exp(-\hat{H}_0(t) \pm z_{0.975}\mathrm{SE}(\hat{H}_0(t)))$.
2. **Residuals (`_cox_residuals_step`):** Supports all 8 `residuals.coxph` types:
   - **Martingale:** $M_i = \delta_i - e^{\hat{\eta}_i} \hat{H}_i$ (with exact Efron tie adjustment at failed times).
   - **Deviance:** $D_i = \mathrm{sgn}(M_i)\sqrt{-2\bigl(M_i + \delta_i \ln(\delta_i - M_i)\bigr)}$.
   - **Cox–Snell (export):** $r_{\mathrm{CS}, i} = \delta_i - M_i$.
   - **Score (`score`), `dfbeta`, `dfbetas`:** Exact Therneau–Grambsch–Fleming (1990) score residuals $L_i$, $\mathrm{DFBETA}_i = w_i L_i V_{\mathrm{naive}}$, and standardized $\mathrm{DFBETAS}_{ij} = \mathrm{DFBETA}_{ij} / \sqrt{V_{\mathrm{naive}, jj}}$.
   - **Schoenfeld (`schoenfeld`), Scaled Schoenfeld (`scaledSchoenfeld`), & Partial (`partial`):** Per-event $s_k = x_k - \bar{x}_k$, scaled $s_k^{\star} = n_{\mathrm{event}} s_k V_{\mathrm{naive}} + \hat{\beta}$, and partial $M_i + x_{c, i} \odot \hat{\beta}$.
3. **Proportional Hazards Test (`_compute_cox_zph`):** Implements `survival >= 3.0` exact score test against time-varying effects $\beta(t) = \beta + \theta g(t)$ where $g(t) = \tau(t) - \overline{\tau}_{\mathrm{ev}}$ under transformation `km` ($1 - \hat{S}_{\mathrm{KM}}(t^-)$), `identity` ($t$), `rank`, or `log` ($\ln t$). Forms the full $2p \times 2p$ block Fisher information matrix $\mathcal{I}$ (`imat_bb`, `imat_bt`, `imat_tt`) and score $u_{\theta} = \sum w_k g_k (x_k - \bar{x}_k)$, evaluating $\chi^2_J = [0, u_{\theta, J}]^\top \mathcal{I}_{J}^{-1} [0, u_{\theta, J}]$ per column or per model term (`proportionalHazardsTestTerms`) plus the Global test. Smooth diagnostic plots fit a natural cubic spline (`df = min(4, max(2, n_uniq - 1))`) with $\pm 2\mathrm{SE}$ confidence bands to scaled Schoenfeld trajectories $\hat{\beta}(t)$.

---

## 2. QML Option Mapping & Defaults

| Group | QML Option(s) | Python Field(s) | Defaults | Role & Dispatch |
|---|---|---|---|---|
| **Response & Design** | `censoringType`, `timeToEvent`, `intervalStart`, `intervalEnd`, `eventStatus`, `eventIndicator`, `covariates`, `factors`, `weights`, `modelTerms` | Snake-case equivalents | `"right"`, `""`, `[]`, `None` (defaults to all main effects) | Selects right-censored vs. counting-process Cox design and $H_0$ (`isNuisance`) vs. $H_1$ terms. |
| **Ties, Strata, Cluster, Frailty** | `method`, `strata`, `id`, `cluster`, `frailty`, `frailtyDistribution`, `frailtyMethod`, `frailtyMethodTDf`, `frailtyMethodFixed`, `frailtyMethodFixedTheta`, `frailtyMethodFixedDf` | Snake-case equivalents | `"efron"`, `[]`, `""`, `"gamma"`, `"em"`, `5.0`, `"theta"`, `0.0`, `0.0` | Controls Eq. `(2)` tie method, stratification, cluster-robust SE, or Eq. `(3)` frailty. |
| **Summary, Tests & Coefficients** | `censoringSummary`, `modelFit`, `testsLikelihoodRatio`, `testsWald`, `testsScore`, `coefficientEstimate`, `vovkSellke`, `coefficientHazardRatioEstimates`, `coefficientHazardRatioEstimatesIncludeFrailty`, `coefficientsConfidenceIntervals`, `coefficientsConfidenceIntervalsLevel` | Snake-case equivalents | Estimates, HRs, and 95% CIs `True`; all others `False` | Controls emitted tables, VS-MPR column, and CI level. |
| **PH Test & Residuals** | `proportionalHazardsTable`, `proportionalHazardsPlot`, `proportionalHazardsTransformation`, `proportionalHazardsTestTerms`, `residualPlotResidualVsTime`, `residualPlotResidualVsPredictors`, `residualPlotResidualVsPredicted`, `residualPlotResidualHistogram`, `residualPlotResidualType` | Snake-case (with aliases for the 5 `residualPlot*` fields) | All `False`, `"km"`, `"martingale"` | Dispatches `_cox_zph_step` and `_cox_residuals_step`. |
| **Survival Plot & Export** | `plot` (+ `SurvivalPlot.qml` fields), `exportColumnPrefix`, `exportResidualsMartingale`, `exportResidualsDeviance`, `exportResidualsCoxSnell`, `exportFittedValuesRelativeRisk`, `exportFittedValuesLinearPredictor` | Snake-case equivalents | All export/plot toggles `False`, `plotType = "survival"`, `plotCi = True` | Renders adjusted survival plot and attaches row-aligned `report.output_column` exports. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Complete-case filtering & Duration units:** Drops rows missing any active response, predictor, stratum, weight, cluster, or frailty variable while retaining exact original `__row_id` indices (`kept_indices`) so exported residual/fitted columns align back to the full dataset. Native Polars `Duration` columns scale consistently via `resolve_time_unit_for_columns`.
2. **Factor-level preservation & contrast coding:** `_build_design_matrix` orders all factors, strata, and frailty levels strictly via `jasp.factor_levels()` (dropping unobserved levels without sorting alphabetically), encodes treatment/cell-means contrasts via `jasp_stats.contrast_matrix` respecting R marginality rules for interactions, and drops rank-deficient columns via `jasp_stats.qr_independent_cols` (reporting dropped coefficients as `None`).
3. **Validation guardrails:** Rejects non-finite or negative survival times, `intervalStart >= intervalEnd` under counting-process censoring, non-integer or `< 1` frequency weights, infinite or zero-variance covariates, frailty with `< 2` levels, Student $t$ frailty with `df <= 2`, fixed frailty with `theta <= 0` / `df <= 0`, non-positive times under `log` PH transformation, and score/Schoenfeld/DFBETA residuals when `method == "exact"`. Cluster/ID robust variance is automatically disabled if frailty or `exact` ties are active.
4. **D11 safety & `@jasp.step(cache="auto")` boundaries:** All variable names decode via `decode_col` (`data.display_name`), node IDs use `slug`, and computation isolates into `_fit_cox_models_step`, `_cox_zph_step`, and `_cox_residuals_step` on minimal `data.select(selected_cols)` views.

---

## 4. Output Tables, Plots & Footnotes

- `censoring_summary` (*Censoring Summary*), `summary_table` (*Cox Proportional Hazards Summary Table* for $H_0$ and $H_1$ with observation/event, missing, nuisance, strata, cluster, and frailty footnotes), `frailty_table` (*Frailty Summary Table*), `tests_table` (*Model Tests Table*: Likelihood ratio, Wald / Robust Wald, Score, with clustering caveat footnote), `model_fit_table` (*Model Fit Summary Table*: Concordance + SE), `estimates_table` (*Cox Proportional Hazards Estimates Table* with optional `Robust Standard Error`, CI, and `VS-MPR*`), and `hazard_ratio_table` (*Hazard Ratios Estimates Table*, optionally including dense frailty HRs).
- `survival_plot` (*Survival / Risk / Cumulative Hazard / Complementary Log-Log Plot* at mean covariates), `proportional_hazards_table` & `proportional_hazards_plots` (natural spline $\hat{\beta}(t)$ curves + $\pm 2\mathrm{SE}$ bands), `residuals_plots` (`_row_id` brushable scatter plots vs. Time, Predictors [with deterministic jitter `seed = 1` for discrete factors], Predicted Survival, and histogram), plus row-aligned `report.output_column` exports (and `export_messages` if any non-finite value was replaced with missing).

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Area | `jaspSurvival` R / `survival` | NEO `jasp-survival` (`semiparametric.py`) |
|---|---|---|
| **Large $n$ concordance computation** | `survival::concordancefit` uses a balanced binary search tree in C. | Uses exact vectorized scoring for $n_s \le 4000$ and a dual-pass $O(n_s \log n_s)$ Fenwick tree (BIT) for $n_s > 4000$, reproducing Harrell's $C$ and cluster-aware Infinitesimal Jackknife SEs. |
| **Residual & prediction exports** | `jaspSurvival` mutates the dataset via legacy `jaspBase::.addColumn`. | Uses NEO `report.output_column(..., row_ids=raw_row_ids, commit="auto")` via `emit_aligned_output_columns`, aligning rows cleanly across missing-value omissions. |
| **Diagnostic & survival plots** | Static `ggplot2` plots in R. | Theme-free interactive Vega-Lite v6 charts with `_row_id` brushing (`jasp_select`), hover tooltips, clipped ribbons, and aligned risk tables. |
