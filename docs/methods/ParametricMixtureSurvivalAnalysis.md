# Methods Card: Parametric Mixture Survival Analysis (`jaspSurvivalNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, finite $K$ component parametric mixture and cure survival likelihoods across all 10 `flexsurv` families, four censoring mechanisms, stick-breaking weight parameterization, multi-start generalized EM with analytic-gradient `L-BFGS-B`/`BFGS` polish, minimum log-time SD spread constraints, observed numerical Hessian covariance, predictions (including NEO multi-dataset `predictionData`), theme-free Vega-Lite v6 plots, `@jasp.step` caching, and dataset exports in `jasp-survival` (`src/jasp_survival/parametric_mixture.py` and `src/jasp_survival/_common.py`).

- **Module ID:** `jaspSurvivalNeo` (`jasp_survival`)
- **Analysis ID:** `ParametricMixtureSurvivalAnalysis`
- **Python Source Files:** `src/jasp_survival/parametric_mixture.py`, `src/jasp_survival/_common.py`, `src/jasp_survival/__init__.py`
- **Core `jasp-stats` & Engine Functions:** `jasp_stats.contrast_matrix`, `jasp_stats.r_quantile`, `jasp_stats.safe_std` ([Ch. 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Ch. 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)), paired with pure-NumPy/`scipy.special` survival kernels in `_common.py` (`DIST_SPECS`, `flexsurv_eval`, `flexsurv_ppf`, `flexsurv_mean`, `flexsurv_rmst`, `censored_loglik_per_obs`, `kaplan_meier_fit`) and `parametric_mixture.py` (`_fast_censored_ll`, `_component_ll_and_grad`, `_mixture_loglik_per_obs`, `_mixture_posterior`, `_build_constraint_spec`, `_build_starts`, `_fast_em_bfgs`, `_run_em`, `_fit_mixture_core`, `_numerical_hessian`, `_hessian_diagnostics`, `_mixture_eval_curves`, `_mixture_quantile`, `_mixture_rmst_grid`, `_predict_curve_with_ci`, `_predict_lifetime_with_ci`).
- **Companion Card:** [ParametricSurvivalAnalysis.md](ParametricSurvivalAnalysis.md)
- **Reference R Implementation:** `jaspSurvival` (`parametricmixturesurvival.R`, `parametricmixturesurvival-starts.R`, `parametricmixturesurvival-constraints.R`) + `flexsurv` (`flexsurvreg`, `normboot.flexsurvreg`) + `survival` (`Surv`, `survfit`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Finite Parametric Mixture & Cure Survival Model (`_mixture_eval_curves`)

For $K \ge 1$ latent subpopulations sharing one of the 10 `flexsurv` parametric survival families with mixing probabilities $\pi_1, \dots, \pi_K > 0$ ($\sum_{k=1}^{K} \pi_k = 1$), the mixture survival, density, and hazard functions are:

```math
S_{\mathrm{mix}}(t) = \sum_{k=1}^{K} \pi_k S_k(t),
\qquad
f_{\mathrm{mix}}(t) = \sum_{k=1}^{K} \pi_k f_k(t),
\qquad
h_{\mathrm{mix}}(t) = \frac{\sum_{k=1}^{K} \pi_k S_k(t) h_k(t)}{\sum_{k=1}^{K} \pi_k S_k(t)}.
\tag{1}
```

When the component family is Gompertz (`gompertz`) with negative shape $a_k < 0$, component $k$ carries an improper survival tail (cure fraction) $\lim_{t \to \infty} S_k(t) = \exp(b_k / a_k) > 0$, yielding an overall mixture cure fraction $\sum_{k: a_k < 0} \pi_k \exp(b_k / a_k)$. More generally, a two-component mixture with a long-plateau second component represents bimodal failure / long-term survivor dynamics.

All 10 `flexsurv` families share exact natural parameterizations, location-parameter designations, and link functions $g_p \in \lbrace \ln, \mathrm{id} \rbrace$:

| Distribution (`flexsurv` code) | Parameters `(links)` | Location | Spread Constraint | Analytic Gradient |
|---|---|---|---|---|
| Exponential (`exp`) | `rate` (`log`) | `rate` | — | Yes (exact closed-form M-step) |
| Weibull (`weibull`) | `shape` (`log`), `scale` (`log`) | `scale` | Yes | Yes |
| Log-normal (`lnorm`) | `meanlog` (`identity`), `sdlog` (`log`) | `meanlog` | Yes | Yes (closed-form if uncensored) |
| Log-logistic (`llogis`) | `shape` (`log`), `scale` (`log`) | `scale` | Yes | Yes |
| Gamma (`gamma`) | `shape` (`log`), `rate` (`log`) | `rate` | Yes | Yes |
| Gompertz (`gompertz`) | `shape` (`identity`), `rate` (`log`) | `rate` | — | Finite-difference |
| Generalized gamma (`gengamma`) | `mu` (`identity`), `sigma` (`log`), `Q` (`identity`) | `mu` | — | Finite-difference |
| Generalized gamma original (`gengamma.orig`) | `shape` (`log`), `scale` (`log`), `k` (`log`) | `scale` | — | Finite-difference |
| Generalized F (`genf`) | `mu` (`identity`), `sigma` (`log`), `Q` (`identity`), `P` (`log`) | `mu` | — | Finite-difference |
| Generalized F original (`genf.orig`) | `mu` (`identity`), `sigma` (`log`), `s1` (`log`), `s2` (`log`) | `mu` | — | Finite-difference |

### 1.2 Stick-Breaking Parameterization & Covariate Links (`_stick_breaking_log_probs`, `_component_obs_params`)

Mixing weights are parameterized unconstrained via $K - 1$ stick-breaking logits $\alpha_1, \dots, \alpha_{K-1} \in [-16, 16]$ evaluated directly in log space via $v_k = \mathrm{expit}(\alpha_k)$:

```math
\ln \pi_k = \ln v_k + \sum_{j=1}^{k-1} \ln(1 - v_j) \quad (1 \le k \le K - 1),
\qquad
\ln \pi_K = \sum_{j=1}^{K-1} \ln(1 - v_j).
\tag{2}
```

Continuous covariates and treatment-coded factors (preserving `jasp.factor_levels()` order via `jasp_stats.contrast_matrix`, first level reference) enter each component's location parameter independently: $g_{\mathrm{loc}}(\theta_{ik,\mathrm{loc}}) = u_{k,\mathrm{loc}} + x_i^{\top}\beta_k$. The unconstrained parameter vector layout matches `jaspSurvival` R: $\theta = [u_1, \dots, u_K, \alpha_1, \dots, \alpha_{K-1}, \beta_1, \dots, \beta_K]$. Unless the user fixes component parameters (`restrictParameters`), components are canonically ordered by ascending baseline median lifetime (`_component_order`).

### 1.3 Censoring Mechanisms, Likelihood & Posterior Responsibilities (`_fast_censored_ll`, `_mixture_loglik_per_obs`, `_mixture_posterior`)

With integer frequency weights $w_i \ge 1$ (default $w_i = 1$), the per-component log-likelihood contribution $\ell_{ik}$ handles four censoring types:

```math
\ell_{ik} =
\begin{cases}
\delta_i \ln f_k(t_i) + (1 - \delta_i) \ln S_k(t_i), & \text{right censoring}, \\[4pt]
\delta_i \ln f_k(t_i) + (1 - \delta_i) \ln F_k(t_i), & \text{left censoring}, \\[4pt]
\delta_i \ln f_k(t_{i2}) + (1 - \delta_i) \ln S_k(t_{i2}), & \text{counting (untruncated numerator)}, \\[4pt]
\ln f_k(t_{i1}) \;\text{if } t_{i1} = t_{i2},\;\;
\ln F_k(t_{i2}) \;\text{if } t_{i1} = -\infty,\;\;
\ln S_k(t_{i1}) \;\text{if } t_{i2} = +\infty,\;\;
\ln\!\bigl(S_k(t_{i1}) - S_k(t_{i2})\bigr) \;\text{if } t_{i1} < t_{i2}, & \text{interval censoring.}
\end{cases}
\tag{3}
```

For `right`, `left`, and `interval` censoring, the weighted mixture log-likelihood is $\ell(\theta) = \sum_{i=1}^{n} w_i \mathrm{logsumexp}_k(\ln \pi_k + \ell_{ik})$. For `counting` censoring (left-truncated on $(t_{i1}, t_{i2}]$), the exact left-truncated mixture log-likelihood divides by the mixture entry survival:

```math
\ell_{\mathrm{mix}, i}^{\mathrm{counting}}(\theta) = \mathrm{logsumexp}_{k=1}^{K}\bigl(\ln \pi_k + \ell_{ik}\bigr) - \mathrm{logsumexp}_{k=1}^{K}\bigl(\ln \pi_k + \ln S_k(t_{i1})\bigr).
\tag{4}
```

In Bayes' rule, the entry-truncation denominator cancels, giving exact log-space posterior responsibilities:

```math
\gamma_{ik} = P(Z_i = k \mid \mathrm{data}_i) = \exp\!\Bigl(\ln \pi_k + \ell_{ik} - \mathrm{logsumexp}_{j=1}^{K}(\ln \pi_j + \ell_{ij})\Bigr).
\tag{5}
```

For `exp`, `weibull`, `lnorm`, `llogis`, `gamma`, `gompertz`, and `gengamma` under right/left censoring, `_fast_censored_ll` evaluates strictly the active event (`logpdf`) or censored (`logsf`/`logcdf`) branch using pure NumPy and `scipy.special` (`gammaln`, `gammainc`, `gammaincc`, `log_ndtr`), splitting gamma tail probabilities at $z > a$ (`gammaincc` above $a$, `gammainc` below $a$) to prevent cancellation and eliminate `scipy.stats` dispatch overhead.

### 1.4 Minimum Log-Time SD Spread Constraints (`_build_constraint_spec`)

To prevent single-observation likelihood spikes in `lnorm`, `weibull`, `llogis`, and `gamma` mixtures, `mixtureConstrainMinimumSpread = True` enforces component log-time standard deviation $\sigma_{\ln T, k} \ge \varepsilon$ (either `relative` $\varepsilon = r \hat{\sigma}_{\ln T, 1}$ from a converged 1-component fit, or `absolute` $\varepsilon$ set to `mixtureMinimumLogTimeSd`):

```math
\text{lnorm: } \sigma_k \ge \varepsilon,
\qquad
\text{weibull: } a_k \le \frac{\pi}{\sqrt{6}\,\varepsilon},
\qquad
\text{llogis: } a_k \le \frac{\pi}{\sqrt{3}\,\varepsilon},
\qquad
\text{gamma: } \psi_1(a_k) \ge \varepsilon^2,
\tag{6}
```

where the gamma upper shape bound solves $\ln \psi_1(e^x) = 2 \ln \varepsilon$ via `brentq` (`_gamma_shape_bound`). When projecting an infeasible gamma parameter vector onto the constraint boundary (`_project_feasible`), `rate` is rescaled to preserve the component mean $a_k / b_k$. Whenever any free constrained parameter lies within $10^{-6}$ of its log-scale bound (`_check_constraint_status`), standard errors, confidence intervals, and LRTs are suppressed.

### 1.5 Multi-Start Generalized EM & Direct `L-BFGS-B`/`BFGS` Polish (`_build_starts`, `_run_em`, `_fit_mixture_core`)

1. **Multi-Start Initializations (`_build_starts`):** Generates soft posterior matrices across all distinct probabilities in `mixtureStartMembershipProbabilities` (default `"0.95, 0.99"`) using up to five strategies: 1D $k$ means on $\ln t$ (20 trials), equal-size quantile partitions, asymmetric tail splits (`(0.15, 0.85)`, `(0.85, 0.15)` for $K = 2$; `(0.15, 0.70, 0.15)` for $K = 3$; `(0.10, 0.40, 0.40, 0.10)` for $K = 4$), censoring-adjusted median splitting of each component of the $(K - 1)$ solution (`_split_posterior`), and `mixtureStartingValuesRandomCount` random-center partitions. Identical initial posterior matrices are deduplicated in `em_cache` before running EM while preserving exact per-start candidate tracking.
2. **Generalized EM Warm-Start (`_run_em`):** Runs up to `mixtureEmIterations` (default `10`) iterations (using untruncated $(t_2, \delta)$ for `counting` censoring as a warm start). Closed-form M-steps are used for `exp` (right/counting, no covariates/restrictions) and uncensored `lnorm` (no covariates/restrictions). For analytic-gradient families (`exp`, `lnorm`, `weibull`, `llogis`, `gamma`, right/left censoring with $t > 0$), warm-started M-steps run a lightweight pure-NumPy box-projected BFGS updater (`_fast_em_bfgs`, `maxiter = 15` on iteration 1 and `6` on iterations $\ge 2$); remaining families use box-bounded `L-BFGS-B`. Each component update is guarded for Q-function monotonicity, and EM stops early when $|\Delta \ell| < 10^{-5}\max(1, |\ell|)$ or $\max_k \lVert \Delta u_k \rVert_\infty < 10^{-3}$, retaining both iteration 1 and the final converged state.
3. **Direct Mixture MLE Polish (`_fit_mixture_core`):** Deduplicates starting vectors within $L_\infty < 0.02$ in free link space, polishes the converged EM state first (falling back to the iteration-1 state only if the converged state fails to converge or is degenerate), and maximizes the exact censored mixture log-likelihood via box-bounded `L-BFGS-B` (`ftol = 1e-14`, `gtol = 1e-8`, `maxiter = 1000`), followed by unconstrained `BFGS` (`maxiter = 400`, `gtol = 1e-7`) when unconstrained and $|\nabla|_\infty > 10^{-5}$. For `exp`, `lnorm`, `weibull`, `llogis`, and `gamma` under right/left censoring ($t > 0$), exact analytic mixture gradients (`jac = True`) apply the posterior chain rule:

```math
\frac{\partial \ell_{\mathrm{mix}}}{\partial u_k} = \sum_{i=1}^{n} w_i \gamma_{ik} \frac{\partial \ell_{ik}}{\partial u_k},
\qquad
\frac{\partial \ell_{\mathrm{mix}}}{\partial \beta_k} = \sum_{i=1}^{n} w_i \gamma_{ik} \frac{\partial \ell_{ik}}{\partial u_{k,\mathrm{loc}}} x_i,
\qquad
\frac{\partial \ell_{\mathrm{mix}}}{\partial \alpha_m} = W_m (1 - v_m) - \left(\sum_{k=m+1}^{K} W_k\right) v_m,
\tag{7}
```

where $W_k = \sum_{i=1}^{n} w_i \gamma_{ik}$ and $v_m = \mathrm{expit}(\alpha_m)$. For `gamma` censored observations, $\partial \ln Q(a, z)/\partial \ln b = -\exp(a\ln z - z - \ln\Gamma(a) - \ln Q(a, z))$ is exact while $\partial \ln Q(a, z)/\partial \ln a$ uses central differences ($h = 10^{-6}$) on the censored subset only.
4. **Candidate Selection & Degeneracy Diagnostics:** Flags unconstrained candidates as degenerate if $\min_k \mathrm{ESS}_k < 3$, $\min_k \mathrm{IQR}_{\ln t, k} / \max_k \mathrm{IQR}_{\ln t, k} < 0.01$, any non-location log parameter satisfies $|u| > 15$, the optimizer fails to converge, or the observed negative log-likelihood Hessian is singular. Selects the highest-likelihood eligible candidate and computes replication count ($\ell > \ell_{\max} - 0.01$), next-best distinct log-likelihood, collapsed components ($\pi_k < 10^{-3}$ or diverging parameters), and coinciding pairs ($\max_i |F_j(t_i) - F_k(t_i)| < 0.01$).

### 1.6 Observed Numerical Hessian, Mixture Summaries & Classification Entropy

- **Observed Information & Covariance (`_numerical_hessian`, `_hessian_diagnostics`):** Evaluates the observed negative log-likelihood Hessian $\hat{H}$ over free link parameters via symmetric central finite differences with step $h_i = 10^{-4}\max(|x_i|, 1)$. Positive-definiteness requires $\lambda_{\min}(\hat{H}) > 0$; singularity is tested on the diagonally normalized matrix $D^{-1/2} \hat{H} D^{-1/2}$ using threshold $\lambda_{\min} \le p \varepsilon_{\mathrm{mach}}\max(1, |\lambda|_{\max})$. When positive-definite and non-singular, $\hat{V}_{\mathrm{free}} = \hat{H}^{-1}$.
- **Summaries, Quantiles, RMST & CIs:** Mixture mean $\mathbb{E}[T_{\mathrm{mix}}] = \sum_k \pi_k \mathbb{E}[T_k]$; RMST $\int_0^t S_{\mathrm{mix}}(u) du$ via 5-point Gauss–Legendre cumulative segments (`_mixture_rmst_grid`); mixture quantiles $F_{\mathrm{mix}}^{-1}(p)$ via component-quantile bracketing and `brentq` in $\ln t$ (`_mixture_quantile`, returning $+\infty$ when $1 - p$ does not exceed the Gompertz cure fraction). Mixing-weight CIs use the logit-scale delta method (`_mixing_probs_with_ci`); lifetime/RMST CIs use the log-scale delta method (`_delta_method_se`); curve CIs draw from $\mathcal{N}(\hat{\theta}_{\mathrm{free}}, \hat{V}_{\mathrm{free}})$ (`_predict_curve_with_ci`, vectorized across draws for single-branch densities).
- **Relative Classification Entropy:**

```math
E_{\mathrm{rel}} = 1 - \frac{-\sum_{i=1}^{n} w_i \sum_{k=1}^{K} \gamma_{ik} \ln \gamma_{ik}}{N_{\mathrm{eff}} \ln K}.
\tag{8}
```

---

## 2. QML Option Mapping & Defaults (`ParametricMixtureOptions`)

| Section | QML Options | Defaults | Mathematical Role & Dispatch |
|---|---|---|---|
| **Variables & Censoring** | `censoringType`, `censoringSummary`, `timeToEvent`, `eventStatus`, `eventIndicator`, `intervalStart`, `intervalEnd`, `covariates`, `factors`, `weights`, `subgroup` | `"right"`, `False`, `""`/`[]` | Censoring $\in \lbrace \text{right}, \text{left}, \text{interval}, \text{counting} \rbrace$; integer frequency weights; optional subgroup stratification. |
| **Distributions & Mixture $K$** | `distribution`, 10 `selectedParametricDistributions*`, `mixtureComponents`, `mixtureMaximumComponents`, `restrictParameters`, `restrictParametersValues` | `"weibull"`, 8 core `True` (`*Original` `False`), `"2"`, `4`, `False`, `[]` | Single family or `"all"`/`"bestAic"`/`"bestBic"`; $K \in [1, 8]$ or `"all"`/`"bestAic"`/`"bestBic"`. |
| **Model Specification** | `modelTerms`, `interpretModel` | 1 null model, `"all"` | Treatment-coded location regression per component (`interpretModel` $\in \lbrace \text{all}, \text{bestAic}, \text{bestBic}, \text{model ID} \rbrace$). |
| **Spread Constraints** | `mixtureConstrainMinimumSpread`, `mixtureConstrainMinimumSpreadType`, `mixtureMinimumLogTimeSdRelative`, `mixtureMinimumLogTimeSd` | `False`, `"relative"`, `0.01`, `0.1` | Enforces $\sigma_{\ln T, k} \ge \varepsilon$ for `lnorm`, `weibull`, `llogis`, `gamma`. |
| **Starts & EM** | `mixtureStartingValuesKMeans`, `mixtureStartingValuesQuantiles`, `mixtureStartTails`, `mixtureStartingValuesSplitOfThePreviousSolution`, `mixtureStartingValuesRandom`, `mixtureStartingValuesRandomCount`, `mixtureStartMembershipProbabilities`, `mixtureEmIterations` | all 5 `True`, `10`, `"0.95, 0.99"`, `10` | At least one strategy required for $K > 1$; membership probabilities must be distinct in $(0.5, 1)$. |
| **Statistics Tables** | `modelSummary*`, `coefficients*`, `fittedModelEquation*`, `sequentialModelComparison`, `mixtureMeanAndMedian`, `mixtureClassification`, `mixtureEstimationDiagnostics` | `modelSummary = True`, `coefficients = True`, CI `0.95`, rest `False` | `confidenceIntervalBounds` (`"twoSided"`), `confidenceIntervalSimulationDraws` (`10000`), `setSeed` (`False`), `seed` (`1`). |
| **Predictions & Plots** | `predictions*`, `mixtureComponentPlot*`, `densityPlot*`, `probabilityPlot*`, `residualPlot*` | `predictionsOutputPlot = True`, component plot `False` (`"density"`, `"log"` x-axis) | `predictionsPredictFor` $\in \lbrace \text{variables}, \text{manual}, \text{dataset}, \text{csv} \rbrace$ (`predictionData` slot). |
| **Exports** | `exportColumnPrefix`, `exportResiduals*`, `exportFittedValues*`, `exportMixtureClassificationComponentProbabilities`, `exportMixtureClassificationComponentIndex` | `""`, all `False` | Row-aligned NEO `output_column` exports (`Component k probability`, `Component index`). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Complete-Case Filtering & Survival Guardrails (`_extract_subgroup_arrays`):** Drops observations missing response, event indicator, weights, subgroup, or active predictors (reporting omitted counts in Model Summary footnotes). Enforces non-negative times, positive integer weights ($w_i \ge 1$), valid interval bounds ($t_{\mathrm{start}} \le t_{\mathrm{end}}$), valid counting intervals ($t_{\mathrm{start}} < t_{\mathrm{end}}$), and strictly positive event times whenever $K > 1$ or spread constraints are enabled.
2. **Factor Ordering, D11 Decoding & Duration Units:** Preserves `jasp.factor_levels()` order for subgroups, contrasts, stratification, and plot legends; decodes D11 tokens via `decode_col` / `data.display_name()` and sanitizes node IDs via `jasp.slug_node_id`. Resolves Arrow `Duration` / semantic `unit_label` metadata consistently across time columns via `resolve_time_unit_for_columns`.
3. **Zero Disk I/O Predictions:** `predictionsPredictFor == "csv"` reads strictly from the bound secondary NEO dataset slot `datasets["predictionData"]` rather than touching the host filesystem.
4. **Granular `@jasp.step(cache="auto")` Isolation:** Loops outside `@jasp.step` over `(subgroup, dist, model, K)`, projecting only required columns via `data.select(step_cols)` into `_fit_mixture_step` and passing the cached $(K - 1)$ fit as `previous_fit` for median-split starts.

---

## 4. Tables, Plots, Exports & Footnotes

- **Core Tables:** *Censoring Summary*, *Model Summary* ($\ell$, $\mathrm{df}$, AIC/ΔAIC/AIC weights, BIC/ΔBIC/BIC weights, rank, missing/constraint/local-optimum/convergence footnotes), *Sequential Model Comparison* (nested LRT $\chi^2$, $\mathrm{df}$, $p$), *Coefficients Summary* (natural-scale component parameters, mixing probabilities with logit-delta CIs, link-scale covariate slopes), *Coefficients Covariance Matrix*, and *Fitted Model Equations*.
- **Mixture-Specific Tables:** *Component Mean and Median* (overall mixture and per-component mean/median with log-delta SEs/CIs), *Mixture Classification* (mixing probability, classified count/proportion, mean posterior probability, relative entropy $E_{\mathrm{rel}}$ footnote), and *Estimation Diagnostics* (starts, failed starts, replications, log-likelihood, next-best log-likelihood, degenerate count, minimum ESS and effective events, convergence, Hessian positive-definiteness).
- **Plots & Exports:** Theme-free Vega-Lite v6 *Mixture Components* plots (`density`, `survival`, `failureProbability`, `hazard`, `cumulativeHazard`, `restrictedMeanSurvivalTime`), prediction curves, observed KM density histograms, probability paper plots, and interactive residual plots; dataset exports emit row-aligned `report.output_column` vectors via `emit_aligned_output_columns`.

---

## 5. Known Differences vs. Reference `jaspSurvival` R Module & `flexsurv`

| Area | `jaspSurvival` R + `flexsurv` | `jasp-survival` (`ParametricMixtureSurvivalAnalysis`) |
|---|---|---|
| **Likelihood & Optimization Engine** | Calls R `flexsurv::flexsurvreg` / `optim` (finite-difference `L-BFGS-B`/`BFGS`) across EM M-steps and direct polish. | Pure-NumPy/`scipy.special` single-branch likelihoods, closed-form M-steps (`exp`, uncensored `lnorm`), pure-NumPy box-projected BFGS for EM M-steps, and exact analytic mixture gradients (`jac = True`) for `exp`, `lnorm`, `weibull`, `llogis`, `gamma` with `L-BFGS-B`/`BFGS` polish and posterior/basin deduplication. |
| **External Prediction Input** | Reads local CSV path (`predictionsCsvFile`) from disk. | Zero disk I/O: reads exclusively from bound multi-dataset slot `datasets["predictionData"]`. |
| **RNG & Curve CI Draws** | R Mersenne Twister (`normboot.flexsurvreg`); full draw count. | NumPy `PCG64` (`seed`); curve simulation draws capped at `400` when evaluating $> 30$ time points (`1500` otherwise) with vectorized single-branch density evaluation; log-scale delta method for RMST and lifetime quantiles. |
| **Ancillary / ALT Equations** | Shared QML options exposed in UI. | Treatment-coded covariates, factors, and interactions enter each component's location link; ALT stress transforms and ancillary regression equations are implemented in `ParametricSurvivalAnalysis`. |
