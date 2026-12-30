# Methods Card: Non-Parametric Survival Analysis (`jaspSurvivalNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, Kaplan–Meier estimation, Greenwood variance, restricted mean survival time (RMST), median survival quantile inversion, Fleming–Harrington $G^{\rho}$ stratified tests, life tables, `@jasp.step` caching, and Vega-Lite v6 survival plots with aligned risk tables in `jasp-survival` (`src/jasp_survival/nonparametric.py`).

- **Module ID:** `jaspSurvivalNeo` (`jasp_survival`)
- **Analysis ID(s):** `NonParametricSurvivalAnalysis`
- **Python Source Files:** `src/jasp_survival/__init__.py`, `_common.py`, `nonparametric.py`
- **Core `jasp-stats` & Engine Functions:** `jasp_stats.quantiles.r_quantile` (Type 7 quantiles for quantile-step life tables; see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)) paired with pure NumPy/SciPy survival kernels in `_common.py` (`kaplan_meier_fit`, `censoring_summary_rows`) and `nonparametric.py` (`_km_rmst`, `_km_quantile`, `_survdiff_fleming_harrington`, `_evaluate_km_at_times`, `build_survival_plot`).
- **Reference R Implementation:** `jaspSurvival` + `survival` (`survfit`, `survdiff`, `summary.survfit`, `survival:::survmean`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Kaplan–Meier Product-Limit Estimator & Greenwood Variance (`kaplan_meier_fit`)

Let $t_{(1)} < t_{(2)} < \dots < t_{(m)}$ denote the ordered unique observed times in a stratum with integer frequency weights $w_i \ge 1$ (`weights`, defaulting to $w_i = 1$). At each time $t_j$, let $n_j = \sum_{i: T_i \ge t_j} w_i$ be the weighted number at risk, $d_j = \sum_{i: T_i = t_j, \delta_i = 1} w_i$ the weighted number of events, and $c_j = \sum_{i: T_i = t_j, \delta_i = 0} w_i$ the weighted number of censored observations. The Kaplan–Meier survival curve $\hat{S}(t)$, Nelson–Aalen cumulative hazard $\hat{H}(t)$, and Greenwood standard error $\mathrm{SE}(\hat{S}(t))$ are:

```math
\hat{S}(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right),
\qquad
\hat{H}(t) = \sum_{t_j \le t} \frac{d_j}{n_j},
\qquad
\mathrm{SE}\bigl(\hat{S}(t)\bigr) = \hat{S}(t) \sqrt{\sum_{t_j \le t} \frac{d_j}{n_j (n_j - d_j)}}.
\tag{1}
```

Matching `survival::survfit`, `_km_std_err_r_parity` sets $\mathrm{SE}(\hat{S}(t_j)) = \mathrm{NaN}$ whenever an event drops the survival curve to $\hat{S}(t_j) = 0$ with $n_j = d_j > 0$.

#### Pointwise Survival Confidence Intervals (`kaplan_meier_fit`)

With $z = \Phi^{-1}(0.5 + c/2)$ (default $c = 0.95$), `kaplan_meier_fit` supports three confidence interval types (`NonParametricSurvivalAnalysis` uses `conf_type = "log"`, matching the `survival::survfit` default):

```math
\mathrm{CI}_c\bigl(\hat{S}(t)\bigr) =
\begin{cases}
\bigl[\max\bigl(0,\, \hat{S}(t)\, e^{-z\,\mathrm{SE}/\hat{S}}\bigr),\; \min\bigl(1,\, \hat{S}(t)\, e^{+z\,\mathrm{SE}/\hat{S}}\bigr)\bigr], & \text{log (default)}, \\[6pt]
\bigl[\hat{S}(t)^{\exp(+z\,\mathrm{SE}/(\hat{S}|\ln \hat{S}|))},\; \hat{S}(t)^{\exp(-z\,\mathrm{SE}/(\hat{S}|\ln \hat{S}|))}\bigr], & \text{log-log}, \\[6pt]
\bigl[\max\bigl(0,\, \hat{S}(t) - z\,\mathrm{SE}\bigr),\; \min\bigl(1,\, \hat{S}(t) + z\,\mathrm{SE}\bigr)\bigr], & \text{plain.}
\end{cases}
\tag{2}
```

When $\hat{S}(t) = 0$, both CI limits are `NaN`; when $\hat{S}(t) = 1$, both limits equal $1$.

---

### 1.2 Restricted Mean Survival Time (RMST) & Median Survival (`_km_rmst`, `_km_quantile`)

1. **Restricted Mean Survival Time (`_km_rmst`):** Matching `survival:::survmean`, every stratum is integrated from $t_0 = \min(0, \min_i T_i)$ to the common maximum observed time $\tau = \max_i T_i$ across the entire analysis sample. Let $t_0 < u_1 < \dots < u_r \le \tau$ be the stratum event/censoring times truncated at $\tau$ with $u_{r+1} = \tau$, step rectangles $R_j = (u_j - u_{j-1})\hat{S}(u_{j-1})$ ($\hat{S}(t_0) = 1$), and tail areas $A_j = \sum_{k=j+1}^{r+1} R_k = \int_{u_j}^{\tau} \hat{S}(u) du$:
   ```math
   \widehat{\mathrm{RMST}}(\tau) = \sum_{j=1}^{r+1} R_j,
   \qquad
   \mathrm{SE}\bigl(\widehat{\mathrm{RMST}}(\tau)\bigr) = \sqrt{\sum_{j=1}^{r} A_j^2 \, \frac{d_j}{n_j (n_j - d_j)} \mathbf{1}_{n_j > d_j}}.
   \tag{3}
   ```
2. **Median Survival & Quantile Inversion (`_km_quantile`):** For target survival probability $s^{\star} = 0.5$ (or $1 - p$ for plot quantile drop-lines), matches `survival:::survmean`'s `minmin` rule: finds the earliest time $t_a$ with $\hat{S}(t_a) \le s^{\star} + \sqrt{\epsilon_{\mathrm{mach}}}$; if $|\hat{S}(t_a) - s^{\star}| < \sqrt{\epsilon_{\mathrm{mach}}}$ and there exists a later time $t_b$ where $\hat{S}(t_b) < \hat{S}(t_a)$, returns the plateau midpoint $\frac{1}{2}(t_a + t_b)$; otherwise returns $t_a$ (or `None` / blank cell if the curve never reaches $s^{\star}$). Applying `_km_quantile` to the pointwise 95% lower and upper survival bands yields the median's 95% CI.

---

### 1.3 Stratified Comparison Tests: Fleming–Harrington $G^{\rho}$ Family (`_survdiff_fleming_harrington`)

Given $G \ge 2$ strata and pooled distinct event times $t_1 < \dots < t_K$, let $n_k = \sum_{g=1}^{G} n_{gk}$ and $d_k = \sum_{g=1}^{G} d_{gk}$ be the weighted risk-set and event counts at $t_k$, and let $\hat{S}_{\mathrm{pool}}(t_k^-) = \prod_{j < k} (1 - d_j / n_j)$ be the left-continuous pooled Kaplan–Meier survival immediately prior to $t_k$. For weight exponent $\rho \ge 0$ (`testsLogRank`: $\rho = 0$, $w_k = 1$; `testsPetoAndPeto`: $\rho = 1$, $w_k = \hat{S}_{\mathrm{pool}}(t_k^-)$; `testsFlemmingHarrington`: user $\rho$, $w_k = \hat{S}_{\mathrm{pool}}(t_k^-)^{\rho}$), define observed/expected score vectors and hypergeometric covariance matrix:

```math
\begin{aligned}
O_g &= \sum_{k=1}^{K} w_k d_{gk}, &
E_g &= \sum_{k=1}^{K} w_k d_k \frac{n_{gk}}{n_k}, \\[6pt]
V_{gh} &= \sum_{k:\, n_k > 1} w_k^2 \frac{d_k (n_k - d_k)}{n_k - 1}\!\left(\delta_{gh} \frac{n_{gk}}{n_k} - \frac{n_{gk} n_{hk}}{n_k^2}\right).
\end{aligned}
\tag{4}
```

Restricting to the $G_{\mathrm{act}}$ active strata with $E_g > 0$ and dropping the first component to remove the zero-sum linear dependence yields $u = (O - E)_{2:G_{\mathrm{act}}}$ and $V_0 = V_{2:G_{\mathrm{act}}, 2:G_{\mathrm{act}}}$, with chi-square statistic (using `pinv` fallback if singular):

```math
\chi^2 = u^\top V_0^{-1} u \sim \chi^2_{\mathrm{df}},
\qquad
\mathrm{df} = \max(0,\, G_{\mathrm{act}} - 1),
\qquad
p = 1 - F_{\chi^2_{\mathrm{df}}}(\chi^2).
\tag{5}
```

---

## 2. QML Option Mapping & Defaults

| Group | QML Option(s) | Python Field(s) | Defaults | Role & Dispatch |
|---|---|---|---|---|
| **Variables** | `timeToEvent`, `eventStatus`, `eventIndicator`, `strata`, `weights` | `time_to_event`, `event_status`, `event_indicator`, `strata`, `weights` | `""`, `""`, `""`, `[]`, `""` | Core survival response, event level recoding, optional strata and positive integer frequency weights. |
| **Summary & Tests** | `censoringSummary`, `testsLogRank`, `testsPetoAndPeto`, `testsFlemmingHarrington`, `testsFlemmingHarringtonRho` | Snake-case equivalents | `False`, `False`, `False`, `False`, `0.5` | Toggles censoring summary table and Eq. `(4)`–`(5)` tests at $\rho = 0, 1, \rho_{\mathrm{user}}$. |
| **Life Tables** | `lifeTable`, `lifeTableStepsType`, `lifeTableStepsNumber`, `lifeTableRoundSteps`, `lifeTableStepsFrom`, `lifeTableStepsSize`, `lifeTableStepsTo` | Snake-case equivalents | `False`, `"default"`, `10`, `True`, `0.0`, `1.0`, `0.0` | Dispatches `_build_life_tables_step` across `"default"` (event times), `"quantiles"` (Type 7), or `"fixedSize"`. |
| **Survival Plot** | `plot`, `plotType`, `plotCi`, `plotRiskTable`, `plotRiskTableNumberAtRisk`, `plotRiskTableCumulativeNumberOfObservedEvents`, `plotRiskTableCumulativeNumberOfCensoredObservations`, `plotRiskTableNumberOfEventsInTimeInterval`, `plotRiskTableNumberOfCensoredObservationsInTimeInterval`, `plotRiskTableAsASingleLine`, `plotAddQuantile`, `plotAddQuantileValue`, `plotLegend`, `colorPalette`, `plotTheme`, `plotWidth`, `plotHeight` | Snake-case (with aliases for the 5 long risk-table option names) | `plot = False`, `"survival"`, `plotCi = True`, risk table `False` (`atRisk` & `cumEvents` `True`), quantile `False`/`0.5`, `"bottom"`, `"colorblind"`, `480`x`320` | Builds Vega-Lite v6 survival/risk/cumulative-hazard/cloglog chart via `build_survival_plot`. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Listwise NA filtering & duration units:** Drops rows with missing values in `(timeToEvent, eventStatus, *strata, weights)` and records `n_missing` for a summary table footnote. Native Polars `Duration` columns automatically convert to consistent `"d"` (if max $\ge 1$ day) or `"s"` (or explicit `duration_unit`), appending `(<unit>)` to time headers and axes (`resolve_time_unit`, `format_time_label`).
2. **Event recoding & factor-level preservation:** `resolve_event_indicator` defaults to `"1"` (if present) or the second factor level (mirroring QML `currentIndex = 1`) when `eventIndicator` is empty, recoding matches to `1.0` and non-matches to `0.0`. `_build_strata_groups` preserves exact `jasp.factor_levels()` order on every stratum column and sorts multi-factor strata combinations lexicographically by preserved level indices (never alphabetically).
3. **Validation guardrails:** Rejects empty post-filtering datasets, negative or non-finite event times, non-finite/non-integer/non-positive frequency weights (`< 1`), fewer than 2 strata when running comparison tests, non-positive `lifeTableStepsSize`, and `lifeTableStepsTo < lifeTableStepsFrom`.
4. **D11 safety & `@jasp.step(cache="auto")` boundaries:** Column names decode via `decode_col` (`data.display_name`), node IDs use `slug`, and computation splits cleanly across `_fit_km_step` (projected via `data.select(selected_cols)`), `_fit_survdiff_step(km_res, rho)` (one cached step per enabled test), and `_build_life_tables_step`, so toggling plots or individual tests reuses the cached Kaplan–Meier fit.

---

## 4. Output Tables, Plots & Footnotes

- `censoring_summary` (*Censoring Summary*): `Events` and `Censored` weighted counts.
- `summary_table` (*Kaplan-Meier Summary Table*): optional `Strata`, `N`, `Events`, `Restricted Mean`, `Standard Error`, `Median Survival`, and `95% CI` (`Lower`, `Upper`), with a missing-observation footnote when `n_missing > 0`.
- `tests_table` (*Tests Table*): `Test` (`Log-rank (Mantel-Haenszel)`, `Peto and Peto`, `Flemming-Harrington`), `Chi Square`, `df`, `p`, with an informative footnote if no strata are assigned or if a single stratum is present.
- `survival_plot` (*Survival / Risk / Cumulative Hazard / Complementary Log-Log Plot*): theme-free Vega-Lite v6 step-after curves with optional clipped 95% CI ribbons, cross censor markers, dashed quantile drop-lines, JASP palette mapping, and optional vertically concatenated risk table aligned to exact `pretty_breaks` ticks.
- `life_table_section` (*Life Table*): per-stratum tables reporting `Time`, `At Risk`, `Events`, `Survival`, `Standard Error`, and `95% CI` (`Lower`, `Upper`).

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Area | `jaspSurvival` R / `survival` | NEO `jasp-survival` (`nonparametric.py`, `_common.py`) |
|---|---|---|
| **Quantile-step life tables on massive weighted counts** | Expanding frequency weights via `rep(time, weights)` before `quantile()` can exhaust memory on large integer weights. | Uses `jasp_stats.r_quantile(..., qtype=7)` directly up to $2\times 10^6$ total weight and switches transparently to an exact $O(n \log n)$ cumulative-weight Type 7 quantile search above that threshold. |
| **Duration & unit metadata** | R `survival` treats survival times as plain numeric doubles without unit annotations. | Native Arrow/Polars `Duration` columns and `unit_label` metadata are automatically scaled to consistent days/seconds and reflected in table headers and plot axis titles. |
| **Survival & risk-table graphics** | Static `ggplot2` + `ggsurvfit` / `survminer` plots in R. | Interactive, theme-free Vega-Lite v6 step-after charts with hover tooltips, clipped CI bands, and aligned `alt.vconcat` risk tables. |
