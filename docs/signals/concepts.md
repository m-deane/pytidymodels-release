# Core Concepts

## Divergence

**Divergence** is the difference between what your fundamental model says a commodity should be worth and what the market's forward curve actually prices it at:

```
divergence = fundamental_value - forward_value
```

A positive divergence means the model sees value above the market; negative means the market prices above the model's fair value.

## The Cohort Concept

A **cohort** tracks the SAME settlement month through time. For example, the "Mar-25" cohort contains every observation of the March 2025 divergence, from when it first appeared at M+6 (six months before settlement) through M+0 (the delivery month).

This is the fundamental analytical unit because it reveals the **convergence pattern**: does the divergence shrink as settlement approaches?

```python
# Get all cohorts
cohorts = panel.as_cohorts()

# Access a single cohort by settlement month
cohort = cohorts["2025-03"]
print(cohort.convergence_path)  # DataFrame: horizon vs divergence over time
print(cohort.compression_rate())  # How much divergence compressed
```

A `CohortCollection` aggregates multiple cohorts for statistical analysis. Completed cohorts (M+0 observed, or a non-null `settlement_value` on the delivery-month row) are the ground truth: `align()` clears `settlement_value` on `relative_horizon > 0` so a settlements file that already lists a future period cannot mark earlier rows complete.

## Vintage Discipline

The library enforces three vintage layers to prevent look-ahead bias:

| Layer | Question it answers | Column |
|-------|---------------------|--------|
| **Data vintage** | When was the underlying data available? | `data_vintage` |
| **Model vintage** | Which model version produced this forecast? | `model_vintage` |
| **Forecast vintage** | When was this specific forecast generated? | `forecast_timestamp` |

All three must be `<= observation_date`. If any row violates this constraint, `VintageIntegrityError` is raised immediately with row-level detail showing exactly which rows are problematic.

This is enforced at construction time (`VintagedForecast.__init__`) so invalid data never propagates through the pipeline. `DivergencePanel` re-checks rows with a non-null `data_vintage`. `align(validate=False)` and `VintagedForecast(..., validate=False)` warn unless you pass `allow_look_ahead=True`.

## Relative Horizon

The **relative horizon** measures how many months remain between the observation date and the target settlement month:

- **M+0**: Delivery / settlement month (required for Bayesian trials). `align()` attaches `settlement_value` only to `relative_horizon <= 0` rows, and the example CSVs set it on horizon-0 rows only
- **M+1**: One month before settlement (near-term)
- **M+3**: Three months before settlement
- **M+6**: Six months before settlement (far-term)

Horizons are important because divergence behavior differs by distance to settlement. Near-term divergence is more likely to converge because the market has less time to reprice. Far-term divergence can persist or widen.

## Convergence

**Convergence** is the tendency for divergence to shrink as settlement approaches. The library measures this through:

- **Compression rate**: Ratio of divergence reduction between horizons
- **Directional consistency**: Whether divergence consistently moves toward zero
- **Hit rate**: Fraction of cohorts where divergence narrowed

`analyze_convergence()` computes these metrics across all completed cohorts. Each horizon's compression rate and directional consistency compare it with the nearest further requested horizon that has data, so the furthest horizon has none. The aggregate `compression_rate` and `directional_consistency` are `nan` when no horizon has a value. Settlement is horizon 0 and is not in the default `horizons=range(1, 7)`: to measure entry horizon M+h to settlement, pass `horizons=[h, 0]` and read `get_horizon(0)`. `pct_converged` is a settlement-level scalar and does not vary by horizon.

`predictive_power_by_horizon()` and `rolling_predictive_power()` report `ic`, which correlates |entry| with `|entry| - |exit|` and so is biased upward by construction. Read it next to the non-mechanical `exit_ic` (Spearman of |entry| and |exit|) and `exit_slope` (OLS slope of |exit| on |entry|, below 1 means shrinkage). `rolling_predictive_power()` is point-in-time: a pair enters the window only once its horizon-1 exit is observed. For a significance verdict use `test_predictive_power()`, whose `statistic` is the one-sided permutation z-score that matches its `p_value` (the OLS HAC t is in `details["ols_hac_tstat"]`).

## Signal Assessment

The `assess_signal()` function produces a 9-value `Recommendation` (`STRONG_LONG` … `STRONG_SHORT`, `HOLD`, `WAIT`, `NO_TRADE`). The simplified view is `result.recommendation.trade_action` → `TradeAction` (`TRADE` / `NO_TRADE` / `WAIT`). There is no `MONITOR` value.

`as_of=` PIT-truncates the panel (`observation_date <= as_of`) before scoring. Two **different** convergence units live on the same result:

| Kwarg | Used for | Unit |
|-------|----------|------|
| `relative_threshold` (default 0.5) | Bayesian posterior | fraction: `\|div_settle\| <= t * \|div_entry\|` |
| `absolute_threshold` (default 0.5) | Historical `pct_converged` | panel units: `\|div\| < t` |
| `convergence_threshold` | deprecated alias | **relative** rule only |

`pooling="hierarchical"` is opt-in (never auto-switched). `calibration_ece` is the ECE of a constant-p forecast; values above 0.10 emit a warning.

Each recommendation includes a **confidence level** (HIGH, MODERATE, LOW, INSUFFICIENT_DATA) based on the 90% CI lower bound of the posterior, historical context, and (when `regime_aware=True`) a recent CUSUM break.

For a full one-call assessment report aggregating all analyses:

```python
from py_signals.assessment import create_signal_report

report = create_signal_report(panel)
print(report.summary())       # human-readable text report
df = report.to_dataframe()    # single-row DataFrame for logging
```

`create_signal_report()` runs `assess_signal()`, `validate_signal()`, `analyze_convergence()`, and `optimal_timing()` in one call and synthesises an `overall_verdict` (STRONG_SIGNAL / MODERATE_SIGNAL / WEAK_SIGNAL / NO_SIGNAL).

## Bayesian Convergence Probability

The `posterior_convergence_probability()` function treats each completed cohort as a Bernoulli trial (did divergence converge by **M+0 / settlement**?) and updates a Beta prior. Nearer-horizon proxies are **censored**, as are near-zero entries (`|div_entry| < 1e-10`) that would otherwise count as automatic successes. `BetaPosterior.n_censored` reports how many trials were dropped.

```python
from py_signals.analysis import posterior_convergence_probability

posterior = posterior_convergence_probability(
    panel,
    horizon=3,
    convergence_threshold=0.5,  # relative: settlement must be ≤ 50% of entry
    prior_alpha=1.0,             # uninformative prior
    prior_beta=1.0,
)

print(posterior.mean)                          # posterior mean probability
print(posterior.credible_interval(0.90))       # (lower, upper) 90% CI
print(posterior.probability_above(0.60))       # P(convergence > 60%)
print(posterior.n_censored)                    # skipped trials
```

`assess_signal()` displays and decides with the same **90%** coverage. The CI lower bound is the operative probability for confidence classification.

Pass `pooling="hierarchical"` on `assess_signal` to use `hierarchical_convergence_probability` instead of naïve pooling. The library never auto-switches.

## Regime Detection (CUSUM)

`detect_regime_breaks()` uses a **two-sided CUSUM** (Cumulative Sum Control Chart) algorithm to identify structural shifts in divergence behaviour. Unlike a rolling z-score, CUSUM accumulates small deviations over time, making it more sensitive to gradual regime transitions:

```python
from py_signals.analysis import detect_regime_breaks

breaks = detect_regime_breaks(panel, cusum_k=0.5, threshold=4.0)
# Returns DataFrame with columns: observation_date, divergence, cusum_pos, cusum_neg, regime_break
```

`cusum_k` (default 0.5) is the slack parameter in σ units; `threshold` (default 4.0) is the detection threshold in σ units. Regime breaks are flagged where `cusum_pos > threshold` or `cusum_neg > threshold`.

## Immutable Transformations

All filter and transform methods on `DivergencePanel` return **new objects**. The original is never modified:

```python
original = panel.z_score(window=252)  # default within="month"
filtered = original.as_of("2024-01-15")
# original is unchanged -- filtered is a separate object
# pooled_z = panel.z_score(within=None)  # old across-target standardisation
```

This ensures reproducibility and prevents accidental mutation of shared state.
