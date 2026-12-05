# Chapter 180: py_signals

`py_signals` asks one question of a fundamental model: when its fair value for a future delivery month differs from the forward price, is the gap tradeable, and when? It aligns vintaged fair values, a forward curve and settlements into a divergence panel, assesses single signals, tests whether divergence predicts convergence, and simulates simple trades. This page tours the API and runs it on a seeded synthetic market. It is a research tool: nothing here is investment advice, and the synthetic market has no relation to any real price.

## Learning Objectives

- Place `py_signals` in the stack and list its API by subpackage from the code
- Build a `DivergencePanel` with `align()` and read its summary
- Assess one signal, validate the signal with a test battery, and estimate mean-reversion half-lives
- Score the signal with `signal_ic` and `convergence_hit_rate` and read the inference columns
- Simulate trades, and know the panel shape the simulator needs
- Read the dashboard Signals tab against the Python results

## Purpose and layer

`py_signals` is a consumer-tier package: it sits on top of the modelling stack, `py_mcp` is the only package allowed to import it, and a standalone copy (`py_tidysignals`) mirrors it, with a test that checks the two stay identical after the rename. It needs Python 3.10+. `py_signals.tidymodels` is the bridge from a py-tidymodels workflow to a signal panel.

## Public API tour

```python
import importlib
import py_signals

print("py_signals", py_signals.__version__, "| top-level names:", len(py_signals.__all__))
for sub in ("core", "analysis", "assessment", "explanation", "utils", "visualization", "tidymodels"):
    mod = importlib.import_module("py_signals." + sub)
    names = list(getattr(mod, "__all__", []))
    print(f"\npy_signals.{sub} ({len(names)})")
    print("  " + ", ".join(names))
```

```text
py_signals 0.7.0 | top-level names: 24

py_signals.core (7)
  VintagedForecast, ForwardCurve, Settlements, DivergencePanel, Cohort, CohortCollection, align

py_signals.analysis (46)
  BetaPosterior, posterior_convergence_probability, HierarchicalPosterior, hierarchical_convergence_probability, CalibrationReport, calibration_report, ConvergenceTrial, collect_convergence_trials, carry_adjusted_divergence, auto_maxlags, hac_slope_test, stationary_block_bootstrap, block_bootstrap_ci, block_bootstrap_pvalue, effective_sample_size, HalfLifeEstimate, estimate_half_life, half_life_by_target, ConvergenceAnalysis, HorizonMetrics, analyze_convergence, convergence_by_quantile, TimingAnalysis, TimingObjective, HorizonTiming, ConvergenceEstimate, optimal_timing, expected_convergence, ValidationResult, ValidationTestResult, ConclusionEnum, TestConclusion, OverallVerdict, ValidationConfidence, validate_signal, test_cointegration, test_hac_slope, test_predictive_power, test_stability, walk_forward_test, rolling_predictive_power, predictive_power_by_horizon, signal_rank_autocorrelation, signal_divergence_autocorrelation, detect_convergence_failures, detect_regime_breaks

py_signals.assessment (14)
  AssessmentResult, BetaPosterior, Confidence, HistoricalContext, Recommendation, SignalAssessor, SignalDirection, SignalStrength, SignalReport, TradeAction, assess_signal, assess_signal_evolution, create_signal_report, posterior_convergence_probability

py_signals.explanation (4)
  DivergenceExplainer, ExplanationResult, FeatureContribution, explain_divergence

py_signals.utils (1)
  parse_period

py_signals.visualization (35)
  PlotConfig, get_config, set_config, reset_config, apply_style, check_backend, create_figure, HORIZON_PALETTE, CONFIDENCE_BAND_ALPHA, get_horizon_color, get_outcome_color, get_band_alpha, plot_divergence_timeseries, plot_divergence_by_target, plot_divergence_distribution, plot_divergence_boxplot, plot_seasonal_divergence, plot_divergence_heatmap, plot_coverage_heatmap, plot_timing_heatmap, plot_cohort_paths, plot_funnel, plot_cohort_comparison, plot_convergence_by_quantile, plot_waterfall, plot_feature_importance, plot_divergence_return_scatter, plot_horizon_comparison, plot_rolling_metrics, plot_panel_summary, plot_vintage_audit, plot_assessment_scorecard, plot_convergence_outcomes, plot_signal_evolution, plot_calibration_curve

py_signals.tidymodels (9)
  SignalResult, SignalResultSet, convergence_hit_rate, entry_exit_pairs, signal_ic, signals_from_workflow, signals_from_workflow_set, vintaged_forecast_from_backtest, vintaged_forecast_from_predictions
```

| Subpackage | What it holds |
|---|---|
| `core` | `VintagedForecast`, `ForwardCurve`, `Settlements`, `DivergencePanel`, `Cohort`, `CohortCollection`, `align` |
| `assessment` | `assess_signal`, `assess_signal_evolution`, `SignalAssessor`, `AssessmentResult`, `create_signal_report` |
| `analysis` | Half-life, timing, convergence, validation tests, block bootstrap, calibration, trade simulation |
| `explanation` | `explain_divergence`, `DivergenceExplainer` |
| `visualization` | More than 20 `plot_*` functions and `PlotConfig` |
| `tidymodels` | `signals_from_workflow`, `signals_from_workflow_set`, `vintaged_forecast_from_predictions`, `signal_ic`, `convergence_hit_rate`, `entry_exit_pairs` |

```mermaid
flowchart LR
    FV["Vintaged fair values"] --> AL["align()"]
    FW["Forward curve"] --> AL
    ST["Settlement"] --> AL
    AL --> DP["DivergencePanel"]
    DP --> AS["assess_signal"]
    DP --> IC["signal_ic, convergence_hit_rate"]
    DP --> VS["validate_signal, half_life_by_target"]
    DP --> TR["simulate_trades"]
```

*From three input tables to the panel and the analyses of this chapter.*

## A synthetic market

The generator below is the one Chapter 94 uses: a slowly moving latent view, a random-walk spot whose drift follows the view, fair values that see the view, and forwards that do not. Business days run from 2021-01-04 to 2024-06-28 and delivery months out to six months ahead. Seed 52 makes it reproducible.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
print("fair values:", fair_df.shape, "| forwards:", fwd_df.shape, "| settlements:", settle_df.shape)
print(fair_df.head(3).to_string(index=False))
```

```text
fair values: (6370, 4) | forwards: (6370, 3) | settlements: (42, 2)
observation_date data_vintage target_period  fair_value
      2021-01-04   2021-01-02       2021-01   50.537494
      2021-01-04   2021-01-02       2021-02   49.911641
      2021-01-04   2021-01-02       2021-03   49.919307
```

## Build the panel

`align()` joins the three tables on observation date and target period. `VintagedForecast` checks at construction that no data vintage is later than its observation date.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair_df, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")

print(panel.summary())
print(panel.to_dataframe().columns.tolist())
print("alignment report:", panel.alignment_report)

bad = fair_df.copy()
bad["data_vintage"] = bad["observation_date"] + pd.Timedelta(days=1)
try:
    VintagedForecast.from_dataframe(bad, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage")
except Exception as exc:
    print(type(exc).__name__ + ":", str(exc).splitlines()[0])
```

```text
DivergencePanel Summary
============================================================
Rows: 6,370
Observation Date Range: 2021-01-04 to 2024-06-28
Unique Observation Dates: 910
Unique Target Periods: 48
Horizons: [0, 1, 2, 3, 4, 5, 6]

Divergence Statistics:
  Mean:  -1.5554
  Std:   5.8388
  Min:   -20.3697
  25%:   -4.9396
  50%:   -1.5963
  75%:   2.8489
  Max:   12.8591

Settlement Coverage:
  Settled: 910 (14.3%)
  Pending: 5,460 (85.7%)
['observation_date', 'target_period', 'fundamental_value', 'data_vintage', 'forward_value', 'relative_horizon', 'settlement_value', 'divergence']
alignment report: {'fundamental_rows': 6370, 'forward_rows': 6370, 'panel_rows': 6370, 'dropped_m0_forward_rows': 0, 'dropped_vintage_lag_rows': 0, 'cleared_premature_settlements': 5009}
VintageIntegrityError: Look-ahead bias detected in VintagedForecast (data_vintage): 6370 violation(s). First offenders:
```

## Assess one signal

`assess_signal(panel, target_period, as_of=...)` scores one delivery month as it looked on a date. The result carries the direction, strength, a convergence probability from a Beta posterior, and the context it was judged against, including warnings.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair_df, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")
from py_signals import assess_signal

r = assess_signal(panel, "2024-09", as_of="2024-06-28")
print(r)
print("horizon:", r.horizon, "| divergence:", round(float(r.current_divergence), 3), "| direction:", r.direction.value, "| strength:", r.strength.value)
print("convergence probability:", round(r.convergence_probability, 3), "| confidence:", r.confidence.value)
ctx = r.historical_context
print("percentile:", round(float(ctx.percentile), 1), "| z:", round(float(ctx.z_score), 2), "| similar cohorts:", ctx.similar_cohorts, "| similar observations:", ctx.similar_observations)
print("warnings:", r.warnings)
```

```text
AssessmentResult(2024-09 M+3 weak_short/low conv_prob=0.32)
horizon: 3 | divergence: -7.218 | direction: short | strength: weak
convergence probability: 0.317 | confidence: low
percentile: 12.9 | z: -1.05 | similar cohorts: 34 | similar observations: 406
warnings: ['Recent structural break (CUSUM) detected in divergence series — pre-break history is less reliable; confidence downgraded.']
```

Read the two counts carefully: `similar_cohorts` counts settlement months, `similar_observations` counts panel rows (one month contributes many daily rows). The warning is the useful part: a CUSUM structural break lowers the stated confidence.

## Validate, then estimate half-lives

`validate_signal` runs a battery (predictive power, cointegration, stability, HAC slope) and returns an overall verdict. `half_life_by_target` fits an AR(1) per target month and reports how fast each divergence decays.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair_df, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")
from py_signals.analysis import validate_signal, test_predictive_power, half_life_by_target

v = validate_signal(panel)
print(v)
print(test_predictive_power(panel, horizons=[1, 3]))

hl = half_life_by_target(panel)
print(hl.columns.tolist())
print(hl[["target_period", "n", "phi", "is_mean_reverting"]].head(5).to_string(index=False))
print("mean-reverting targets:", int(hl["is_mean_reverting"].sum()), "of", len(hl))
```

```text
ValidationResult(marginal, 1/4 tests passed)
ValidationTestResult(predictive_power: pass, p=0.0010)
['target_period', 'n', 'phi', 'theta', 'half_life', 'ci_low', 'ci_high', 'long_run_mean', 'sigma', 'is_mean_reverting', 'method']
target_period   n      phi  is_mean_reverting
      2021-01  20 0.460123               True
      2021-02  40 0.521172               True
      2021-03  63 0.879923               True
      2021-04  85 0.899043               True
      2021-05 106 0.902757               True
mean-reverting targets: 48 of 48
```

The verdict is "marginal, 1 of 4 tests passed": only the predictive-power test passed on this seeded market. That shows how strict the battery is, and how little one passing test proves.

## Score with signal IC and hit rate

`signal_ic` is the Spearman correlation between divergence at M+`horizon` and the forward's later move to M+0, counting each target month once; `convergence_hit_rate` is the share of months where the forward moved toward the fair value. With `inference=True` a block bootstrap adds `p_value`, `conf_low`, `conf_high` and `n_eff`.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair_df, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")
import py_signals.tidymodels as pt

print(pt.signal_ic(panel, horizon=3).to_string(index=False))
print(pt.convergence_hit_rate(panel, horizon=3).to_string(index=False))
print(pt.signal_ic(panel, horizon=3, inference=True, n_resamples=300).round(3).to_string(index=False))
```

```text
group    metric    value  n  horizon
  all signal_ic 0.246154 39        3
group               metric    value  n  horizon
  all convergence_hit_rate 0.538462 39        3
group    metric  value  n  horizon  p_value  conf_low  conf_high  n_eff
  all signal_ic  0.246 39        3    0.133    -0.088      0.516   13.0
```

The inferential row shows why `inference=True` exists. The point IC looks like a positive signal, but the effective sample size `n_eff` is about 13 against 39 target months because overlapping months are serially dependent, and the interval spans zero. A naive test would overstate it.

## Simulate trades

`simulate_trades` needs a panel with one observation per target month and horizon. This synthetic panel has daily observations, so the call fails with an opaque error. Sampling the last business day of each month gives the shape the simulator expects.

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair_df, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")
from py_signals import simulate_trades, default_trade_params, random_entry_baseline

try:
    simulate_trades(panel, entry_horizon=3, entry_threshold=5.0)
except Exception as exc:
    print("daily panel ->", type(exc).__name__ + ":", exc)

obs = pd.Series(pd.bdate_range("2021-01-04", "2024-06-28"))
month_end = set(obs.groupby(obs.dt.to_period("M")).max())
monthly = align(
    VintagedForecast.from_dataframe(fair_df[fair_df.observation_date.isin(month_end)], observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df[fwd_df.observation_date.isin(month_end)], observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")
print("monthly panel rows:", monthly.n_rows)

dp = default_trade_params(monthly, entry_horizon=3)
print("tuning cutoff:", dp["tuning_cutoff"].date(), "| threshold:", round(dp["entry_threshold"], 3), "| cost:", round(dp["cost_per_trade"], 3))
for line in dp["assumptions"]:
    print(" -", line)
tr = simulate_trades(monthly, entry_horizon=3, entry_threshold=dp["entry_threshold"], cost_per_trade=dp["cost_per_trade"],
                     entry_date_range=(monthly.date_range[0], dp["tuning_cutoff"]))
print({k: round(v, 3) for k, v in tr.metrics.items()})
print(tr.ledger[["target_period", "entry_date", "exit_date", "direction", "exit_reason", "net_pnl"]].to_string(index=False))
base = random_entry_baseline(tr, n_sims=200, seed=0)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in base.items()})
```

```text
daily panel -> TypeError: cannot convert the series to <class 'float'>
monthly panel rows: 294
tuning cutoff: 2023-07-31 | threshold: 5.366 | cost: 0.475
 - entry_threshold = 1 std of divergence on the tuning slice
 - cost_per_trade = 5% of settlement std on the tuning slice
 - exit_fraction = 0.5 of entry divergence closed
 - stop_multiple = 2.0 x entry divergence
 - slippage_frac = 0 of entry divergence
{'n_trades': 7, 'total_pnl': 16.731, 'mean_pnl': 2.39, 'hit_rate': 0.571, 'sharpe_per_trade': 0.338, 'sharpe_monthly': 0.603, 'max_drawdown': 13.222, 'avg_holding_months': 2.143, 'trades_per_asof_month': 0.226, 'skipped_incomplete': 3}
target_period entry_date  exit_date  direction exit_reason   net_pnl
      2021-10 2021-07-30 2021-08-31          1 convergence  7.166407
      2022-05 2022-02-28 2022-03-31         -1 convergence  9.977878
      2022-06 2022-03-31 2022-06-30         -1  settlement -0.978311
      2022-10 2022-07-29 2022-08-31          1 convergence  6.586284
      2022-11 2022-08-31 2022-11-30          1  settlement -8.209677
      2023-02 2022-11-30 2023-02-28         -1  settlement -5.012142
      2023-10 2023-07-31 2023-10-31         -1  settlement  7.200548
{'actual_total_pnl': 16.731, 'baseline_mean': -5.739, 'baseline_std': 17.232, 'percentile': 0.895, 'p_value': 0.109, 'n_sims': 200}
```

Seven trades is far too few to conclude anything: the baseline percentile is 0.895 and the p-value is 0.109, so the result is not distinguishable from random entry. The cut-off in `entry_date_range` keeps the scored trades in the tuning slice that `default_trade_params` used; scoring the holdout is a separate call with its own range.

## Plots

```python
import warnings
import numpy as np
import pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align
warnings.filterwarnings("ignore")

def make_market(view_k=3.0, seed=52):
    rng = np.random.default_rng(seed)
    obs = pd.bdate_range("2021-01-04", "2024-06-28")
    months = pd.period_range("2021-01", "2025-06", freq="M")
    view = np.zeros(len(obs))
    for i in range(1, len(obs)):
        view[i] = 0.97 * view[i - 1] + rng.normal(0, 0.5)
    spot = np.empty(len(obs)); spot[0] = 50.0
    for i in range(1, len(obs)):
        spot[i] = spot[i - 1] + 0.1 * view[i - 1] + rng.normal(0, 0.6)
    fair_rows, fwd_rows = [], []
    for i, d in enumerate(obs):
        for p in months:
            h = (p.year - d.year) * 12 + (p.month - d.month)
            if 0 <= h <= 6:
                fwd_rows.append({"observation_date": d, "target_period": str(p), "forward_value": spot[i] + 0.3 * h + rng.normal(0, 0.3)})
                fair_rows.append({"observation_date": d, "data_vintage": d - pd.Timedelta(days=2), "target_period": str(p), "fair_value": spot[i] + view_k * view[i] + rng.normal(0, 0.4)})
    settle_rows = []
    for p in months:
        in_month = obs[obs.to_period("M") == p]
        if len(in_month) and p <= pd.Period("2024-06", "M"):
            last = obs.get_loc(in_month[-1])
            settle_rows.append({"settlement_period": str(p), "settlement_value": spot[last] + rng.normal(0, 0.2)})
    return pd.DataFrame(fair_rows), pd.DataFrame(fwd_rows), pd.DataFrame(settle_rows)

fair_df, fwd_df, settle_df = make_market()
panel = align(
    VintagedForecast.from_dataframe(fair_df, observation_date="observation_date", target_period="target_period", value_col="fair_value", data_vintage="data_vintage"),
    ForwardCurve.from_dataframe(fwd_df, observation_date="observation_date", target_period="target_period", value_col="forward_value"),
    settlements=Settlements.from_dataframe(settle_df, settlement_period="settlement_period", value_col="settlement_value"),
    compute_divergence="simple")
import matplotlib
matplotlib.use("Agg")
from py_signals.visualization import plot_divergence_timeseries, plot_divergence_heatmap

for fn in (plot_divergence_timeseries, plot_divergence_heatmap):
    fig = fn(panel)
    print(fn.__name__, "->", type(fig).__name__)
```

```text
plot_divergence_timeseries -> Figure
plot_divergence_heatmap -> Figure
```

## From a py-tidymodels workflow (not executed)

`py_signals.tidymodels.signals_from_workflow(wf, vintages, frames_for, forwards, settlements, *, predictors, outcome, ...)` fits a workflow per vintage, forecasts the target months with only the data published by that vintage, and returns a `SignalResult`; `signals_from_workflow_set` does it per workflow. It needs vintaged fundamentals (publication dates per observation), which this chapter's synthetic market does not have, so I did not run it. Chapters 99 to 101 run it end to end.

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| `simulate_trades` on a daily panel | One observation per target month and horizon; a daily panel raises `TypeError: cannot convert the series to <class 'float'>` |
| Reading `similar_cohorts` as a row count | It counts settlement months; `similar_observations` counts rows |
| A point IC without inference | Use `inference=True`; `n_eff` shows the overlap (13 against 39 months here) |
| Trusting 7 simulated trades | Compare with `random_entry_baseline`; here p = 0.109 |
| `data_vintage` after `observation_date` | `VintagedForecast` refuses it at construction |
| Calling a failed validation test proof of no signal | The battery is strict and the verdict is a count of passes |

## Dashboard

The Signals tab (`/dashboard/signals`, `/api/signals/*`) opens on the three input tables, with a banner "Research signal - not investment advice", sample-table downloads (`GET /api/signals/samples`) and a generated-data demo further down. The captures below use the dashboard's own synthetic sample tables (not this chapter's market), target `gasoil_spread_m2_m3`, three drivers, product type Spread:

![Signals: the three input table slots and sample-table downloads](../images/dash/dash_signals_inputs.png)

![Signals: summary with signal, direction, divergence, cohorts, signal_ic and convergence_hit_rate](../images/dash/dash_signals_summary.png)

![Signals: divergence heatmap by cutoff and horizon, coverage heatmap, divergence over time](../images/dash/dash_signals_charts.png)

![Signals: backtest by fold with signal_ic and convergence_hit_rate per refit date](../images/dash/dash_signals_backtest.png)

The summary tiles map to the Python objects used above: signal and direction to the assessment result, `signal_ic` and `convergence_hit_rate` to `py_signals.tidymodels`.

## When to use it

| Pros | Cons |
|---|---|
| Point-in-time checks at construction and through `as_of=` | Needs vintaged inputs to be meaningful; it cannot repair a leaky input |
| Honest inference (block bootstrap, `n_eff`) and a random-entry baseline | Simulator needs a month-end panel shape |
| One bridge from a py-tidymodels workflow | A validation battery on short samples is low powered |
| Standalone mirror for use without the rest of py-tidymodels | Research output only, not advice |

## Related chapters

Chapters 94 to 98 (core concepts, timing and vintage, commodity signals, Bayesian convergence), Chapters 99 to 101 (signals from a workflow, plots, carry and inference), Chapter 102 (ranking signals), Chapter 103 (simulating trades), Chapter 148 (from a signal to a decision).
