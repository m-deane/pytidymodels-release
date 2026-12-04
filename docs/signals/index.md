# py_signals

**Assess divergence between fundamental model fair values and forward curves as tradeable signals in commodities markets.**

*The Core Question: "Is this divergence tradeable, and when should I trade it?"*

## What is py_signals?

py_signals is a Python library for quantitative analysts and commodity traders who need to systematically evaluate whether the gap between their fundamental model's fair value and the market's forward curve represents a genuine trading opportunity.

The library provides:

- **Vintage-Aware Data Management** -- Track forecasts with proper vintage discipline to prevent look-ahead bias
- **Cohort-Based Analysis** -- Analyze how divergence for specific settlement months evolves over time
- **Timing Optimization** -- Determine optimal entry/exit horizons based on historical convergence patterns
- **Statistical Validation** -- Default four tests (cointegration, predictive power, stability, walk-forward) plus optional `test_hac_slope`; BH-FDR is applied per family (predictive vs stability)
- **SHAP-based Explanation** -- Understand what drives divergence; synthetic level-reconstruction is labeled on `ExplanationResult`
- **Signal Assessment** -- 9-value `Recommendation` (STRONG_LONG…NO_TRADE) with simplified `TradeAction` (TRADE / NO_TRADE / WAIT); split relative/absolute thresholds, optional hierarchical pooling + ECE; `create_signal_report()` aggregates analyses
- **Signal Quality Analysis** -- Rolling IC, IC decay by horizon, quantile-bucketed convergence, and rank autocorrelation (alphalens-style diagnostics adapted for commodities)
- **Bayesian Convergence Probability** -- Beta-Binomial posterior over M+0 settlement trials (nearer-horizon proxies and near-zero entries are censored); hierarchical partial pooling; calibration ECE
- **CUSUM Regime Detection** -- Two-sided cumulative-sum change-point detection (replaces rolling z-score) with configurable slack and σ-unit threshold
- **Comprehensive Visualization** -- 23 plot functions with dual matplotlib/plotly backend support

## Installation

`py_signals` ships inside py-tidymodels. The package requires Python 3.10 or newer;
importing `py_signals` on an older interpreter still raises
`ImportError: py_signals requires Python 3.10+`.

```bash
pip install -e .            # scipy, statsmodels, matplotlib and plotly are core dependencies
pip install -e ".[signals]" # xarray export (DivergencePanel.to_xarray())
pip install -e ".[interpret]"  # SHAP explanations
```

## Quick Example

```python
from py_signals import VintagedForecast, ForwardCurve, align, assess_signal
from py_signals.assessment import create_signal_report

# Load and align data
fundamentals = VintagedForecast.from_dataframe(
    df, observation_date="obs_date", target_period="delivery",
    value_col="fair_value", data_vintage="model_run_date",
)
forwards = ForwardCurve.from_dataframe(
    df, observation_date="price_date", target_period="contract",
    value_col="price",
)
panel = align(fundamentals, forwards, compute_divergence="simple")

# One-call comprehensive assessment
report = create_signal_report(panel)
print(report.summary())
# Overall Verdict: STRONG_SIGNAL
# Recommendation: LONG  |  TradeAction: TRADE  |  Confidence: HIGH
# ...
```

## Example Notebooks

The standalone package shipped 17 example notebooks; they are not yet ported into this repository. [Getting Started](getting-started.md#example-notebooks) lists them as a feature map.

## Scope

**IN SCOPE**: Signal assessment, convergence analysis, timing optimization, validation, explanation, visualization

**OUT OF SCOPE**: Backtesting, position sizing, execution, model training, real-time feeds
