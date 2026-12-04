# Getting Started

## Installation

```bash
pip install -e "."

# With the optional extras (SHAP, xarray export, and the other optional stacks)
pip install -e ".[all]"
```

## Quick Start

The core pipeline is five lines:

```python
from py_signals import VintagedForecast, ForwardCurve, align, assess_signal

# 1. Load fundamental forecasts with vintage tracking
fundamentals = VintagedForecast.from_dataframe(
    forecast_df,
    observation_date="obs_date",
    target_period="delivery_month",
    value_col="fair_value",
    data_vintage="model_run_date",
)

# 2. Load forward curve prices
forwards = ForwardCurve.from_dataframe(
    forward_df,
    observation_date="price_date",
    target_period="contract",
    value_col="price",
)

# 3. Align and compute divergence
panel = align(fundamentals, forwards, compute_divergence="simple")

# 4. Assess the signal for a specific target period (PIT-truncated at as_of)
result = assess_signal(
    panel,
    target_period="2024-06",
    as_of="2024-03-15",
    relative_threshold=0.5,   # Bayesian fraction
    absolute_threshold=0.5,   # historical |div| band
)
print(result.summary())
print(result.recommendation.trade_action)  # TRADE | NO_TRADE | WAIT
```

!!! note "Vintage Discipline"
    `VintagedForecast` validates that every present vintage layer is
    `<= observation_date`. If any row violates this, a `VintageIntegrityError` is
    raised immediately with details of the offending rows. `DivergencePanel`
    re-checks non-null `data_vintage` on construction. Passing `validate=False`
    without `allow_look_ahead=True` emits a look-ahead warning.

## Example Notebooks

The notebooks below shipped with the standalone `py-tidysignals` package. They have **not** been ported into this repository yet (there is no `examples/` directory here), so the names are a feature map rather than runnable files. The runnable examples in this repository are the snippets on this page, the Signals tab in the dashboard, and `scripts/regenerate_signal_panels.py`:

| # | Notebook | Topics |
|---|----------|--------|
| 01 | `01_basic_usage.ipynb` | VintagedForecast, ForwardCurve, align(), DivergencePanel filtering |
| 02 | `02_cohort_analysis.ipynb` | as_cohorts(), CohortCollection, compression rates |
| 03 | `03_visualization_demo.ipynb` | All plot functions, matplotlib backend |
| 04 | `04_full_pipeline_demo.ipynb` | End-to-end: alignment, cohorts, timing, validation |
| 05 | `05_timing_validation_demo.ipynb` | optimal_timing(), validate_signal(), individual test functions |
| 06 | `06_plotly_interactive.ipynb` | All plot functions with plotly backend, HTML export |
| 07 | `07_vintage_point_in_time.ipynb` | VintageIntegrityError, as_of() filtering |
| 08 | `08_signal_assessment_framework.ipynb` | assess_signal(), Recommendation, Confidence monitoring |
| 09 | `09_advanced_panel_operations.ipynb` | Method chaining, z_score(within="month"), percentile_rank() |
| 10 | `10_multi_commodity_analysis.ipynb` | Portfolio view, cross-commodity comparison |
| 11 | `11_practitioner_workflow.ipynb` | Screener, pitfalls guide, rolling metrics |
| 12 | `12_signal_quality_analysis.ipynb` | Rolling IC, IC decay, quantile convergence, rank autocorrelation, create_signal_report() |
| 13 | `13_refinery_margins_end_to_end.ipynb` | Refinery margin signal: full pipeline with Bayesian convergence and CUSUM regime detection |
| 14 | `14_natural_gas_end_to_end.ipynb` | Natural gas seasonal signal: storage spread, hedging horizon optimisation |
| 15 | `15_corn_futures_end_to_end.ipynb` | Corn crop-year signal: harvest basis, cross-quarter convergence patterns |
| 16 | `16_copper_futures_end_to_end.ipynb` | Copper macro signal: LME cash-3m spread, regime-conditioned timing |
| 17 | `17_bayesian_convergence_probability.ipynb` | Deep dive: prior sensitivity, sample-size shrinkage, 90% CI lower-bound decision rule |
| 17b | `17_psv_ttf_location_spread_end_to_end.ipynb` | Location-spread pipeline (PSV–TTF); `product_type="spread"` |
