# API Reference

Complete API documentation for `py_signals` (formerly py-tidysignals), auto-generated from source code docstrings.

## Package Structure

| Module | Description |
|--------|-------------|
| [Core](core.md) | Data containers: VintagedForecast, ForwardCurve, Settlements, DivergencePanel, Cohort, CohortCollection, align() |
| [Analysis](analysis.md) | Convergence, timing, validation (FDR families), Bayesian (pooled + hierarchical), inference, half-life, carry |
| [Assessment](assessment.md) | 9-value Recommendation, PIT `assess_signal`, relative/absolute thresholds, pooling + ECE |
| [Explanation](explanation.md) | SHAP-based divergence decomposition (`used_synthetic_features`) |
| [Tidymodels adapter](tidymodels.md) | `py_signals.tidymodels`: point-in-time fair values from a workflow, `signal_ic`, `convergence_hit_rate`, `signals_from_workflow`, `SignalResult` |
| [Visualization](visualization.md) | 23 plot functions with dual matplotlib/plotly backend |
| [Exceptions](exceptions.md) | Exception hierarchy for error handling |

## Top-Level Exports

```python
from py_signals import (
    VintagedForecast,    # Fundamental model forecasts with vintage tracking
    ForwardCurve,        # Market forward curve prices
    Settlements,         # Realized settlement values
    DivergencePanel,     # Aligned panel with divergence computation
    Cohort,              # Single settlement month tracked through time
    CohortCollection,    # Aggregate cohort analysis
    align,               # Merge fundamentals + forwards into DivergencePanel
    assess_signal,       # PIT signal assessment
    assess_signal_evolution,
    Recommendation,      # 9-value detailed recommendation
    Confidence,
    TradeAction,         # TRADE | NO_TRADE | WAIT
)
```
