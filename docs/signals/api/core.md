# Core Module

Data containers and alignment functions. All core classes are immutable -- methods return new instances rather than mutating state.

## VintagedForecast

Fundamental model forecasts with vintage discipline enforcement.

::: py_signals.core.vintaged_forecast.VintagedForecast
    options:
      members_order: source
      show_root_heading: true

---

## ForwardCurve

Market forward curve prices with observation date tracking.

::: py_signals.core.forward_curve.ForwardCurve
    options:
      members_order: source
      show_root_heading: true

---

## Settlements

Realized settlement values for completed delivery months.

::: py_signals.core.settlements.Settlements
    options:
      members_order: source
      show_root_heading: true

---

## DivergencePanel

Central container for aligned divergence data with filtering and transformation methods.

::: py_signals.core.divergence_panel.DivergencePanel
    options:
      members_order: source
      show_root_heading: true

---

## Cohort

A single settlement month tracked through time, showing how divergence evolved from far-horizon to settlement.

::: py_signals.core.cohort.Cohort
    options:
      members_order: source
      show_root_heading: true

---

## CohortCollection

Aggregate collection of cohorts for cross-cohort analysis.

::: py_signals.core.cohort.CohortCollection
    options:
      members_order: source
      show_root_heading: true

---

## align()

Merge fundamentals and forwards into a DivergencePanel.

::: py_signals.core.alignment.align
    options:
      show_root_heading: true
