# ADR: Unified `as_of` point-in-time semantics

**Status:** Accepted (v0.6.1)  
**Related:** R-B06, R-B08, R-E02

## Context

Containers expose `as_of(date)` for point-in-time filtering. Historically
`ForwardCurve.as_of` used equality on the observation date while
`DivergencePanel.as_of` / `VintagedForecast.as_of` used inclusive `<=`.

## Decision

All public `as_of` filters use **inclusive `observation_date <= as_of`**
(PIT semantics). Timezone-aware timestamps are aligned via shared helpers in
`py_signals.utils.datetime_helpers` before comparison; mixed-tz vintage
compares raise `ConfigurationError`.

`assess_signal(..., as_of=)` and `assess_signal_evolution` apply the same
inclusive filter: the assessor scores on `panel.as_of(as_of)` so future-dated
rows of earlier targets cannot change percentile / z / posterior at a fixed
as-of (v0.6.1 remediations).

## Consequences

- Callers that relied on ForwardCurve equality-only filtering now receive all
  observations on or before the as-of date (the correct PIT view).
- Tests and docs should treat FC / VF / panel `as_of` and `assess_signal(as_of=)`
  as the same policy.
