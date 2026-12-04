# Assessment Module

Signal recommendation engine that produces actionable trading recommendations with confidence levels.

## assess_signal()

Convenience function for quick signal assessment.

::: py_signals.assessment.signal_assessor.assess_signal
    options:
      show_root_heading: true

---

## assess_signal_evolution()

Track how signal recommendations change over time for a specific target period.

::: py_signals.assessment.signal_assessor.assess_signal_evolution
    options:
      show_root_heading: true

---

## SignalAssessor

::: py_signals.assessment.signal_assessor.SignalAssessor
    options:
      members_order: source
      show_root_heading: true

---

## AssessmentResult

::: py_signals.assessment.signal_assessor.AssessmentResult
    options:
      members_order: source
      show_root_heading: true

---

## HistoricalContext

::: py_signals.assessment.signal_assessor.HistoricalContext
    options:
      show_root_heading: true

---

## Enums

### Recommendation

::: py_signals.assessment.signal_assessor.Recommendation
    options:
      show_root_heading: true
      members: true

### Confidence

::: py_signals.assessment.signal_assessor.Confidence
    options:
      show_root_heading: true
      members: true

### SignalDirection

::: py_signals.assessment.signal_assessor.SignalDirection
    options:
      show_root_heading: true
      members: true

### SignalStrength

::: py_signals.assessment.signal_assessor.SignalStrength
    options:
      show_root_heading: true
      members: true

---

## Reporting

### SignalReport

::: py_signals.assessment.reporting.SignalReport
    options:
      members_order: source
      show_root_heading: true

### create_signal_report()

::: py_signals.assessment.reporting.create_signal_report
    options:
      show_root_heading: true
