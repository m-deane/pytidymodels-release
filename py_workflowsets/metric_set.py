"""Named metric-weight bundle used by rank / promote."""

from collections.abc import Mapping
from typing import Dict, Optional, Union


class MetricSet(Mapping):
    """
    Reusable, named bundle of ``{metric_name: weight}`` pairs with one
    flagged "primary" metric.

    A thin, dict-like wrapper and nothing more. It exists so a multi-metric
    weighting scheme can be declared once and reused across several
    :meth:`WorkflowSetResults.rank_results` (and
    :meth:`WorkflowSetResults.promote` /
    :meth:`WorkflowSetResults.pct_improvement_over_baseline`) calls instead
    of re-typing the same ``{"rmse": 0.5, "mae": 0.3, "r_squared": 0.2}``
    dict every time. ``MetricSet`` implements the ``Mapping`` protocol, so
    it IS a ``Dict[str, float]`` for every purpose
    ``rank_results(metrics=...)`` already supports — no other method needed
    changing to accept it.

    Not to be confused with :func:`py_yardstick.metrics.metric_set`, which
    bundles metric *callables* (``rmse``, ``mae``, ...) to compute values
    from ``(truth, estimate)`` pairs during fitting/evaluation. ``MetricSet``
    instead bundles metric *names* with post-hoc ranking weights, applied to
    the already-computed output of
    :meth:`WorkflowSetResults.collect_metrics`. Deliberately a different
    name from that existing helper to keep the two concepts from being
    confused when both are imported into the same file.

    Args:
        metrics: Mapping of metric_name -> weight, e.g.
            ``{"rmse": 0.5, "mae": 0.3, "r_squared": 0.2}``. Weights need
            not sum to 1 — ``rank_results``/``_weighted_rank`` normalize
            them internally.
        primary: Name of the single "headline" metric, used by
            :meth:`WorkflowSetResults.promote` /
            :meth:`WorkflowSetResults.pct_improvement_over_baseline` when a
            ``MetricSet`` is passed where a single metric name is expected.
            Must be one of ``metrics``' keys. Defaults to the first key.

    Examples:
        >>> ms = MetricSet({"rmse": 0.5, "mae": 0.3, "r_squared": 0.2}, primary="rmse")
        >>> results.rank_results(metrics=ms, n=5)
        >>> results.promote(metric=ms, threshold=1.2)
    """

    def __init__(self, metrics: Dict[str, float], primary: Optional[str] = None):
        if not metrics:
            raise ValueError("MetricSet requires at least one {metric: weight} entry.")
        self._metrics: Dict[str, float] = dict(metrics)
        if primary is not None and primary not in self._metrics:
            raise ValueError(
                f"MetricSet: primary={primary!r} must be one of {list(self._metrics)}."
            )
        self.primary = primary if primary is not None else next(iter(self._metrics))

    def __getitem__(self, key: str) -> float:
        return self._metrics[key]

    def __iter__(self):
        return iter(self._metrics)

    def __len__(self) -> int:
        return len(self._metrics)

    def __repr__(self) -> str:
        return f"MetricSet({self._metrics!r}, primary={self.primary!r})"

    def as_dict(self) -> Dict[str, float]:
        """Plain ``{metric_name: weight}`` dict copy."""
        return dict(self._metrics)


def _resolve_primary_metric(metric: Union[str, "MetricSet"]) -> str:
    """Unwrap a MetricSet to its flagged `.primary` metric name; str passes through."""
    if isinstance(metric, MetricSet):
        return metric.primary
    return metric
