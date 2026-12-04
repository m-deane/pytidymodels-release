"""Finding A4: every primary-metric option offered by TuningConfigPanel.tsx
must resolve through the backend metric registry, otherwise
``_resolve_primary_metric`` silently falls back to rmse."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.metric_registry import METRIC_REGISTRY, normalize_metric_name  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

PANEL = (
    Path(__file__).parent.parent
    / "frontend/src/components/workflow/TuningConfigPanel.tsx"
)


def _primary_metric_options():
    src = PANEL.read_text()
    anchor = src.index('aria-label="Primary metric for model selection"')
    start = src.rindex("options={[", 0, anchor)
    block = src[start:anchor]
    return re.findall(r"\{\s*value:\s*'([^']+)'", block)


OPTIONS = _primary_metric_options()


def test_options_were_extracted():
    assert len(OPTIONS) >= 15
    assert "rsq_adj" in OPTIONS and "rmse" in OPTIONS


@pytest.mark.parametrize("value", OPTIONS)
def test_every_panel_metric_resolves_to_registered_name(value):
    canon = normalize_metric_name(value)
    assert canon is not None, f"{value!r} is offered by the UI but unknown to the registry"
    assert canon in METRIC_REGISTRY


def test_rsq_adj_resolves_to_adjusted_r_squared():
    assert normalize_metric_name("rsq_adj") == "adjusted_r_squared"
    got = WorkflowExecutor._resolve_primary_metric(
        {"primary": "rsq_adj", "all": ["rmse", "rsq_adj"]}
    )
    assert got == "adjusted_r_squared"
