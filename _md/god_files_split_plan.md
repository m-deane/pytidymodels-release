# GOD-FILES split plan (Wave 5 deferred)

**Status:** Documented / deferred — not executed in the ultrareview blocker PR.  
**Reason:** `workflow.py`, `workflowset.py`, and `model_spec.py` are large orchestration modules; a mechanical split without a dedicated migration window risks import cycles and silent API breaks.

## Target extractions (keep public re-exports stable)

| Module | Extract candidates | Public surface stays on |
|---|---|---|
| `py_workflows/workflow.py` | conformal helpers, lag-history bake, nested forecast aggregation, residual-stage helpers | `py_workflows` / `WorkflowFit` / `NestedWorkflowFit` |
| `py_workflowsets/workflowset.py` | per-method `tune_*` fan-out, desirability/pareto collectors | `WorkflowSet` / `WorkflowSetResults` |
| `py_parsnip/model_spec.py` | `extract_outputs` metric assembly, conformal wrappers, explain/sensitivity bridges | `ModelSpec` / `ModelFit` |

## Acceptance for a future split PR

1. Public imports (`from py_workflows import workflow, WorkflowFit`, etc.) unchanged.
2. Existing ultrareview blocker suites + fast gate remain green.
3. No new Layer violations (workflows may import parsnip/recipes; never the reverse).
4. Prefer moving pure helpers first; leave dataclass methods as thin delegates.
