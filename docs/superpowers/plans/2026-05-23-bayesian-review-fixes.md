# Bayesian Review Fix Sprint — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all 7 findings from the 2026-05-23 Bayesian ultra-review of py-tidymodels v1.0.2.

**Architecture:** Seven independent fix tasks ordered by effort (quick wins first). Tasks 1–2 are single-file engine fixes. Task 3 creates 6 new test files. Task 4 registers 7 new models in the React dashboard backend + frontend. Task 5 breaks a circular import in py_mcp. Task 6 adds a column guard to py_sensitivity. Task 7 corrects documentation.

**Tech Stack:** Python 3.10, pytest, py_parsnip (sklearn/statsmodels/statsforecast engines), FastAPI (React dashboard backend), TypeScript React (frontend), py_sensitivity, py_mcp.

**Environment:** Always activate `source py-tidymodels2/bin/activate` before any Python or pytest command. After any source file change run `find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; pip install -e . --force-reinstall --no-deps` before re-running tests.

**Baseline:** `pytest tests/ --ignore=tests/test_mlflow --ignore=tests/dashboard_review_regression -q` must not regress. One pre-existing failure in `tests/dashboard_review_regression/` is excluded.

---

## File Map

| File | Action | Task |
|---|---|---|
| `py_parsnip/engines/statsforecast_auto_ces.py` | Modify — change base class | 1 |
| `py_parsnip/engines/statsforecast_auto_theta.py` | Modify — change base class | 1 |
| `py_parsnip/engines/sklearn_bayesian_ridge.py` | Modify — replace inline metrics | 2 |
| `py_parsnip/engines/sklearn_huber_reg.py` | Modify — replace inline metrics | 2 |
| `py_parsnip/engines/sklearn_quantile_reg.py` | Modify — replace inline metrics | 2 |
| `py_parsnip/engines/statsmodels_robust_reg.py` | Modify — replace inline metrics | 2 |
| `py_parsnip/engines/statsmodels_glm.py` | Modify — replace inline metrics | 2 |
| `tests/test_parsnip/test_bayesian_ridge.py` | Create | 3 |
| `tests/test_parsnip/test_huber_reg.py` | Create | 3 |
| `tests/test_parsnip/test_robust_reg.py` | Create | 3 |
| `tests/test_parsnip/test_glm.py` | Create | 3 |
| `tests/test_parsnip/test_auto_ces.py` | Create | 3 |
| `tests/test_parsnip/test_auto_theta.py` | Create | 3 |
| `react-dashboard/backend/services/workflow_executor.py` | Modify — add 7 imports + 7 factory entries | 4 |
| `react-dashboard/backend/api/routes/models.py` | Modify — add 7 ModelDefinition entries | 4 |
| `react-dashboard/frontend/src/data/modelDefinitions.ts` | Modify — add 7 model cards | 4 |
| `py_mcp/tools/_model_constants.py` | Create — extracted constants | 5 |
| `py_mcp/tools/metadata.py` | Modify — import from _model_constants | 5 |
| `py_sensitivity/compare.py` | Modify — add column alignment guard | 6 |
| `CLAUDE.md` | Modify — fix "9 new models" → "7 new models" | 7 |

---

## Task 1: Fix auto_ces / auto_theta Inheritance (2 lines, < 5 min)

**Finding**: These engines inherit `Engine` directly. All other statsforecast engines inherit `TimeSeriesEngine`. Both are functionally valid (model_spec.py uses `hasattr(engine, "fit_raw")`), but inconsistency will confuse future contributors.

**Files:**
- Modify: `py_parsnip/engines/statsforecast_auto_ces.py:11,17`
- Modify: `py_parsnip/engines/statsforecast_auto_theta.py:11,17`

- [ ] **Step 1: Open statsforecast_auto_ces.py and update the import + class line**

In `py_parsnip/engines/statsforecast_auto_ces.py`, change:
```python
# OLD (line 11)
from py_parsnip.engine_registry import Engine, register_engine

# OLD (line 17)
class StatsforecastAutoCESEngine(Engine):
```
To:
```python
# NEW
from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine

# NEW
class StatsforecastAutoCESEngine(TimeSeriesEngine):
```

- [ ] **Step 2: Same change in statsforecast_auto_theta.py**

In `py_parsnip/engines/statsforecast_auto_theta.py`, change:
```python
# OLD (line 11)
from py_parsnip.engine_registry import Engine, register_engine

# OLD (line 17)
class StatsforecastAutoThetaEngine(Engine):
```
To:
```python
# NEW
from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine

# NEW
class StatsforecastAutoThetaEngine(TimeSeriesEngine):
```

- [ ] **Step 3: Reinstall and verify no regression**

```bash
source py-tidymodels2/bin/activate
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
pip install -e . --force-reinstall --no-deps -q
python -c "
from py_parsnip.engines.statsforecast_auto_ces import StatsforecastAutoCESEngine
from py_parsnip.engines.statsforecast_auto_theta import StatsforecastAutoThetaEngine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
assert issubclass(StatsforecastAutoCESEngine, TimeSeriesEngine), 'auto_ces not TimeSeriesEngine'
assert issubclass(StatsforecastAutoThetaEngine, TimeSeriesEngine), 'auto_theta not TimeSeriesEngine'
assert hasattr(StatsforecastAutoCESEngine, 'fit_raw'), 'fit_raw missing'
print('PASS: both engines now inherit TimeSeriesEngine')
"
```
Expected: `PASS: both engines now inherit TimeSeriesEngine`

- [ ] **Step 4: Commit**

```bash
git add py_parsnip/engines/statsforecast_auto_ces.py py_parsnip/engines/statsforecast_auto_theta.py
git commit -m "fix(engines): auto_ces and auto_theta inherit TimeSeriesEngine for consistency

Both engines implement fit_raw/predict_raw (dual-path TS pattern).
Was: Engine (still functional via hasattr detection).
Now: TimeSeriesEngine (consistent with tbats_reg, theta_reg, croston_reg).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 2: Centralize Metrics in 5 New Engines (15 min)

**Finding**: bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm each compute RMSE and MAE inline. 26+ other engines use `calculate_engine_metrics()` from `py_parsnip/utils/metrics_utils.py`.

The fix is identical for all 5 files:
1. Add import of `calculate_engine_metrics`
2. Replace the 2 inline `stats_rows.append` calls with a loop over `calculate_engine_metrics()`

**Files:**
- Modify: `py_parsnip/engines/sklearn_bayesian_ridge.py`
- Modify: `py_parsnip/engines/sklearn_huber_reg.py`
- Modify: `py_parsnip/engines/sklearn_quantile_reg.py`
- Modify: `py_parsnip/engines/statsmodels_robust_reg.py`
- Modify: `py_parsnip/engines/statsmodels_glm.py`

- [ ] **Step 1: Add import to all 5 engines**

At the top of each file (after the existing imports), add:
```python
from py_parsnip.utils.metrics_utils import calculate_engine_metrics
```

Do this in all 5 files:
- `py_parsnip/engines/sklearn_bayesian_ridge.py`
- `py_parsnip/engines/sklearn_huber_reg.py`
- `py_parsnip/engines/sklearn_quantile_reg.py`
- `py_parsnip/engines/statsmodels_robust_reg.py`
- `py_parsnip/engines/statsmodels_glm.py`

- [ ] **Step 2: Replace inline metrics in sklearn_bayesian_ridge.py**

Find and replace the two inline append lines (currently around line 166-167):
```python
# REMOVE these two lines:
            stats_rows.append({"metric": "rmse", "value": np.sqrt(np.mean(residuals**2)), "split": "train"})
            stats_rows.append({"metric": "mae", "value": np.mean(np.abs(residuals)), "split": "train"})
```
Replace with:
```python
# ADD this block:
            actuals_arr = outputs_df["actuals"].values
            fitted_arr = outputs_df["fitted"].values
            metrics = calculate_engine_metrics(actuals_arr, fitted_arr)
            for metric_name, metric_val in metrics.items():
                stats_rows.append({"metric": metric_name, "value": metric_val, "split": "train"})
```

- [ ] **Step 3: Apply the same replacement to the other 4 engines**

Each of the 4 remaining engines has the same pattern. Find the two inline `stats_rows.append` lines for `rmse` and `mae` in each file and replace with the block from Step 2 above. The outputs_df column names are consistent across all 5 engines (`actuals`, `fitted`).

Files: `sklearn_huber_reg.py`, `sklearn_quantile_reg.py`, `statsmodels_robust_reg.py`, `statsmodels_glm.py`

- [ ] **Step 4: Verify no inline metrics remain**

```bash
grep -n "np.sqrt(np.mean\|np.mean(np.abs" \
  py_parsnip/engines/sklearn_bayesian_ridge.py \
  py_parsnip/engines/sklearn_huber_reg.py \
  py_parsnip/engines/sklearn_quantile_reg.py \
  py_parsnip/engines/statsmodels_robust_reg.py \
  py_parsnip/engines/statsmodels_glm.py
```
Expected: no output (0 matches).

- [ ] **Step 5: Reinstall and smoke-test**

```bash
source py-tidymodels2/bin/activate
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
pip install -e . --force-reinstall --no-deps -q
python -c "
import pandas as pd, numpy as np
from py_parsnip import bayesian_ridge, huber_reg, quantile_reg
data = pd.DataFrame({'y': [1.0,2,3,4,5], 'x': [1.0,2,3,4,5]})
for spec in [bayesian_ridge(), huber_reg(), quantile_reg()]:
    fit = spec.fit(data, 'y ~ x')
    _, _, stats = fit.extract_outputs()
    assert 'rmse' in stats['metric'].values, f'rmse missing in {spec.model_type}'
    assert 'mae' in stats['metric'].values, f'mae missing in {spec.model_type}'
    print(f'PASS: {spec.model_type}')
"
```
Expected: 3 PASS lines.

- [ ] **Step 6: Commit**

```bash
git add \
  py_parsnip/engines/sklearn_bayesian_ridge.py \
  py_parsnip/engines/sklearn_huber_reg.py \
  py_parsnip/engines/sklearn_quantile_reg.py \
  py_parsnip/engines/statsmodels_robust_reg.py \
  py_parsnip/engines/statsmodels_glm.py
git commit -m "refactor(engines): centralize metrics in 5 new v1.0.2 engines

Replace inline rmse/mae with calculate_engine_metrics() from metrics_utils.
Affected: bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm.
Consistent with 26+ other engines.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 3: Create Test Files for 6 New Models (1 hour)

**Finding**: bayesian_ridge, huber_reg, robust_reg, glm, auto_ces, auto_theta have no dedicated test files.

Each test file follows the same 3-class structure as `tests/test_parsnip/test_linear_reg.py`:
- `TestXxxSpec` — model spec creation, set_engine, set_args, immutability
- `TestXxxFit` — fit with formula, extract_outputs three-DataFrame contract
- `TestXxxPredict` — predict returns DataFrame with `.pred` column

Cross-section models (bayesian_ridge, huber_reg, robust_reg, glm) use standard `fit(data, formula)`.
Time series models (auto_ces, auto_theta) use `fit_raw` path — test via `workflow.fit()` with a date column.

**Files:**
- Create: `tests/test_parsnip/test_bayesian_ridge.py`
- Create: `tests/test_parsnip/test_huber_reg.py`
- Create: `tests/test_parsnip/test_robust_reg.py`
- Create: `tests/test_parsnip/test_glm.py`
- Create: `tests/test_parsnip/test_auto_ces.py`
- Create: `tests/test_parsnip/test_auto_theta.py`

### 3a — test_bayesian_ridge.py

- [ ] **Step 1: Create tests/test_parsnip/test_bayesian_ridge.py**

```python
"""Tests for bayesian_ridge model specification and sklearn engine."""
import pytest
import pandas as pd
import numpy as np
from py_parsnip import bayesian_ridge, ModelSpec, ModelFit


@pytest.fixture
def reg_data():
    np.random.seed(0)
    x = np.arange(1, 11, dtype=float)
    return pd.DataFrame({"y": x * 2 + np.random.randn(10) * 0.1, "x": x})


class TestBayesianRidgeSpec:
    def test_default_spec(self):
        spec = bayesian_ridge()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "bayesian_ridge"
        assert spec.engine == "sklearn"
        assert spec.mode == "regression"

    def test_custom_priors(self):
        spec = bayesian_ridge(alpha_1=1e-4, lambda_1=1e-4)
        assert spec.args["alpha_1"] == 1e-4
        assert spec.args["lambda_1"] == 1e-4

    def test_immutability(self):
        spec1 = bayesian_ridge(alpha_1=1e-6)
        spec2 = spec1.set_args(alpha_1=1e-4)
        assert spec1.args["alpha_1"] == 1e-6
        assert spec2.args["alpha_1"] == 1e-4


class TestBayesianRidgeFit:
    def test_fit_returns_modelfit(self, reg_data):
        fit = bayesian_ridge().fit(reg_data, "y ~ x")
        assert isinstance(fit, ModelFit)

    def test_extract_outputs_three_dataframes(self, reg_data):
        outputs, coefs, stats = bayesian_ridge().fit(reg_data, "y ~ x").extract_outputs()
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefs, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_columns(self, reg_data):
        outputs, _, _ = bayesian_ridge().fit(reg_data, "y ~ x").extract_outputs()
        for col in ("actuals", "fitted", "residuals", "split"):
            assert col in outputs.columns, f"missing column: {col}"
        assert all(outputs["split"] == "train")
        assert len(outputs) == len(reg_data)

    def test_coefs_columns(self, reg_data):
        _, coefs, _ = bayesian_ridge().fit(reg_data, "y ~ x").extract_outputs()
        assert "term" in coefs.columns
        assert "estimate" in coefs.columns

    def test_stats_has_rmse_and_mae(self, reg_data):
        _, _, stats = bayesian_ridge().fit(reg_data, "y ~ x").extract_outputs()
        metrics = stats["metric"].tolist()
        assert "rmse" in metrics
        assert "mae" in metrics

    def test_stats_has_bayesian_params(self, reg_data):
        _, _, stats = bayesian_ridge().fit(reg_data, "y ~ x").extract_outputs()
        metrics = stats["metric"].tolist()
        assert "alpha_" in metrics
        assert "lambda_" in metrics


class TestBayesianRidgePredict:
    def test_predict_returns_pred_column(self, reg_data):
        fit = bayesian_ridge().fit(reg_data, "y ~ x")
        preds = fit.predict(reg_data[["x"]])
        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert len(preds) == len(reg_data)

    def test_predictions_reasonable(self, reg_data):
        fit = bayesian_ridge().fit(reg_data, "y ~ x")
        preds = fit.predict(pd.DataFrame({"x": [5.0]}))
        assert 5.0 < preds[".pred"].iloc[0] < 15.0
```

- [ ] **Step 2: Run and verify it passes**

```bash
source py-tidymodels2/bin/activate
pytest tests/test_parsnip/test_bayesian_ridge.py -v 2>&1 | tail -20
```
Expected: all tests PASS (9 tests).

### 3b — test_huber_reg.py

- [ ] **Step 3: Create tests/test_parsnip/test_huber_reg.py**

```python
"""Tests for huber_reg model specification and sklearn engine."""
import pytest
import pandas as pd
import numpy as np
from py_parsnip import huber_reg, ModelSpec, ModelFit


@pytest.fixture
def reg_data():
    np.random.seed(1)
    x = np.arange(1, 11, dtype=float)
    # Add an outlier
    y = x * 3.0 + np.random.randn(10) * 0.1
    y[0] = 100.0  # outlier
    return pd.DataFrame({"y": y, "x": x})


class TestHuberRegSpec:
    def test_default_spec(self):
        spec = huber_reg()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "huber_reg"
        assert spec.engine == "sklearn"

    def test_custom_epsilon(self):
        spec = huber_reg(epsilon=1.0)
        assert spec.args["epsilon"] == 1.0

    def test_immutability(self):
        spec1 = huber_reg(epsilon=1.35)
        spec2 = spec1.set_args(epsilon=2.0)
        assert spec1.args["epsilon"] == 1.35
        assert spec2.args["epsilon"] == 2.0


class TestHuberRegFit:
    def test_fit_returns_modelfit(self, reg_data):
        fit = huber_reg().fit(reg_data, "y ~ x")
        assert isinstance(fit, ModelFit)

    def test_extract_outputs_three_dataframes(self, reg_data):
        outputs, coefs, stats = huber_reg().fit(reg_data, "y ~ x").extract_outputs()
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefs, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_columns(self, reg_data):
        outputs, _, _ = huber_reg().fit(reg_data, "y ~ x").extract_outputs()
        for col in ("actuals", "fitted", "residuals", "split"):
            assert col in outputs.columns
        assert len(outputs) == len(reg_data)

    def test_stats_has_rmse_and_mae(self, reg_data):
        _, _, stats = huber_reg().fit(reg_data, "y ~ x").extract_outputs()
        assert "rmse" in stats["metric"].tolist()
        assert "mae" in stats["metric"].tolist()


class TestHuberRegPredict:
    def test_predict_returns_pred_column(self, reg_data):
        fit = huber_reg().fit(reg_data, "y ~ x")
        preds = fit.predict(reg_data[["x"]])
        assert ".pred" in preds.columns
        assert len(preds) == len(reg_data)
```

- [ ] **Step 4: Run**

```bash
pytest tests/test_parsnip/test_huber_reg.py -v 2>&1 | tail -15
```
Expected: all PASS.

### 3c — test_robust_reg.py

- [ ] **Step 5: Create tests/test_parsnip/test_robust_reg.py**

```python
"""Tests for robust_reg model specification and statsmodels engine."""
import pytest
import pandas as pd
import numpy as np
from py_parsnip import robust_reg, ModelSpec, ModelFit


@pytest.fixture
def reg_data():
    np.random.seed(2)
    x = np.arange(1, 11, dtype=float)
    y = x * 2.5 + np.random.randn(10) * 0.2
    return pd.DataFrame({"y": y, "x": x})


class TestRobustRegSpec:
    def test_default_spec(self):
        spec = robust_reg()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "robust_reg"
        assert spec.engine == "statsmodels"

    def test_custom_m_estimator(self):
        spec = robust_reg(m_estimator="bisquare")
        assert spec.args["m_estimator"] == "bisquare"

    def test_immutability(self):
        spec1 = robust_reg(m_estimator="huber")
        spec2 = spec1.set_args(m_estimator="bisquare")
        assert spec1.args["m_estimator"] == "huber"
        assert spec2.args["m_estimator"] == "bisquare"


class TestRobustRegFit:
    def test_fit_returns_modelfit(self, reg_data):
        fit = robust_reg().fit(reg_data, "y ~ x")
        assert isinstance(fit, ModelFit)

    def test_extract_outputs_three_dataframes(self, reg_data):
        outputs, coefs, stats = robust_reg().fit(reg_data, "y ~ x").extract_outputs()
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefs, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_length(self, reg_data):
        outputs, _, _ = robust_reg().fit(reg_data, "y ~ x").extract_outputs()
        assert len(outputs) == len(reg_data)
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns

    def test_stats_has_metrics(self, reg_data):
        _, _, stats = robust_reg().fit(reg_data, "y ~ x").extract_outputs()
        assert "rmse" in stats["metric"].tolist()


class TestRobustRegPredict:
    def test_predict_pred_column(self, reg_data):
        fit = robust_reg().fit(reg_data, "y ~ x")
        preds = fit.predict(reg_data[["x"]])
        assert ".pred" in preds.columns
        assert len(preds) == len(reg_data)
```

- [ ] **Step 6: Run**

```bash
pytest tests/test_parsnip/test_robust_reg.py -v 2>&1 | tail -12
```

### 3d — test_glm.py

- [ ] **Step 7: Create tests/test_parsnip/test_glm.py**

```python
"""Tests for glm model specification and statsmodels engine."""
import pytest
import pandas as pd
import numpy as np
from py_parsnip import glm, ModelSpec, ModelFit


@pytest.fixture
def reg_data():
    np.random.seed(3)
    x = np.arange(1, 11, dtype=float)
    y = x * 1.5 + np.random.randn(10) * 0.3
    return pd.DataFrame({"y": y, "x": x})


class TestGlmSpec:
    def test_default_spec(self):
        spec = glm()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "glm"
        assert spec.engine == "statsmodels"
        assert spec.args["family"] == "gaussian"

    def test_poisson_family(self):
        spec = glm(family="poisson")
        assert spec.args["family"] == "poisson"

    def test_with_link(self):
        spec = glm(family="gaussian", link="identity")
        assert spec.args["link"] == "identity"

    def test_immutability(self):
        spec1 = glm(family="gaussian")
        spec2 = spec1.set_args(family="poisson")
        assert spec1.args["family"] == "gaussian"
        assert spec2.args["family"] == "poisson"


class TestGlmFit:
    def test_fit_gaussian(self, reg_data):
        fit = glm(family="gaussian").fit(reg_data, "y ~ x")
        assert isinstance(fit, ModelFit)

    def test_extract_outputs_three_dataframes(self, reg_data):
        outputs, coefs, stats = glm().fit(reg_data, "y ~ x").extract_outputs()
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefs, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_columns(self, reg_data):
        outputs, _, _ = glm().fit(reg_data, "y ~ x").extract_outputs()
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert len(outputs) == len(reg_data)

    def test_coefs_has_variables(self, reg_data):
        _, coefs, _ = glm().fit(reg_data, "y ~ x").extract_outputs()
        assert len(coefs) >= 1  # at least intercept

    def test_stats_has_rmse(self, reg_data):
        _, _, stats = glm().fit(reg_data, "y ~ x").extract_outputs()
        assert "rmse" in stats["metric"].tolist()


class TestGlmPredict:
    def test_predict_pred_column(self, reg_data):
        fit = glm().fit(reg_data, "y ~ x")
        preds = fit.predict(reg_data[["x"]])
        assert ".pred" in preds.columns
        assert len(preds) == len(reg_data)

    def test_poisson_positive_predictions(self):
        """Poisson predictions should be non-negative."""
        data = pd.DataFrame({
            "y": [1, 3, 2, 5, 4, 6, 3, 7, 5, 8],
            "x": list(range(1, 11)),
        })
        fit = glm(family="poisson").fit(data, "y ~ x")
        preds = fit.predict(data[["x"]])
        assert (preds[".pred"] >= 0).all()
```

- [ ] **Step 8: Run**

```bash
pytest tests/test_parsnip/test_glm.py -v 2>&1 | tail -15
```

### 3e — test_auto_ces.py and test_auto_theta.py

Time series engines use the raw-path via Workflow (no mold/forge). Test via `workflow.fit()` with a date column, same pattern as `tests/test_parsnip/test_tbats_reg.py` or `tests/test_parsnip/test_theta_reg.py`.

- [ ] **Step 9: Create tests/test_parsnip/test_auto_ces.py**

```python
"""Tests for auto_ces model specification and statsforecast engine."""
import pytest
import pandas as pd
import numpy as np
from py_parsnip import auto_ces, ModelSpec
from py_workflows import Workflow


@pytest.fixture
def ts_data():
    dates = pd.date_range("2022-01-01", periods=24, freq="MS")
    np.random.seed(42)
    vals = 100 + np.arange(24) * 2 + np.random.randn(24) * 3
    return pd.DataFrame({"date": dates, "y": vals})


class TestAutoCesSpec:
    def test_default_spec(self):
        spec = auto_ces()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "auto_ces"
        assert spec.engine == "statsforecast"

    def test_custom_season_length(self):
        spec = auto_ces(season_length=12)
        assert spec.args["season_length"] == 12

    def test_immutability(self):
        spec1 = auto_ces(season_length=12)
        spec2 = spec1.set_args(season_length=4)
        assert spec1.args["season_length"] == 12
        assert spec2.args["season_length"] == 4


class TestAutoCesFit:
    def test_fit_via_workflow(self, ts_data):
        wf = Workflow()
        wf = wf.add_formula("y ~ .").add_model(auto_ces(season_length=12))
        fit = wf.fit(ts_data, date_col="date")
        assert fit is not None

    def test_predict_returns_pred_column(self, ts_data):
        wf = Workflow()
        wf = wf.add_formula("y ~ .").add_model(auto_ces(season_length=12))
        fit = wf.fit(ts_data, date_col="date")
        preds = fit.predict(ts_data)
        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert len(preds) == len(ts_data)

    def test_engine_is_registered(self):
        from py_parsnip.engine_registry import ENGINE_REGISTRY
        assert "auto_ces" in ENGINE_REGISTRY
        assert "statsforecast" in ENGINE_REGISTRY["auto_ces"]
```

- [ ] **Step 10: Create tests/test_parsnip/test_auto_theta.py**

```python
"""Tests for auto_theta model specification and statsforecast engine."""
import pytest
import pandas as pd
import numpy as np
from py_parsnip import auto_theta, ModelSpec
from py_workflows import Workflow


@pytest.fixture
def ts_data():
    dates = pd.date_range("2022-01-01", periods=24, freq="MS")
    np.random.seed(7)
    vals = 200 + np.arange(24) * 1.5 + np.random.randn(24) * 4
    return pd.DataFrame({"date": dates, "y": vals})


class TestAutoThetaSpec:
    def test_default_spec(self):
        spec = auto_theta()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "auto_theta"
        assert spec.engine == "statsforecast"

    def test_decomposition_type(self):
        spec = auto_theta(decomposition_type="additive")
        assert spec.args["decomposition_type"] == "additive"

    def test_immutability(self):
        spec1 = auto_theta(decomposition_type="multiplicative")
        spec2 = spec1.set_args(decomposition_type="additive")
        assert spec1.args["decomposition_type"] == "multiplicative"
        assert spec2.args["decomposition_type"] == "additive"


class TestAutoThetaFit:
    def test_fit_via_workflow(self, ts_data):
        wf = Workflow()
        wf = wf.add_formula("y ~ .").add_model(auto_theta(season_length=12))
        fit = wf.fit(ts_data, date_col="date")
        assert fit is not None

    def test_predict_returns_pred_column(self, ts_data):
        wf = Workflow()
        wf = wf.add_formula("y ~ .").add_model(auto_theta(season_length=12))
        fit = wf.fit(ts_data, date_col="date")
        preds = fit.predict(ts_data)
        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert len(preds) == len(ts_data)

    def test_engine_is_registered(self):
        from py_parsnip.engine_registry import ENGINE_REGISTRY
        assert "auto_theta" in ENGINE_REGISTRY
        assert "statsforecast" in ENGINE_REGISTRY["auto_theta"]
```

- [ ] **Step 11: Run all 6 new test files**

```bash
source py-tidymodels2/bin/activate
pytest tests/test_parsnip/test_bayesian_ridge.py \
       tests/test_parsnip/test_huber_reg.py \
       tests/test_parsnip/test_robust_reg.py \
       tests/test_parsnip/test_glm.py \
       tests/test_parsnip/test_auto_ces.py \
       tests/test_parsnip/test_auto_theta.py \
       -v 2>&1 | tail -30
```
Expected: all tests PASS. If any fail, diagnose and fix before proceeding.

- [ ] **Step 12: Commit**

```bash
git add tests/test_parsnip/test_bayesian_ridge.py \
        tests/test_parsnip/test_huber_reg.py \
        tests/test_parsnip/test_robust_reg.py \
        tests/test_parsnip/test_glm.py \
        tests/test_parsnip/test_auto_ces.py \
        tests/test_parsnip/test_auto_theta.py
git commit -m "test(parsnip): add dedicated test files for 6 new v1.0.2 models

Covers: bayesian_ridge, huber_reg, robust_reg, glm, auto_ces, auto_theta.
Each file tests: spec creation, immutability, fit, extract_outputs
three-DataFrame contract, and predict .pred column.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 4: Register 7 New Models in React Dashboard (1 hour)

**Finding**: bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm, auto_ces, auto_theta are absent from all 3 dashboard registration points. Per CLAUDE.md checklist step 6, new models require updates to: `workflow_executor.py` (imports + MODEL_FACTORIES), `api/routes/models.py` (MODEL_DEFINITIONS), and `frontend/src/data/modelDefinitions.ts`.

**Files:**
- Modify: `react-dashboard/backend/services/workflow_executor.py`
- Modify: `react-dashboard/backend/api/routes/models.py`
- Modify: `react-dashboard/frontend/src/data/modelDefinitions.ts`

### 4a — workflow_executor.py

- [ ] **Step 1: Add 7 imports to workflow_executor.py**

Find the `# Sklearn extended models` comment block (around line 61-63) and add after it:
```python
# v1.0.2 new models
from py_parsnip.models.bayesian_ridge import bayesian_ridge
from py_parsnip.models.huber_reg import huber_reg
from py_parsnip.models.quantile_reg import quantile_reg
from py_parsnip.models.robust_reg import robust_reg
from py_parsnip.models.glm import glm
from py_parsnip.models.auto_ces import auto_ces
from py_parsnip.models.auto_theta import auto_theta
```

- [ ] **Step 2: Add 7 entries to MODEL_FACTORIES in workflow_executor.py**

Find the `# Sklearn extended models` section in MODEL_FACTORIES (around line 375) and add:
```python
    # v1.0.2 new models
    "bayesian_ridge": bayesian_ridge,
    "huber_reg": huber_reg,
    "quantile_reg": quantile_reg,
    "robust_reg": robust_reg,
    "glm": glm,
    "auto_ces": auto_ces,
    "auto_theta": auto_theta,
```

- [ ] **Step 3: Verify workflow_executor imports cleanly**

```bash
cd react-dashboard/backend
source ../../py-tidymodels2/bin/activate
python -c "from services.workflow_executor import MODEL_FACTORIES; \
  for m in ['bayesian_ridge','huber_reg','quantile_reg','robust_reg','glm','auto_ces','auto_theta']: \
    assert m in MODEL_FACTORIES, f'MISSING: {m}'; \
    print(f'OK: {m}')"
```
Expected: 7 OK lines.

### 4b — api/routes/models.py

- [ ] **Step 4: Add 7 ModelDefinition entries to MODEL_DEFINITIONS in models.py**

Find the `"stl_reg"` entry (end of Time Series section) and add after the closing `,` of the last TS model:

```python
    # v1.0.2 new models — Linear & GLM
    "bayesian_ridge": ModelDefinition(
        type="bayesian_ridge",
        category="Linear & GLM",
        description="Bayesian Ridge regression with automatic regularization via evidence maximization",
        icon="🎲",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(name="alpha_1", type="float", default=1e-6, min=1e-10, max=1.0, tunable=True, scale="log", description="Shape param for Gamma prior on noise precision"),
            ParamDefinition(name="alpha_2", type="float", default=1e-6, min=1e-10, max=1.0, tunable=True, scale="log", description="Rate param for Gamma prior on noise precision"),
            ParamDefinition(name="lambda_1", type="float", default=1e-6, min=1e-10, max=1.0, tunable=True, scale="log", description="Shape param for Gamma prior on coef precision"),
            ParamDefinition(name="lambda_2", type="float", default=1e-6, min=1e-10, max=1.0, tunable=True, scale="log", description="Rate param for Gamma prior on coef precision"),
        ],
    ),
    "huber_reg": ModelDefinition(
        type="huber_reg",
        category="Linear & GLM",
        description="Huber regression — robust to outliers via Huber loss (squared for small residuals, linear for large)",
        icon="🛡️",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(name="epsilon", type="float", default=1.35, min=1.0, max=5.0, tunable=True, description="Threshold separating squared from linear loss"),
            ParamDefinition(name="penalty", type="float", default=0.0001, min=0.0, max=10.0, tunable=True, scale="log", description="L2 regularization strength"),
        ],
    ),
    "quantile_reg": ModelDefinition(
        type="quantile_reg",
        category="Linear & GLM",
        description="Quantile regression — estimates conditional quantiles rather than mean (e.g. median, P10, P90)",
        icon="📊",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(name="quantile", type="float", default=0.5, min=0.01, max=0.99, tunable=True, description="Quantile to estimate (0.5 = median)"),
            ParamDefinition(name="penalty", type="float", default=0.0001, min=0.0, max=10.0, tunable=True, scale="log"),
        ],
    ),
    "robust_reg": ModelDefinition(
        type="robust_reg",
        category="Linear & GLM",
        description="Robust regression with M-estimators (statsmodels RLM) — down-weights outlier influence",
        icon="💪",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(name="m_estimator", type="select", default="huber", options=["huber", "bisquare", "hampel", "andrewswave", "leastsquares"], description="M-estimator weighting function"),
        ],
    ),
    "glm": ModelDefinition(
        type="glm",
        category="Linear & GLM",
        description="Generalized Linear Model — extends linear regression to non-normal response distributions",
        icon="📐",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(name="family", type="select", default="gaussian", options=["gaussian", "poisson", "gamma", "binomial", "inverse_gaussian", "negative_binomial", "tweedie"], description="Response distribution family"),
            ParamDefinition(name="link", type="string", default=None, description="Link function (None = canonical link for family)"),
        ],
    ),
    # v1.0.2 new models — Time Series
    "auto_ces": ModelDefinition(
        type="auto_ces",
        category="Time Series",
        description="Auto CES — Complex Exponential Smoothing with automatic model selection (statsforecast)",
        icon="🌀",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            ParamDefinition(name="season_length", type="integer", default=12, min=1, max=365, tunable=False, description="Length of seasonal period"),
            ParamDefinition(name="model", type="select", default="Z", options=["N", "S", "P", "F", "Z"], description="CES model type (Z = auto)"),
        ],
    ),
    "auto_theta": ModelDefinition(
        type="auto_theta",
        category="Time Series",
        description="Auto Theta — Theta method with automatic decomposition selection (statsforecast)",
        icon="📐",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            ParamDefinition(name="season_length", type="integer", default=12, min=1, max=365, tunable=False),
            ParamDefinition(name="decomposition_type", type="select", default="multiplicative", options=["multiplicative", "additive"]),
        ],
    ),
```

- [ ] **Step 5: Verify routes/models.py loads cleanly**

```bash
cd react-dashboard/backend
python -c "
from api.routes.models import MODEL_DEFINITIONS
for m in ['bayesian_ridge','huber_reg','quantile_reg','robust_reg','glm','auto_ces','auto_theta']:
    assert m in MODEL_DEFINITIONS, f'MISSING: {m}'
    print(f'OK: {m}')
print('Total models:', len(MODEL_DEFINITIONS))
"
```
Expected: 7 OK lines, total count increased by 7.

### 4c — frontend/src/data/modelDefinitions.ts

- [ ] **Step 6: Read the existing TypeScript model definition structure**

```bash
grep -n "extra_trees\|tbats_reg\|ModelDef" react-dashboard/frontend/src/data/modelDefinitions.ts | head -20
```
This shows you the TypeScript interface. Add entries matching the same shape.

- [ ] **Step 7: Add 7 model entries to modelDefinitions.ts**

Find the `extra_trees` entry (or last entry in the file before the closing `}` or array bracket) and append:

```typescript
  bayesian_ridge: {
    type: 'bayesian_ridge',
    label: 'Bayesian Ridge',
    category: 'Linear & GLM',
    description: 'Bayesian Ridge regression with automatic regularization via evidence maximization',
    engines: ['sklearn'],
    defaultEngine: 'sklearn',
    params: [
      { name: 'alpha_1', type: 'float', default: 1e-6, min: 1e-10, max: 1.0, tunable: true, scale: 'log', description: 'Gamma prior shape on noise precision' },
      { name: 'lambda_1', type: 'float', default: 1e-6, min: 1e-10, max: 1.0, tunable: true, scale: 'log', description: 'Gamma prior shape on coef precision' },
    ],
  },
  huber_reg: {
    type: 'huber_reg',
    label: 'Huber Regression',
    category: 'Linear & GLM',
    description: 'Robust regression with Huber loss — insensitive to outliers',
    engines: ['sklearn'],
    defaultEngine: 'sklearn',
    params: [
      { name: 'epsilon', type: 'float', default: 1.35, min: 1.0, max: 5.0, tunable: true, description: 'Outlier threshold' },
      { name: 'penalty', type: 'float', default: 0.0001, min: 0, max: 10.0, tunable: true, scale: 'log' },
    ],
  },
  quantile_reg: {
    type: 'quantile_reg',
    label: 'Quantile Regression',
    category: 'Linear & GLM',
    description: 'Estimates conditional quantiles (median, P10, P90, etc.)',
    engines: ['sklearn'],
    defaultEngine: 'sklearn',
    params: [
      { name: 'quantile', type: 'float', default: 0.5, min: 0.01, max: 0.99, tunable: true, description: 'Target quantile (0.5 = median)' },
      { name: 'penalty', type: 'float', default: 0.0001, min: 0, max: 10.0, tunable: true, scale: 'log' },
    ],
  },
  robust_reg: {
    type: 'robust_reg',
    label: 'Robust Regression',
    category: 'Linear & GLM',
    description: 'M-estimator robust regression (statsmodels RLM)',
    engines: ['statsmodels'],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'm_estimator', type: 'select', default: 'huber', options: ['huber', 'bisquare', 'hampel', 'andrewswave', 'leastsquares'] },
    ],
  },
  glm: {
    type: 'glm',
    label: 'GLM',
    category: 'Linear & GLM',
    description: 'Generalized Linear Model — Gaussian, Poisson, Gamma, Binomial, etc.',
    engines: ['statsmodels'],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'family', type: 'select', default: 'gaussian', options: ['gaussian', 'poisson', 'gamma', 'binomial', 'inverse_gaussian', 'negative_binomial', 'tweedie'] },
      { name: 'link', type: 'string', default: null, description: 'Link function (null = canonical)' },
    ],
  },
  auto_ces: {
    type: 'auto_ces',
    label: 'Auto CES',
    category: 'Time Series',
    description: 'Auto Complex Exponential Smoothing (statsforecast)',
    engines: ['statsforecast'],
    defaultEngine: 'statsforecast',
    params: [
      { name: 'season_length', type: 'integer', default: 12, min: 1, max: 365 },
      { name: 'model', type: 'select', default: 'Z', options: ['N', 'S', 'P', 'F', 'Z'], description: 'CES model type (Z = auto)' },
    ],
  },
  auto_theta: {
    type: 'auto_theta',
    label: 'Auto Theta',
    category: 'Time Series',
    description: 'Theta method with automatic decomposition (statsforecast)',
    engines: ['statsforecast'],
    defaultEngine: 'statsforecast',
    params: [
      { name: 'season_length', type: 'integer', default: 12, min: 1, max: 365 },
      { name: 'decomposition_type', type: 'select', default: 'multiplicative', options: ['multiplicative', 'additive'] },
    ],
  },
```

- [ ] **Step 8: TypeScript compile check**

```bash
cd react-dashboard/frontend
npm run build 2>&1 | tail -10
```
Expected: Build succeeded. If TypeScript errors appear, match the exact shape of an existing entry and fix the field names.

- [ ] **Step 9: Commit**

```bash
cd /Users/matthewdeane/Documents/Data\ Science/python/_projects/py-tidymodels
git add react-dashboard/backend/services/workflow_executor.py \
        react-dashboard/backend/api/routes/models.py \
        react-dashboard/frontend/src/data/modelDefinitions.ts
git commit -m "feat(dashboard): register 7 new v1.0.2 models in React dashboard

Add bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm,
auto_ces, auto_theta to all 3 required registration points:
- workflow_executor.py MODEL_FACTORIES (imports + entries)
- api/routes/models.py MODEL_DEFINITIONS
- frontend/src/data/modelDefinitions.ts

Completes CLAUDE.md checklist step 6 for all 7 new models.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 5: Fix MCP Circular Import (30 min)

**Finding**: `from py_mcp.tools.metadata import MODEL_CATEGORIES` raises a circular ImportError. Chain: `metadata.py → py_mcp.server → (tools registration) → metadata.py`. Breaks automated verification of the model registry.

**Fix**: Extract the data constants (MODEL_CATEGORIES, MODEL_DESCRIPTIONS, STEP_CATEGORIES, FEATURE_SELECTION_STEPS) into a new standalone module `py_mcp/tools/_model_constants.py` that imports nothing from py_mcp. Then have `metadata.py` import from there.

**Files:**
- Create: `py_mcp/tools/_model_constants.py`
- Modify: `py_mcp/tools/metadata.py`

- [ ] **Step 1: Create py_mcp/tools/_model_constants.py**

Read `py_mcp/tools/metadata.py` lines 21–672 (the four big dicts). Extract them verbatim into a new file:

```python
# py_mcp/tools/_model_constants.py
"""
Static data constants for py_mcp metadata tools.

Extracted to a standalone module to break the circular import:
  metadata.py → py_mcp.server → metadata.py

Nothing in this file imports from py_mcp.
"""

MODEL_CATEGORIES = {
    # ... paste exact content of MODEL_CATEGORIES dict from metadata.py lines 21-42 ...
}

MODEL_DESCRIPTIONS = {
    # ... paste exact content of MODEL_DESCRIPTIONS dict from metadata.py lines 43-140 ...
}

STEP_CATEGORIES = {
    # ... paste exact content of STEP_CATEGORIES dict from metadata.py lines 141-338 ...
}

FEATURE_SELECTION_STEPS = {
    # ... paste exact content of FEATURE_SELECTION_STEPS dict from metadata.py lines 339-673 ...
}
```

**Important**: Copy the dict content exactly. Do not paraphrase. Read the file first.

- [ ] **Step 2: Update metadata.py to import from _model_constants**

At the top of `py_mcp/tools/metadata.py`, replace the inline dict definitions with imports:

```python
# At the top of metadata.py, replace the four big dicts with:
from py_mcp.tools._model_constants import (
    MODEL_CATEGORIES,
    MODEL_DESCRIPTIONS,
    STEP_CATEGORIES,
    FEATURE_SELECTION_STEPS,
)
```

Remove the now-duplicate dict literals from metadata.py (lines 21 through ~673).

- [ ] **Step 3: Verify the circular import is broken**

```bash
source py-tidymodels2/bin/activate
python -c "
from py_mcp.tools._model_constants import MODEL_CATEGORIES, MODEL_DESCRIPTIONS
models = [m for cat in MODEL_CATEGORIES.values() for m in cat]
print('Total models in registry:', len(models))
for m in ['bayesian_ridge','huber_reg','quantile_reg','robust_reg','glm','auto_ces','auto_theta']:
    assert m in models, f'MISSING: {m}'
    print(f'OK: {m}')
"
```
Expected: Total models count printed (should be 53), 7 OK lines.

- [ ] **Step 4: Verify full MCP server still starts**

```bash
source py-tidymodels2/bin/activate
python -c "import py_mcp.server; print('MCP server imports OK')"
```
Expected: `MCP server imports OK`

- [ ] **Step 5: Run MCP tests**

```bash
pytest tests/test_mcp/ -q --tb=short 2>&1 | tail -10
```
Expected: same pass/fail count as baseline.

- [ ] **Step 6: Commit**

```bash
git add py_mcp/tools/_model_constants.py py_mcp/tools/metadata.py
git commit -m "fix(mcp): break circular import by extracting constants to _model_constants.py

metadata.py → py_mcp.server → metadata.py caused ImportError when
importing MODEL_CATEGORIES directly. Fix: move the 4 static dicts
(MODEL_CATEGORIES, MODEL_DESCRIPTIONS, STEP_CATEGORIES,
FEATURE_SELECTION_STEPS) into py_mcp/tools/_model_constants.py which
imports nothing from py_mcp. metadata.py now imports from there.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 6: Add Column Alignment Guard to compare_sensitivity() (10 min)

**Finding**: `py_sensitivity/compare.py` concatenates results frames from heterogeneous engine types without validating that all frames have the same columns, which can raise cryptic errors or produce NaN-filled columns.

**Files:**
- Modify: `py_sensitivity/compare.py:~151`

- [ ] **Step 1: Read the concat site**

```bash
sed -n '145,165p' py_sensitivity/compare.py
```

- [ ] **Step 2: Wrap the concat with a column alignment step**

Find the line (around 151):
```python
    all_scores = pd.concat(scores_frames, ignore_index=True)
```

Replace with:
```python
    # Align columns across frames from heterogeneous engine types before concat
    if scores_frames:
        all_cols = sorted({col for f in scores_frames for col in f.columns})
        scores_frames = [f.reindex(columns=all_cols) for f in scores_frames]
    all_scores = pd.concat(scores_frames, ignore_index=True)
```

- [ ] **Step 3: Do the same for curves_frames (line ~153)**

Find:
```python
        pd.concat(curves_frames, ignore_index=True) if curves_frames else None
```

Replace with:
```python
        (lambda frames: pd.concat(
            [f.reindex(columns=sorted({c for fr in frames for c in fr.columns})) for f in frames],
            ignore_index=True
        ))(curves_frames) if curves_frames else None
```

- [ ] **Step 4: Run sensitivity tests**

```bash
source py-tidymodels2/bin/activate
pytest tests/test_sensitivity/ -q --tb=short 2>&1 | tail -10
```
Expected: same or better pass rate as baseline.

- [ ] **Step 5: Commit**

```bash
git add py_sensitivity/compare.py
git commit -m "fix(sensitivity): align columns before concat in compare_sensitivity()

Heterogeneous engine types (PFI vs ALE vs ICE) can produce different
column sets. Guard with reindex to a union of all columns before
pd.concat to prevent KeyError or silent NaN columns.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Task 7: Fix Documentation Count (5 min)

**Finding**: Several documentation references claim "9 new models" were added in v1.0.2. The actual count is 7 (bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm, auto_ces, auto_theta). extra_trees and croston_reg pre-dated v1.0.2.

**Files:**
- Modify: `CLAUDE.md` (if it says "9 new models")
- Modify: `CHANGELOG.md` (update v1.0.2 entry if needed)
- Modify: `review_output/00_consolidated_report.md` (update Finding 4 — no models were lost, count was just wrong)

- [ ] **Step 1: Check what CLAUDE.md and CHANGELOG.md say**

```bash
grep -n "9 new model\|auto_ets_cros\|nbeats" CLAUDE.md CHANGELOG.md 2>/dev/null | head -20
```

- [ ] **Step 2: Update any "9 new models" references to "7 new models"**

For each hit, update to reflect the correct list:
> bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm, auto_ces, auto_theta

- [ ] **Step 3: Update Finding 4 in consolidated review**

In `review_output/00_consolidated_report.md`, update Finding 4 to:
> The "9 new models" count in the v1.0.2 release commit message was inaccurate. Only 7 truly new models were added (extra_trees and croston_reg pre-existed). No models were lost during cherry-pick repair. Action: update documentation from "9" to "7".

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md CHANGELOG.md review_output/00_consolidated_report.md
git commit -m "docs: correct v1.0.2 new model count from 9 to 7

extra_trees and croston_reg pre-dated v1.0.2. The 7 truly new models
are: bayesian_ridge, huber_reg, quantile_reg, robust_reg, glm,
auto_ces, auto_theta.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Final Verification

- [ ] **Run the full test suite**

```bash
source py-tidymodels2/bin/activate
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
pip install -e . --force-reinstall --no-deps -q
pytest tests/ --ignore=tests/test_mlflow --ignore=tests/dashboard_review_regression -q 2>&1 | tail -8
```
Expected: same or higher pass count than baseline, 0 new failures.

- [ ] **Verify MCP constants importable**

```bash
python -c "from py_mcp.tools._model_constants import MODEL_CATEGORIES; print('OK:', len([m for v in MODEL_CATEGORIES.values() for m in v]), 'models')"
```

- [ ] **Verify all 7 models in React MODEL_FACTORIES**

```bash
cd react-dashboard/backend
python -c "from services.workflow_executor import MODEL_FACTORIES; print('Total factories:', len(MODEL_FACTORIES))"
```
