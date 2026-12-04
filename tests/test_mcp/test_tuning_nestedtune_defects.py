"""Regression tests for MCP ``tune_hyperparameters`` defects.

1. The tool split off a test set but only reported its row count; the only score
   returned was the inner cross-validation estimate of the winning
   configuration, which is optimistically biased by the selection itself.
2. ``method="race_anova"`` with ``cv_folds <= race_burn_in`` (for example the
   defaults ``cv_folds=3`` and ``race_burn_in=3``) failed deep inside the worker
   with a generic "Tuning failed ... check param_grid" message.
"""

import re

import numpy as np
import pandas as pd
import pytest

from py_mcp.errors import MCPToolError
from py_mcp.tools.tuning import tune_hyperparameters
from test_mcp.conftest import make_mock_ctx


def _regression_df(n=80):
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3 * x1 + 2 * x2 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.mark.mcp
class TestHeldOutTestScore:
    def test_reports_labelled_test_score_alongside_cv(self):
        ctx = make_mock_ctx()
        df = _regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_heldout")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            param_grid={"penalty": [0.001, 0.1, 1.0]},
            method="grid",
            cv_folds=3,
            metric="rmse",
            test_prop=0.25,
        )

        # The inner CV table is still there (schema preserved) ...
        assert "#### Top 5 Configurations" in result
        assert "#### Best Parameters" in result
        # ... and a held-out score is reported in its own labelled section.
        assert "#### Held-out Test Performance" in result
        m = re.search(r"\*\*Held-out test rmse\*\*: ([0-9.eE+-]+)", result)
        assert m, result
        reported = float(m.group(1))

        m_cv = re.search(r"\*\*Inner CV rmse \(best config\)\*\*: ([0-9.eE+-]+)", result)
        assert m_cv, result

        # Recompute independently: refit the winner on the training rows and
        # score the last 25% of rows, which the tool held out.
        from py_tune import finalize_workflow, tune
        from py_parsnip import linear_reg
        from py_workflows import workflow
        from py_yardstick import rmse

        best_line = re.search(r"- \*\*penalty\*\*: ([0-9.eE+-]+)", result)
        best_penalty = float(best_line.group(1))
        n_train = int(len(df) * 0.75)
        train, test = df.iloc[:n_train], df.iloc[n_train:]
        wf = (
            workflow()
            .add_formula("y ~ x1 + x2")
            .add_model(linear_reg(penalty=tune(id="penalty")).set_engine("sklearn"))
        )
        fitted = finalize_workflow(wf, {"penalty": best_penalty}).fit(train)
        pred = fitted.predict(test)[".pred"].to_numpy()
        expected = float(rmse(test["y"].reset_index(drop=True), pd.Series(pred))["value"].iloc[0])
        assert reported == pytest.approx(expected, rel=1e-3)


@pytest.mark.mcp
class TestRaceMinimumFolds:
    def test_default_burn_in_with_three_folds_is_a_clear_error(self):
        ctx = make_mock_ctx()
        dataset_id = ctx.lifespan_context.datasets.register(_regression_df(), name="tune_race3")
        with pytest.raises(MCPToolError) as excinfo:
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                param_grid={"penalty": [0.01, 0.1, 1.0]},
                method="race_anova",
                cv_folds=3,
            )
        text = str(excinfo.value)
        assert "Tuning failed" not in text
        assert "race_burn_in" in text and "cv_folds" in text
        assert "at least 4" in text
