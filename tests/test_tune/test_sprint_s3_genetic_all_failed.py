"""Sprint S3: tune_genetic must fail loudly when no candidate can be fit."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_genetic, tune, tune_genetic
from py_workflows import workflow


def test_tune_genetic_raises_when_every_candidate_fails():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=60)})
    df["y"] = 2 * df.x1 + rng.normal(size=60) * 0.1
    wf = (
        workflow().add_formula("y ~ x1").add_model(linear_reg(penalty=tune()).set_engine("sklearn"))
    )
    # param_info names a parameter the model does not have -> penalty stays an
    # unresolved tune() placeholder and every fit fails.
    pi = {"trees": {"range": (5, 20), "type": "int"}}
    ctrl = control_genetic(population_size=4, n_generations=1)
    with pytest.warns(Warning), pytest.raises(RuntimeError, match="every candidate"):
        tune_genetic(wf, vfold_cv(df, v=3, seed=1), param_info=pi, control=ctrl, n_jobs=1)
