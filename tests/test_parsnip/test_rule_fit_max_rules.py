"""rule_fit max_rules must reach imodels (the resolver must not inject an overriding penalty)."""

import warnings

import numpy as np
import pandas as pd

from py_parsnip import rule_fit
from py_parsnip.utils.default_params import resolve_default_params

warnings.filterwarnings("ignore")


def _frame():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 6)})
    df["y"] = (
        2 * df.x1
        + 1.5 * (df.x2 > 0)
        + 1.0 * (df.x3 > 0.5) * (df.x4 < 0)
        + 0.5 * df.x5
        + 0.3 * rng.normal(size=n)
    )
    return df


def _n_terms(max_rules):
    fit = rule_fit(max_rules=max_rules).set_mode("regression").fit(_frame(), "y ~ x1+x2+x3+x4+x5")
    _, coefs, _ = fit.extract_outputs()
    return int((coefs["coefficient"] != 0).sum())


class TestResolver:
    def test_user_max_rules_suppresses_filled_penalty(self):
        out = resolve_default_params("rule_fit", "imodels", {"max_rules": 5}, freq="D", n_obs=2000)
        assert out["max_rules"] == 5
        assert out.get("penalty") is None

    def test_unset_max_rules_still_gets_penalty(self):
        out = resolve_default_params("rule_fit", "imodels", {}, freq="D", n_obs=2000)
        assert out["penalty"] > 0
        assert out["max_rules"] > 0

    def test_explicit_penalty_wins_with_max_rules(self):
        out = resolve_default_params(
            "rule_fit", "imodels", {"max_rules": 5, "penalty": 0.3}, freq="D", n_obs=2000
        )
        assert out["penalty"] == 0.3


class TestMaxRulesIsNotInert:
    def test_max_rules_bounds_nonzero_terms(self):
        small, large = _n_terms(2), _n_terms(30)
        assert small <= 2 + 5  # imodels counts rules; linear terms ride on top
        assert small < large

    def test_explicit_penalty_still_wins(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
        df["y"] = df.x1 + df.x2
        fit = rule_fit(max_rules=2, penalty=0.2).set_mode("regression").fit(df, "y ~ x1 + x2")
        assert fit.spec.args["penalty"] == 0.2
