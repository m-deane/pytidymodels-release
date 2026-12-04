"""Shared fitted workflows for optimisation tests."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow


@pytest.fixture(scope="module")
def quadratic_fit():
    """Noiseless ``y = 10 + 3x - x**2 + 0.5z``. Vertex in x is 1.5."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-4.0, 4.0, 80)
    z = rng.uniform(-2.0, 2.0, 80)
    y = 10.0 + 3.0 * x - x**2 + 0.5 * z
    data = pd.DataFrame({"y": y, "x": x, "z": z})
    return workflow().add_formula("y ~ x + I(x**2) + z").add_model(linear_reg()).fit(data)


@pytest.fixture(scope="module")
def integer_quadratic_fit():
    """Noiseless ``y = -(n - 4)**2``. Unique integer maximum at n = 4."""
    n = np.linspace(0, 8, 45)
    y = -((n - 4.0) ** 2)
    data = pd.DataFrame({"y": y, "n": n})
    return workflow().add_formula("y ~ n + I(n**2)").add_model(linear_reg()).fit(data)


@pytest.fixture(scope="module")
def promo_fit():
    """``y = 5 * promo + 0.2 * x`` with promo in {0, 1}."""
    rng = np.random.default_rng(1)
    promo = rng.integers(0, 2, 50)
    x = rng.normal(size=50)
    y = 5.0 * promo + 0.2 * x
    data = pd.DataFrame({"y": y, "promo": promo.astype(float), "x": x})
    return workflow().add_formula("y ~ promo + x").add_model(linear_reg()).fit(data)


@pytest.fixture(scope="module")
def nested_quadratic_fit():
    """Group A peaks at x=1, group B at x=3."""
    frames = []
    for store, center in (("A", 1.0), ("B", 3.0)):
        x = np.linspace(-1.0, 5.0, 40)
        y = -((x - center) ** 2)
        frames.append(pd.DataFrame({"store": store, "y": y, "x": x}))
    data = pd.concat(frames, ignore_index=True)
    return (
        workflow()
        .add_formula("y ~ x + I(x**2)")
        .add_model(linear_reg())
        .fit_nested(data, group_col="store", min_group_size=30)
    )
