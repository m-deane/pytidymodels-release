"""AC-6. Fails on main: opt_spec is not exported.

Refusals must match optimize_inputs text, and the grammar must not call
fit, refit, update, or fit_nested on the stored model.
"""
import numpy as np
import pandas as pd

from py_optimize import optimize_inputs, opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow


class _Watch:
    def __init__(self, inner):
        self._inner = inner
        self.calls = []

    def __getattr__(self, name):
        if name in {"fit", "refit", "update", "fit_nested"}:
            def _blocked(*_args, **_kwargs):
                self.calls.append(name)
                raise AssertionError(name)
            return _blocked
        return getattr(self._inner, name)


class _Spec:
    model_type = "arima_reg"


class _Engine:
    def fit_raw(self):
        return None


class _ModelFit:
    spec = _Spec()
    engine = _Engine()


class _Arima:
    fit = _ModelFit()


def _same_error(label, left, right):
    got = None
    want = None
    try:
        left()
    except ValueError as exc:
        got = str(exc)
    try:
        right()
    except ValueError as exc:
        want = str(exc)
    if got != want or not got:
        raise SystemExit(f"{label} mismatch\n grammar: {got}\n direct: {want}")


def main():
    x = np.linspace(0.0, 3.0, 30)
    data = pd.DataFrame({"x": x, "y": 2.0 * x})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data)
    watched = _Watch(fit)

    def grammar_outcome():
        opt_spec(watched, baseline={"x": 0.0, "y": 0.0}, decision_vars={"y": (0.0, 1.0)}).fit()

    def direct_outcome():
        optimize_inputs(fit, {"x": 0.0, "y": 0.0}, {"y": (0.0, 1.0)})

    _same_error("outcome", grammar_outcome, direct_outcome)

    def grammar_arima():
        opt_spec(_Arima(), baseline={"x": 0.0}, decision_vars={"x": (0.0, 1.0)}).fit()

    def direct_arima():
        optimize_inputs(_Arima(), {"x": 0.0}, {"x": (0.0, 1.0)})

    _same_error("arima_reg", grammar_arima, direct_arima)
    if watched.calls:
        raise SystemExit(f"stored model was called: {watched.calls}")
    print("AC-6 pass")


if __name__ == "__main__":
    main()
