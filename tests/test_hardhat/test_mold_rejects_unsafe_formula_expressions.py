"""
mold() refuses formulas whose Python-evaluated factors can run arbitrary code (issue #547).

formulaic evaluates every non-lookup factor of a formula (``I(...)``, ``log(x)``,
``{...}``, ``C(...)``) with ``eval``.  ``mold()`` now checks those factors
against an allow-list first, so an attack string raises ``UnsafeFormulaError``
*before* anything is evaluated, while the documented transformations keep
working and give the same design matrix.
"""

import builtins
import threading

import numpy as np
import pandas as pd
import pytest

import py_hardhat
from py_hardhat import (
    UnsafeFormulaError,
    allow_unsafe_formulas,
    check_formula_expressions,
    forge,
    mold,
)
from py_parsnip import linear_reg
from py_workflows import workflow


@pytest.fixture
def data():
    rng = np.random.default_rng(547)
    n = 40
    d = pd.DataFrame(
        {
            "x1": rng.uniform(1.0, 5.0, n),
            "x2": rng.uniform(1.0, 5.0, n),
            "cat": ["a", "b", "c", "d"] * (n // 4),
        }
    )
    d["y"] = 2.0 + 1.5 * d["x1"] - 0.5 * d["x2"] + rng.normal(0, 0.1, n)
    d["y2"] = d["y"] * 2.0
    return d


@pytest.fixture
def hits():
    """A side-effect counter reachable from any formula (it lives in builtins)."""
    recorded = []
    builtins._hit = lambda tag="hit": recorded.append(tag) or 0
    try:
        yield recorded
    finally:
        del builtins._hit


# Each attack would call ``_hit`` (or something worse) if it were evaluated.
ATTACKS = [
    # the issue's reproducer
    'y ~ I(_hit("mold") or x1)',
    # plain calls of non-allow-listed names, with and without I()
    "y ~ _hit() + x1",
    "y ~ I(_hit())",
    "y ~ {_hit() or x1}",
    'y ~ I(__import__("os").system("true"))',
    'y ~ I(print("pwned") or x1)',
    'y ~ I(open("/etc/passwd").read())',
    'y ~ I(eval("_hit()") or x1)',
    'y ~ I(exec("_hit()") or x1)',
    'y ~ I(getattr(x1, "shape"))',
    "y ~ I(globals())",
    "y ~ I(vars())",
    "y ~ I(compile('1', '', 'eval'))",
    # attribute chains and dunder names
    "y ~ I(x1.__class__.__mro__)",
    "y ~ I(().__class__.__bases__[0].__subclasses__())",
    "y ~ I(__builtins__)",
    "y ~ I(x1.apply(_hit))",
    "y ~ x1.pipe(_hit)",
    'y ~ I(x1.to_pickle("/tmp/issue547.pkl"))',
    # modules reachable from the evaluation context: only np maths is allowed
    'y ~ I(np.load("/etc/passwd"))',
    'y ~ I(np.save("/tmp/issue547", x1))',
    "y ~ I(np.lib)",
    "y ~ I(np.log.__class__)",
    'y ~ I(pd.read_csv("/etc/passwd"))',
    'y ~ I(pd.eval("_hit()"))',
    'y ~ I(re.compile("a"))',
    'y ~ I(warnings.warn("x"))',
    'y ~ I(model_matrix("y ~ I(_hit())", data))',
    # lambda, comprehension, f-string, starred, walrus, subscript
    "y ~ I((lambda: _hit())())",
    "y ~ I([_hit() for _ in range(1)])",
    'y ~ I(f"{_hit()}")',
    "y ~ I(max(*[_hit()]))",
    "y ~ I((z := _hit()))",
    "y ~ I(x1[_hit()])",
    "y ~ I(x1[0])",
    # nested inside allowed calls
    'y ~ I(log(__import__("os").system("true")))',
    "y ~ log(_hit() + x1)",
    "y ~ np.log(_hit() + x1)",
    "y ~ C(_hit())",
    "y ~ C(cat, _hit())",
    "y ~ C(cat, levels=[_hit()])",
    "y ~ C(cat, contr.treatment(_hit()))",
    "y ~ poly(x1, _hit())",
    "y ~ Q(_hit())",
    "y ~ x1:I(_hit())",
    "y ~ x1*I(_hit())",
    "y ~ (x1 + I(_hit()))**2",
    # a function passed as a value
    "y ~ I(max(x1, key=_hit))",
    "y ~ hashed(cat, levels=4, hash_fn=_hit)",
    # left-hand side
    'I(_hit("lhs") or y) ~ x1',
    "y + I(_hit() or y2) ~ x1",
    "log(_hit() + y) ~ x1",
    # multi-part formula
    "y ~ x1 | I(_hit())",
]


@pytest.mark.parametrize("formula", ATTACKS)
def test_mold_rejects_attack_without_executing_it(formula, data, hits):
    with pytest.raises(UnsafeFormulaError):
        mold(formula, data)
    assert hits == []


@pytest.mark.parametrize("formula", ATTACKS)
def test_check_formula_expressions_rejects_attack(formula, data, hits):
    with pytest.raises(UnsafeFormulaError):
        check_formula_expressions(formula, data.columns)
    assert hits == []


def test_issue_reproducer_raises_through_every_entry_point(data, hits):
    with pytest.raises(UnsafeFormulaError):
        mold('y ~ I(_hit("mold") or x1)', data)
    with pytest.raises(UnsafeFormulaError):
        linear_reg().fit(data, 'y ~ I(_hit("spec") or x1)')
    with pytest.raises(UnsafeFormulaError):
        workflow().add_formula('y ~ I(_hit("workflow") or x1)').add_model(linear_reg()).fit(data)
    assert hits == []


@pytest.mark.parametrize(
    "formula",
    ['y ~ I(__import__("os").system("true"))', "y ~ I(x1.__class__)", "y ~ C(_hit())"],
)
def test_model_spec_and_workflow_reject_attacks(formula, data, hits):
    with pytest.raises(UnsafeFormulaError):
        linear_reg().fit(data, formula)
    with pytest.raises(UnsafeFormulaError):
        workflow().add_formula(formula).add_model(linear_reg()).fit(data)
    assert hits == []


def test_error_is_a_value_error_and_explains_itself(data, hits):
    with pytest.raises(ValueError) as excinfo:
        mold('y ~ x2 + I(_hit("mold") or x1)', data)
    assert isinstance(excinfo.value, UnsafeFormulaError)
    message = str(excinfo.value)
    assert "_hit" in message  # the offending name
    assert "I(_hit('mold') or x1)" in message  # the offending factor
    assert "Allowed" in message
    assert "allow_unsafe_formulas" in message  # how to opt out


def test_parsing_the_formula_does_not_execute_code(data, hits):
    """The check splits the formula with formulaic's parser; that must not evaluate."""
    from formulaic import Formula

    Formula('y ~ I(_hit("parse") or x1) + log(_hit()) + {_hit()}')
    assert hits == []


def test_terms_formulaic_never_evaluates_are_not_executed(data, hits):
    """A dotted bare term is a (failing) name lookup; a subtracted term is dropped unevaluated."""
    with pytest.raises(ValueError, match="Failed to parse formula"):
        mold("y ~ x1.__class__", data)
    assert list(mold("y ~ x1 + x2 - I(_hit())", data).predictors.columns) == [
        "Intercept",
        "x1",
        "x2",
    ]
    assert hits == []


def test_unknown_name_is_named_in_the_error(data):
    with pytest.raises(UnsafeFormulaError, match="not_a_column"):
        mold("y ~ I(not_a_column * 2)", data)


def test_a_column_named_like_a_builtin_is_not_callable(hits):
    d = pd.DataFrame({"y": [1.0, 2, 3, 4], "open": [1.0, 2, 3, 5], "_hit": [1.0, 0, 1, 0]})
    assert list(mold("y ~ open + I(open * 2)", d).predictors.columns) == [
        "Intercept",
        "open",
        "I(open * 2)",
    ]
    with pytest.raises(UnsafeFormulaError):
        mold('y ~ I(open("/etc/passwd"))', d)
    with pytest.raises(UnsafeFormulaError):
        mold("y ~ I(_hit())", d)


# --- legitimate formulas keep working and give the same design matrix ---------


def _predictors(formula, data):
    return mold(formula, data).predictors


def test_polynomial_and_interaction_inside_I(data):
    X = _predictors("y ~ x1 + I(x1**2) + I(x1*x2)", data)
    assert list(X.columns) == ["Intercept", "x1", "I(x1 ** 2)", "I(x1 * x2)"]
    np.testing.assert_allclose(X["I(x1 ** 2)"], data["x1"] ** 2)
    np.testing.assert_allclose(X["I(x1 * x2)"], data["x1"] * data["x2"])


def test_arithmetic_comparison_and_conditional_inside_I(data):
    X = _predictors(
        "y ~ I(x1 / x2) + I(-x1) + I(x1 % 2) + I(x1 // 2) + I(1.5 * x1 + 1e3)"
        " + I(x1 > 2) + I((x1 > 2) & (x2 < 3)) + I(cat == 'a') + I(x1 if True else x2)",
        data,
    )
    np.testing.assert_allclose(X["I(x1 / x2)"], data["x1"] / data["x2"])
    np.testing.assert_allclose(X["I(-x1)"], -data["x1"])
    np.testing.assert_allclose(X["I(x1 % 2)"], data["x1"] % 2)
    np.testing.assert_allclose(X["I(x1 // 2)"], data["x1"] // 2)
    np.testing.assert_allclose(X["I(1.5 * x1 + 1000.0)"], 1.5 * data["x1"] + 1e3)
    np.testing.assert_allclose(X["I(x1 if True else x2)"], data["x1"])
    assert (X["I(x1 > 2)"].astype(float) == (data["x1"] > 2).astype(float)).all()
    both = ((data["x1"] > 2) & (data["x2"] < 3)).astype(float)
    assert (X["I((x1 > 2) & (x2 < 3))"].astype(float) == both).all()
    assert (X["I(cat == 'a')"].astype(float) == (data["cat"] == "a").astype(float)).all()


@pytest.mark.parametrize(
    "term, expected",
    [
        ("log(x1)", np.log),
        ("log10(x1)", np.log10),
        ("log2(x1)", np.log2),
        ("exp(x1)", np.exp),
        ("exp2(x1)", np.exp2),
        ("abs(x1)", np.abs),
        ("round(x1)", np.round),
        ("np.log(x1)", np.log),
        ("np.log1p(x1)", np.log1p),
        ("np.exp(x1)", np.exp),
        ("np.expm1(x1)", np.expm1),
        ("np.sqrt(x1)", np.sqrt),
        ("np.abs(x1)", np.abs),
        ("np.sin(x1)", np.sin),
        ("np.cos(x1)", np.cos),
        ("np.tan(x1)", np.tan),
        ("np.square(x1)", np.square),
        ("np.sign(x1)", np.sign),
        ("np.floor(x1)", np.floor),
        ("np.ceil(x1)", np.ceil),
        ("np.round(x1)", np.round),
        ("np.isnan(x1)", np.isnan),
        ("np.power(x1, 2)", lambda x: np.power(x, 2)),
        ("np.minimum(x1, 2)", lambda x: np.minimum(x, 2)),
        ("np.maximum(x1, 2)", lambda x: np.maximum(x, 2)),
        ("np.clip(x1, 2, 3)", lambda x: np.clip(x, 2, 3)),
        ("np.where(x1 > 2, x1, 0)", lambda x: np.where(x > 2, x, 0)),
        ("I(np.pi * x1)", lambda x: np.pi * x),
        ("I(np.log(x1) + np.sqrt(x1))", lambda x: np.log(x) + np.sqrt(x)),
        ("I(log(x1 + 1) ** 2)", lambda x: np.log(x + 1) ** 2),
        ("{x1 + 1}", lambda x: x + 1),
    ],
)
def test_maths_functions_that_worked_before_still_work(term, expected, data):
    X = _predictors(f"y ~ {term}", data)
    assert X.shape[1] == 2
    np.testing.assert_allclose(X.iloc[:, 1].astype(float), expected(data["x1"]).astype(float))


def test_transformed_outcome(data):
    molded = mold("log(y) ~ x1", data)
    np.testing.assert_allclose(molded.outcomes["log(y)"], np.log(data["y"]))


def test_categorical_wrappers_and_contrasts(data):
    assert list(_predictors("y ~ C(cat)", data).columns) == [
        "Intercept",
        "C(cat)[T.b]",
        "C(cat)[T.c]",
        "C(cat)[T.d]",
    ]
    for formula, n_cols in [
        ("y ~ C(cat, contr.treatment)", 4),
        ("y ~ C(cat, contr.treatment('b'))", 4),
        ("y ~ C(cat, contr.sum)", 4),
        ("y ~ C(cat, contr.helmert())", 4),
        ("y ~ C(cat, contr.poly)", 4),
        ("y ~ C(cat, Treatment(reference='b'))", 4),
        ("y ~ C(cat, Sum)", 4),
        ("y ~ C(cat, levels=['d', 'c', 'b', 'a'])", 4),
        ("y ~ x1 + C(cat):x2", 6),
    ]:
        assert _predictors(formula, data).shape[1] == n_cols, formula
    X = _predictors("y ~ C(cat, contr.treatment('b'))", data)
    np.testing.assert_allclose(
        X["C(cat, contr.treatment('b'))[T.a]"], (data["cat"] == "a").astype(float)
    )


def test_quoted_column_names():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"y": rng.normal(size=20), "col-a": rng.normal(size=20)})
    X = _predictors('y ~ Q("col-a")', d)
    np.testing.assert_allclose(X.iloc[:, 1], d["col-a"])
    X = _predictors("y ~ `col-a`", d)
    np.testing.assert_allclose(X["col-a"], d["col-a"])
    X = _predictors("y ~ I(`col-a` * 2)", d)
    np.testing.assert_allclose(X.iloc[:, 1], d["col-a"] * 2)


def test_stateful_transforms_that_worked_before_still_work(data):
    for formula, n_cols in [
        ("y ~ poly(x1, 2)", 3),
        ("y ~ poly(x1, degree=3)", 4),
        ("y ~ bs(x1, df=4)", 5),
        ("y ~ cs(x1, df=4)", 5),
        ("y ~ cr(x1, df=4)", 5),
        ("y ~ cc(x1, df=4)", 5),
        ("y ~ center(x1)", 2),
        ("y ~ scale(x1)", 2),
        ("y ~ standardize(x1)", 2),
        ("y ~ lag(x1)", 2),
        ("y ~ hashed(cat, levels=4)", 5),
    ]:
        assert _predictors(formula, data).shape[1] == n_cols, formula
    X = _predictors("y ~ center(x1)", data)
    np.testing.assert_allclose(X["center(x1)"], data["x1"] - data["x1"].mean())


def test_formula_structure_operators(data):
    cols = lambda f: list(_predictors(f, data).columns)  # noqa: E731
    assert cols("y ~ .") == ["Intercept", "x1", "x2", "cat[T.b]", "cat[T.c]", "cat[T.d]", "y2"]
    assert cols("y ~ . - y2 - cat") == ["Intercept", "x1", "x2"]
    assert cols("y ~ x1 - 1") == ["x1"]
    assert cols("y ~ x1 + 0") == ["x1"]
    assert cols("y ~ x1*x2") == ["Intercept", "x1", "x2", "x1:x2"]
    assert cols("y ~ x1:x2") == ["Intercept", "x1:x2"]
    assert cols("y ~ (x1 + x2)**2") == ["Intercept", "x1", "x2", "x1:x2"]
    assert cols("y ~ (x1 + x2)^2") == ["Intercept", "x1", "x2", "x1:x2"]
    assert cols("y ~ 1") == ["Intercept"]
    molded = mold("y + y2 ~ x1 + I(x2**2)", data)
    assert list(molded.outcomes.columns) == ["y", "y2"]
    assert list(molded.predictors.columns) == ["Intercept", "x1", "I(x2 ** 2)"]


def test_dot_formula_with_a_datetime_column(data):
    d = data.assign(date=pd.date_range("2024-01-01", periods=len(data), freq="D"))
    assert "date" not in mold("y ~ .", d).predictors.columns


def test_fit_and_predict_with_I_terms_matches_closed_form(data):
    fit = linear_reg().fit(data, "y ~ x1 + I(x1**2) + I(x1*x2)")
    pred = fit.predict(data)[".pred"].to_numpy()
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x1"] ** 2, data["x1"] * data["x2"]])
    beta, *_ = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)
    np.testing.assert_allclose(pred, X @ beta, rtol=1e-6)

    wf_fit = workflow().add_formula("y ~ x1 + I(x1**2)").add_model(linear_reg()).fit(data)
    assert len(wf_fit.predict(data)) == len(data)


def test_forge_reuses_a_checked_blueprint(data):
    molded = mold("y ~ x1 + I(x1**2) + log(x2)", data)
    forged = forge(data.head(5), molded.blueprint)
    np.testing.assert_allclose(forged.predictors["I(x1 ** 2)"], data["x1"].head(5) ** 2)


def test_malformed_formula_keeps_its_parse_error(data):
    with pytest.raises(ValueError, match="Failed to parse formula") as excinfo:
        mold("y ~ x1 +", data)
    assert not isinstance(excinfo.value, UnsafeFormulaError)
    with pytest.raises(ValueError, match="Failed to parse formula") as excinfo:
        mold("y ~ missing_col", data)
    assert not isinstance(excinfo.value, UnsafeFormulaError)


def test_check_is_cheap_on_repeat_calls(data):
    import time

    formula = "y ~ x1 + I(x1**2) + log(x2) + C(cat)"
    check_formula_expressions(formula, data.columns)
    start = time.perf_counter()
    for _ in range(200):
        check_formula_expressions(formula, data.columns)
    assert (time.perf_counter() - start) / 200 < 1e-3


# --- opt-out ------------------------------------------------------------------


def test_allow_unsafe_formulas_restores_unrestricted_evaluation(data, hits):
    with allow_unsafe_formulas():
        molded = mold('y ~ I(_hit("mold") or x1)', data)
        linear_reg().fit(data, 'y ~ I(_hit("spec") or x1)')
        workflow().add_formula('y ~ I(_hit("workflow") or x1)').add_model(linear_reg()).fit(data)
        X = mold("y ~ x1.shift(1)", data).predictors
    assert hits == ["mold", "spec", "workflow"]
    np.testing.assert_allclose(molded.predictors.iloc[:, 1], data["x1"])
    assert X.shape[1] == 2


def test_allow_unsafe_formulas_does_not_leak_out_of_the_block(data, hits):
    with allow_unsafe_formulas():
        mold("y ~ I(_hit() or x1)", data)
    assert hits == ["hit"]
    with pytest.raises(UnsafeFormulaError):
        mold("y ~ I(_hit() or x1)", data)
    assert hits == ["hit"]


def test_allow_unsafe_formulas_is_restored_after_an_exception(data, hits):
    with pytest.raises(RuntimeError, match="boom"):
        with allow_unsafe_formulas():
            raise RuntimeError("boom")
    with pytest.raises(UnsafeFormulaError):
        mold("y ~ I(_hit() or x1)", data)
    assert hits == []


def test_allow_unsafe_formulas_nests(data, hits):
    with allow_unsafe_formulas():
        with allow_unsafe_formulas():
            mold("y ~ I(_hit() or x1)", data)
        mold("y ~ I(_hit() or x1)", data)
    with pytest.raises(UnsafeFormulaError):
        mold("y ~ I(_hit() or x1)", data)
    assert hits == ["hit", "hit"]


def test_allow_unsafe_formulas_does_not_leak_across_threads(data, hits):
    outcome = {}
    entered = threading.Event()
    release = threading.Event()

    def holder():
        with allow_unsafe_formulas():
            entered.set()
            release.wait(timeout=30)

    def other():
        try:
            mold("y ~ I(_hit() or x1)", data)
            outcome["other"] = "evaluated"
        except UnsafeFormulaError:
            outcome["other"] = "rejected"

    t1 = threading.Thread(target=holder)
    t1.start()
    assert entered.wait(timeout=30)
    try:
        t2 = threading.Thread(target=other)
        t2.start()
        t2.join(timeout=60)
        # the main thread is not inside the block either
        with pytest.raises(UnsafeFormulaError):
            mold("y ~ I(_hit() or x1)", data)
    finally:
        release.set()
        t1.join(timeout=30)
    assert outcome == {"other": "rejected"}
    assert hits == []


def test_strict_boundary_validators_are_unchanged():
    """validate_formula / check_formula still reject I() outright (dashboard, MCP)."""
    from py_hardhat.formula_safety import check_formula, validate_formula

    with pytest.raises(ValueError, match=r"I\(\)"):
        validate_formula("y ~ I(x1**2)", ["y", "x1"])
    assert [f.code for f in check_formula("y ~ I(x1**2)", ["y", "x1"])][0] == "eval_gateway"
    assert "check_formula_expressions" in py_hardhat.__all__
    assert "UnsafeFormulaError" in py_hardhat.__all__
    assert "allow_unsafe_formulas" in py_hardhat.__all__


def test_allow_listed_names_resolve_to_formulaic_numpy_or_builtins():
    """mold()'s own namespace sits in the evaluation context ahead of formulaic's
    transforms, so no allow-listed callable may be shadowed by a name defined there."""
    import sys

    from formulaic.transforms import TRANSFORMS
    from formulaic.transforms.contrasts import ContrastsRegistry

    from py_hardhat import formula_safety as fs

    mold_module = sys.modules["py_hardhat.mold"]
    callee_names = fs._SAFE_FUNCTIONS | {"np", "contr"}
    assert not callee_names & set(vars(mold_module))
    assert not callee_names & set(mold_module.mold.__code__.co_varnames)
    assert all(name in TRANSFORMS or hasattr(builtins, name) for name in fs._SAFE_FUNCTIONS)
    assert TRANSFORMS["np"] is np
    assert all(callable(getattr(np, name)) for name in fs._SAFE_NP_FUNCTIONS)
    assert all(isinstance(getattr(np, name), float) for name in fs._SAFE_NP_CONSTANTS)
    assert all(hasattr(ContrastsRegistry, name) for name in fs._SAFE_CONTR_ATTRS)
