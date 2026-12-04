"""Tests for C5_rules (C5-style rule-based classifier)."""

import re

import numpy as np
import pandas as pd
import pytest

import py_parsnip.engines.c5_rules_engine  # noqa: F401  (registers engine)
from py_parsnip.models.C5_rules import C5_rules


def _blobs(n_per, seed, noise=0.6):
    rng = np.random.default_rng(seed)
    centers = {"alpha": (0.0, 0.0), "beta": (4.0, 0.0), "gamma": (2.0, 4.0)}
    rows = []
    for label, (cx, cy) in centers.items():
        rows.append(
            pd.DataFrame(
                {
                    "x1": rng.normal(cx, noise, n_per),
                    "x2": rng.normal(cy, noise, n_per),
                    "x3": rng.normal(0, 1, n_per),
                    "species": label,
                }
            )
        )
    return (
        pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    )


@pytest.fixture(scope="module")
def data():
    return _blobs(80, 11), _blobs(40, 12)


def test_spec_defaults_and_validation():
    spec = C5_rules()
    assert spec.model_type == "C5_rules"
    assert spec.engine == "c5"
    assert spec.mode == "classification"
    assert spec.args == {"trees": 1, "min_n": 2}
    with pytest.raises(ValueError):
        C5_rules(trees=0)
    with pytest.raises(ValueError):
        C5_rules(min_n=0)


def test_accuracy_on_separable_three_class(data):
    train, test = data
    fit = C5_rules().fit(train, "species ~ x1 + x2 + x3")
    pred = fit.predict(test, type="class")
    assert list(pred.columns) == [".pred_class"]
    acc = float(np.mean(pred[".pred_class"].values == test["species"].values))
    assert acc >= 0.85


def test_probabilities_sum_to_one(data):
    train, test = data
    for trees in (1, 5):
        fit = C5_rules(trees=trees).fit(train, "species ~ x1 + x2 + x3")
        prob = fit.predict(test, type="prob")
        assert list(prob.columns) == [".pred_alpha", ".pred_beta", ".pred_gamma"]
        np.testing.assert_allclose(prob.sum(axis=1).values, 1.0, atol=1e-9)
        assert (prob.values >= 0).all()
        # class prediction agrees with the most probable class
        cls = fit.predict(test, type="class")[".pred_class"].values
        top = prob.columns[prob.values.argmax(axis=1)].str.replace(".pred_", "", regex=False)
        assert (cls == top.values).all()


def test_rules_are_readable_strings(data):
    train, _ = data
    fit = C5_rules().fit(train, "species ~ x1 + x2 + x3")
    rules = fit.fit_data["rules"]
    for col in ["tree", "rule_id", "rule", "value", "n", "confidence"]:
        assert col in rules.columns
    assert len(rules) >= 3
    assert set(rules["value"]) <= {"alpha", "beta", "gamma"}
    pattern = re.compile(r"^(TRUE|\S+ (<=|>) -?\d+(\.\d+)?( & \S+ (<=|>) -?\d+(\.\d+)?)*)$")
    for r in rules["rule"]:
        assert isinstance(r, str)
        assert pattern.match(r), r
        if r != "TRUE":
            assert train.eval(r).dtype == bool
    # every leaf class is represented by at least one rule
    assert set(rules["value"]) == {"alpha", "beta", "gamma"}


def test_rule_post_pruning_simplifies_rules():
    # Overlapping classes plus a pure-noise predictor: the unpruned tree has
    # many long paths; pessimistic-error post-pruning must shorten them.
    train = _blobs(80, 31, noise=1.6)
    fit = C5_rules().fit(train, "species ~ x1 + x2 + x3")
    rule_set = fit.fit_data["model"].estimators_[0]

    def n_conds(rules):
        return sum(0 if r == "TRUE" else r.count(" & ") + 1 for r in rules)

    unpruned = rule_set.unpruned_rule_strings_
    pruned = list(fit.fit_data["rules"]["rule"])
    assert n_conds(pruned) < n_conds(unpruned)
    assert len(pruned) <= len(unpruned)
    assert sum("x3 " in r for r in pruned) < sum("x3 " in r for r in unpruned)


def test_boosting_does_not_reduce_training_accuracy(data):
    train, _ = data
    accs = {}
    for trees in (1, 10):
        fit = C5_rules(trees=trees).fit(train, "species ~ x1 + x2 + x3")
        pred = fit.predict(train, type="class")[".pred_class"].values
        accs[trees] = float(np.mean(pred == train["species"].values))
    assert accs[10] >= accs[1]


def test_boosting_on_noisy_data_builds_multiple_rule_sets():
    train = _blobs(80, 31, noise=1.6)
    fit = C5_rules(trees=8).fit(train, "species ~ x1 + x2 + x3")
    model = fit.fit_data["model"]
    assert len(model.estimators_) > 1
    assert set(fit.fit_data["rules"]["tree"]) == set(range(len(model.estimators_)))
    one = C5_rules(trees=1).fit(train, "species ~ x1 + x2 + x3")
    acc1 = np.mean(
        one.predict(train, type="class")[".pred_class"].values == train["species"].values
    )
    acc8 = np.mean(
        fit.predict(train, type="class")[".pred_class"].values == train["species"].values
    )
    assert acc8 >= acc1


def test_numeric_type_rejected(data):
    train, test = data
    fit = C5_rules().fit(train, "species ~ x1 + x2")
    with pytest.raises(ValueError):
        fit.predict(test, type="numeric")


def test_extract_outputs(data):
    train, test = data
    fit = C5_rules(trees=3).fit(train, "species ~ x1 + x2 + x3").evaluate(test)
    outputs, coefs, stats = fit.extract_outputs()
    assert set(outputs["split"]) == {"train", "test"}
    for col in ["actuals", "fitted", "forecast", "split"]:
        assert col in outputs.columns
    for col in ["tree", "rule_id", "rule", "variable", "coefficient"]:
        assert col in coefs.columns
    assert len(coefs) == len(fit.fit_data["rules"])
    acc = stats[(stats.metric == "accuracy") & (stats.split == "test")]["value"].iloc[0]
    assert acc >= 0.85
    assert "n_rules" in set(stats["metric"])
