"""Engine argument contracts.

TBATS must honor the factory key ``seasonal_period`` (periods 12 and 4 reach
the fitted model's season lengths), keep the plural ``seasonal_periods``
alias, prefer the singular key when both are set, and forward
``use_damped_trend``.

The synonym audit flags an ``args.get`` key that the model factory never
writes when a singular/plural or season/seasonal spelling of that key is a
factory argument the engine never reads. That is the TBATS
``seasonal_periods`` vs ``seasonal_period`` bug. Other engines had no match.
"""

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsforecast")

from py_parsnip import tbats_reg  # noqa: E402
from py_parsnip.engines.statsforecast_tbats import _resolve_season_length  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_ENGINES = _REPO / "py_parsnip" / "engines"
_MODELS = _REPO / "py_parsnip" / "models"


def _series(n, period, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 40 + 0.05 * t + 4 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.2, n)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"date": dates, "y": y})


def _fast_spec(**kwargs):
    """One TBATS specification so the contract fits stay on a single candidate."""
    params = dict(
        use_box_cox=False,
        use_trend=True,
        use_damped_trend=False,
        use_arma_errors=False,
    )
    params.update(kwargs)
    return tbats_reg(**params)


def _get_keys(tree):
    keys = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "get":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        key = node.args[0].value
        if isinstance(key, str):
            keys.add(key)
    return keys


def _factory_keys(tree):
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in ("args", "new_args")
                ):
                    keys.add(target.slice.value)
                if (
                    isinstance(target, ast.Name)
                    and target.id == "args"
                    and isinstance(node.value, ast.Dict)
                ):
                    for key in node.value.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            keys.add(key.value)
        if (
            isinstance(node, ast.keyword)
            and node.arg == "args"
            and isinstance(node.value, ast.Dict)
        ):
            for key in node.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
    return keys


def _registered_models(tree):
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for dec in node.decorator_list:
            if not (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Name)
                and dec.func.id == "register_engine"
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
                and isinstance(dec.args[0].value, str)
            ):
                continue
            engine = "?"
            if len(dec.args) > 1 and isinstance(dec.args[1], ast.Constant):
                engine = dec.args[1].value
            found.append((dec.args[0].value, engine))
    return found


def _spellings(key):
    """Singular/plural and season vs seasonal spellings of an args key."""
    found = set()
    if key.endswith("s"):
        found.add(key[:-1])
    else:
        found.add(key + "s")
    if key.endswith("_period"):
        found.add(key.replace("_period", "al_period"))
    if "al_period" in key:
        found.add(key.replace("al_period", "_period"))
    if "seasonal" in key:
        found.add(key.replace("seasonal", "season"))
    elif "season" in key:
        found.add(key.replace("season", "seasonal"))
    found.discard(key)
    return found


def args_get_synonym_mismatches():
    """Return engine reads that shadow an unread factory argument."""
    factory = {}
    for path in _MODELS.glob("*.py"):
        factory[path.stem] = _factory_keys(ast.parse(path.read_text(encoding="utf-8")))

    mismatches = []
    for path in sorted(_ENGINES.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        registrations = _registered_models(tree)
        if not registrations:
            continue
        read = _get_keys(tree)
        for model_type, engine in registrations:
            written = factory.get(model_type, set())
            if not written:
                continue
            for key in sorted(read):
                if key in written:
                    continue
                shadowed = sorted(
                    spelling
                    for spelling in _spellings(key)
                    if spelling in written and spelling not in read
                )
                if shadowed:
                    mismatches.append(
                        f"{path.name} {model_type}/{engine}: "
                        f"args.get({key!r}) shadows unread factory {shadowed}"
                    )
    return mismatches


class TestTBATSSeasonLengthContract:
    """Fitted TBATS season_length follows the spec, not a hard-coded week."""

    @pytest.mark.parametrize("period", [12, 4])
    def test_seasonal_period_reaches_engine(self, period):
        data = _series(48, period)
        fit = _fast_spec(seasonal_period=period).fit(data, formula="y ~ date")
        assert list(fit.fit_data["model"].season_length) == [period]
        assert fit.fit_data["seasonal_periods"] == [period]

    def test_plural_alias_reaches_engine(self):
        data = _series(36, 4, seed=1)
        spec = _fast_spec().set_args(seasonal_periods=[4])
        assert spec.args["seasonal_period"] is None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = spec.fit(data, formula="y ~ date")
        assert list(fit.fit_data["model"].season_length) == [4]
        assert not any("ignoring seasonal_periods" in str(item.message) for item in caught)

    def test_both_keys_singular_wins_and_warns(self):
        data = _series(48, 12, seed=2)
        spec = _fast_spec(seasonal_period=12).set_args(seasonal_periods=[4])
        with pytest.warns(UserWarning, match="using seasonal_period"):
            fit = spec.fit(data, formula="y ~ date")
        assert list(fit.fit_data["model"].season_length) == [12]
        assert fit.fit_data["seasonal_periods"] == [12]

    def test_use_damped_trend_reaches_tbats(self):
        data = _series(36, 4, seed=3)
        # use_trend left unset (None). Damping still has to reach TBATS.
        spec = tbats_reg(
            seasonal_period=4,
            use_box_cox=False,
            use_arma_errors=False,
            use_damped_trend=True,
        )
        fit = spec.fit(data, formula="y ~ date")
        model = fit.fit_data["model"]
        assert model.use_damped_trend is True
        assert model.use_trend is True
        assert list(model.season_length) == [4]

    def test_unset_season_keeps_weekly_default(self):
        lengths, both = _resolve_season_length({"seasonal_period": None})
        assert lengths == [7]
        assert both is False

    def test_raw_int_seasonal_period_is_wrapped(self):
        lengths, both = _resolve_season_length({"seasonal_period": 12})
        assert lengths == [12]
        assert both is False


class TestArgsGetSynonymAudit:
    def test_no_engine_shadows_an_unread_factory_key(self):
        assert args_get_synonym_mismatches() == []
