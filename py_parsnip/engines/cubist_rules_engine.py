"""
Cubist engine for cubist_rules.

Wraps the Python ``cubist`` package (``pip install -e ".[cubist]"``), a
binding of Quinlan's open-source Cubist C code: M5-style model tree -> rules
with linear models in their consequents, committees (boosting-like residual
adjustment) and instance-based neighbour correction (composite model).

Parameter mapping (tidymodels -> cubist.Cubist):
- committees -> n_committees
- neighbors  -> neighbors (0 -> None, i.e. no instance correction)
- max_rules  -> n_rules

The fitted rule table is exposed as ``fit.fit_data["rules"]`` (one row per
committee x rule: ``committee``, ``rule_id``, ``rule``, ``model``, ``n``,
``support``) and as the ``coefficients`` frame of ``extract_outputs()`` in
long form (one row per rule x linear term).

In-sample caveat (``neighbors > 0``): the training ``fitted`` values (and so
the ``split == "train"`` rows of ``extract_outputs()`` and their metrics) come
from ``model.predict(X_train)``. With instance-based correction each training
row is its own nearest neighbour, so these values are optimistic, exactly as
in R ``Cubist`` (``predict(fit, train)``). The numbers are left unchanged for
parity; ``fit`` emits a ``UserWarning`` and records
``fit_data["in_sample_optimistic"] = True``. Judge the model on held-out data
(``evaluate()`` / resampling).
"""

from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from py_hardhat import MoldedData
from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelFit, ModelSpec


def _import_cubist():
    try:
        from cubist import Cubist
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "cubist_rules(engine='cubist') requires the optional 'cubist' package. "
            'Install it with: pip install -e ".[cubist]"  (or pip install cubist)'
        ) from exc
    return Cubist


def _quote(name: str) -> str:
    """Backtick-quote a column name that DataFrame.eval cannot parse bare."""
    return name if str(name).isidentifier() else f"`{name}`"


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def _prepare_X(X: pd.DataFrame) -> pd.DataFrame:
    if "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])
    return X


@register_engine("cubist_rules", "cubist")
class CubistRulesEngine(Engine):
    """Cubist rule-based model trees (regression only)."""

    param_map = {
        "committees": "n_committees",
        "neighbors": "neighbors",
        "max_rules": "n_rules",
    }

    # ------------------------------------------------------------------
    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        if spec.mode not in ("regression", "unknown"):
            raise ValueError(f"cubist_rules only supports mode='regression', got '{spec.mode}'.")
        Cubist = _import_cubist()

        X = _prepare_X(molded.predictors)
        y = molded.outcomes
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError("cubist_rules supports a single numeric outcome.")
            y = y.iloc[:, 0]
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)

        if X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_*() or step_naomit() in a recipe before fitting."
            )

        feature_names = list(X.columns)
        # Cubist writes names into a C-format spec file; use safe aliases.
        safe_names = [f"v{i}" for i in range(len(feature_names))]
        name_map = dict(zip(safe_names, feature_names))
        X_safe = X.copy()
        X_safe.columns = safe_names

        args = self.translate_params(spec.args)
        kwargs: Dict[str, Any] = {
            "n_committees": int(args.get("n_committees", 1)),
            "neighbors": int(args.get("neighbors", 0)) or None,
            "random_state": 0,
        }
        if args.get("n_rules") is not None:
            kwargs["n_rules"] = int(args["n_rules"])

        model = Cubist(**kwargs)
        model.fit(X_safe, y.values)
        fitted = np.asarray(model.predict(X_safe), dtype=float)
        in_sample_optimistic = bool(kwargs["neighbors"])
        if in_sample_optimistic:
            import warnings

            warnings.warn(
                f"cubist_rules(neighbors={kwargs['neighbors']}): in-sample fitted values "
                "and train-split metrics are optimistic because each training row is "
                "its own nearest neighbour in the instance-based correction (same as R "
                "Cubist). Assess the model on held-out data (evaluate() or resampling).",
                UserWarning,
                stacklevel=2,
            )

        rules = self._rule_table(model, name_map, X, molded)

        return {
            "model": model,
            "name_map": name_map,
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "n_obs": len(X),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": y.values - fitted,
            "rules": rules,
            "in_sample_optimistic": in_sample_optimistic,
            "original_training_data": original_training_data,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _rule_table(model, name_map, X: pd.DataFrame, molded) -> pd.DataFrame:
        """Build one row per (committee, rule) with readable condition/model."""
        coeffs = model.coeffs_.copy()
        splits = model.splits_.copy() if model.splits_ is not None else pd.DataFrame()
        outcome = "y"
        if isinstance(molded.outcomes, pd.DataFrame) and molded.outcomes.shape[1] == 1:
            outcome = str(molded.outcomes.columns[0])
        elif isinstance(molded.outcomes, pd.Series) and molded.outcomes.name is not None:
            outcome = str(molded.outcomes.name)

        term_cols = [c for c in coeffs.columns if c not in ("committee", "rule")]
        rows: List[Dict[str, Any]] = []
        for _, crow in coeffs.iterrows():
            committee, rule = int(crow["committee"]), int(crow["rule"])
            conds: List[str] = []
            mask = np.ones(len(X), dtype=bool)
            if not splits.empty:
                srows = splits[(splits["committee"] == committee) & (splits["rule"] == rule)]
                for _, s in srows.iterrows():
                    var = name_map.get(str(s["variable"]), str(s["variable"]))
                    direction = str(s["dir"]).strip()
                    if str(s.get("type", "continuous")) == "continuous":
                        thr = float(s["value"])
                        conds.append(f"{_quote(var)} {direction} {_fmt(thr)}")
                        col = X[var].values
                        mask &= (col <= thr) if direction == "<=" else (col > thr)
                    else:
                        conds.append(f"{_quote(var)} {direction} {s['category']}")
            terms: List[str] = []
            linear: Dict[str, float] = {}
            for c in term_cols:
                val = crow[c]
                if pd.isna(val):
                    continue
                name = "(Intercept)" if c == "(Intercept)" else name_map.get(c, c)
                linear[name] = float(val)
                if name == "(Intercept)":
                    terms.insert(0, _fmt(val))
                else:
                    terms.append(f"{'-' if val < 0 else '+'} {_fmt(abs(val))} * {name}")
            n = int(mask.sum())
            rows.append(
                {
                    "committee": committee,
                    "rule_id": rule,
                    "rule": " & ".join(conds) if conds else "TRUE",
                    "model": f"{outcome} = " + (" ".join(terms) if terms else "0"),
                    "n": n,
                    "support": n / len(X) if len(X) else np.nan,
                    "terms": linear,
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"] = "numeric",
    ) -> pd.DataFrame:
        if type != "numeric":
            raise ValueError(f"cubist_rules supports only type='numeric', got type='{type}'.")
        X = _prepare_X(molded.predictors)
        names = fit.fit_data["feature_names"]
        missing = [c for c in names if c not in X.columns]
        if missing:
            raise ValueError(f"New data is missing predictor columns: {missing}")
        X_safe = X[names].copy()
        X_safe.columns = list(fit.fit_data["name_map"].keys())
        pred = np.asarray(fit.fit_data["model"].predict(X_safe), dtype=float)
        return pd.DataFrame({".pred": pred})

    # ------------------------------------------------------------------
    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""

        y_train = np.asarray(fit.fit_data["y_train"], dtype=float)
        fitted = np.asarray(fit.fit_data["fitted"], dtype=float)
        frames = [
            pd.DataFrame(
                {
                    "actuals": y_train,
                    "fitted": fitted,
                    "forecast": fitted,
                    "residuals": y_train - fitted,
                    "split": "train",
                }
            )
        ]
        test_actuals = test_pred = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            outcome_col = fit.evaluation_data["outcome_col"]
            test_actuals = np.asarray(test_data[outcome_col].values, dtype=float)
            test_pred = np.asarray(
                fit.evaluation_data["test_predictions"][".pred"].values, dtype=float
            )
            frames.append(
                pd.DataFrame(
                    {
                        "actuals": test_actuals,
                        "fitted": test_pred,
                        "forecast": test_pred,
                        "residuals": test_actuals - test_pred,
                        "split": "test",
                    }
                )
            )
        outputs = pd.concat(frames, ignore_index=True)
        outputs["model"] = model_name
        outputs["model_group_name"] = group_name
        outputs["group"] = "global"

        try:
            from py_parsnip.utils import _infer_date_column

            orig = fit.fit_data.get("original_training_data")
            if orig is not None:
                date_col = _infer_date_column(orig, spec_date_col=None, fit_date_col=None)
                get = (
                    (lambda d: d.index.values)
                    if date_col == "__index__"
                    else (lambda d: d[date_col].values)
                )
                dates = get(orig)
                if "original_test_data" in fit.evaluation_data:
                    dates = np.concatenate([dates, get(fit.evaluation_data["original_test_data"])])
                if len(dates) == len(outputs):
                    outputs.insert(0, "date", dates)
        except (ValueError, ImportError, KeyError):
            pass

        # Coefficients: long rule table, one row per rule x linear term
        coef_rows = []
        for _, r in fit.fit_data["rules"].iterrows():
            for var, coef in r["terms"].items():
                coef_rows.append(
                    {
                        "committee": r["committee"],
                        "rule_id": r["rule_id"],
                        "rule": r["rule"],
                        "n": r["n"],
                        "variable": var,
                        "coefficient": coef,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )
        coefficients = pd.DataFrame(coef_rows)
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"

        stats_rows = []
        for k, v in calculate_engine_metrics(y_train, fitted).items():
            stats_rows.append({"metric": k, "value": v, "split": "train"})
        if test_actuals is not None and test_pred is not None:
            for k, v in calculate_engine_metrics(test_actuals, test_pred).items():
                stats_rows.append({"metric": k, "value": v, "split": "test"})
        model = fit.fit_data["model"]
        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {"metric": "formula", "value": getattr(blueprint, "formula", ""), "split": ""},
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "n_rules", "value": len(fit.fit_data["rules"]), "split": ""},
                {"metric": "committees", "value": int(model.n_committees_used_), "split": ""},
                {"metric": "neighbors", "value": int(model.neighbors or 0), "split": ""},
                {"metric": "n_features", "value": fit.fit_data["n_features"], "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data["n_obs"], "split": "train"},
            ]
        )
        stats = pd.DataFrame(stats_rows)
        stats["model"] = model_name
        stats["model_group_name"] = group_name
        stats["group"] = "global"
        return outputs, coefficients, stats
