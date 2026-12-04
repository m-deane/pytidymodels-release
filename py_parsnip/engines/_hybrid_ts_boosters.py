"""
Shared stage-2 residual boosters for the LightGBM / CatBoost variants of the
``arima_boost`` (incl. auto-ARIMA) and ``prophet_boost`` hybrid engines.

The XGBoost engines (``hybrid_arima_xgboost``, ``hybrid_auto_arima_xgboost``,
``hybrid_prophet_xgboost``) remain the reference implementations. The LightGBM /
CatBoost engines subclass them and swap only the stage-2 regressor that is fit on
the base model's residuals; prediction and output extraction are inherited, since
they only call ``.predict()`` on the stored booster.

Parameter mapping (parsnip -> backend):

=================  =======================  ======================
parsnip arg        LightGBM (LGBMRegressor)  CatBoost
=================  =======================  ======================
trees              n_estimators             iterations
tree_depth         max_depth                depth
learn_rate         learning_rate            learning_rate
min_n              min_child_samples        min_data_in_leaf
loss_reduction     min_split_gain           (not supported; ignored)
sample_size        subsample (+freq=1)      subsample
mtry               colsample_bytree         rsm
=================  =======================  ======================
"""

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

# Engine-name suffix -> short prefix used in stats/coefficients/output column names.
BOOSTER_PREFIX = {"lightgbm": "lgbm", "catboost": "catboost"}


def _build_lightgbm_params(args: Mapping[str, Any], seed: Optional[int]) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "n_estimators": args.get("trees"),
        "max_depth": args.get("tree_depth"),
        "learning_rate": args.get("learn_rate"),
        "min_child_samples": args.get("min_n"),
        "min_split_gain": args.get("loss_reduction"),
        "subsample": args.get("sample_size"),
        "colsample_bytree": args.get("mtry"),
        "random_state": seed,
        "verbose": -1,
    }
    params = {k: v for k, v in params.items() if v is not None or k in ("random_state", "verbose")}
    if "min_child_samples" in params:
        params["min_child_samples"] = int(params["min_child_samples"])
    if "max_depth" in params:
        params["max_depth"] = int(params["max_depth"])
    if "n_estimators" in params:
        params["n_estimators"] = int(params["n_estimators"])
    # LightGBM only applies row subsampling (bagging) when subsample_freq > 0.
    if params.get("subsample") is not None and params["subsample"] < 1.0:
        params["subsample_freq"] = 1
    return params


def _build_catboost_params(args: Mapping[str, Any], seed: Optional[int]) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "iterations": args.get("trees"),
        "depth": args.get("tree_depth"),
        "learning_rate": args.get("learn_rate"),
        "min_data_in_leaf": args.get("min_n"),
        "subsample": args.get("sample_size"),
        "rsm": args.get("mtry"),
        "random_seed": seed if seed is not None else 42,
        "verbose": 0,
        "allow_writing_files": False,
    }
    params = {
        k: v
        for k, v in params.items()
        if v is not None or k in ("random_seed", "verbose", "allow_writing_files")
    }
    for key in ("iterations", "depth", "min_data_in_leaf"):
        if key in params:
            params[key] = int(params[key])
    # CatBoost requires depth >= 1.
    if "depth" in params:
        params["depth"] = max(1, params["depth"])
    # loss_reduction has no CatBoost equivalent and is intentionally not passed.
    return params


def build_booster_params(
    booster: str, args: Mapping[str, Any], seed: Optional[int]
) -> Dict[str, Any]:
    """Map parsnip boosting args onto backend constructor kwargs."""
    if booster == "lightgbm":
        return _build_lightgbm_params(args, seed)
    if booster == "catboost":
        return _build_catboost_params(args, seed)
    raise ValueError(f"Unknown residual booster '{booster}'. Use 'lightgbm' or 'catboost'.")


def fit_residual_booster(
    booster: str,
    args: Mapping[str, Any],
    X_boost: np.ndarray,
    y_boost: np.ndarray,
    seed: Optional[int],
    early_stopping: bool = False,
    thread_params: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any], np.ndarray]:
    """
    Fit a LightGBM or CatBoost regressor on base-model residuals.

    Args:
        booster: ``"lightgbm"`` or ``"catboost"``.
        args: Resolved ``spec.args`` (the central default resolver has already
            filled unset knobs with conservative values).
        X_boost: Stage-2 feature matrix.
        y_boost: Base-model residuals (stage-2 target).
        seed: Random seed (None -> backend default / 42 for CatBoost).
        early_stopping: When True and ``args["stop_iter"]`` > 0, hold out the last
            20% of rows (time-ordered) as the early-stopping eval set. Mirrors the
            XGBoost engine of the same base model.
        thread_params: Backend thread setting from ``Engine.apply_ensemble_n_jobs``
            (LightGBM ``num_threads``, CatBoost ``thread_count``), so the booster
            runs on one thread inside an outer worker pool.

    Returns:
        ``(fitted_model, params, in_sample_predictions)``
    """
    X_boost = np.asarray(X_boost)
    y_boost = np.asarray(y_boost, dtype=float)
    params = build_booster_params(booster, args, seed)
    if thread_params:
        params.update(thread_params)

    stop_iter = int(args.get("stop_iter", 0) or 0) if early_stopping else 0
    use_es = stop_iter > 0 and len(y_boost) > 10
    split_idx = max(1, int(len(y_boost) * 0.8))

    if booster == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:  # pragma: no cover - lightgbm is a core dependency
            raise ImportError(
                "LightGBM residual booster requires 'lightgbm'. Install with: pip install lightgbm"
            ) from exc

        model = LGBMRegressor(**params)
        if use_es:
            import lightgbm as lgb

            model.fit(
                X_boost[:split_idx],
                y_boost[:split_idx],
                eval_set=[(X_boost[split_idx:], y_boost[split_idx:])],
                callbacks=[lgb.early_stopping(stop_iter, verbose=False)],
            )
        else:
            model.fit(X_boost, y_boost)
    else:
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:  # pragma: no cover - catboost is a core dependency
            raise ImportError(
                "CatBoost residual booster requires 'catboost'. Install with: pip install catboost"
            ) from exc

        model = CatBoostRegressor(**params)
        if use_es:
            model.fit(
                X_boost[:split_idx],
                y_boost[:split_idx],
                eval_set=(X_boost[split_idx:], y_boost[split_idx:]),
                early_stopping_rounds=stop_iter,
            )
        else:
            model.fit(X_boost, y_boost)

    if use_es:
        params = {**params, "early_stopping_rounds": stop_iter}

    fitted = np.asarray(model.predict(X_boost), dtype=float)
    return model, params, fitted


def relabel_outputs(
    booster: str,
    engine_name: str,
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Rename the inherited XGBoost-labelled columns/metrics to the actual booster.

    The parent XGBoost engines label stage-2 artefacts ``xgb_*``. For the
    LightGBM/CatBoost subclasses those labels are rewritten to ``lgbm_*`` /
    ``catboost_*`` so the three-DataFrame output reports the backend truthfully.
    """
    prefix = BOOSTER_PREFIX[booster]
    outputs = outputs.rename(columns={"xgb_fitted": f"{prefix}_fitted"})

    def _swap(val: Any) -> Any:
        if isinstance(val, str) and val.startswith("xgb_"):
            return f"{prefix}_" + val[len("xgb_") :]
        return val

    if "variable" in coefficients.columns:
        coefficients = coefficients.assign(variable=coefficients["variable"].map(_swap))
    if "metric" in stats.columns:
        stats = stats.assign(metric=stats["metric"].map(_swap))
        is_engine = stats["metric"] == "engine"
        if is_engine.any():
            stats = stats.copy()
            stats.loc[is_engine, "value"] = engine_name
        else:
            stats = pd.concat(
                [stats, pd.DataFrame([{"metric": "engine", "value": engine_name, "split": ""}])],
                ignore_index=True,
            )
    return outputs, coefficients, stats
