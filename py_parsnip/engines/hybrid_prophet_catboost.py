"""
Hybrid Prophet + CatBoost engine.

Stage 1 fits Prophet; stage 2 fits ``catboost.CatBoostRegressor`` on the
stage-1 residuals. Shares the stage-1 implementation with
``hybrid_prophet_lightgbm`` (see that module and ``_hybrid_ts_boosters``).
"""

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.hybrid_prophet_lightgbm import _HybridProphetAltBoostEngine


@register_engine("prophet_boost", "hybrid_prophet_catboost")
class HybridProphetCatBoostEngine(_HybridProphetAltBoostEngine):
    """
    Hybrid Prophet + CatBoost engine.

    Parameter mapping (stage 2, ``catboost.CatBoostRegressor``):
    trees -> iterations, tree_depth -> depth, learn_rate -> learning_rate,
    min_n -> min_data_in_leaf, sample_size -> subsample, mtry -> rsm.
    loss_reduction has no CatBoost equivalent and is ignored.
    """

    _booster = "catboost"
    _engine_name = "hybrid_prophet_catboost"
