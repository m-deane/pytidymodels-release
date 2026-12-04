"""
py_causal engine for the rlearner_reg model (R-Learner).

Wraps py_causal.meta_learners.RLearner. See ``_meta_learner_base`` for the
shared fit/predict/extract_outputs implementation and the treatment-column
contract.
"""

from typing import Any, Dict

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._meta_learner_base import MetaLearnerEngine


@register_engine("rlearner_reg", "py_causal")
class PyCausalRLearnerEngine(MetaLearnerEngine):
    """py_causal engine for the R-Learner (orthogonal Robinson-style learner)."""

    model_type = "rlearner_reg"
    model_class = "RLearner"

    def _make_learner(self, args: Dict[str, Any]):
        from py_causal.meta_learners import RLearner

        return RLearner(
            base_model=args.get("base_model"),
            n_folds=args.get("n_folds", 2),
            propensity_clip=args.get("propensity_clip", 0.01),
        )
