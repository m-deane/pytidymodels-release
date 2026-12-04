"""
py_causal engine for the xlearner_reg model (X-Learner).

Wraps py_causal.meta_learners.XLearner. See ``_meta_learner_base`` for the
shared fit/predict/extract_outputs implementation and the treatment-column
contract.
"""

from typing import Any, Dict

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._meta_learner_base import MetaLearnerEngine


@register_engine("xlearner_reg", "py_causal")
class PyCausalXLearnerEngine(MetaLearnerEngine):
    """py_causal engine for the X-Learner (cross-learner with propensity weights)."""

    model_type = "xlearner_reg"
    model_class = "XLearner"

    def _make_learner(self, args: Dict[str, Any]):
        from py_causal.meta_learners import XLearner

        return XLearner(base_model=args.get("base_model"))
