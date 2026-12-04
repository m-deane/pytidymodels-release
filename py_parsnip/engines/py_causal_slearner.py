"""
py_causal engine for the slearner_reg model (S-Learner).

Wraps py_causal.meta_learners.SLearner. See ``_meta_learner_base`` for the
shared fit/predict/extract_outputs implementation and the treatment-column
contract.
"""

from typing import Any, Dict

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._meta_learner_base import MetaLearnerEngine


@register_engine("slearner_reg", "py_causal")
class PyCausalSLearnerEngine(MetaLearnerEngine):
    """py_causal engine for the S-Learner (single model, treatment as feature)."""

    model_type = "slearner_reg"
    model_class = "SLearner"

    def _make_learner(self, args: Dict[str, Any]):
        from py_causal.meta_learners import SLearner

        return SLearner(base_model=args.get("base_model"))
