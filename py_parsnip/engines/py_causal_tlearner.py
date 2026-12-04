"""
py_causal engine for the tlearner_reg model (T-Learner).

Wraps py_causal.meta_learners.TLearner. See ``_meta_learner_base`` for the
shared fit/predict/extract_outputs implementation and the treatment-column
contract.
"""

from typing import Any, Dict

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._meta_learner_base import MetaLearnerEngine


@register_engine("tlearner_reg", "py_causal")
class PyCausalTLearnerEngine(MetaLearnerEngine):
    """py_causal engine for the T-Learner (separate treated/control models)."""

    model_type = "tlearner_reg"
    model_class = "TLearner"

    def _make_learner(self, args: Dict[str, Any]):
        from py_causal.meta_learners import TLearner

        return TLearner(base_model=args.get("base_model"))
