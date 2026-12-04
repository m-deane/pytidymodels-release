"""FEAT-CAP: /models/{type}/params?engine= filters unsupported knobs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


@pytest.mark.asyncio
async def test_boost_tree_catboost_params_omit_unsupported():
    from api.routes.models import get_model_params

    params = await get_model_params("boost_tree", engine="catboost")
    names = {p.name for p in params}
    assert "reg_alpha" not in names
    assert "loss_reduction" not in names
    assert "trees" in names

    xgb = await get_model_params("boost_tree", engine="xgboost")
    xgb_names = {p.name for p in xgb}
    assert "reg_alpha" in xgb_names
    assert "loss_reduction" in xgb_names
