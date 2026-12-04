"""capability_manifest is generated from the live engine registry."""

import json

from py_parsnip.engine_capabilities import UNSUPPORTED_PARAMS, capability_manifest
from py_parsnip.engine_registry import ENGINE_REGISTRY


def test_covers_every_registered_engine_exactly_once():
    rows = capability_manifest()
    pairs = [(r["model_type"], r["engine"]) for r in rows]
    assert len(pairs) == len(set(pairs))
    assert set(pairs) == set(ENGINE_REGISTRY)


def test_filters_by_model_type_and_engine():
    rows = capability_manifest("linear_reg")
    assert rows and {r["model_type"] for r in rows} == {"linear_reg"}
    one = capability_manifest("linear_reg", rows[0]["engine"])
    assert len(one) == 1
    assert capability_manifest("no_such_model") == []


def test_unsupported_params_come_from_the_matrix():
    row = capability_manifest("boost_tree", "catboost")[0]
    assert row["unsupported_params"] == sorted(UNSUPPORTED_PARAMS[("boost_tree", "catboost")])


def test_path_follows_fit_raw_and_rows_are_json_serialisable():
    for row in capability_manifest():
        cls = ENGINE_REGISTRY[(row["model_type"], row["engine"])]
        assert row["path"] == ("raw" if hasattr(cls, "fit_raw") else "standard")
    assert {r["path"] for r in capability_manifest()} == {"raw", "standard"}
    json.dumps(capability_manifest())
