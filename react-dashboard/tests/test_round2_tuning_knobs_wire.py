"""Round-2: the new tuning knobs travel request dict -> Pydantic TuningConfig ->
model_dump -> tune_dispatch.build_*_control -> py_tune Control objects."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from api.routes.workflow import TuningConfig  # noqa: E402
from services.executor.tune_dispatch import (  # noqa: E402
    build_bayes_control,
    build_genetic_control,
    build_sim_anneal_control,
)

NEW_KEYS = {
    "bayes_n_initial": 8,
    "bayes_acquisition": "ucb",
    "bayes_kappa": 1.5,
    "bayes_xi": 0.05,
    "bayes_no_improve": 4,
    "sim_anneal_restart_after": 7,
    "sim_anneal_initial_temp": 2.5,
    "sim_anneal_cooling_schedule": "linear",
    "genetic_no_improve": 6,
    "genetic_tournament_size": 5,
    "genetic_blend_alpha": 0.3,
    "genetic_mutation_scale": 0.4,
}


def _wire(**extra):
    return TuningConfig(method="tune_bayes", **extra).model_dump()


def test_pydantic_keeps_every_new_knob():
    dumped = _wire(**NEW_KEYS)
    for k, v in NEW_KEYS.items():
        assert dumped[k] == v, k


def test_pydantic_defaults_are_unset_not_invented():
    dumped = _wire()
    for k in NEW_KEYS:
        assert dumped[k] is None, k


def test_bayes_request_reaches_control():
    c = build_bayes_control(_wire(**NEW_KEYS), 12)
    assert (c.n_initial, c.n_iter, c.acquisition, c.kappa, c.xi, c.no_improve) == (8, 12, "ucb", 1.5, 0.05, 4)


def test_sim_anneal_request_reaches_control():
    c = build_sim_anneal_control(_wire(**NEW_KEYS), 30, 0.9)
    assert (c.restart_after, c.initial_temp, c.cooling_schedule) == (7, 2.5, "linear")
    assert c.max_iter == 30 and c.cooling_rate == 0.9


def test_genetic_request_reaches_control():
    c = build_genetic_control(_wire(**NEW_KEYS), False)
    assert (c.no_improve, c.tournament_size, c.blend_alpha, c.mutation_scale) == (6, 5, 0.3, 0.4)


def test_absent_knobs_give_library_defaults():
    from py_tune.bayes import BayesControl
    from py_tune.genetic import GeneticControl

    w = _wire()
    b, d = build_bayes_control(w, 25), BayesControl()
    assert (b.n_initial, b.acquisition, b.kappa, b.xi, b.no_improve) == (
        d.n_initial, d.acquisition, d.kappa, d.xi, d.no_improve)
    g, gd = build_genetic_control(w, False), GeneticControl()
    assert (g.no_improve, g.tournament_size, g.blend_alpha, g.mutation_scale) == (
        gd.no_improve, gd.tournament_size, gd.blend_alpha, gd.mutation_scale)


def test_legacy_restart_flag_still_works_without_restart_after():
    assert build_sim_anneal_control(_wire(sim_anneal_restart=True), 30, 0.9).restart_after == 10
    assert build_sim_anneal_control(_wire(sim_anneal_restart=False), 30, 0.9).restart_after is None
