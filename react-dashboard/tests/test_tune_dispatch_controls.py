"""Control pass-through for the tuning dispatch (report rows 18 and 21).

Each ``build_*_control`` helper in ``services.executor.tune_dispatch`` turns the
wire-level ``tuning_config`` dict into a py_tune Control dataclass. Unset keys
must fall back to the library defaults, set keys must reach the dataclass.
"""

import sys
from dataclasses import fields
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from services.executor import tune_dispatch as td  # noqa: E402

from py_tune.bayes import BayesControl  # noqa: E402
from py_tune.genetic import GeneticControl  # noqa: E402
from py_tune.racing import RaceControl  # noqa: E402
from py_tune.sim_anneal import SimAnnealControl  # noqa: E402


class TestBayesControl:
    def test_defaults_match_library(self):
        c = td.build_bayes_control({}, n_iter=25)
        d = BayesControl()
        for f in ("n_initial", "acquisition", "kappa", "xi", "no_improve", "n_iter"):
            assert getattr(c, f) == getattr(d, f)

    def test_all_knobs_pass_through(self):
        c = td.build_bayes_control(
            {
                "bayes_n_initial": 9,
                "bayes_acquisition": "ucb",
                "bayes_kappa": 1.5,
                "bayes_xi": 0.05,
                "bayes_no_improve": 4,
            },
            n_iter=12,
        )
        assert (c.n_initial, c.acquisition, c.kappa, c.xi, c.no_improve, c.n_iter) == (
            9, "ucb", 1.5, 0.05, 4, 12,
        )

    def test_invalid_acquisition_raises(self):
        with pytest.raises(ValueError):
            td.build_bayes_control({"bayes_acquisition": "nope"}, n_iter=10)


class TestSimAnnealControl:
    def test_defaults_keep_legacy_restart_behaviour(self):
        c = td.build_sim_anneal_control({}, max_iter=50, cooling_rate=0.9)
        assert c.restart_after == 10  # legacy sim_anneal_restart=True default
        assert c.initial_temp == SimAnnealControl().initial_temp
        assert c.cooling_schedule == SimAnnealControl().cooling_schedule
        assert c.no_improve == SimAnnealControl().no_improve

    def test_restart_false_disables_restart(self):
        c = td.build_sim_anneal_control({"sim_anneal_restart": False}, max_iter=50, cooling_rate=0.9)
        assert c.restart_after is None

    def test_explicit_restart_after_wins(self):
        c = td.build_sim_anneal_control(
            {"sim_anneal_restart": True, "sim_anneal_restart_after": 7}, max_iter=50, cooling_rate=0.9
        )
        assert c.restart_after == 7

    def test_all_knobs_pass_through(self):
        c = td.build_sim_anneal_control(
            {
                "sim_anneal_initial_temp": 2.5,
                "sim_anneal_cooling_schedule": "linear",
                "sim_anneal_no_improve": 6,
            },
            max_iter=30,
            cooling_rate=0.5,
        )
        assert (c.initial_temp, c.cooling_schedule, c.no_improve, c.max_iter, c.cooling_rate) == (
            2.5, "linear", 6, 30, 0.5,
        )


class TestGeneticControl:
    def _base(self, cfg):
        return td.build_genetic_control(cfg, verbose=False)

    def test_defaults_match_library(self):
        c = self._base({})
        d = GeneticControl()
        for f in fields(GeneticControl):
            if f.name in ("verbose", "save_pred", "save_workflow"):
                continue
            assert getattr(c, f.name) == getattr(d, f.name), f.name

    def test_all_knobs_pass_through(self):
        c = self._base(
            {
                "genetic_population_size": 20,
                "max_iterations": 8,
                "genetic_no_improve": 3,
                "genetic_tournament_size": 4,
                "genetic_blend_alpha": 0.3,
                "genetic_mutation_scale": 0.4,
                "genetic_crossover": "blend",
            }
        )
        assert (c.population_size, c.n_generations, c.no_improve) == (20, 8, 3)
        assert (c.tournament_size, c.blend_alpha, c.mutation_scale) == (4, 0.3, 0.4)
        assert c.crossover_method == "blend"


class TestRaceControl:
    def test_anova_uses_confidence_as_alpha(self):
        c = td.build_race_control(burn_in=3, alpha=0.1)
        assert isinstance(c, RaceControl) and c.alpha == 0.1

    def test_win_loss_margin_key_is_the_significance_level(self):
        """RaceControl has no margin field: race_min_margin IS alpha."""
        assert "margin" not in {f.name for f in fields(RaceControl)}
        c = td.build_win_loss_race_control({"race_min_margin": 0.2}, burn_in=3)
        assert c.alpha == 0.2

    def test_win_loss_default(self):
        assert td.build_win_loss_race_control({}, burn_in=3).alpha == 0.05


class TestPrimaryMetricResolution:
    """Row 21: only metrics the backend registry resolves may be offered."""

    def test_wape_resolves_and_builds_a_metric_set(self):
        from services.metric_registry import create_metric_set_from_names, normalize_metric_name

        assert normalize_metric_name("wape") == "wape"
        assert create_metric_set_from_names(["wape", "rmse"]) is not None

    @pytest.mark.parametrize("name", ["bias"])
    def test_not_resolvable_by_name_so_not_offered(self, name):
        from services.metric_registry import normalize_metric_name

        assert normalize_metric_name(name) is None
