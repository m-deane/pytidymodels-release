"""Cross-sectional GAM smoothing default. AC-14.

With no date frequency, unset ``gen_additive_mod`` ``adjust_deg_free`` resolves
to 10. A yearly series stays at 3, including the acceptance check's series
(``freq="YS"``, ``n_obs=20``), which is the first yearly long count.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip.utils.default_params import resolve_default_params


def test_cross_section_adjust_deg_free_is_10():
    for n_obs in (None, 40, 80, 250):
        resolved = resolve_default_params("gen_additive_mod", "pygam", {}, freq=None, n_obs=n_obs)
        assert resolved["adjust_deg_free"] == 10


def test_yearly_short_adjust_deg_free_stays_3():
    short = resolve_default_params("gen_additive_mod", "pygam", {}, freq="YS", n_obs=8)
    medium = resolve_default_params("gen_additive_mod", "pygam", {}, freq="YS", n_obs=19)
    assert short["adjust_deg_free"] == 3
    assert medium["adjust_deg_free"] == 3


def test_yearly_acceptance_series_stays_3():
    # n_obs=20 is the first yearly long count (medium cut is exclusive) and the
    # series the acceptance check names. Longer yearly series share that cell.
    boundary = resolve_default_params("gen_additive_mod", "pygam", {}, freq="YS", n_obs=20)
    longer = resolve_default_params("gen_additive_mod", "pygam", {}, freq="YS", n_obs=40)
    assert boundary["adjust_deg_free"] == 3
    assert longer["adjust_deg_free"] == 3


def test_explicit_adjust_deg_free_is_kept_without_a_date_frequency():
    resolved = resolve_default_params(
        "gen_additive_mod", "pygam", {"adjust_deg_free": 7}, freq=None, n_obs=80
    )
    assert resolved["adjust_deg_free"] == 7


def test_dated_gam_schedule_is_unchanged():
    daily = resolve_default_params("gen_additive_mod", "pygam", {}, freq="D", n_obs=800)
    monthly = resolve_default_params("gen_additive_mod", "pygam", {}, freq="MS", n_obs=24)
    assert daily["adjust_deg_free"] == 10
    assert daily["select_features"] is False
    assert monthly["adjust_deg_free"] == 3
    assert monthly["select_features"] is True


def test_other_models_keep_the_unknown_frequency_fallback():
    resolved = resolve_default_params("svm_rbf", "sklearn", {}, freq=None, n_obs=None)
    assert resolved["cost"] == 0.1


def test_cross_section_fit_records_adjust_deg_free_10():
    pytest.importorskip("pygam")
    from py_parsnip import gen_additive_mod

    x = np.linspace(0.0, 1.0, 40)
    data = pd.DataFrame({"y": 1.0 + 2.0 * x, "x": x})
    fit = gen_additive_mod().fit(data, "y ~ x")
    assert fit.spec.args["adjust_deg_free"] == 10
