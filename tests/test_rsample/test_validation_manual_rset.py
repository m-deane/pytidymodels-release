"""R-aligned initial validation splits, validation_set, and manual rsets.

Golden panel ``widget_orders``: 20 daily rows, order_id WO-001..WO-020,
region alternating north/south, date 2024-01-01 onward, orders 100..119.

Time split prop=(0.6, 0.2) is 12/4/4:
training WO-001..WO-012, validation WO-013..WO-016, testing WO-017..WO-020.

Random split seed 1353 (NumPy Generator) is locked below. Unstratified sampling
is one permutation then the rsample floors, so counts match R; the membership
is this library's RNG, not R's.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_rsample import (
    RSplit,
    Split,
    analysis,
    assessment,
    audit_resamples,
    initial_time_split,
    initial_validation_split,
    initial_validation_time_split,
    make_splits,
    manual_rset,
    validation,
    validation_set,
)
from py_rsample.validation_split import InitialValidationSplit


def widget_orders() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    return pd.DataFrame(
        {
            "order_id": [f"WO-{i:03d}" for i in range(1, 21)],
            "region": ["north" if i % 2 == 0 else "south" for i in range(20)],
            "date": dates,
            "orders": np.arange(100, 120),
        }
    )


TIME_TRAIN = [f"WO-{i:03d}" for i in range(1, 13)]
TIME_VAL = [f"WO-{i:03d}" for i in range(13, 17)]
TIME_TEST = [f"WO-{i:03d}" for i in range(17, 21)]

SEED_1353_TRAIN = [
    "WO-001",
    "WO-006",
    "WO-007",
    "WO-008",
    "WO-010",
    "WO-011",
    "WO-012",
    "WO-014",
    "WO-015",
    "WO-017",
    "WO-018",
    "WO-019",
]
SEED_1353_VAL = ["WO-005", "WO-009", "WO-016", "WO-020"]
SEED_1353_TEST = ["WO-002", "WO-003", "WO-004", "WO-013"]


def _ids(frame: pd.DataFrame) -> list:
    return frame["order_id"].tolist()


class TestInitialValidationTimeSplit:
    def test_golden_roles_and_repr(self):
        split = initial_validation_time_split(widget_orders(), prop=(0.6, 0.2), date_column="date")
        assert _ids(split.training()) == TIME_TRAIN
        assert _ids(split.validation()) == TIME_VAL
        assert _ids(split.testing()) == TIME_TEST
        assert repr(split) == "InitialValidationTimeSplit(<12/4/4/20>)"
        assert split.time_ordered is True

    def test_analysis_and_assessment_are_refused(self):
        split = initial_validation_time_split(widget_orders(), prop=(0.6, 0.2))
        with pytest.raises(ValueError, match="does not contain an analysis set"):
            split.analysis()
        with pytest.raises(ValueError, match="does not contain an analysis set"):
            analysis(split)
        with pytest.raises(ValueError, match="does not contain an assessment set"):
            split.assessment()
        with pytest.raises(ValueError, match="does not contain an assessment set"):
            assessment(split)

    def test_default_prop_is_sixty_twenty(self):
        split = initial_validation_time_split(widget_orders())
        assert (len(split.training()), len(split.validation()), len(split.testing())) == (12, 4, 4)

    def test_unsorted_date_column_raises(self):
        frame = widget_orders().iloc[::-1].reset_index(drop=True)
        with pytest.raises(ValueError, match="not sorted"):
            initial_validation_time_split(frame, prop=(0.6, 0.2), date_column="date")

    def test_empty_validation_warns(self):
        frame = widget_orders().iloc[:10].reset_index(drop=True)
        with pytest.warns(UserWarning, match="empty role"):
            split = initial_validation_time_split(frame, prop=(0.9, 0.05))
        assert (len(split.training()), len(split.validation()), len(split.testing())) == (9, 0, 1)


class TestInitialValidationSplit:
    def test_seed_1353_membership_is_stable(self):
        split = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=1353)
        assert _ids(split.training()) == SEED_1353_TRAIN
        assert _ids(split.validation()) == SEED_1353_VAL
        assert _ids(split.testing()) == SEED_1353_TEST
        assert repr(split) == "InitialValidationSplit(<12/4/4/20>)"

    def test_same_seed_reproduces_and_other_seed_differs(self):
        first = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=1353)
        second = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=1353)
        other = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=7)
        assert _ids(first.training()) == _ids(second.training())
        assert _ids(first.training()) != _ids(other.training())

    def test_roles_partition_the_frame(self):
        split = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=1353)
        seen = set(_ids(split.training()) + _ids(split.validation()) + _ids(split.testing()))
        assert seen == set(widget_orders()["order_id"])
        assert len(seen) == 20

    def test_strata_region_keeps_balance(self):
        split = initial_validation_split(widget_orders(), prop=(0.6, 0.2), strata="region", seed=1)
        for role in (split.training(), split.validation(), split.testing()):
            counts = role["region"].value_counts()
            assert counts["north"] == counts["south"]
        assert (len(split.training()), len(split.validation()), len(split.testing())) == (12, 4, 4)

    def test_numeric_strata_bins_quartiles(self):
        split = initial_validation_split(
            widget_orders(), prop=(0.6, 0.2), strata="orders", breaks=4, pool=0.01, seed=1
        )
        # 20 values, 4 quantile bins of 5: floor(5*0.6)=3, floor(2*0.2/0.4)=1, remainder 1.
        assert (len(split.training()), len(split.validation()), len(split.testing())) == (12, 4, 4)

    def test_pool_merges_rare_stratum(self):
        frame = widget_orders()
        labels = ["common"] * 18 + ["rare"] * 2
        frame = frame.assign(bucket=labels)
        merged = initial_validation_split(frame, prop=(0.6, 0.2), strata="bucket", pool=0.2, seed=1)
        kept = initial_validation_split(frame, prop=(0.6, 0.2), strata="bucket", pool=0.05, seed=1)
        assert (len(merged.training()), len(merged.validation()), len(merged.testing())) == (
            12,
            4,
            4,
        )
        assert (len(kept.training()), len(kept.validation()), len(kept.testing())) == (11, 4, 5)

    @pytest.mark.parametrize(
        "prop",
        [0.75, (0.6,), (0.0, 0.2), (0.6, 0.4), (np.nan, 0.2)],
    )
    def test_prop_errors(self, prop):
        with pytest.raises(ValueError):
            initial_validation_split(widget_orders(), prop=prop, seed=1)


class TestMakeSplitsAndManualRSet:
    def test_index_round_trip(self):
        data = widget_orders()
        split = make_splits({"analysis": [0, 1], "assessment": [2]}, data)
        assert split.analysis()["order_id"].tolist() == ["WO-001", "WO-002"]
        assert split.assessment()["order_id"].tolist() == ["WO-003"]
        assert isinstance(split, RSplit)

    def test_unsorted_indices_return_ascending_rows(self):
        data = widget_orders()
        split = make_splits({"analysis": [4, 0, 2], "assessment": [9, 7]}, data)
        assert split.analysis()["order_id"].tolist() == ["WO-001", "WO-003", "WO-005"]
        assert split.assessment()["order_id"].tolist() == ["WO-008", "WO-010"]

    def test_frame_round_trip_and_empty_assessment(self):
        data = widget_orders()
        analysis_frame = data.iloc[[0, 1]].reset_index(drop=True)
        assessment_frame = data.iloc[[5]].reset_index(drop=True)
        split = make_splits(analysis_frame, assessment=assessment_frame, split_class="hold")
        assert split.extra_class == "hold"
        assert split.analysis()["order_id"].tolist() == ["WO-001", "WO-002"]
        empty = make_splits(analysis_frame, assessment=assessment_frame.iloc[:0])
        assert len(empty.assessment()) == 0
        assert empty.analysis()["order_id"].tolist() == ["WO-001", "WO-002"]

    def test_overlap_out_of_bounds_duplicates_and_columns(self):
        data = widget_orders()
        with pytest.raises(ValueError, match="both analysis and assessment"):
            make_splits({"analysis": [0, 1], "assessment": [1]}, data)
        with pytest.raises(ValueError, match="Illegal"):
            make_splits({"analysis": [0], "assessment": [20]}, data)
        with pytest.raises(ValueError, match="duplicates"):
            make_splits({"analysis": [0, 0], "assessment": [1]}, data)
        other = data.rename(columns={"orders": "qty"})
        with pytest.raises(ValueError, match="same columns"):
            make_splits(data.iloc[:2], assessment=other.iloc[:1])
        with pytest.raises(ValueError, match="at least one row"):
            make_splits(data.iloc[:0], assessment=data.iloc[:1])

    def test_manual_rset_ids_and_rejections(self):
        data = widget_orders()
        one = make_splits({"analysis": [0, 1], "assessment": [2]}, data)
        two = make_splits({"analysis": [3], "assessment": [4, 5]}, data)
        rset = manual_rset([one, two], ids=["Fold01", "Fold02"])
        assert rset.ids == ["Fold01", "Fold02"]
        assert [split.split.id for split in rset] == ["Fold01", "Fold02"]
        assert len(rset[:1]) == 1
        with pytest.raises(TypeError, match="single string"):
            manual_rset([one], ids="Fold01")
        with pytest.raises(TypeError, match="single split"):
            manual_rset(one, ids=["Fold01"])
        with pytest.raises(ValueError, match="same length"):
            manual_rset([one, two], ids=["only"])

    def test_non_range_index_uses_positions(self):
        data = widget_orders()
        data.index = pd.date_range("2020-01-01", periods=20, freq="D")
        split = make_splits({"analysis": [0], "assessment": [19]}, data)
        assert split.analysis()["order_id"].tolist() == ["WO-001"]
        assert split.assessment()["order_id"].tolist() == ["WO-020"]


class TestValidationSet:
    def test_golden_excludes_test_and_audits_forward(self):
        split = initial_validation_time_split(widget_orders(), prop=(0.6, 0.2), date_column="date")
        rset = validation_set(split)
        inner = rset[0]
        assert _ids(inner.training()) == TIME_TRAIN
        assert _ids(inner.validation()) == TIME_VAL
        assert _ids(inner.testing()) == TIME_VAL
        assert _ids(inner.analysis()) == TIME_TRAIN
        assert _ids(assessment(inner)) == TIME_VAL
        stored = set(inner.split.data["order_id"])
        assert "WO-017" not in stored
        assert len(inner.split.data) == 16
        audit = audit_resamples(rset, date_column="date")
        assert audit.scheme == "forward"
        assert audit.ok

    def test_random_validation_set_audits_as_random(self):
        split = initial_validation_split(widget_orders(), prop=(0.6, 0.2), seed=1353)
        rset = validation_set(split)
        assert rset.time_ordered is False
        audit = audit_resamples(rset)
        assert audit.scheme == "random"
        assert audit.ok

    def test_two_way_split_is_rejected(self):
        two_way = initial_time_split(widget_orders(), prop=0.75)
        with pytest.raises(TypeError, match="InitialValidationSplit"):
            validation_set(two_way)
        with pytest.raises(TypeError):
            validation(two_way)

    def test_fit_resamples_assesses_validation_not_test(self):
        from py_parsnip import linear_reg
        from py_tune import fit_resamples
        from py_workflows import workflow
        from py_yardstick import rmse

        frame = widget_orders().assign(
            x=lambda d: d["orders"].astype(float), y=lambda d: d["orders"] * 2
        )
        split = initial_validation_time_split(frame, prop=(0.5, 0.3))
        assert (len(split.training()), len(split.validation()), len(split.testing())) == (10, 6, 4)
        rset = validation_set(split)
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        result = fit_resamples(wf, rset, metrics=[rmse], control={"save_pred": True}, n_jobs=1)
        preds = result.collect_predictions()
        assert len(preds) == 6
        metrics = result.collect_metrics()
        value_col = "mean" if "mean" in metrics.columns else "value"
        assert float(metrics.loc[metrics["metric"] == "rmse", value_col].iloc[0]) < 1e-6

    def test_manual_rset_two_folds_fit(self):
        from py_parsnip import linear_reg
        from py_tune import fit_resamples
        from py_workflows import workflow
        from py_yardstick import rmse

        frame = widget_orders().assign(
            x=lambda d: np.arange(len(d), dtype=float), y=lambda d: np.arange(len(d)) * 2.0
        )
        folds = [
            make_splits({"analysis": list(range(0, 10)), "assessment": list(range(10, 15))}, frame),
            make_splits({"analysis": list(range(5, 15)), "assessment": list(range(15, 20))}, frame),
        ]
        rset = manual_rset(folds, ids=["Fold01", "Fold02"])
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        result = fit_resamples(wf, rset, metrics=[rmse], n_jobs=1)
        metrics = result.collect_metrics()
        assert set(metrics[".resample"]) == {"Fold01", "Fold02"}
        assert (metrics.loc[metrics["metric"] == "rmse", "value"] < 1e-6).all()

    def test_tune_grid_on_validation_set(self):
        from py_parsnip import linear_reg
        from py_tune import fit_resamples, tune, tune_grid
        from py_workflows import workflow
        from py_yardstick import rmse

        frame = widget_orders().assign(
            x=lambda d: d["orders"].astype(float), y=lambda d: d["orders"] * 2.0
        )
        split = initial_validation_split(frame, prop=(0.5, 0.3), seed=1353)
        rset = validation_set(split)
        spec = linear_reg(penalty=tune(), mixture=0.0)
        wf = workflow().add_formula("y ~ x").add_model(spec)
        grid = pd.DataFrame({"penalty": [0.0, 0.1]})
        tuned = tune_grid(wf, rset, grid=grid, metrics=[rmse], n_jobs=1)
        metrics = tuned.collect_metrics()
        rmse_rows = metrics[metrics["metric"] == "rmse"]
        assert len(rmse_rows) == 2
        plain = fit_resamples(
            workflow().add_formula("y ~ x").add_model(linear_reg()),
            rset,
            metrics=[rmse],
            n_jobs=1,
        )
        assert not plain.collect_metrics().empty
        assert isinstance(split, InitialValidationSplit)


def test_module_validation_dispatches():
    split = initial_validation_time_split(widget_orders(), prop=(0.6, 0.2))
    assert _ids(validation(split)) == TIME_VAL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tiny = widget_orders().iloc[:3]
        assert isinstance(tiny, pd.DataFrame)


def test_split_constructor_still_accepts_one_argument():
    data = widget_orders()
    rs = RSplit(Split(data=data, in_id=np.array([0]), out_id=np.array([1]), id="a"))
    assert rs.extra_class is None
    assert rs.training()["order_id"].tolist() == ["WO-001"]
