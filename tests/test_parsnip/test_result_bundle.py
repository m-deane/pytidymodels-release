"""R-N16': portable three-DataFrame result bundle (not py_mlflow.load_bundle)."""

import datetime
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, load_result_bundle, save_result_bundle
from py_workflows import workflow


def test_result_bundle_round_trip(tmp_path: Path):
    outputs = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "actuals": [1.0, 2.0, 3.0],
            "fitted": [1.1, 1.9, 3.2],
        }
    )
    coefficients = pd.DataFrame({"variable": ["x1"], "coefficient": [0.5]})
    stats = pd.DataFrame({"metric": ["rmse"], "value": [0.1], "split": ["train"]})
    dest = save_result_bundle(outputs, coefficients, stats, tmp_path / "bundle")
    out2, coef2, stats2, processed = load_result_bundle(dest)
    assert processed is None
    pd.testing.assert_frame_equal(out2, outputs, check_dtype=False)
    pd.testing.assert_frame_equal(coef2, coefficients, check_dtype=False)
    pd.testing.assert_frame_equal(stats2, stats, check_dtype=False)
    assert pd.api.types.is_datetime64_any_dtype(out2["date"])


# --- Regression: lossless round trip (empty strings, mixed object columns) ---

_GAS_CSV = (
    Path(__file__).resolve().parents[2] / "_md" / "__data" / "european_gas_demand_weather_data.csv"
)


@pytest.fixture(scope="module")
def gas_fit_frames():
    """Real ungrouped linear_reg fit on the German gas series (textbook ch32 §32.10)."""
    gas = pd.read_csv(_GAS_CSV, parse_dates=["date"])
    de = gas[(gas["country"] == "Germany") & (gas["date"] >= "2021-01-01")].reset_index(drop=True)
    train, test = de[de["date"] < "2023-01-01"], de[de["date"] >= "2023-01-01"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wf_fit = (
            workflow()
            .add_formula("gas_demand ~ temperature + wind_speed")
            .add_model(linear_reg())
            .fit(train)
            .evaluate(test, inplace=False)
        )
        outputs, coefs, stats = wf_fit.extract_outputs()
    return outputs.reset_index(drop=True), coefs, stats, de


def test_real_fit_round_trip_is_exact(gas_fit_frames, tmp_path: Path):
    outputs, coefs, stats, de = gas_fit_frames
    # The ungrouped fit carries "" in model_group_name: the value that used to become NaN.
    assert (outputs["model_group_name"] == "").all()
    dest = save_result_bundle(outputs, coefs, stats, tmp_path / "gas", processed_data=de)
    out2, coefs2, stats2, de2 = load_result_bundle(dest)

    pd.testing.assert_frame_equal(out2, outputs)
    pd.testing.assert_frame_equal(coefs2, coefs)
    pd.testing.assert_frame_equal(stats2, stats)
    pd.testing.assert_frame_equal(de2, de)

    for frame in (out2, coefs2, stats2):
        assert frame["model_group_name"].tolist() == [""] * len(frame)
        assert frame["model_group_name"].notna().all()


def test_mixed_object_value_column_keeps_cell_types(gas_fit_frames, tmp_path: Path):
    outputs, coefs, stats, _ = gas_fit_frames
    dest = save_result_bundle(outputs, coefs, stats, tmp_path / "gas")
    _, _, stats2, _ = load_result_bundle(dest)
    got = dict(zip(stats2["metric"] + "/" + stats2["split"], stats2["value"]))
    want = dict(zip(stats["metric"] + "/" + stats["split"], stats["value"]))
    assert got.keys() == want.keys()
    for key, value in want.items():
        assert type(got[key]) is type(value) or (
            isinstance(value, (float, np.floating)) and isinstance(got[key], float)
        ), key
        assert got[key] == value, key
    assert got["inference_available/"] is True
    assert got["formula/"] == "gas_demand ~ temperature + wind_speed"
    assert isinstance(got["n_obs_train/train"], int)


def test_empty_string_and_missing_stay_distinct(tmp_path: Path):
    outputs = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "label": ["", np.nan, "a", "", "NA"],
            "mixed": ["", None, 1.5, True, "x"],
            "n": pd.array([1, 2, 3, 4, 5], dtype="int64"),
            "f": [1.0, np.nan, 3.0, 4.0, 5.0],
            "s": pd.array(["", None, "b", "c", "d"], dtype="string"),
        }
    )
    coefficients = pd.DataFrame({"variable": ["x1", ""], "coefficient": [0.5, np.nan]})
    stats = pd.DataFrame({"metric": ["rmse"], "value": [0.1], "split": [""]})
    dest = save_result_bundle(outputs, coefficients, stats, tmp_path / "b")
    out2, coef2, stats2, _ = load_result_bundle(dest)
    pd.testing.assert_frame_equal(out2, outputs)
    pd.testing.assert_frame_equal(coef2, coefficients)
    pd.testing.assert_frame_equal(stats2, stats)
    assert out2["label"].tolist()[0] == "" and pd.isna(out2["label"].tolist()[1])
    assert out2["label"].tolist()[4] == "NA"
    assert out2["mixed"].tolist()[1] is None


def test_bundle_without_schema_still_loads(gas_fit_frames, tmp_path: Path):
    """A bundle written by the pre-schema code (CSV + datetime_columns only) still reads."""
    outputs, coefs, stats, _ = gas_fit_frames
    dest = tmp_path / "old"
    dest.mkdir()
    outputs.to_csv(dest / "outputs.csv", index=False)
    coefs.to_csv(dest / "coefficients.csv", index=False)
    stats.to_csv(dest / "stats.csv", index=False)
    meta = {"datetime_columns": {"outputs": ["date"], "coefficients": [], "stats": []}}
    (dest / "bundle_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    out2, coefs2, stats2, processed = load_result_bundle(dest)
    assert processed is None
    assert out2.shape == outputs.shape and coefs2.shape == coefs.shape
    assert pd.api.types.is_datetime64_any_dtype(out2["date"])
    # Old bundles cannot distinguish "" from missing: they read as before (NaN).
    assert out2["model_group_name"].isna().all()
    np.testing.assert_allclose(out2["fitted"].to_numpy(), outputs["fitted"].to_numpy())


# --- Regression: duplicate labels, categoricals, date objects, non-str labels ---


def _round_trip(tmp_path: Path, df: pd.DataFrame, name: str) -> pd.DataFrame:
    dest = save_result_bundle(df, df.iloc[:0], df.iloc[:0], tmp_path / name, processed_data=df)
    out2, coef2, stats2, processed = load_result_bundle(dest)
    pd.testing.assert_frame_equal(out2, df)
    pd.testing.assert_frame_equal(coef2, df.iloc[:0])
    pd.testing.assert_frame_equal(stats2, df.iloc[:0])
    pd.testing.assert_frame_equal(processed, df)
    return out2


def test_duplicate_column_labels_round_trip(tmp_path: Path):
    df = pd.DataFrame([["", 1.0], ["a", 2.0]], columns=["x", "x"])
    out2 = _round_trip(tmp_path, df, "dup")
    assert list(out2.columns) == ["x", "x"]
    assert out2.iloc[:, 0].tolist() == ["", "a"]


def test_categorical_keeps_empty_string_category(tmp_path: Path):
    df = pd.DataFrame(
        {
            "g": pd.Categorical(["", "a", "", "b", "a"]),
            "o": pd.Categorical(["b", None, "", "a", "b"], categories=["b", "", "a"], ordered=True),
            "f": pd.Categorical([1.5, 2.0, None, 1.5, 2.0]),
            "amb": pd.Categorical([1, "1", None, 1, "1"], categories=[1, "1"]),
        }
    )
    out2 = _round_trip(tmp_path, df, "cat")
    assert out2["g"].tolist() == ["", "a", "", "b", "a"]
    assert list(out2["g"].cat.categories) == ["", "a", "b"]
    assert list(out2["o"].cat.categories) == ["b", "", "a"] and out2["o"].cat.ordered
    assert pd.isna(out2["o"].tolist()[1]) and out2["o"].tolist()[2] == ""
    assert out2["amb"].tolist()[:2] == [1, "1"]


def test_object_date_cells_keep_their_type(tmp_path: Path):
    gas = pd.read_csv(_GAS_CSV, parse_dates=["date"])
    head = gas[gas["country"] == "Germany"].head(5).reset_index(drop=True)
    df = pd.DataFrame(
        {
            "date": [d.date() for d in head["date"]],
            # Mixed time zones keep this an object column of pd.Timestamp cells.
            "stamp": [
                d.tz_localize("Europe/Berlin" if i % 2 else "US/Eastern")
                for i, d in enumerate(head["date"])
            ],
            "when": pd.Series([d.to_pydatetime() for d in head["date"]], dtype=object),
            "gas_demand": head["gas_demand"],
        }
    )
    df.loc[2, "stamp"] = None
    assert (df[["date", "stamp", "when"]].dtypes == object).all()
    out2 = _round_trip(tmp_path, df, "dates")
    assert [type(v) for v in out2["date"]] == [type(v) for v in df["date"]]
    assert type(out2["date"][0]) is datetime.date
    assert isinstance(out2["stamp"][0], pd.Timestamp) and out2["stamp"][2] is None
    assert type(out2["when"][0]) is datetime.datetime


def test_non_string_column_labels_round_trip(tmp_path: Path):
    out2 = _round_trip(tmp_path, pd.DataFrame(np.arange(6).reshape(3, 2)), "intlabels")
    assert list(out2.columns) == [0, 1]
    df = pd.DataFrame({1: ["a", ""], "b": [1, 2], 2.5: [True, False]})
    out2 = _round_trip(tmp_path, df, "mixedlabels")
    assert list(out2.columns) == [1, "b", 2.5]
    assert out2[1].tolist() == ["a", ""]
