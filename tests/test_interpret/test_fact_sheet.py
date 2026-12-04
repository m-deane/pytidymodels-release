"""shap_fact_sheet on exact SHAP values of a real linear model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from py_interpret import shap_fact_sheet


def _linear_shap_frame(n=200, seed=0):
    """Exact SHAP for a linear model: coef_j * (x_j - mean_j), long format."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {"big": rng.normal(size=n), "neg": rng.normal(size=n), "tiny": rng.normal(size=n)}
    )
    y = 4.0 * X["big"] - 2.0 * X["neg"] + 0.1 * X["tiny"] + rng.normal(scale=0.1, size=n)
    model = LinearRegression().fit(X, y)
    shap = (X - X.mean()) * model.coef_
    base = float(model.predict(X).mean())
    pred = model.predict(X)
    rows = []
    for i in range(n):
        for col in X.columns:
            rows.append(
                {
                    "observation_id": i,
                    "variable": col,
                    "shap_value": float(shap.iloc[i][col]),
                    "abs_shap": abs(float(shap.iloc[i][col])),
                    "feature_value": float(X.iloc[i][col]),
                    "base_value": base,
                    "prediction": float(pred[i]),
                }
            )
    return pd.DataFrame(rows)


def test_ranking_share_direction_and_additivity():
    sheet = shap_fact_sheet(_linear_shap_frame(), top_n=2)
    assert sheet["n_observations"] == 200 and sheet["n_features"] == 3
    assert [f["feature"] for f in sheet["features"]] == ["big", "neg"]
    big, neg = sheet["features"]
    assert big["rank"] == 1 and big["direction"] == "positive"
    assert neg["direction"] == "negative"
    assert big["mean_abs_shap"] > neg["mean_abs_shap"]
    # share is of ALL features, so the top-2 shares are < 1 and ordered
    assert 0.9 < big["share_of_total"] + neg["share_of_total"] < 1.0
    assert sheet["additivity"]["status"] == "ok"
    assert sheet["additivity"]["max_abs_error"] < 1e-6


def test_additivity_violation_is_detected():
    df = _linear_shap_frame()
    df["prediction"] = df["prediction"] + 5.0
    assert shap_fact_sheet(df)["additivity"]["status"] == "violated"


def test_unchecked_without_prediction_and_constant_feature_direction():
    df = _linear_shap_frame().drop(columns=["prediction"])
    df.loc[df["variable"] == "tiny", "feature_value"] = 1.0
    sheet = shap_fact_sheet(df, top_n=3)
    assert sheet["additivity"]["status"] == "unchecked"
    assert {f["feature"]: f["direction"] for f in sheet["features"]}["tiny"] == "n/a"


def test_bad_inputs():
    with pytest.raises(ValueError, match="missing columns"):
        shap_fact_sheet(pd.DataFrame({"variable": ["a"]}))
    with pytest.raises(ValueError, match="top_n"):
        shap_fact_sheet(_linear_shap_frame(), top_n=0)
