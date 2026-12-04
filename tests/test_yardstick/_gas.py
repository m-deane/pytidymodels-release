"""Shared real-data loader: Germany gas demand, 2022 test period."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = (
    Path(__file__).resolve().parents[2] / "_md" / "__data" / "european_gas_demand_weather_data.csv"
)


def germany():
    # ``_md/__data/*.csv`` is gitignored, so a clean checkout does not ship this series.
    if not DATA.is_file():
        pytest.skip("gitignored gas demand series is not in this checkout")
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = df[df["country"] == "Germany"].sort_values("date").reset_index(drop=True)
    df["lag7"] = df["gas_demand"].shift(7)
    df["hdd"] = np.maximum(15.0 - df["temperature"], 0.0)
    df = df.dropna(subset=["lag7"])
    return df


def ols_errors(df, cols):
    tr, te = df[df["date"] < "2022-01-01"], df[df["date"] >= "2022-01-01"]
    X = np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols])
    beta = np.linalg.lstsq(X, tr["gas_demand"].to_numpy(), rcond=None)[0]
    Xt = np.column_stack([np.ones(len(te))] + [te[c] for c in cols])
    pred = Xt @ beta
    return te["gas_demand"].to_numpy(), pred
