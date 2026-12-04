"""Shared fixtures for visualization tests."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from py_signals import ForwardCurve, Settlements, VintagedForecast, align


@pytest.fixture
def sample_panel():
    """Build a DivergencePanel with settlements for viz tests."""
    np.random.seed(42)
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 6, 30)

    months = pd.date_range(start=start_date, end=end_date, freq="MS")
    target_periods = [m.strftime("%Y-%m") for m in months]
    obs_dates = pd.date_range(start=start_date, end=end_date, freq="W")

    forecast_rows = []
    forward_rows = []
    settlement_rows = []

    base_price = 45.0
    prices = base_price + np.cumsum(np.random.normal(0, 0.3, len(obs_dates)))

    for i, obs_date in enumerate(obs_dates):
        current_price = prices[i]
        obs_period = obs_date.strftime("%Y-%m")
        # Include the delivery month (M+0) so the PIT settlement gate can
        # attach settlement_value and mark those cohorts complete.
        visible_periods = [p for p in target_periods if p >= obs_period][:7]
        data_vintage = obs_date - timedelta(days=2)

        for j, target_period in enumerate(visible_periods):
            horizon = j
            noise = np.random.normal(0, 1 + 0.5 * horizon)
            fundamental_value = current_price + 1.5 * (horizon / 6) + noise
            forward_value = current_price + np.random.normal(0, 0.5)

            forecast_rows.append(
                {
                    "observation_date": obs_date,
                    "data_vintage": data_vintage,
                    "target_period": target_period,
                    "value": fundamental_value,
                }
            )
            forward_rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": target_period,
                    "value": forward_value,
                }
            )

    for period in target_periods:
        period_date = pd.Timestamp(period + "-01")
        if period_date < end_date:
            idx = min(len(prices) - 1, int((period_date - obs_dates[0]).days / 7))
            settlement_value = prices[max(0, idx)] + np.random.normal(0, 0.2)
            settlement_rows.append(
                {
                    "settlement_period": period,
                    "settlement_price": settlement_value,
                }
            )

    fundamentals = VintagedForecast.from_dataframe(pd.DataFrame(forecast_rows))
    forwards = ForwardCurve.from_dataframe(
        pd.DataFrame(forward_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    settlements = Settlements.from_dataframe(
        pd.DataFrame(settlement_rows),
        settlement_period="settlement_period",
        value_col="settlement_price",
    )

    panel = align(fundamentals, forwards, settlements=settlements)
    return panel.compute_divergence(method="simple")
