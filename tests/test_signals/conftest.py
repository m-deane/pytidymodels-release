"""
Pytest fixtures for py-tidysignals tests.

Provides sample data fixtures for testing core functionality.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_fundamentals_df() -> pd.DataFrame:
    """
    Sample fundamental forecast data with vintage tracking.

    Creates 6 months of daily forecasts for 6 forward months (M+1 to M+6).
    """
    np.random.seed(42)

    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")  # Business days
    target_periods = [f"2024-{m:02d}" for m in range(2, 8)]  # Feb to Jul

    rows = []
    for obs_date in dates:
        for target in target_periods:
            # Only include if target is after observation month
            target_month = int(target.split("-")[1])
            obs_month = obs_date.month
            if target_month > obs_month or (target_month <= obs_month and obs_date.year < 2024):
                continue

            fair_value = 20.0 + np.random.normal(0, 2)
            # Data vintage is observation date minus some lag (1-5 days)
            data_vintage = obs_date - timedelta(days=np.random.randint(1, 6))

            rows.append(
                {
                    "forecast_date": obs_date,
                    "delivery_month": target,
                    "fair_value": round(fair_value, 2),
                    "data_as_of": data_vintage,
                    "model_version": "v1.0",
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def sample_forwards_df() -> pd.DataFrame:
    """
    Sample forward curve data.

    Creates 6 months of daily prices for 6 forward months.
    """
    np.random.seed(42)

    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    target_periods = [f"2024-{m:02d}" for m in range(2, 8)]

    rows = []
    for obs_date in dates:
        for target in target_periods:
            target_month = int(target.split("-")[1])
            obs_month = obs_date.month
            if target_month > obs_month or (target_month <= obs_month and obs_date.year < 2024):
                continue

            price = 18.0 + np.random.normal(0, 1.5)
            rows.append(
                {
                    "price_date": obs_date,
                    "contract_month": target,
                    "price": round(price, 2),
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def sample_settlements_df() -> pd.DataFrame:
    """
    Sample settlement data.

    Creates settlements for completed months.
    """
    periods = [f"2024-{m:02d}" for m in range(1, 7)]
    settlements = [19.50, 20.10, 21.00, 18.75, 19.25, 20.50]

    return pd.DataFrame(
        {
            "delivery_month": periods,
            "settlement_price": settlements,
        }
    )


@pytest.fixture
def sample_settlements_with_revisions_df() -> pd.DataFrame:
    """
    Sample settlement data with revision tracking.
    """
    rows = []
    periods = [f"2024-{m:02d}" for m in range(1, 4)]

    for period in periods:
        # Preliminary revision
        rows.append(
            {
                "delivery_month": period,
                "settlement_price": 19.00 + np.random.uniform(-0.5, 0.5),
                "revision": 1,
            }
        )
        # Final revision
        rows.append(
            {
                "delivery_month": period,
                "settlement_price": 19.50 + np.random.uniform(-0.5, 0.5),
                "revision": 2,
            }
        )

    return pd.DataFrame(rows)


@pytest.fixture
def vintage_violation_df() -> pd.DataFrame:
    """
    DataFrame with vintage discipline violations (for testing error handling).
    """
    return pd.DataFrame(
        {
            "forecast_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "delivery_month": ["2024-02", "2024-02", "2024-02"],
            "fair_value": [20.0, 21.0, 22.0],
            # Violation: data_as_of is AFTER forecast_date for row 2
            "data_as_of": pd.to_datetime(["2023-12-28", "2024-01-05", "2024-01-01"]),
        }
    )


@pytest.fixture
def minimal_fundamentals_df() -> pd.DataFrame:
    """Minimal valid fundamentals DataFrame."""
    return pd.DataFrame(
        {
            "forecast_date": pd.to_datetime(["2024-01-15", "2024-01-16"]),
            "delivery_month": ["2024-03", "2024-03"],
            "fair_value": [22.0, 22.5],
            "data_as_of": pd.to_datetime(["2024-01-14", "2024-01-15"]),
        }
    )


@pytest.fixture
def minimal_forwards_df() -> pd.DataFrame:
    """Minimal valid forwards DataFrame."""
    return pd.DataFrame(
        {
            "price_date": pd.to_datetime(["2024-01-15", "2024-01-16"]),
            "contract_month": ["2024-03", "2024-03"],
            "price": [18.0, 18.5],
        }
    )


@pytest.fixture
def minimal_settlements_df() -> pd.DataFrame:
    """Minimal valid settlements DataFrame."""
    return pd.DataFrame(
        {
            "delivery_month": ["2024-03"],
            "settlement_price": [21.0],
        }
    )


import sys as _sys

collect_ignore_glob = [] if _sys.version_info >= (3, 10) else ["*"]
