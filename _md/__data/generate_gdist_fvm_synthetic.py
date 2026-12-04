#!/usr/bin/env python3
"""
Generate synthetic data for 05-forecasting-example-fs-recipes.ipynb

This script creates a synthetic dataset with structure matching the notebook's
expectations, including a 'target_gasoil_spread_m2m3' column that can be
renamed to 'target'.
"""

import pandas as pd
import numpy as np
import os


def _one_series(dates, random_seed):
    """One plant's daily series on a shared date index."""
    n_samples = len(dates)
    np.random.seed(random_seed)
    data = {}
    data["date"] = dates

    # Price features (oil benchmarks)
    data["brent"] = np.random.randn(n_samples) * 15 + 80  # Brent crude
    data["wti"] = data["brent"] + np.random.randn(n_samples) * 3 - 2  # WTI (correlated with Brent)
    data["dubai"] = data["brent"] + np.random.randn(n_samples) * 3 - 5  # Dubai crude

    # Crack spreads (refining margins)
    data["gasoline_crack"] = np.random.randn(n_samples) * 5 + 15
    data["diesel_crack"] = np.random.randn(n_samples) * 5 + 18
    data["jet_crack"] = np.random.randn(n_samples) * 4 + 12

    # Inventory levels
    data["crude_inventory_days"] = np.random.uniform(20, 60, n_samples)
    data["product_inventory_days"] = np.random.uniform(15, 45, n_samples)

    # Supply/demand indicators
    data["refinery_utilization"] = np.random.uniform(0.7, 0.95, n_samples)
    data["demand_index"] = np.random.randn(n_samples) * 10 + 100
    data["supply_index"] = np.random.randn(n_samples) * 10 + 100

    # Seasonal factors
    day_of_year = np.arange(n_samples) % 365
    data["seasonal_factor"] = np.sin(day_of_year * 2 * np.pi / 365) * 8
    data["winter_indicator"] = ((day_of_year < 90) | (day_of_year > 335)).astype(int)

    # Weather/temperature
    data["temperature"] = (
        15 + 10 * np.sin(day_of_year * 2 * np.pi / 365) + np.random.randn(n_samples) * 5
    )

    # Economic indicators
    data["economic_growth"] = np.random.randn(n_samples) * 2 + 3
    data["industrial_production"] = np.random.randn(n_samples) * 5 + 100

    # Transport/logistics
    data["shipping_cost"] = np.random.randn(n_samples) * 10 + 50
    data["port_congestion"] = np.random.uniform(0, 1, n_samples)

    # Market sentiment
    data["volatility_index"] = np.random.uniform(10, 40, n_samples)
    data["speculation_ratio"] = np.random.uniform(0.3, 0.7, n_samples)

    # Generate target variable with realistic relationships
    # Gasoil spread is influenced by multiple factors
    target = (
        20  # Base spread
        + data["diesel_crack"] * 1.5  # Strong positive relationship with diesel crack
        + data["brent"] * 0.3  # Positive relationship with crude price
        - data["crude_inventory_days"] * 0.2  # Negative relationship with inventory
        + data["refinery_utilization"] * 20  # Positive with utilization
        + data["seasonal_factor"]  # Seasonal effects
        + data["winter_indicator"] * 5  # Winter premium
        - data["product_inventory_days"] * 0.15
        + data["demand_index"] * 0.1
        - data["supply_index"] * 0.08
        + np.random.randn(n_samples) * 8  # Random noise
    )

    data["target_gasoil_spread_m2m3"] = target
    return pd.DataFrame(data)


def generate_synthetic_data(n_samples=500, random_seed=42, n_groups=2, start_date="2020-01-01"):
    """
    Generate a synthetic gasoil-spread *panel*.

    Each group shares the same daily date index so nested time-series CV
    with ``initial='24 months'`` + ``assess='6 months'`` has enough rows
    per series (notebooks 05-fs-wflowsets / 06-vintage-goe).

    Parameters
    ----------
    n_samples : int
        Number of daily observations *per group*.
    random_seed : int
        Base seed; each group offsets it by group index.
    n_groups : int
        Panel width. Names are GOE_NW, GOE_MED, then GOE_02...
    start_date : str
        First calendar date (default 2020-01-01 so 2020–2023 windows work).

    Returns
    -------
    pd.DataFrame
        Synthetic dataset with target, predictors, and ``group``.
    """
    dates = pd.date_range(start_date, periods=n_samples, freq="D")
    names = ["GOE_NW", "GOE_MED"] + [f"GOE_{i:02d}" for i in range(2, n_groups)]
    frames = []
    for i, name in enumerate(names[:n_groups]):
        part = _one_series(dates, random_seed + i)
        part["group"] = name
        frames.append(part)
    # Date-major order so initial_time_split sees a globally ascending date column.
    return (
        pd.concat(frames, ignore_index=True).sort_values(["date", "group"]).reset_index(drop=True)
    )


FORWARD_VARIANTS = ("planted", "null")


def generate_forward_settlement(
    data,
    variant="planted",
    planted_strength=1.0,
    noise_scale=0.35,
    max_horizon=6,
    random_seed=42,
    date_col="date",
    target_col="target_gasoil_spread_m2m3",
    group_col="group",
):
    """
    Build a forward curve and settlement table for a panel from
    :func:`generate_synthetic_data`, one value per (group, target month, as-of month).

    Construction (per group and target month ``m``)
    -----------------------------------------------
    * ``expectation`` E_m is the monthly mean of the daily target (the quantity a
      fundamentals model can estimate).
    * Information arrives as independent increments ``d_k ~ N(0, s_d^2)`` for
      k = max_horizon .. 0 (martingale shocks the fundamentals model cannot see).
      Settlement S_m = E_m + sum_k d_k.
    * The forward at horizon h (as-of = first day of the month h months before the
      target month) is ``F_h = E_m + sum_{k>=h} d_k + mispricing_h``.
      Later increments (k < h) are independent of F_h, so a model with no
      forward-specific edge cannot predict S - F.
    * ``variant="planted"``: ``mispricing_h = planted_strength * sigma_E * u_m * h/max_horizon``
      with ``u_m ~ N(0,1)``; it decays linearly to zero at settlement (h = 0), so the
      forward is wrong by an amount that closes toward settlement and fair value
      (~E_m) points the right way.
    * ``variant="null"``: ``mispricing_h = 0`` (efficient forward). The same random
      draws are used for both variants, so they differ ONLY by the planted term and
      the null variant never depends on ``planted_strength``.

    Parameters
    ----------
    data : DataFrame
        Output of :func:`generate_synthetic_data` (daily rows, ``group`` column).
    variant : {"planted", "null"}
    planted_strength : float
        Planted mispricing size in units of sigma_E (std of monthly expectation in
        the group). Ignored for ``variant="null"``.
    noise_scale : float
        Total std of the information shocks (S - E) in units of sigma_E.
    max_horizon : int
        Largest months-ahead horizon (M+max_horizon). Horizon 0 = settlement month.
    random_seed : int

    Returns
    -------
    (forwards, settlements) : tuple of DataFrame
        forwards: ``group, observation_date, target_period, relative_horizon,
        forward_price, expectation``; settlements: ``group, target_period,
        settlement, expectation``. ``observation_date`` is a month-start Timestamp
        and ``target_period`` is "YYYY-MM". Rows whose observation_date is before the
        first data month are dropped. ``expectation`` is the generator's true
        expectation, for audit/testing only; it must NOT be used as a model feature.
    """
    if variant not in FORWARD_VARIANTS:
        raise ValueError(f"variant must be one of {FORWARD_VARIANTS}, got {variant!r}")
    if max_horizon < 1:
        raise ValueError("max_horizon must be >= 1")
    d = data[[date_col, target_col, group_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d["_month"] = d[date_col].dt.to_period("M")
    first_month = d["_month"].min()
    fwd_rows, set_rows = [], []
    for gi, (grp, g) in enumerate(d.groupby(group_col, sort=True)):
        monthly = g.groupby("_month")[target_col].mean()
        sigma_e = float(monthly.std(ddof=0)) or 1.0
        rng = np.random.default_rng(random_seed + 7919 * (gi + 1))
        n = len(monthly)
        s_d = noise_scale * sigma_e / np.sqrt(max_horizon + 1)
        incr = rng.normal(0.0, s_d, size=(n, max_horizon + 1))  # col k = increment at horizon k
        u = rng.normal(0.0, 1.0, size=n)
        for i, (per, e_m) in enumerate(monthly.items()):
            settle = e_m + incr[i].sum()
            set_rows.append(
                {"group": grp, "target_period": str(per), "settlement": settle, "expectation": e_m}
            )
            for h in range(0, max_horizon + 1):
                obs = per - h
                if obs < first_month:
                    continue
                revealed = incr[i, h:].sum()
                mis = 0.0
                if variant == "planted":
                    mis = planted_strength * sigma_e * u[i] * (h / max_horizon)
                fwd_rows.append(
                    {
                        "group": grp,
                        "observation_date": obs.to_timestamp(),
                        "target_period": str(per),
                        "relative_horizon": h,
                        "forward_price": e_m + revealed + mis,
                        "expectation": e_m,
                    }
                )
    forwards = (
        pd.DataFrame(fwd_rows)
        .sort_values(["group", "observation_date", "target_period"])
        .reset_index(drop=True)
    )
    return forwards, pd.DataFrame(set_rows)


def main():
    """Generate and save synthetic data."""
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "gdist_fvm_synthetic.csv")

    # Generate data
    print("Generating synthetic gasoil spread data...")
    # 1461 days (2020-01-01 .. 2023-12-31) × 2 groups covers the
    # 05-fs-wflowsets train/test windows and 24-month nested CV.
    df = generate_synthetic_data(
        n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01"
    )

    # Save to CSV
    df.to_csv(output_path, index=False)

    # Print summary
    print(f"\n{'=' * 80}")
    print(f"Synthetic data created successfully!")
    print(f"{'=' * 80}")
    print(f"Output file: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"\nColumns ({len(df.columns)}):")
    for col in df.columns:
        print(f"  - {col}")

    print(f"\nTarget variable statistics:")
    print(f"  Mean: {df['target_gasoil_spread_m2m3'].mean():.2f}")
    print(f"  Std:  {df['target_gasoil_spread_m2m3'].std():.2f}")
    print(f"  Min:  {df['target_gasoil_spread_m2m3'].min():.2f}")
    print(f"  Max:  {df['target_gasoil_spread_m2m3'].max():.2f}")

    print(f"\nFirst 3 rows:")
    print(df.head(3))

    print(f"\n{'=' * 80}")
    print("Ready to use with notebook: 05-forecasting-example-fs-recipes.ipynb")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
