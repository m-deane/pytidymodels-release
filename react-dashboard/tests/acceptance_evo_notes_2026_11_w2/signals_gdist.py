"""GDIST FVM inputs for the Signals acceptance checks.

Everything comes from the repository generator
``_md/__data/generate_gdist_fvm_synthetic.py``: the daily plant panel, and the
forward curve and settlements built on it. Nothing is hand-written.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

DASHBOARD = Path(__file__).resolve().parents[2]
REPO = DASHBOARD.parent
BACKEND = DASHBOARD / "backend"
GENERATOR = REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
TARGET = "target_gasoil_spread_m2m3"
MAX_HORIZON = 6

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def load_generator():
    spec = importlib.util.spec_from_file_location("gdist_fvm_generator_acceptance", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upload_frames(
    n_samples: int, seed: int, variant: str = "planted"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The two files the as-of panel's upload mode takes, for a two-plant panel.

    ``fundamentals`` is the generator's daily table without the outcome column
    (date, group, numeric drivers). ``curve`` has one row per group, as-of month
    and target month: observation_date, target_period, forward_price, settlement.
    """
    gen = load_generator()
    daily = gen.generate_synthetic_data(n_samples=n_samples, random_seed=seed, n_groups=2)
    forwards, settlements = gen.generate_forward_settlement(
        daily, variant, random_seed=seed, max_horizon=MAX_HORIZON
    )
    curve = forwards.merge(
        settlements[["group", "target_period", "settlement"]], on=["group", "target_period"]
    )[["group", "observation_date", "target_period", "forward_price", "settlement"]]
    return daily.drop(columns=[TARGET]), curve


def three_tables(
    drivers: List[str], group: str = "GOE_NW", variant: str = "planted", seed: int = 42
) -> Dict[str, pd.DataFrame]:
    """The three tables of the Signals form for one plant of the generator.

    Monthly means of the daily table become a vintage table through
    ``create_vintage_data`` (two releases, one-month publication lag), the same
    way the as-of signal service builds its own. For every as-of month the long
    ``fundamentals`` table holds the latest release of each published month
    (``vintage_actual``) and, for the as-of month and the six after it, each
    driver's first release as its forecast (``fundamental_forecast``).
    """
    from py_backtest.vintage_utils import create_vintage_data

    gen = load_generator()
    daily = gen.generate_synthetic_data(
        n_samples=1461, random_seed=seed, n_groups=2, start_date="2020-01-01"
    )
    forwards, settlements = gen.generate_forward_settlement(
        daily, variant, random_seed=seed, max_horizon=MAX_HORIZON
    )
    plant = daily[daily["group"] == group].copy()
    plant["date"] = plant["date"].dt.to_period("M").dt.to_timestamp()
    monthly = plant.groupby("date")[drivers + [TARGET]].mean().reset_index()
    table = create_vintage_data(
        monthly,
        date_column="date",
        n_revisions=2,
        revision_std=0.02,
        revision_lag="1 month",
        seed=seed,
    )
    table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)

    months = sorted(monthly["date"].unique())
    rows = []
    for as_of in months[18:-MAX_HORIZON]:
        as_of = pd.Timestamp(as_of)
        published = table[table["as_of_date"] <= as_of]
        latest = published.loc[published.groupby("date")["as_of_date"].idxmax()]
        for _, row in latest.iterrows():
            for variable in [TARGET] + drivers:
                rows.append(
                    (
                        as_of,
                        row["date"],
                        variable,
                        row[variable],
                        "vintage_actual",
                        row["as_of_date"],
                    )
                )
        ahead = table[
            (table["date"] >= as_of) & (table["date"] <= as_of + pd.DateOffset(months=MAX_HORIZON))
        ]
        first = ahead.loc[ahead.groupby("date")["as_of_date"].idxmin()]
        for _, row in first.iterrows():
            for variable in drivers:
                rows.append(
                    (as_of, row["date"], variable, row[variable], "fundamental_forecast", as_of)
                )
    fundamentals = pd.DataFrame(
        rows, columns=["as_of_date", "date", "variable", "value", "value_type", "publication_date"]
    )
    plant_forwards = forwards[forwards["group"] == group]
    plant_settlements = settlements[settlements["group"] == group]
    return {
        "fundamentals": fundamentals,
        "forwards": pd.DataFrame(
            {
                "observation_date": plant_forwards["observation_date"],
                "target_period": plant_forwards["target_period"],
                "forward_value": plant_forwards["forward_price"],
            }
        ),
        "settlements": pd.DataFrame(
            {
                "settlement_period": plant_settlements["target_period"],
                "settlement_value": plant_settlements["settlement"],
            }
        ),
    }
