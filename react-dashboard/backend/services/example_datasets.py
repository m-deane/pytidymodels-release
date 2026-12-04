"""Bundled example datasets and their registration as saved datasets.

``BUNDLED_EXAMPLES`` describes every CSV in ``backend/sample_data``. The
listing route (``GET /data/sample-datasets``) reads it, and
``seed_example_datasets`` copies each file into ``UPLOAD_DIR`` with a
``.meta.json`` sidecar, so the examples also appear under the saved datasets
(``GET /data/datasets``) with their outcome, date and group roles set.

Seeding runs at backend startup. The Space image starts with an empty
``UPLOAD_DIR`` on every rebuild, so the examples are written again there.
Each example keeps a fixed id (``example-<name>``):

- a missing data file, or one whose size differs from the bundled CSV, is
  copied again;
- an existing sidecar is kept, so a rename or role change made in the
  dashboard survives a restart (rows, columns and size are refreshed when
  the file was copied again);
- an example deleted in the dashboard comes back at the next restart.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

EXAMPLE_ID_PREFIX = "example-"

BUNDLED_EXAMPLES: List[Dict[str, Optional[str] | bool]] = [
    {
        "name": "airpassengers",
        "display_name": "Air Passengers",
        "description": "Classic monthly airline passengers (1949-1960). Great for learning univariate time series forecasting.",
        "difficulty": "beginner",
        "use_case": "Simple univariate forecasting",
        "has_groups": False,
        "default_outcome": "passengers",
        "default_date": "date",
        "default_group": None,
    },
    {
        "name": "boston_housing",
        "display_name": "Housing Prices",
        "description": "Housing price prediction with 10 features. Ideal for regression model comparison.",
        "difficulty": "beginner",
        "use_case": "Cross-sectional regression",
        "has_groups": False,
        "default_outcome": "medv",
        "default_date": None,
        "default_group": None,
    },
    {
        "name": "preem",
        "display_name": "Preem Refinery Margin",
        "description": "Monthly refinery margin drivers (crack spreads) with a target margin (2020-2024). Multivariate time series regression with exogenous predictors.",
        "difficulty": "intermediate",
        "use_case": "Multivariate margin forecasting with exogenous features",
        "has_groups": False,
        "default_outcome": "target",
        "default_date": "date",
        "default_group": None,
    },
    {
        "name": "refinery_margins",
        "display_name": "Refinery Margins by Country",
        "description": "Monthly refinery throughput and crude/product crack margins across 10 countries (2006+). Panel forecasting with exogenous benchmarks.",
        "difficulty": "advanced",
        "use_case": "Panel forecasting with exogenous benchmarks",
        "has_groups": True,
        "default_outcome": "refinery_kbd",
        "default_date": "date",
        "default_group": "country",
    },
    {
        "name": "jodi_crude_production",
        "display_name": "JODI Crude Oil Production",
        "description": "Monthly crude oil production by country from JODI (2002+, 49 countries, KBD). Large multi-series panel for grouped/global forecasting.",
        "difficulty": "advanced",
        "use_case": "Grouped / global panel forecasting",
        "has_groups": True,
        "default_outcome": "value",
        "default_date": "date",
        "default_group": "country",
    },
    {
        "name": "jodi_refinery_production",
        "display_name": "JODI Refinery Intake",
        "description": "Monthly refinery intake by country from JODI (2002+, 49 countries, KBD). Large multi-series panel for grouped/global forecasting.",
        "difficulty": "advanced",
        "use_case": "Grouped / global panel forecasting",
        "has_groups": True,
        "default_outcome": "value",
        "default_date": "date",
        "default_group": "country",
    },
    {
        "name": "european_gas_demand",
        "display_name": "European Gas Demand and Weather",
        "description": "Daily gas demand with temperature and wind speed for 24 European countries (2013-2024). Large daily panel with weather drivers.",
        "difficulty": "advanced",
        "use_case": "Daily panel demand forecasting with weather predictors",
        "has_groups": True,
        "default_outcome": "gas_demand",
        "default_date": "date",
        "default_group": "country",
    },
    {
        "name": "commodity_futures",
        "display_name": "Commodity Futures Prices",
        "description": "Daily open, high, low, close and volume for 24 commodity futures in 5 categories (2000-2024). Large daily panel of price series.",
        "difficulty": "advanced",
        "use_case": "Daily panel price forecasting by commodity",
        "has_groups": True,
        "default_outcome": "close",
        "default_date": "date",
        "default_group": "commodity",
    },
    {
        "name": "gdist_fvm",
        "display_name": "Gdist Gasoil Spread (synthetic)",
        "description": "Synthetic daily gasoil M2-M3 spread for two plants (GOE_NW, GOE_MED), 2020-2023, from _md/__data/generate_gdist_fvm_synthetic.py (seed 42). The target is a known linear function of 9 of the 20 predictors (diesel crack, Brent, crude and product inventories, utilisation, seasonal factor, winter indicator, demand and supply) plus noise; the other 11 do not enter it.",
        "difficulty": "intermediate",
        "use_case": "Panel feature selection with a known data-generating process",
        "has_groups": True,
        "default_outcome": "target_gasoil_spread_m2m3",
        "default_date": "date",
        "default_group": "group",
    },
    {
        "name": "gdist_fvm_vintage",
        "display_name": "Gdist Gasoil Spread, as-of vintages (synthetic)",
        "description": "The Gdist panel with three revisions per observation (as_of_date), built by py_backtest.create_vintage_data(seed=42) for the gdist as-of notebooks. Use with an as-of snapshot or a vintage backtest.",
        "difficulty": "advanced",
        "use_case": "Point-in-time (as-of) modelling and vintage backtests",
        "has_groups": True,
        "default_outcome": "target_gasoil_spread_m2m3",
        "default_date": "date",
        "default_group": "group",
        "default_vintage": "as_of_date",
    },
]


def example_file_id(name: str) -> str:
    """Saved-dataset id of a bundled example."""
    return f"{EXAMPLE_ID_PREFIX}{name}"


def _csv_shape(path: Path) -> tuple[list[str], int]:
    """Header and data-row count of a CSV (quoted newlines counted correctly)."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = sum(1 for _ in reader)
    return header, rows


def _example_roles(info: Dict, columns: List[str]) -> List[dict]:
    named = {
        info.get("default_outcome"): "outcome",
        info.get("default_date"): "date",
        info.get("default_group"): "group",
        info.get("default_vintage"): "vintage",
    }
    roles = []
    for column in columns:
        roles.append({"column": column, "role": named.get(column, "predictor")})
    return roles


def seed_example_datasets(upload_dir: Path, sample_dir: Path = SAMPLE_DIR) -> List[str]:
    """Register every bundled example in ``upload_dir`` as a saved dataset.

    Returns the ids whose data file or sidecar was written this call. A
    bundled CSV that is missing is skipped with a warning.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    for info in BUNDLED_EXAMPLES:
        name = str(info["name"])
        source = sample_dir / f"{name}.csv"
        if not source.is_file():
            logger.warning("Bundled example %s is missing at %s", name, source)
            continue
        file_id = example_file_id(name)
        dest = upload_dir / f"{file_id}.csv"
        meta_path = upload_dir / f"{file_id}.meta.json"

        copied = not dest.is_file() or dest.stat().st_size != source.stat().st_size
        if copied:
            shutil.copyfile(source, dest)

        existing: Optional[dict] = None
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text())
            except (OSError, json.JSONDecodeError):
                existing = None
        if existing is not None and not copied:
            continue

        columns, rows = _csv_shape(dest)
        meta = {
            "file_id": file_id,
            "name": f"{name}.csv",
            "original_filename": f"{name}.csv",
            "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z",
            "rows": rows,
            "columns": len(columns),
            "column_names": columns,
            "file_size_bytes": dest.stat().st_size,
            "column_roles": _example_roles(info, columns),
        }
        if existing is not None:
            for key in ("name", "saved_at", "column_roles"):
                if existing.get(key):
                    meta[key] = existing[key]
        meta_path.write_text(json.dumps(meta, indent=2))
        written.append(file_id)
    return written
