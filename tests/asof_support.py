"""Shared real-data builders for as-of signal tests (generator -> ridge fair values -> panel).

Load from a test with importlib (tests/ is not a package):
    spec = importlib.util.spec_from_file_location("asof_support", Path(__file__).parents[1] / "asof_support.py")
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
TARGET = "target_gasoil_spread_m2m3"


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "gdist_gen", ROOT / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_case(variant="planted", strength=1.0, seed=42, n_samples=1800, n_groups=2, min_train=18):
    """Real generated data + ridge fair values trained only on months before each as-of month.

    Returns (daily_df, forwards, settlements, fair) where ``fair`` has
    ``group, observation_date, target_period, fundamental_value`` for horizons 0..6.
    Target-month fundamentals are taken as known (perfect-foresight predictors); only the
    model fit is point-in-time.
    """
    gen = load_generator()
    df = gen.generate_synthetic_data(n_samples=n_samples, random_seed=seed, n_groups=n_groups)
    fwd, sett = gen.generate_forward_settlement(
        df, variant, planted_strength=strength, random_seed=seed
    )
    feats = [c for c in df.columns if c not in ("date", "group", TARGET)]
    rows = []
    for grp, d in df.groupby("group"):
        d = d.assign(m=d["date"].dt.to_period("M"))
        mm = d.groupby("m")[feats + [TARGET]].mean()
        for v in sorted(fwd.loc[fwd.group == grp, "observation_date"].unique()):
            vm = pd.Timestamp(v).to_period("M")
            train = mm[mm.index < vm]
            if len(train) < min_train:
                continue
            mdl = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(train[feats], train[TARGET])
            for h in range(0, 7):
                tp = vm + h
                if tp in mm.index:
                    rows.append(
                        {
                            "group": grp,
                            "observation_date": pd.Timestamp(v),
                            "target_period": str(tp),
                            "fundamental_value": float(mdl.predict(mm.loc[[tp], feats])[0]),
                        }
                    )
    return df, fwd, sett, pd.DataFrame(rows)


def build_panel(fwd, sett, fair, group):
    from py_signals import ForwardCurve, Settlements, VintagedForecast, align

    f = fair[fair.group == group].assign(data_vintage=lambda x: x["observation_date"])
    vf = VintagedForecast.from_long_dataframe(
        f[["observation_date", "target_period", "fundamental_value", "data_vintage"]],
        observation_date="observation_date",
        target_period="target_period",
        value_col="fundamental_value",
        data_vintage="data_vintage",
        product_type="spread",
    )
    fc = ForwardCurve.from_dataframe(
        fwd[fwd.group == group].rename(columns={"forward_price": "forward_value"}),
        observation_date="observation_date",
        target_period="target_period",
        value_col="forward_value",
        product_type="spread",
    )
    st = Settlements.from_dataframe(
        sett[sett.group == group],
        settlement_period="target_period",
        value_col="settlement",
        product_type="spread",
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return align(vf, fc, st)


def holm(pvals):
    """Holm-adjusted p-values (monotone), same order as input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
