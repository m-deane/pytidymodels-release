"""
test_demand_actual_fix.py
=========================
Comprehensive test of whether truncating data to max(target) date fixes model failures
when using the gas demand CSV with demand_actual as the target column.

The CSV has:
- 123,543 rows, 29 groups, dates 2014-01-01 to 2026-03-13
- demand_actual only has values up to ~2026-01-28
- 44 trailing NaN rows per group (future forecast period)
- Some groups have scattered historical NaNs (Ireland 1321, Denmark 408, etc.)

Run from project root:
    source py-tidymodels2/bin/activate
    python react-dashboard/tests/test_demand_actual_fix.py
"""

import sys
import os
import traceback
from datetime import datetime
from pathlib import Path

import pytest

# Repo root, so the script and pytest both resolve the CSV inside the checkout.
REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = str(REPO_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

_GAS_CANDIDATES = (
    REPO_ROOT / "_md" / "__data" / "gas demand weather synthetic.csv",
    REPO_ROOT / "_md" / "__data" / "european_gas_demand_weather_data.csv",
)
_REQUIRED_COLUMNS = {"date", "group", "demand_actual"}

import pandas as pd
import numpy as np


def _has_required_columns(path: Path) -> bool:
    """True when the CSV carries the columns this script analyses.

    The committed ``european_gas_demand_weather_data.csv`` has a different schema
    (date, temperature, wind_speed, gas_demand, country); only the synthetic file
    (gitignored, so absent in CI) has ``group`` / ``demand_actual``.
    """
    try:
        return _REQUIRED_COLUMNS <= set(pd.read_csv(path, nrows=0).columns)
    except (OSError, ValueError):
        return False


_GAS_CSV = next(
    (path for path in _GAS_CANDIDATES if path.is_file() and _has_required_columns(path)), None
)
_NO_CSV_MSG = (
    "gas-demand CSV with columns date/group/demand_actual is not in this checkout "
    "(expected under _md/__data/)"
)
if _GAS_CSV is None and __name__ != "__main__":
    pytest.skip(_NO_CSV_MSG, allow_module_level=True)
if _GAS_CSV is None:
    raise SystemExit(_NO_CSV_MSG)

# ── helpers ──────────────────────────────────────────────────────────────────

RESULTS = []


def section(title):
    line = "=" * 70
    msg = f"\n{line}\n{title}\n{line}"
    print(msg)
    RESULTS.append(msg)


def log(msg):
    print(msg)
    RESULTS.append(msg)


def ok(msg):
    m = f"  PASS  {msg}"
    print(m)
    RESULTS.append(m)


def fail(msg):
    m = f"  FAIL  {msg}"
    print(m)
    RESULTS.append(m)


def info(msg):
    m = f"  INFO  {msg}"
    print(m)
    RESULTS.append(m)


# ── load data ─────────────────────────────────────────────────────────────────

section("0. Load gas demand CSV")

CSV_PATH = str(_GAS_CSV)
df = pd.read_csv(CSV_PATH, parse_dates=["date"])
log(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")
log(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
log(f"Groups: {df['group'].nunique()}")
log(f"demand_actual total NaN: {df['demand_actual'].isna().sum():,}")
max_actual_date = df.loc[df["demand_actual"].notna(), "date"].max()
log(f"Global max non-null demand_actual date: {max_actual_date.date()}")

# Per-group stats
log("\nPer-group NaN counts (top 8 worst):")
group_stats = []
for grp in sorted(df["group"].unique()):
    gdf = df[df["group"] == grp]
    nan_ct = gdf["demand_actual"].isna().sum()
    max_d = gdf.loc[gdf["demand_actual"].notna(), "date"].max()
    group_stats.append((grp, nan_ct, len(gdf), max_d))

group_stats.sort(key=lambda x: -x[1])
for grp, nan_ct, total, max_d in group_stats[:8]:
    log(f"  {grp:<15} NaN={nan_ct:>4}/{total}  max_actual={max_d.date()}")


# ── Section 1: Baseline (current behaviour) ───────────────────────────────────

section("1. BASELINE - Split on all data (includes future NaN rows)")

try:
    from py_rsample import initial_time_split

    split = initial_time_split(df, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = train["demand_actual"].isna().sum()
    test_nan = test["demand_actual"].isna().sum()
    log(f"Train rows: {len(train):,}  NaN targets: {train_nan:,}")
    log(f"Test  rows: {len(test):,}  NaN targets: {test_nan:,}")
    log(f"Train split date range: {train['date'].min().date()} to {train['date'].max().date()}")
    log(f"Test  split date range: {test['date'].min().date()} to {test['date'].max().date()}")

    if train_nan > 0:
        info("Baseline train split CONTAINS NaN targets — models will fail")
    if test_nan > 0:
        info("Baseline test split CONTAINS NaN targets — predictions skewed")

except Exception as e:
    fail(f"Baseline split crashed: {e}")
    traceback.print_exc()


# ── Section 2: Fix 1 — Truncate to global max actual date ─────────────────────

section("2. FIX 1 - Truncate to global max(demand_actual) date")

df_truncated = df[df["date"] <= max_actual_date].copy()
log(
    f"Truncated rows: {df_truncated.shape[0]:,} (removed {len(df) - len(df_truncated):,} trailing rows)"
)
log(f"demand_actual NaN after truncation: {df_truncated['demand_actual'].isna().sum():,}")

try:
    split = initial_time_split(df_truncated, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = train["demand_actual"].isna().sum()
    test_nan = test["demand_actual"].isna().sum()
    log(f"Train rows: {len(train):,}  NaN targets: {train_nan:,}")
    log(f"Test  rows: {len(test):,}  NaN targets: {test_nan:,}")

    if train_nan == 0 and test_nan == 0:
        ok("Fix 1: ZERO NaN targets in both splits")
    else:
        info(f"Fix 1: Still has NaNs (scattered historical) — train={train_nan}, test={test_nan}")

except Exception as e:
    fail(f"Fix 1 split crashed: {e}")
    traceback.print_exc()


# ── Section 3: Fix 2 — Truncate + dropna on target ────────────────────────────

section("3. FIX 2 - Truncate to max actual date + dropna on demand_actual")

df_clean = df[df["date"] <= max_actual_date].dropna(subset=["demand_actual"]).copy()
log(f"Clean rows: {df_clean.shape[0]:,}")
log(f"Removed via dropna: {len(df_truncated) - len(df_clean):,} historical NaN rows")
log(f"demand_actual NaN after fix 2: {df_clean['demand_actual'].isna().sum():,}")

try:
    split = initial_time_split(df_clean, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = train["demand_actual"].isna().sum()
    test_nan = test["demand_actual"].isna().sum()
    log(f"Train rows: {len(train):,}  NaN targets: {train_nan:,}")
    log(f"Test  rows: {len(test):,}  NaN targets: {test_nan:,}")

    if train_nan == 0 and test_nan == 0:
        ok("Fix 2: ZERO NaN targets in both splits")
    else:
        fail(f"Fix 2: Still NaNs — train={train_nan}, test={test_nan}")

except Exception as e:
    fail(f"Fix 2 split crashed: {e}")
    traceback.print_exc()


# ── Section 4: Model fitting per group (baseline vs fix 2) ───────────────────

section("4. Model fitting on individual groups — Austria, Denmark, Ireland")

try:
    from py_workflows import Workflow
    from py_parsnip.models.linear_reg import linear_reg

    FORMULA = "demand_actual ~ windchill + cdd + daylight_hours_cap14"
    TEST_GROUPS = ["Austria", "Denmark", "Ireland"]

    log("\n--- 4a. BASELINE (raw data, includes trailing NaN) ---")
    for grp in TEST_GROUPS:
        group_df = df[df["group"] == grp].copy()
        wf = Workflow().add_formula(FORMULA).add_model(linear_reg())
        try:
            split = initial_time_split(group_df, prop=0.8, date_column="date")
            fit = wf.fit(split.training())
            preds = fit.predict(split.testing())
            ok(f"{grp}: {len(preds)} predictions (pred NaN={preds['.pred'].isna().sum()})")
        except Exception as e:
            fail(f"{grp}: {e}")

    log("\n--- 4b. FIX 1 (truncated to global max actual date) ---")
    for grp in TEST_GROUPS:
        group_df = df_truncated[df_truncated["group"] == grp].copy()
        wf = Workflow().add_formula(FORMULA).add_model(linear_reg())
        try:
            split = initial_time_split(group_df, prop=0.8, date_column="date")
            fit = wf.fit(split.training())
            preds = fit.predict(split.testing())
            ok(f"{grp}: {len(preds)} predictions (pred NaN={preds['.pred'].isna().sum()})")
        except Exception as e:
            fail(f"{grp}: {e}")

    log("\n--- 4c. FIX 2 (truncated + dropna) ---")
    for grp in TEST_GROUPS:
        group_df = df_clean[df_clean["group"] == grp].copy()
        wf = Workflow().add_formula(FORMULA).add_model(linear_reg())
        try:
            split = initial_time_split(group_df, prop=0.8, date_column="date")
            fit = wf.fit(split.training())
            preds = fit.predict(split.testing())
            ok(f"{grp}: {len(preds)} predictions (pred NaN={preds['.pred'].isna().sum()})")
        except Exception as e:
            fail(f"{grp}: {e}")

except Exception as e:
    fail(f"Section 4 setup failed: {e}")
    traceback.print_exc()


# ── Section 5: Nested WorkflowSet fitting ─────────────────────────────────────

section("5. Nested WorkflowSet fitting (3 groups)")

try:
    from py_workflowsets import WorkflowSet
    from py_parsnip.models.linear_reg import linear_reg

    FORMULA = "demand_actual ~ windchill + cdd + daylight_hours_cap14"
    TEST_GROUPS = ["Austria", "Denmark", "Ireland"]

    log("\n--- 5a. BASELINE nested fit (raw data) ---")
    df_test_raw = df[df["group"].isin(TEST_GROUPS)].copy()
    wf_set = WorkflowSet.from_cross(
        models=[linear_reg()],
        formulas=[FORMULA],
    )
    try:
        results = wf_set.fit_nested(df_test_raw, group_col="group")
        outputs_df, coefs_df, stats_df = results.extract_outputs()
        ok(f"Baseline nested fit SUCCESS: {len(outputs_df)} output rows")
        for g in TEST_GROUPS:
            if "group" in outputs_df.columns:
                g_out = outputs_df[outputs_df["group"] == g]
                log(
                    f"  {g}: {len(g_out)} rows, pred NaN={g_out['.pred'].isna().sum() if '.pred' in g_out.columns else 'N/A'}"
                )
    except Exception as e:
        fail(f"Baseline nested fit FAILED: {e}")

    log("\n--- 5b. FIX 2 nested fit (truncated + dropna) ---")
    df_test_clean = df_clean[df_clean["group"].isin(TEST_GROUPS)].copy()
    wf_set2 = WorkflowSet.from_cross(
        models=[linear_reg()],
        formulas=[FORMULA],
    )
    try:
        results2 = wf_set2.fit_nested(df_test_clean, group_col="group")
        outputs_df2, coefs_df2, stats_df2 = results2.extract_outputs()
        ok(f"Fix 2 nested fit SUCCESS: {len(outputs_df2)} output rows")
        for g in TEST_GROUPS:
            if "group" in outputs_df2.columns:
                g_out = outputs_df2[outputs_df2["group"] == g]
                log(
                    f"  {g}: {len(g_out)} rows, pred NaN={g_out['.pred'].isna().sum() if '.pred' in g_out.columns else 'N/A'}"
                )
        if len(stats_df2) > 0:
            log(f"\n  Stats sample (first 6 rows, long format):")
            log(f"  {stats_df2.head(6).to_string(index=False)}")
    except Exception as e:
        fail(f"Fix 2 nested fit FAILED: {e}")
        traceback.print_exc()

except Exception as e:
    fail(f"Section 5 setup failed: {e}")
    traceback.print_exc()


# ── Section 6: Per-group truncation analysis ──────────────────────────────────

section("6. Per-group truncation — max actual dates vary across groups")

log("Checking whether per-group max dates differ (important for dashboard logic):")
log("")

per_group_max = {}
for grp in sorted(df["group"].unique()):
    gdf = df[df["group"] == grp]
    max_d = gdf.loc[gdf["demand_actual"].notna(), "date"].max()
    nan_ct = gdf["demand_actual"].isna().sum()
    per_group_max[grp] = max_d
    log(f"  {grp:<15} max_actual={max_d.date()}  trailing_NaN_approx={nan_ct}")

# Are they all the same?
unique_dates = set(d.date() for d in per_group_max.values())
log(f"\nUnique max actual dates across groups: {sorted(unique_dates)}")

if len(unique_dates) == 1:
    ok("All groups share same max actual date — global truncation is sufficient")
else:
    info(
        f"Groups have {len(unique_dates)} different max actual dates — per-group truncation may be needed"
    )

# Demonstrate per-group truncation approach
log("\nPer-group truncation approach (each group cut to its own max actual date):")
per_group_frames = []
for grp in sorted(df["group"].unique()):
    gdf = df[df["group"] == grp].copy()
    max_d = gdf.loc[gdf["demand_actual"].notna(), "date"].max()
    gdf_cut = gdf[gdf["date"] <= max_d]
    per_group_frames.append(gdf_cut)
    nan_after = gdf_cut["demand_actual"].isna().sum()
    log(
        f"  {grp:<15}: {len(gdf_cut)} rows remaining, NaN={nan_after} (down from {gdf['demand_actual'].isna().sum()})"
    )

df_per_group_truncated = pd.concat(per_group_frames, ignore_index=True)
remaining_nan = df_per_group_truncated["demand_actual"].isna().sum()
log(f"\nPer-group truncated total rows: {len(df_per_group_truncated):,}")
log(f"Per-group truncated remaining NaN: {remaining_nan:,}")

if remaining_nan > 0:
    info(
        "Per-group truncation still leaves scattered historical NaNs — dropna still needed for clean fit"
    )
else:
    ok("Per-group truncation removes ALL NaN targets")


# ── Section 7: time_series_cv with NaN targets ────────────────────────────────

section("7. Edge case: time_series_cv on data with NaN targets")

try:
    from py_rsample import time_series_cv
    from py_workflows import Workflow
    from py_parsnip.models.linear_reg import linear_reg

    FORMULA = "demand_actual ~ windchill + cdd + daylight_hours_cap14"

    log("\n--- 7a. time_series_cv on Austria (clean, just 44 trailing NaN) BASELINE ---")
    austria_raw = df[df["group"] == "Austria"].copy()
    log(f"Austria raw rows: {len(austria_raw)}, NaN: {austria_raw['demand_actual'].isna().sum()}")
    try:
        cv = time_series_cv(
            austria_raw, date_column="date", initial=365 * 3, assess=365, skip=180, cumulative=True
        )
        log(f"CV created: {len(cv)} folds")
        fold_results = []
        for i, fold in enumerate(cv):
            tr = fold.training()
            ts = fold.testing()
            tr_nan = tr["demand_actual"].isna().sum()
            ts_nan = ts["demand_actual"].isna().sum()
            fold_results.append((i + 1, len(tr), len(ts), tr_nan, ts_nan))
        # Show first, middle, last
        for idx in [0, len(fold_results) // 2, -1]:
            fi, tr_n, ts_n, tr_nan, ts_nan = fold_results[idx]
            log(f"  Fold {fi}: train={tr_n} (NaN={tr_nan}), test={ts_n} (NaN={ts_nan})")
        any_nan = any(r[3] > 0 or r[4] > 0 for r in fold_results)
        if any_nan:
            fail("Austria baseline CV: some folds have NaN targets")
        else:
            ok("Austria baseline CV: all folds have zero NaN targets")
    except Exception as e:
        fail(f"Austria baseline CV failed: {e}")

    log("\n--- 7b. time_series_cv on Ireland (1321 scattered NaN) BASELINE ---")
    ireland_raw = df[df["group"] == "Ireland"].copy()
    log(f"Ireland raw rows: {len(ireland_raw)}, NaN: {ireland_raw['demand_actual'].isna().sum()}")
    try:
        cv = time_series_cv(
            ireland_raw, date_column="date", initial=365 * 3, assess=365, skip=180, cumulative=True
        )
        log(f"CV created: {len(cv)} folds")
        fold_results = []
        for i, fold in enumerate(cv):
            tr = fold.training()
            ts = fold.testing()
            tr_nan = tr["demand_actual"].isna().sum()
            ts_nan = ts["demand_actual"].isna().sum()
            fold_results.append((i + 1, len(tr), len(ts), tr_nan, ts_nan))
        for idx in [0, len(fold_results) // 2, -1]:
            fi, tr_n, ts_n, tr_nan, ts_nan = fold_results[idx]
            log(f"  Fold {fi}: train={tr_n} (NaN={tr_nan}), test={ts_n} (NaN={ts_nan})")
        any_nan = any(r[3] > 0 or r[4] > 0 for r in fold_results)
        if any_nan:
            info("Ireland baseline CV: some folds have NaN targets (expected - scattered NaN)")
        else:
            ok("Ireland baseline CV: all folds clean (surprising)")
    except Exception as e:
        fail(f"Ireland baseline CV failed: {e}")

    log("\n--- 7c. time_series_cv on Ireland after Fix 2 (truncated + dropna) ---")
    ireland_clean = df_clean[df_clean["group"] == "Ireland"].copy()
    log(
        f"Ireland clean rows: {len(ireland_clean)}, NaN: {ireland_clean['demand_actual'].isna().sum()}"
    )
    try:
        cv = time_series_cv(
            ireland_clean,
            date_column="date",
            initial=365 * 3,
            assess=365,
            skip=180,
            cumulative=True,
        )
        log(f"CV created: {len(cv)} folds")
        fold_results = []
        for i, fold in enumerate(cv):
            tr = fold.training()
            ts = fold.testing()
            tr_nan = tr["demand_actual"].isna().sum()
            ts_nan = ts["demand_actual"].isna().sum()
            fold_results.append((i + 1, len(tr), len(ts), tr_nan, ts_nan))
        for idx in [0, len(fold_results) // 2, -1]:
            fi, tr_n, ts_n, tr_nan, ts_nan = fold_results[idx]
            log(f"  Fold {fi}: train={tr_n} (NaN={tr_nan}), test={ts_n} (NaN={ts_nan})")
        any_nan = any(r[3] > 0 or r[4] > 0 for r in fold_results)
        if not any_nan:
            ok("Ireland Fix 2 CV: all folds have zero NaN targets")
        else:
            fail(f"Ireland Fix 2 CV: still has NaN in some folds")
    except Exception as e:
        fail(f"Ireland Fix 2 CV failed: {e}")

    log("\n--- 7d. Full model fit using CV on Ireland (Fix 2) ---")
    try:
        wf = Workflow().add_formula(FORMULA).add_model(linear_reg())
        cv = time_series_cv(
            ireland_clean,
            date_column="date",
            initial=365 * 3,
            assess=365,
            skip=180,
            cumulative=True,
        )
        # Fit on first fold to verify
        fold = cv[0]
        fit = wf.fit(fold.training())
        preds = fit.predict(fold.testing())
        ok(
            f"Ireland Fix 2 CV fold 0 fit: {len(preds)} predictions, pred NaN={preds['.pred'].isna().sum()}"
        )
    except Exception as e:
        fail(f"Ireland Fix 2 CV fit failed: {e}")

except Exception as e:
    fail(f"Section 7 setup failed: {e}")
    traceback.print_exc()


# ── Section 8: Dashboard-specific scenario (full pipeline) ────────────────────

section("8. Dashboard scenario — simulate what backend workflow_executor does")

try:
    from py_workflows import Workflow
    from py_workflowsets import WorkflowSet
    from py_parsnip.models.linear_reg import linear_reg

    FORMULA = "demand_actual ~ windchill + cdd + daylight_hours_cap14"

    log("Simulating dashboard execute_workflow with nested fit on 5 groups")
    log("Groups: Austria (clean), Denmark (moderate NaN), Ireland (high NaN),")
    log("        Netherlands (clean, different cutoff), Ukraine (very high NaN)")

    DASHBOARD_GROUPS = ["Austria", "Denmark", "Ireland", "Netherlands", "Ukraine"]

    log("\n--- 8a. Current dashboard behavior (raw data, no truncation) ---")
    df_dash_raw = df[df["group"].isin(DASHBOARD_GROUPS)].copy()
    log(f"Raw data: {len(df_dash_raw):,} rows, NaN={df_dash_raw['demand_actual'].isna().sum():,}")

    wf_set_raw = WorkflowSet.from_cross(
        models=[linear_reg()],
        formulas=[FORMULA],
    )
    try:
        results_raw = wf_set_raw.fit_nested(df_dash_raw, group_col="group")
        outputs_raw, _, stats_raw = results_raw.extract_outputs()
        ok(f"Dashboard raw nested fit succeeded: {len(outputs_raw)} rows")
        if ".pred" in outputs_raw.columns:
            pred_nan = outputs_raw[".pred"].isna().sum()
            log(f"  Prediction NaN count: {pred_nan}")
        if "group" in stats_raw.columns and "metric" in stats_raw.columns:
            for g in DASHBOARD_GROUPS:
                gs = stats_raw[(stats_raw["group"] == g) & (stats_raw["metric"] == "rmse")]
                if len(gs) > 0:
                    rmse_val = round(float(gs["value"].iloc[0]), 4)
                    log(f"  {g}: RMSE={rmse_val}")
    except Exception as e:
        fail(f"Dashboard raw nested fit FAILED: {e}")
        info("This is the bug being fixed")

    log("\n--- 8b. Fixed dashboard behavior (truncate + dropna) ---")
    df_dash_clean = df_clean[df_clean["group"].isin(DASHBOARD_GROUPS)].copy()
    log(
        f"Clean data: {len(df_dash_clean):,} rows, NaN={df_dash_clean['demand_actual'].isna().sum():,}"
    )

    wf_set_clean = WorkflowSet.from_cross(
        models=[linear_reg()],
        formulas=[FORMULA],
    )
    try:
        results_clean = wf_set_clean.fit_nested(df_dash_clean, group_col="group")
        outputs_clean, _, stats_clean = results_clean.extract_outputs()
        ok(f"Dashboard clean nested fit succeeded: {len(outputs_clean)} rows")
        if ".pred" in outputs_clean.columns:
            pred_nan = outputs_clean[".pred"].isna().sum()
            if pred_nan == 0:
                ok("Zero prediction NaN in clean fit")
            else:
                info(f"Prediction NaN count: {pred_nan}")
        if "group" in stats_clean.columns and "metric" in stats_clean.columns:
            for g in DASHBOARD_GROUPS:
                gs = stats_clean[(stats_clean["group"] == g) & (stats_clean["metric"] == "rmse")]
                if len(gs) > 0:
                    rmse_val = round(float(gs["value"].iloc[0]), 4)
                    log(f"  {g}: RMSE={rmse_val}")
    except Exception as e:
        fail(f"Dashboard clean nested fit FAILED: {e}")
        traceback.print_exc()

except Exception as e:
    fail(f"Section 8 setup failed: {e}")
    traceback.print_exc()


# ── Section 9: Recommended fix approach summary ───────────────────────────────

section("9. Summary and recommendation")

log("""
FINDINGS
--------
1. Raw data (123,543 rows) includes 44 trailing NaN rows per group beyond
   the last actual observation date. These are future dates with predictor
   values but no target. When passed to initial_time_split() with prop=0.8,
   these rows land in the train or test sets causing model failures.

2. FIX 1 (truncate to global max actual date):
   - Removes only trailing future rows (44 per group = 1,276 rows total)
   - Historical scattered NaN rows remain (Ireland 1277, Ukraine 882, etc.)
   - Eliminates trailing NaN problem; historical NaN still causes issues in
     models that require complete cases

3. FIX 2 (truncate + dropna on target):
   - Removes trailing future rows AND historical NaN rows
   - Produces completely clean data for model fitting
   - Removes Ireland 1277 rows, Ukraine 882 rows, etc.
   - Slight data loss for high-NaN groups but models reliably succeed
   - RECOMMENDED as primary fix

4. Per-group truncation:
   - Each group cut to its own max actual date
   - Dates vary slightly (Netherlands 2026-01-27, Ukraine 2026-01-25, etc.)
   - More precise than global truncation but same result for most groups
   - Still requires dropna for scattered historical NaN

RECOMMENDED FIX FOR DASHBOARD BACKEND (workflow_executor.py)
-------------------------------------------------------------
After reading the CSV but before splitting/fitting:

    # Step 1: Truncate to max non-null target date
    max_actual_date = df.loc[df[target_col].notna(), date_col].max()
    df = df[df[date_col] <= max_actual_date].copy()

    # Step 2: Drop rows where target is NaN (historical missing)
    df = df.dropna(subset=[target_col]).copy()

Or equivalently (single operation):
    df = df.dropna(subset=[target_col]).copy()
    # (dropna alone handles both trailing and historical NaN)

The dropna-only approach is simpler and equally safe: it drops all rows
where the target is NaN regardless of whether they are trailing or historical.
""")


# ── Save results ──────────────────────────────────────────────────────────────

section("10. Saving results")

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    ".claude_plans/demand_actual_test_results.md",
)

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
header = f"""# demand_actual NaN Fix Test Results

Generated: {timestamp}
Script: react-dashboard/tests/test_demand_actual_fix.py

"""

full_output = header + "\n".join(RESULTS)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    f.write(full_output)

log(f"Results saved to: {OUTPUT_PATH}")
log("\nDone.")
