"""
Comprehensive Time Series Integration Test
Tests recipes, workflows, workflow sets, tuning, and cross-validation with daily and monthly data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytest

from py_recipes import recipe, all_numeric_predictors, all_nominal_predictors
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, decision_tree
from py_rsample import time_series_cv, initial_time_split
from py_tune import tune_grid, grid_regular, tune, finalize_workflow
from py_yardstick import metric_set, rmse, mae, r_squared

# ============================================================================
# DATA GENERATION FUNCTIONS
# ============================================================================


def generate_daily_data(seed=42):
    """Generate synthetic daily time series data (3 years)."""
    np.random.seed(seed)

    # Date range: 2021-01-01 to 2023-12-31 (1095 days)
    dates = pd.date_range("2021-01-01", "2023-12-31", freq="D")
    n = len(dates)

    # Create trend
    trend = np.linspace(100, 200, n)

    # Create weekly seasonality (7-day cycle)
    weekly_seasonality = 20 * np.sin(2 * np.pi * np.arange(n) / 7)

    # Create noise
    noise = np.random.normal(0, 10, n)

    # Sales = trend + seasonality + noise
    sales = trend + weekly_seasonality + noise

    # Temperature with seasonal pattern
    temperature = 20 + 15 * np.sin(2 * np.pi * np.arange(n) / 365.25) + np.random.normal(0, 3, n)

    # Day of week
    day_of_week = pd.Series(dates).dt.day_name().values

    # Is weekend
    is_weekend = pd.Series(dates).dt.dayofweek.isin([5, 6]).astype(int).values

    # Create DataFrame
    df = pd.DataFrame(
        {
            "date": dates,
            "sales": sales,
            "temperature": temperature,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
        }
    )

    # Add lag features (shifted sales)
    df["lag_7"] = df["sales"].shift(7)
    df["lag_14"] = df["sales"].shift(14)

    # Add rolling mean
    df["rolling_mean_7"] = df["sales"].shift(1).rolling(window=7, min_periods=1).mean()

    # Drop initial NaN rows from lag features
    df = df.dropna().reset_index(drop=True)

    return df


def generate_monthly_data(seed=42):
    """Generate synthetic monthly time series data (10 years)."""
    np.random.seed(seed)

    # Date range: 2014-01-01 to 2023-12-31 (120 months)
    dates = pd.date_range("2014-01-01", "2023-12-31", freq="MS")
    n = len(dates)

    # Create trend
    trend = np.linspace(1000, 2000, n)

    # Create yearly seasonality (12-month cycle)
    yearly_seasonality = 200 * np.sin(2 * np.pi * np.arange(n) / 12)

    # Create noise
    noise = np.random.normal(0, 50, n)

    # Revenue = trend + seasonality + noise
    revenue = trend + yearly_seasonality + noise

    # Marketing spend
    marketing_spend = 100 + 50 * np.random.rand(n)

    # Month name
    month = pd.Series(dates).dt.month_name().values

    # Quarter
    quarter = pd.Series(dates).dt.quarter.map(lambda x: f"Q{x}").values

    # Create DataFrame
    df = pd.DataFrame(
        {
            "date": dates,
            "revenue": revenue,
            "marketing_spend": marketing_spend,
            "month": month,
            "quarter": quarter,
        }
    )

    # Add lag features
    df["lag_1"] = df["revenue"].shift(1)
    df["lag_12"] = df["revenue"].shift(12)

    # Add rolling mean
    df["rolling_mean_3"] = df["revenue"].shift(1).rolling(window=3, min_periods=1).mean()

    # Drop initial NaN rows from lag features
    df = df.dropna().reset_index(drop=True)

    return df


# ============================================================================
# RECIPE TESTING
# ============================================================================


def test_recipes_daily():
    """Test 3 recipe strategies with daily data."""
    df = generate_daily_data()

    # Recipe 1: Minimal preprocessing
    rec1 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors())
        .step_naomit()
    )

    # Recipe 2: Feature engineering
    rec2 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_poly(["lag_7", "lag_14"], degree=2)
        .step_dummy(all_nominal_predictors())
        .step_pca(all_numeric_predictors(), num_comp=5)
    )

    # Recipe 3: Advanced preprocessing
    rec3 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_interact(["temperature", "is_weekend"])
        .step_dummy(all_nominal_predictors())
        .step_select_corr(outcome="sales", threshold=0.9)
    )

    # Test each recipe
    for i, rec in enumerate([rec1, rec2, rec3], 1):
        # Prep and bake
        prepped = rec.prep(df)
        baked = prepped.bake(df)

        # Validations
        assert baked is not None, f"Recipe {i}: bake() returned None"
        assert len(baked) > 0, f"Recipe {i}: baked data is empty"
        # Note: Recipes preserve datetime columns, they just don't transform them
        assert not baked.isnull().any().any(), f"Recipe {i}: NaN values in baked data"

        print(f"✅ Recipe {i} (daily): prep/bake successful - shape {baked.shape}")


def test_recipes_monthly():
    """Test 3 recipe strategies with monthly data."""
    df = generate_monthly_data()

    # Recipe 1: Minimal preprocessing
    rec1 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors())
        .step_naomit()
    )

    # Recipe 2: Feature engineering
    rec2 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_poly(["lag_1", "lag_12"], degree=2)
        .step_dummy(all_nominal_predictors())
        .step_pca(all_numeric_predictors(), num_comp=3)
    )

    # Recipe 3: Advanced preprocessing
    rec3 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_interact(["marketing_spend", "lag_1"])
        .step_dummy(all_nominal_predictors())
        .step_select_corr(outcome="revenue", threshold=0.9)
    )

    # Test each recipe
    for i, rec in enumerate([rec1, rec2, rec3], 1):
        # Prep and bake
        prepped = rec.prep(df)
        baked = prepped.bake(df)

        # Validations
        assert baked is not None, f"Recipe {i}: bake() returned None"
        assert len(baked) > 0, f"Recipe {i}: baked data is empty"
        # Note: Recipes preserve datetime columns, they just don't transform them
        assert not baked.isnull().any().any(), f"Recipe {i}: NaN values in baked data"

        print(f"✅ Recipe {i} (monthly): prep/bake successful - shape {baked.shape}")


# ============================================================================
# WORKFLOW TESTING
# ============================================================================


def test_workflows_daily():
    """Test workflows with daily data."""
    df = generate_daily_data()

    # Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()
    test = split.assessment()

    # Models to test
    models = [
        linear_reg(),
        rand_forest(trees=100).set_mode("regression"),
        decision_tree(tree_depth=10).set_mode("regression"),
    ]

    # Test formula-based workflows
    for i, model in enumerate(models, 1):
        wf = workflow().add_formula("sales ~ .").add_model(model)
        fit = wf.fit(train)
        preds = fit.predict(test)

        # Validations
        assert preds is not None, f"Model {i}: predictions are None"
        assert ".pred" in preds.columns, f"Model {i}: .pred column missing"
        assert len(preds) == len(test), f"Model {i}: prediction length mismatch"
        assert not preds[".pred"].isnull().any(), f"Model {i}: NaN in predictions"

        # Extract outputs
        outputs, coeffs, stats = fit.extract_outputs()
        assert outputs is not None, f"Model {i}: outputs DataFrame is None"
        assert "fitted" in outputs.columns, f"Model {i}: fitted column missing"

        print(f"✅ Workflow {i} (daily, formula): fit/predict successful")

    # Test recipe-based workflows
    rec = recipe().step_normalize(all_numeric_predictors()).step_dummy(all_nominal_predictors())

    for i, model in enumerate(models, 1):
        wf = workflow().add_recipe(rec).add_model(model)
        fit = wf.fit(train)
        preds = fit.predict(test)

        # Validations
        assert preds is not None, f"Model {i} (recipe): predictions are None"
        assert ".pred" in preds.columns, f"Model {i} (recipe): .pred column missing"
        assert len(preds) == len(test), f"Model {i} (recipe): prediction length mismatch"

        print(f"✅ Workflow {i} (daily, recipe): fit/predict successful")


def test_workflows_monthly():
    """Test workflows with monthly data."""
    df = generate_monthly_data()

    # Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()
    test = split.assessment()

    # Models to test
    models = [
        linear_reg(),
        rand_forest(trees=100).set_mode("regression"),
        decision_tree(tree_depth=10).set_mode("regression"),
    ]

    # Test formula-based workflows
    for i, model in enumerate(models, 1):
        wf = workflow().add_formula("revenue ~ .").add_model(model)
        fit = wf.fit(train)
        preds = fit.predict(test)

        # Validations
        assert preds is not None, f"Model {i}: predictions are None"
        assert ".pred" in preds.columns, f"Model {i}: .pred column missing"
        assert len(preds) == len(test), f"Model {i}: prediction length mismatch"

        print(f"✅ Workflow {i} (monthly, formula): fit/predict successful")

    # Test recipe-based workflows
    rec = recipe().step_normalize(all_numeric_predictors()).step_dummy(all_nominal_predictors())

    for i, model in enumerate(models, 1):
        wf = workflow().add_recipe(rec).add_model(model)
        fit = wf.fit(train)
        preds = fit.predict(test)

        # Validations
        assert preds is not None, f"Model {i} (recipe): predictions are None"
        assert ".pred" in preds.columns, f"Model {i} (recipe): .pred column missing"

        print(f"✅ Workflow {i} (monthly, recipe): fit/predict successful")


# ============================================================================
# CROSS-VALIDATION TESTING
# ============================================================================


def test_cv_daily():
    """Test time series cross-validation with daily data."""
    df = generate_daily_data()

    # Split for training
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()

    # Create CV folds
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="18 months",
        assess="3 months",
        skip="1 month",
        cumulative=False,
    )

    # Validations
    assert cv_folds is not None, "CV folds are None"
    assert len(cv_folds.splits) > 0, "No CV folds created"

    # Check each fold
    for i, split in enumerate(cv_folds.splits, 1):
        analysis_data = split.analysis()
        assessment_data = split.assessment()

        assert len(analysis_data) > 0, f"Fold {i}: empty analysis data"
        assert len(assessment_data) > 0, f"Fold {i}: empty assessment data"

        # Check temporal ordering (last analysis date < first assessment date)
        last_analysis = analysis_data["date"].max()
        first_assessment = assessment_data["date"].min()
        assert last_analysis < first_assessment, f"Fold {i}: temporal order violation"

    print(f"✅ CV (daily): {len(cv_folds.splits)} folds created, temporal order verified")


def test_cv_monthly():
    """Test time series cross-validation with monthly data."""
    df = generate_monthly_data()

    # Split for training
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()

    # Create CV folds
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="60 months",
        assess="12 months",
        skip="6 months",
        cumulative=False,
    )

    # Validations
    assert cv_folds is not None, "CV folds are None"
    assert len(cv_folds.splits) > 0, "No CV folds created"

    # Check each fold
    for i, split in enumerate(cv_folds.splits, 1):
        analysis_data = split.analysis()
        assessment_data = split.assessment()

        assert len(analysis_data) > 0, f"Fold {i}: empty analysis data"
        assert len(assessment_data) > 0, f"Fold {i}: empty assessment data"

        # Check temporal ordering
        last_analysis = analysis_data["date"].max()
        first_assessment = assessment_data["date"].min()
        assert last_analysis < first_assessment, f"Fold {i}: temporal order violation"

    print(f"✅ CV (monthly): {len(cv_folds.splits)} folds created, temporal order verified")


# ============================================================================
# WORKFLOW SET TESTING
# ============================================================================


def test_workflowset_daily():
    """Test workflow set with daily data."""
    df = generate_daily_data()

    # Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()

    # Create CV folds (fewer for speed)
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="18 months",
        assess="3 months",
        skip="3 months",  # Larger skip for fewer folds
        cumulative=False,
    )

    # Create 3 recipes
    rec1 = recipe().step_normalize(all_numeric_predictors()).step_dummy(all_nominal_predictors())
    rec2 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_poly(["lag_7"], degree=2)
        .step_dummy(all_nominal_predictors())
    )
    rec3 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors())
        .step_pca(all_numeric_predictors(), num_comp=3)
    )

    # Create workflow set (3 recipes × 2 models = 6 workflows for speed)
    wf_set = WorkflowSet.from_cross(
        preproc=[rec1, rec2, rec3],
        models=[
            linear_reg(),
            rand_forest(trees=50).set_mode("regression"),  # Fewer trees for speed
        ],
    )

    # Evaluate all workflows
    results = wf_set.fit_resamples(resamples=cv_folds, metrics=metric_set(rmse, mae, r_squared))

    # Validations
    assert results is not None, "Results are None"

    # Collect metrics
    metrics = results.collect_metrics()
    assert metrics is not None, "Metrics are None"
    assert len(metrics) > 0, "No metrics collected"
    assert "wflow_id" in metrics.columns, "wflow_id column missing"
    assert "metric" in metrics.columns, "metric column missing"

    # Rank results
    ranked = results.rank_results("rmse", n=10)
    assert ranked is not None, "Ranked results are None"
    assert len(ranked) > 0, "No ranked results"

    print(
        f"✅ WorkflowSet (daily): {len(wf_set)} workflows evaluated across {len(cv_folds.splits)} folds"
    )
    print(f"   Best RMSE: {ranked.iloc[0]['rmse_mean']:.2f}")


def test_workflowset_monthly():
    """Test workflow set with monthly data."""
    df = generate_monthly_data()

    # Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()

    # Create CV folds (fewer for speed)
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="24 months",
        assess="6 months",
        skip="6 months",  # Larger skip for fewer folds
        cumulative=False,
    )

    # Create 3 recipes
    rec1 = recipe().step_normalize(all_numeric_predictors()).step_dummy(all_nominal_predictors())
    rec2 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_poly(["lag_1"], degree=2)
        .step_dummy(all_nominal_predictors())
    )
    rec3 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors())
        .step_pca(all_numeric_predictors(), num_comp=2)
    )

    # Create workflow set (3 recipes × 2 models = 6 workflows for speed)
    wf_set = WorkflowSet.from_cross(
        preproc=[rec1, rec2, rec3],
        models=[
            linear_reg(),
            rand_forest(trees=50).set_mode("regression"),  # Fewer trees for speed
        ],
    )

    # Evaluate all workflows
    results = wf_set.fit_resamples(resamples=cv_folds, metrics=metric_set(rmse, mae, r_squared))

    # Validations
    assert results is not None, "Results are None"

    # Collect metrics
    metrics = results.collect_metrics()
    assert metrics is not None, "Metrics are None"
    assert len(metrics) > 0, "No metrics collected"

    # Rank results
    ranked = results.rank_results("rmse", n=10)
    assert ranked is not None, "Ranked results are None"
    assert len(ranked) > 0, "No ranked results"

    print(
        f"✅ WorkflowSet (monthly): {len(wf_set)} workflows evaluated across {len(cv_folds.splits)} folds"
    )
    print(f"   Best RMSE: {ranked.iloc[0]['rmse_mean']:.2f}")


# ============================================================================
# HYPERPARAMETER TUNING TESTING
# ============================================================================


def test_tuning_daily():
    """Test hyperparameter tuning with daily data."""
    df = generate_daily_data()

    # Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()

    # Create CV folds (fewer for speed)
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="18 months",
        assess="3 months",
        skip="6 months",  # Larger skip for fewer folds
        cumulative=False,
    )

    # Create tunable spec (smaller grid for speed)
    rf_spec = rand_forest(trees=tune(), min_n=tune()).set_mode("regression")

    # Create workflow with recipe (formula required for recipe to know outcome)
    rec = (
        recipe("sales ~ .")
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors())
    )
    wf = workflow().add_recipe(rec).add_model(rf_spec)

    # Define grid (2×2 for speed)
    grid = grid_regular(
        {"trees": {"range": (50, 100), "levels": 2}, "min_n": {"range": (5, 10), "levels": 2}}
    )

    # Tune
    tune_results = tune_grid(wf, resamples=cv_folds, grid=grid, metrics=metric_set(rmse, mae))

    # Validations
    assert tune_results is not None, "Tune results are None"
    assert hasattr(tune_results, "show_best"), "show_best method missing"
    assert hasattr(tune_results, "select_best"), "select_best method missing"

    # Get best parameters
    best = tune_results.select_best("rmse", maximize=False)
    assert best is not None, "Best parameters are None"
    assert "trees" in best, "trees parameter missing"
    assert "min_n" in best, "min_n parameter missing"

    # Finalize workflow
    final_wf = finalize_workflow(wf, best)
    assert final_wf is not None, "Finalized workflow is None"

    # Fit final workflow
    final_fit = final_wf.fit(train)
    assert final_fit is not None, "Final fit is None"

    print(f"✅ Tuning (daily): {len(grid)} grid points evaluated")
    print(f"   Best trees: {best['trees']}, Best min_n: {best['min_n']}")


def test_tuning_monthly():
    """Test hyperparameter tuning with monthly data."""
    df = generate_monthly_data()

    # Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()

    # Create CV folds (fewer for speed)
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="24 months",
        assess="6 months",
        skip="6 months",  # Larger skip for fewer folds
        cumulative=False,
    )

    # Create tunable spec (smaller grid for speed)
    rf_spec = rand_forest(trees=tune(), min_n=tune()).set_mode("regression")

    # Create workflow with recipe (formula required for recipe to know outcome)
    rec = (
        recipe("revenue ~ .")
        .step_normalize(all_numeric_predictors())
        .step_dummy(all_nominal_predictors())
    )
    wf = workflow().add_recipe(rec).add_model(rf_spec)

    # Define grid (2×2 for speed)
    grid = grid_regular(
        {"trees": {"range": (50, 100), "levels": 2}, "min_n": {"range": (5, 10), "levels": 2}}
    )

    # Tune
    tune_results = tune_grid(wf, resamples=cv_folds, grid=grid, metrics=metric_set(rmse, mae))

    # Validations
    assert tune_results is not None, "Tune results are None"

    # Get best parameters
    best = tune_results.select_best("rmse", maximize=False)
    assert best is not None, "Best parameters are None"

    # Finalize workflow
    final_wf = finalize_workflow(wf, best)
    final_fit = final_wf.fit(train)
    assert final_fit is not None, "Final fit is None"

    print(f"✅ Tuning (monthly): {len(grid)} grid points evaluated")
    print(f"   Best trees: {best['trees']}, Best min_n: {best['min_n']}")


# ============================================================================
# FULL INTEGRATION TESTING
# ============================================================================


def test_full_pipeline_daily():
    """Full integration test with daily data."""
    print("\n" + "=" * 80)
    print("FULL PIPELINE TEST - DAILY DATA")
    print("=" * 80)

    # 1. Load data
    df = generate_daily_data()
    print(f"1. Generated daily data: {len(df)} rows")

    # 2. Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()
    test = split.assessment()
    print(f"2. Split data: {len(train)} train, {len(test)} test")

    # 3. Create CV folds
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="12 months",
        assess="3 months",
        skip="6 months",
        cumulative=False,
    )
    print(f"3. Created {len(cv_folds.splits)} CV folds")

    # 4. Create recipes (smaller set for speed)
    rec1 = recipe().step_normalize(all_numeric_predictors()).step_dummy(all_nominal_predictors())
    rec2 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_poly(["lag_7"], degree=2)
        .step_dummy(all_nominal_predictors())
    )
    print("4. Created 2 recipes")

    # 5. Create workflow set (2 recipes × 2 models = 4 workflows)
    wf_set = WorkflowSet.from_cross(
        preproc=[rec1, rec2], models=[linear_reg(), rand_forest(trees=50).set_mode("regression")]
    )
    print(f"5. Created workflow set: {len(wf_set)} workflows")

    # 6. Evaluate with CV
    results = wf_set.fit_resamples(resamples=cv_folds, metrics=metric_set(rmse, mae))
    print("6. Evaluated all workflows with CV")

    # 7. Rank workflows
    ranked = results.rank_results("rmse", n=10)
    best_wf_id = ranked.iloc[0]["wflow_id"]
    print(f"7. Best workflow: {best_wf_id} (RMSE: {ranked.iloc[0]['rmse_mean']:.2f})")

    # 8. Get best workflow and fit on full training data
    best_wf = wf_set[best_wf_id]
    best_fit = best_wf.fit(train)
    print("8. Fitted best workflow on full training data")

    # 9. Evaluate on test set
    test_preds = best_fit.predict(test)
    test_rmse = rmse(test["sales"].values, test_preds[".pred"].values).iloc[0]["value"]
    test_mae = mae(test["sales"].values, test_preds[".pred"].values).iloc[0]["value"]
    print(f"9. Test set evaluation: RMSE={test_rmse:.2f}, MAE={test_mae:.2f}")

    # 10. Extract outputs
    outputs, coeffs, stats = best_fit.extract_outputs()
    print(f"10. Extracted outputs: {len(outputs)} rows")

    # Final validations
    assert test_rmse is not None and not np.isnan(test_rmse), "Test RMSE is invalid"
    assert test_rmse > 0, "Test RMSE should be positive"

    print("\n✅ FULL PIPELINE (DAILY) - SUCCESS")
    print("=" * 80)


def test_full_pipeline_monthly():
    """Full integration test with monthly data."""
    print("\n" + "=" * 80)
    print("FULL PIPELINE TEST - MONTHLY DATA")
    print("=" * 80)

    # 1. Load data
    df = generate_monthly_data()
    print(f"1. Generated monthly data: {len(df)} rows")

    # 2. Split data
    split = initial_time_split(df, prop=0.8)
    train = split.analysis()
    test = split.assessment()
    print(f"2. Split data: {len(train)} train, {len(test)} test")

    # 3. Create CV folds
    cv_folds = time_series_cv(
        train,
        date_column="date",
        initial="24 months",
        assess="6 months",
        skip="6 months",
        cumulative=False,
    )
    print(f"3. Created {len(cv_folds.splits)} CV folds")

    # 4. Create recipes
    rec1 = recipe().step_normalize(all_numeric_predictors()).step_dummy(all_nominal_predictors())
    rec2 = (
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_poly(["lag_1"], degree=2)
        .step_dummy(all_nominal_predictors())
    )
    print("4. Created 2 recipes")

    # 5. Create workflow set
    wf_set = WorkflowSet.from_cross(
        preproc=[rec1, rec2], models=[linear_reg(), rand_forest(trees=50).set_mode("regression")]
    )
    print(f"5. Created workflow set: {len(wf_set)} workflows")

    # 6. Evaluate with CV
    results = wf_set.fit_resamples(resamples=cv_folds, metrics=metric_set(rmse, mae))
    print("6. Evaluated all workflows with CV")

    # 7. Rank workflows
    ranked = results.rank_results("rmse", n=10)
    best_wf_id = ranked.iloc[0]["wflow_id"]
    print(f"7. Best workflow: {best_wf_id} (RMSE: {ranked.iloc[0]['rmse_mean']:.2f})")

    # 8. Get best workflow and fit on full training data
    best_wf = wf_set[best_wf_id]
    best_fit = best_wf.fit(train)
    print("8. Fitted best workflow on full training data")

    # 9. Evaluate on test set
    test_preds = best_fit.predict(test)
    test_rmse = rmse(test["revenue"].values, test_preds[".pred"].values).iloc[0]["value"]
    test_mae = mae(test["revenue"].values, test_preds[".pred"].values).iloc[0]["value"]
    print(f"9. Test set evaluation: RMSE={test_rmse:.2f}, MAE={test_mae:.2f}")

    # 10. Extract outputs
    outputs, coeffs, stats = best_fit.extract_outputs()
    print(f"10. Extracted outputs: {len(outputs)} rows")

    # Final validations
    assert test_rmse is not None and not np.isnan(test_rmse), "Test RMSE is invalid"
    assert test_rmse > 0, "Test RMSE should be positive"

    print("\n✅ FULL PIPELINE (MONTHLY) - SUCCESS")
    print("=" * 80)


# ============================================================================
# MAIN TEST EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("COMPREHENSIVE TIME SERIES INTEGRATION TEST SUITE")
    print("=" * 80)

    tests = [
        ("Recipe Testing - Daily", test_recipes_daily),
        ("Recipe Testing - Monthly", test_recipes_monthly),
        ("Workflow Testing - Daily", test_workflows_daily),
        ("Workflow Testing - Monthly", test_workflows_monthly),
        ("Cross-Validation - Daily", test_cv_daily),
        ("Cross-Validation - Monthly", test_cv_monthly),
        ("WorkflowSet - Daily", test_workflowset_daily),
        ("WorkflowSet - Monthly", test_workflowset_monthly),
        ("Hyperparameter Tuning - Daily", test_tuning_daily),
        ("Hyperparameter Tuning - Monthly", test_tuning_monthly),
        ("Full Pipeline - Daily", test_full_pipeline_daily),
        ("Full Pipeline - Monthly", test_full_pipeline_monthly),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        print(f"\n{'='*80}")
        print(f"Running: {name}")
        print(f"{'='*80}")

        try:
            test_func()
            passed += 1
            print(f"✅ PASSED: {name}")
        except Exception as e:
            failed += 1
            print(f"❌ FAILED: {name}")
            print(f"   Error: {str(e)}")
            import traceback

            traceback.print_exc()

    print("\n" + "=" * 80)
    print("COMPREHENSIVE TEST SUITE - FINAL RESULTS")
    print("=" * 80)
    print(f"Total Tests: {passed + failed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success Rate: {100*passed/(passed+failed):.1f}%")
    print("=" * 80)

    if failed == 0:
        print("\n🎉 ALL TESTS PASSED! 🎉")
    else:
        print(f"\n⚠️  {failed} test(s) failed - review errors above")
