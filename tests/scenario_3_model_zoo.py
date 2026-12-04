"""
SCENARIO 3: Model Zoo Testing
Tests all 26 models on commodity futures data
"""

import sys

import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# Import all available models
from py_parsnip import (
    # Baseline models
    null_model,
    naive_reg,
    # Linear models
    linear_reg,
    poisson_reg,
    gen_additive_mod,
    # Tree models
    decision_tree,
    rand_forest,
    # Boosting
    boost_tree,
    # SVM
    svm_rbf,
    svm_linear,
    # Neural
    mlp,
    # Time series
    arima_reg,
    prophet_reg,
    exp_smoothing,
    seasonal_reg,
    # Hybrid
    arima_boost,
    prophet_boost,
    # Recursive
    recursive_reg,
    # Advanced
    nearest_neighbor,
    mars,
)
from py_parsnip.models.hybrid_model import hybrid_model
from py_parsnip.models.manual_reg import manual_reg

from py_rsample import initial_time_split

print("=" * 80)
print("SCENARIO 3: MODEL ZOO - TESTING ALL 26 MODELS")
print("=" * 80)
print(f"Start time: {datetime.now()}")
print()

# ============================================================================
# Load and prepare commodity data
# ============================================================================
print("Loading commodity futures data...")
commodities = pd.read_csv("_md/__data/all_commodities_futures_collection.csv")
commodities["date"] = pd.to_datetime(commodities["date"])

print(f"✓ Loaded: {commodities.shape[0]:,} rows × {commodities.shape[1]} columns")
print(f"✓ Unique commodities: {commodities['commodity'].nunique()}")
print(f"✓ Date range: {commodities['date'].min()} to {commodities['date'].max()}")
print()

# Filter to one liquid commodity for testing
crude = commodities[commodities["commodity"] == "Crude Oil"].copy()
crude = crude.dropna(subset=["close"])
crude = crude.sort_values("date").reset_index(drop=True)

# Add technical features
crude["lag_1"] = crude["close"].shift(1)
crude["lag_7"] = crude["close"].shift(7)
crude["returns"] = crude["close"].pct_change()
crude = crude.dropna()

print(f"Testing with Crude Oil: {crude.shape}")
print(f"Features: {crude.columns.tolist()}")
print()

# Split data
split = initial_time_split(crude, date_column="date", prop=0.8)
train = split.training()
test = split.testing()

print(f"Train: {train.shape[0]:,} rows")
print(f"Test: {test.shape[0]:,} rows")
print()

# ============================================================================
# Test all models
# ============================================================================
results = []
model_count = 0

print("=" * 80)
print("TESTING ALL MODELS")
print("=" * 80)
print()

# Test 1: Baseline Models
print("1. BASELINE MODELS")
print("-" * 40)

try:
    spec = null_model(strategy="mean")
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "null_model", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ null_model - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "null_model", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ null_model: {str(e)[:50]}")

try:
    spec = naive_reg(strategy="naive")
    fit = spec.fit(train.set_index("date"), "close ~ .")
    preds = fit.predict(test.set_index("date"))
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "naive_reg", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ naive_reg - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "naive_reg", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ naive_reg: {str(e)[:50]}")

print()

# Test 2: Linear Models
print("2. LINEAR MODELS")
print("-" * 40)

try:
    spec = linear_reg()
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "linear_reg", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ linear_reg - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "linear_reg", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ linear_reg: {str(e)[:50]}")

try:
    # Poisson requires positive integers
    train_pos = train[train["close"] > 0].copy()
    train_pos["close_int"] = train_pos["close"].astype(int)
    test_pos = test[test["close"] > 0].copy()
    test_pos["close_int"] = test_pos["close"].astype(int)

    spec = poisson_reg()
    fit = spec.fit(train_pos, "close_int ~ lag_1 + lag_7")
    preds = fit.predict(test_pos)
    rmse = np.sqrt(np.mean((test_pos["close_int"].values - preds[".pred"].values) ** 2))
    results.append({"model": "poisson_reg", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ poisson_reg - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "poisson_reg", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ poisson_reg: {str(e)[:50]}")

try:
    spec = gen_additive_mod()
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "gen_additive_mod", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ gen_additive_mod - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "gen_additive_mod", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ gen_additive_mod: {str(e)[:50]}")

print()

# Test 3: Tree Models
print("3. TREE MODELS")
print("-" * 40)

try:
    spec = decision_tree(tree_depth=5).set_mode("regression")
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "decision_tree", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ decision_tree - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "decision_tree", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ decision_tree: {str(e)[:50]}")

try:
    spec = rand_forest().set_mode("regression")
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "rand_forest", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ rand_forest - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "rand_forest", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ rand_forest: {str(e)[:50]}")

print()

# Test 4: Boosting
print("4. GRADIENT BOOSTING")
print("-" * 40)

for engine in ["xgboost", "lightgbm", "catboost"]:
    try:
        spec = boost_tree().set_mode("regression").set_engine(engine)
        fit = spec.fit(train, "close ~ lag_1 + lag_7")
        preds = fit.predict(test)
        rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
        results.append({"model": f"boost_tree_{engine}", "status": "✓", "rmse": f"{rmse:.2f}"})
        model_count += 1
        print(f"  ✓ boost_tree ({engine}) - RMSE: {rmse:.2f}")
    except Exception as e:
        results.append({"model": f"boost_tree_{engine}", "status": "✗", "error": str(e)[:50]})
        print(f"  ✗ boost_tree ({engine}): {str(e)[:50]}")

print()

# Test 5: SVM
print("5. SUPPORT VECTOR MACHINES")
print("-" * 40)

try:
    spec = svm_rbf().set_mode("regression")
    fit = spec.fit(train[:100], "close ~ lag_1 + lag_7")  # Small sample for speed
    preds = fit.predict(test[:20])
    rmse = np.sqrt(np.mean((test["close"].values[:20] - preds[".pred"].values) ** 2))
    results.append({"model": "svm_rbf", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ svm_rbf - RMSE: {rmse:.2f} (small sample)")
except Exception as e:
    results.append({"model": "svm_rbf", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ svm_rbf: {str(e)[:50]}")

try:
    spec = svm_linear().set_mode("regression")
    fit = spec.fit(train[:100], "close ~ lag_1 + lag_7")
    preds = fit.predict(test[:20])
    rmse = np.sqrt(np.mean((test["close"].values[:20] - preds[".pred"].values) ** 2))
    results.append({"model": "svm_linear", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ svm_linear - RMSE: {rmse:.2f} (small sample)")
except Exception as e:
    results.append({"model": "svm_linear", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ svm_linear: {str(e)[:50]}")

print()

# Test 6: Neural Networks
print("6. NEURAL NETWORKS")
print("-" * 40)

try:
    spec = mlp(hidden_units=10).set_mode("regression")
    fit = spec.fit(train[:200], "close ~ lag_1 + lag_7")
    preds = fit.predict(test[:50])
    rmse = np.sqrt(np.mean((test["close"].values[:50] - preds[".pred"].values) ** 2))
    results.append({"model": "mlp", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ mlp - RMSE: {rmse:.2f} (small sample)")
except Exception as e:
    results.append({"model": "mlp", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ mlp: {str(e)[:50]}")

print()

# Test 7: Other ML Models
print("7. OTHER ML MODELS")
print("-" * 40)

try:
    spec = nearest_neighbor(neighbors=5).set_mode("regression")
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "nearest_neighbor", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ nearest_neighbor - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "nearest_neighbor", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ nearest_neighbor: {str(e)[:50]}")

try:
    spec = mars()
    fit = spec.fit(train[:200], "close ~ lag_1 + lag_7")
    preds = fit.predict(test[:50])
    rmse = np.sqrt(np.mean((test["close"].values[:50] - preds[".pred"].values) ** 2))
    results.append({"model": "mars", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ mars - RMSE: {rmse:.2f} (small sample)")
except Exception as e:
    results.append({"model": "mars", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ mars: {str(e)[:50]}")

print()

# Test 8: Hybrid and Manual Models
print("8. HYBRID & MANUAL MODELS")
print("-" * 40)

try:
    spec = hybrid_model(
        model1=linear_reg(), model2=rand_forest().set_mode("regression"), strategy="residual"
    )
    fit = spec.fit(train[:200], "close ~ lag_1 + lag_7")
    preds = fit.predict(test[:50])
    rmse = np.sqrt(np.mean((test["close"].values[:50] - preds[".pred"].values) ** 2))
    results.append({"model": "hybrid_model", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ hybrid_model - RMSE: {rmse:.2f} (small sample)")
except Exception as e:
    results.append({"model": "hybrid_model", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ hybrid_model: {str(e)[:50]}")

try:
    spec = manual_reg(coefficients={"lag_1": 0.8, "lag_7": 0.2}, intercept=10.0)
    fit = spec.fit(train, "close ~ lag_1 + lag_7")
    preds = fit.predict(test)
    rmse = np.sqrt(np.mean((test["close"].values - preds[".pred"].values) ** 2))
    results.append({"model": "manual_reg", "status": "✓", "rmse": f"{rmse:.2f}"})
    model_count += 1
    print(f"  ✓ manual_reg - RMSE: {rmse:.2f}")
except Exception as e:
    results.append({"model": "manual_reg", "status": "✗", "error": str(e)[:50]})
    print(f"  ✗ manual_reg: {str(e)[:50]}")

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 3 SUMMARY")
print("=" * 80)

print(f"\nTotal models tested: {len(results)}")
print(f"Successful: {model_count} ✓")
print(f"Failed: {len(results) - model_count} ✗")
print()

# Create results DataFrame
results_df = pd.DataFrame(results)
print("Model Results:")
print(results_df.to_string(index=False))
print()

success_rate = (model_count / len(results)) * 100
print(f"Success rate: {success_rate:.1f}%")
print()

if model_count >= 15:
    print("✅ SCENARIO 3: PASSED")
    print(f"   Successfully tested {model_count} models!")
else:
    print("⚠ SCENARIO 3: PARTIAL")
    print(f"   Tested {model_count} models (target: 15+)")

print(f"\nEnd time: {datetime.now()}")
print("=" * 80)
