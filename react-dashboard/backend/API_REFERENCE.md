# API Reference - Interpretability & Conformal Prediction

This document provides reference for the newly added interpretability and conformal prediction endpoints.

## Base URL

All endpoints are prefixed with `/api` (configurable via `API_PREFIX` in settings).

---

## Interpretability Endpoints (`/api/interpret`)

### 1. GET SHAP Summary
**POST** `/api/interpret/shap/summary`

Get SHAP summary values for feature importance analysis.

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "data_id": "optional-data-id",
  "max_samples": 100,
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "feature_names": ["feature1", "feature2", ...],
  "importance": [0.45, 0.32, ...],
  "values": [[0.1, -0.2, ...], [0.3, 0.1, ...], ...],
  "base_value": 5.2,
  "model_id": "workflow_1_linear_reg"
}
```

---

### 2. GET Force Plot Data
**POST** `/api/interpret/shap/force`

Get force plot data for explaining a single observation.

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "observation_index": 0,
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "base_value": 5.2,
  "features": ["feature1", "feature2", ...],
  "values": [0.3, -0.1, ...],
  "feature_values": [10.5, 2.3, ...],
  "prediction": 5.5,
  "observation_index": 0,
  "model_id": "workflow_1_linear_reg"
}
```

---

### 3. GET Waterfall Plot Data
**POST** `/api/interpret/shap/waterfall`

Get waterfall plot data (force plot sorted by magnitude with cumulative sums).

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "observation_index": 0,
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "base_value": 5.2,
  "features": ["feature2", "feature1", ...],
  "values": [0.3, -0.1, ...],
  "feature_values": [2.3, 10.5, ...],
  "cumulative": [5.2, 5.5, 5.4, ...],
  "prediction": 5.5,
  "observation_index": 0,
  "model_id": "workflow_1_linear_reg"
}
```

---

### 4. GET SHAP Interactions
**POST** `/api/interpret/shap/interactions`

Get SHAP interaction values (requires interaction analysis during execution).

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "data_id": "optional-data-id",
  "max_samples": 100,
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "feature_pairs": [["feature1", "feature2"], ["feature1", "feature3"], ...],
  "values": [[0.05], [0.12], ...],
  "main_feature": "feature1",
  "model_id": "workflow_1_linear_reg"
}
```

---

### 5. GET Temporal SHAP
**POST** `/api/interpret/shap/temporal`

Get temporal SHAP values showing how feature importance changes over time.

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "data_id": "optional-data-id",
  "max_samples": 100,
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "timestamps": ["2023-01-01", "2023-01-02", ...],
  "features": ["feature1", "feature2", ...],
  "values": [[0.1, -0.2, ...], [0.3, 0.1, ...], ...],
  "predictions": [5.5, 5.8, ...],
  "actuals": [5.4, 5.9, ...],
  "model_id": "workflow_1_linear_reg"
}
```

---

### 6. GET SHAP Dependence Plot
**POST** `/api/interpret/shap/dependence`

Get SHAP dependence plot data showing relationship between feature values and SHAP values.

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "feature": "temperature",
  "interaction_feature": "humidity",
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "feature": "temperature",
  "feature_values": [10.5, 12.3, ...],
  "shap_values": [0.3, 0.5, ...],
  "interaction_feature": "humidity",
  "interaction_values": [45.2, 52.1, ...],
  "model_id": "workflow_1_linear_reg"
}
```

---

## Conformal Prediction Endpoints (`/api/conformal`)

### 1. List Available Methods
**GET** `/api/conformal/methods`

Get metadata for all available conformal prediction methods.

**Response:**
```json
[
  {
    "name": "split",
    "description": "Split conformal prediction - fastest, uses calibration set",
    "complexity": "O(1)",
    "best_for": ["Large datasets", "Real-time prediction", "Quick prototyping"]
  },
  {
    "name": "cv+",
    "description": "Cross-validation+ conformal - better data efficiency",
    "complexity": "O(K)",
    "best_for": ["Medium datasets", "Better coverage", "K-fold CV available"]
  },
  {
    "name": "jackknife+",
    "description": "Jackknife+ conformal - tightest intervals, leave-one-out",
    "complexity": "O(n)",
    "best_for": ["Small datasets", "Tightest intervals", "Maximum efficiency"]
  },
  {
    "name": "enbpi",
    "description": "Ensemble batch prediction intervals - for time series",
    "complexity": "O(B)",
    "best_for": ["Time series", "Sequential data", "Ensemble models"]
  },
  {
    "name": "auto",
    "description": "Automatic selection based on model and data characteristics",
    "complexity": "varies",
    "best_for": ["Default choice", "Unknown data characteristics", "General use"]
  }
]
```

---

### 2. GET Conformal Predictions
**POST** `/api/conformal/predict`

Get conformal prediction intervals with coverage guarantees.

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "data_id": "optional-data-id",
  "alpha": 0.05,
  "method": "auto",
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "predictions": [5.5, 5.8, 6.1, ...],
  "lower": [4.8, 5.1, 5.4, ...],
  "upper": [6.2, 6.5, 6.8, ...],
  "coverage": 0.95,
  "method": "jackknife+",
  "alpha": 0.05,
  "model_id": "workflow_1_linear_reg",
  "interval_widths": [1.4, 1.4, 1.4, ...],
  "mean_interval_width": 1.4
}
```

**Parameters:**
- `alpha`: Significance level (1-alpha = target coverage). Default: 0.05 (95% coverage)
- `method`: One of ["split", "cv+", "jackknife+", "enbpi", "auto"]

---

### 3. Compare Methods
**POST** `/api/conformal/compare`

Compare multiple conformal prediction methods on the same data.

**Request Body:**
```json
{
  "workflow_id": "job-uuid-here",
  "data_id": "optional-data-id",
  "alpha": 0.05,
  "methods": ["split", "cv+", "jackknife+"],
  "model_id": "optional-model-filter",
  "group": "optional-group-filter"
}
```

**Response:**
```json
{
  "methods": ["split", "cv+", "jackknife+"],
  "results": {
    "split": {
      "predictions": [...],
      "lower": [...],
      "upper": [...],
      "coverage": 0.94,
      "method": "split",
      "alpha": 0.05,
      "model_id": "workflow_1_linear_reg",
      "interval_widths": [...],
      "mean_interval_width": 1.5
    },
    "cv+": { ... },
    "jackknife+": { ... }
  },
  "alpha": 0.05,
  "model_id": "workflow_1_linear_reg",
  "summary": {
    "methods_compared": ["split", "cv+", "jackknife+"],
    "coverage": {
      "split": 0.94,
      "cv+": 0.95,
      "jackknife+": 0.96
    },
    "mean_interval_width": {
      "split": 1.5,
      "cv+": 1.45,
      "jackknife+": 1.4
    },
    "target_coverage": 0.95,
    "best_coverage": "jackknife+",
    "tightest_intervals": "jackknife+",
    "efficiency": {
      "split": 0.627,
      "cv+": 0.655,
      "jackknife+": 0.686
    },
    "most_efficient": "jackknife+"
  }
}
```

---

### 4. GET Coverage Diagnostics
**GET** `/api/conformal/coverage/{workflow_id}`

Get detailed coverage diagnostics across different data slices.

**Query Parameters:**
- `model_id`: Optional model filter
- `group`: Optional group filter

**Response:**
```json
{
  "workflow_id": "job-uuid-here",
  "model_id": "workflow_1_linear_reg",
  "diagnostics": {
    "split": {
      "overall_coverage": 0.94,
      "quantile_coverage": {
        "q25": 0.93,
        "q50": 0.94,
        "q75": 0.95
      },
      "interval_width_stats": {
        "min": 1.2,
        "max": 1.8,
        "mean": 1.5,
        "median": 1.5,
        "std": 0.15
      },
      "n_predictions": 100,
      "n_actuals": 100
    },
    "cv+": { ... },
    "jackknife+": { ... }
  },
  "methods_analyzed": ["split", "cv+", "jackknife+"]
}
```

---

## Error Responses

All endpoints return standard HTTP error codes:

**404 Not Found:**
```json
{
  "detail": "Results not found for job {job_id}. The workflow may still be running or may have failed."
}
```

**400 Bad Request:**
```json
{
  "detail": "Invalid method 'invalid_method'. Valid methods: ['split', 'cv+', 'jackknife+', 'enbpi', 'auto']"
}
```

**500 Internal Server Error:**
```json
{
  "detail": "Failed to load results: {error_message}"
}
```

---

## Usage Examples

### Example 1: Get SHAP Summary for Model Analysis

```python
import requests

response = requests.post(
    "http://localhost:8000/api/interpret/shap/summary",
    json={
        "workflow_id": "abc-123",
        "max_samples": 200,
        "model_id": "recipe_basic_linear_reg"
    }
)

shap_data = response.json()
print(f"Top 5 features: {shap_data['feature_names'][:5]}")
print(f"Importance: {shap_data['importance'][:5]}")
```

### Example 2: Compare Conformal Methods

```python
import requests

response = requests.post(
    "http://localhost:8000/api/conformal/compare",
    json={
        "workflow_id": "abc-123",
        "alpha": 0.05,
        "methods": ["split", "cv+", "jackknife+"]
    }
)

comparison = response.json()
print(f"Best coverage: {comparison['summary']['best_coverage']}")
print(f"Tightest intervals: {comparison['summary']['tightest_intervals']}")
print(f"Most efficient: {comparison['summary']['most_efficient']}")
```

### Example 3: Get Force Plot for Single Prediction

```python
import requests

response = requests.post(
    "http://localhost:8000/api/interpret/shap/force",
    json={
        "workflow_id": "abc-123",
        "observation_index": 42,
        "model_id": "recipe_basic_linear_reg"
    }
)

force_data = response.json()
print(f"Base value: {force_data['base_value']}")
print(f"Prediction: {force_data['prediction']}")
print("Top contributors:")
for feat, val in zip(force_data['features'][:5], force_data['values'][:5]):
    print(f"  {feat}: {val:+.3f}")
```

---

## Notes

1. **SHAP Values**: Must be generated during workflow execution by enabling `generate_shap: true` in execution config
2. **Conformal Predictions**: Must be enabled during workflow execution by setting `conformal_intervals: true`
3. **Interaction Values**: Require additional computation and are not generated by default
4. **Coverage Guarantees**: Conformal prediction provides finite-sample coverage guarantees under exchangeability assumption
5. **Performance**: Complexity varies by method:
   - `split`: O(1) - Fastest
   - `cv+`: O(K) - K-fold cross-validation
   - `jackknife+`: O(n) - Leave-one-out
   - `enbpi`: O(B) - B bootstrap samples

---

## Integration with Frontend

The frontend can use these endpoints to:

1. Display SHAP summary plots (bar charts of feature importance)
2. Show force plots for individual predictions
3. Create waterfall diagrams for prediction explanations
4. Visualize temporal evolution of feature importance
5. Display dependence plots with interaction effects
6. Compare conformal prediction methods
7. Show prediction intervals with coverage diagnostics
8. Create interactive dashboards combining multiple visualizations

Example frontend workflow:
1. User runs workflow with SHAP and conformal enabled
2. Results are stored with `job_id`
3. Frontend fetches SHAP summary to show feature importance
4. User clicks on prediction → Frontend fetches force plot data
5. User requests prediction intervals → Frontend fetches conformal predictions
6. User compares methods → Frontend displays comparison table and plots
