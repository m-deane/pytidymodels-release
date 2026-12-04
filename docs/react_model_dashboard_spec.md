# React Model Health Dashboard - Complete Project Specification

## Project Overview

Build a comprehensive React application that combines:
1. **Workflow Builder** - Visual interface for creating py-tidymodels workflows (recipes, models, workflow sets)
2. **Model Health Dashboard** - Results visualization replicating the existing Plotly Dash dashboard functionality

The application enables users to define ML workflows through an intuitive UI, execute them via a FastAPI backend, and visualize results in a professional dashboard.

---

## Part 1: Technology Stack

### Frontend
- **React 18+** with TypeScript
- **Tailwind CSS** with custom emerald dark theme
- **Plotly.js** (react-plotly.js) for interactive charts
- **Zustand** for state management
- **React Query (TanStack Query)** for server state
- **React Hook Form + Zod** for form validation
- **Framer Motion** for animations
- **Lucide React** for icons
- **React DnD** for drag-and-drop workflow builder

### Backend
- **FastAPI** with Python 3.11+
- **py-tidymodels** ecosystem (py_parsnip, py_recipes, py_workflows, py_workflowsets, py_tune, py_rsample, py_yardstick)
- **Pydantic** for request/response validation
- **WebSockets** for real-time execution progress

---

## Part 2: Emerald Dark Theme System

### CSS Variables (match existing Plotly Dash theme)
```css
:root {
  /* Background colors */
  --bg-primary: #0f172a;      /* slate-900 - main background */
  --bg-secondary: #1e293b;    /* slate-800 - cards, panels */
  --bg-tertiary: #334155;     /* slate-700 - hover states */

  /* Emerald accents */
  --emerald-900: #064e3b;
  --emerald-800: #065f46;
  --emerald-700: #047857;
  --emerald-600: #059669;     /* header backgrounds */
  --emerald-500: #10b981;     /* primary accent */
  --emerald-400: #34d399;     /* hover accent */
  --emerald-300: #6ee7b7;

  /* Text colors */
  --text-primary: #e2e8f0;    /* slate-200 */
  --text-secondary: #94a3b8;  /* slate-400 */
  --text-muted: #64748b;      /* slate-500 */

  /* Borders */
  --border-primary: #334155;  /* slate-700 */
  --border-secondary: #475569; /* slate-600 */

  /* Status colors */
  --success: #22c55e;
  --warning: #f59e0b;
  --error: #ef4444;
  --info: #3b82f6;
}
```

### Light Theme Variables
```css
[data-theme="light"] {
  --bg-primary: #f8fafc;      /* slate-50 */
  --bg-secondary: #ffffff;
  --bg-tertiary: #f1f5f9;     /* slate-100 */

  --text-primary: #1e293b;    /* slate-800 */
  --text-secondary: #475569;  /* slate-600 */
  --text-muted: #64748b;      /* slate-500 */

  --border-primary: #e2e8f0;  /* slate-200 */
  --border-secondary: #cbd5e1; /* slate-300 */
}
```

---

## Part 3: Workflow Builder Interface

### 3.1 Data Source Configuration

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ DATA SOURCE                                                          [Hide] │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                         📁 Drop CSV/Parquet here                     │   │
│  │                              or click to browse                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Recent Files: [sales_data.csv ▼]  Sample Datasets: [Air Passengers ▼]     │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ DATA PREVIEW                                                    Rows: 1,000 │
├─────────────────────────────────────────────────────────────────────────────┤
│ ┌─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────────┐│
│ │  date   │  sales  │  temp   │  promo  │ region  │ holiday │   trend     ││
│ ├─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────────┤│
│ │2023-01-01│  1250  │  32.5   │    1    │  North  │    0    │   rising    ││
│ │2023-01-02│  1180  │  35.2   │    0    │  North  │    0    │   rising    ││
│ │2023-01-03│  1320  │  28.9   │    1    │  North  │    0    │   rising    ││
│ └─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────────┘│
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ COLUMN ROLES                                                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Outcome (Y):        [sales ▼]           Date Column:    [date ▼]          │
│                                                                             │
│  Group Column:       [region ▼]          ID Column:      [None ▼]          │
│                                                                             │
│  Predictors:         [✓] temp  [✓] promo  [✓] holiday  [✓] trend           │
│                      [ ] Select All   [ ] Auto-detect                       │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ TRAIN/TEST SPLIT                                                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Split Type: (●) Time-based  ( ) Random  ( ) Grouped                       │
│                                                                             │
│  Training Period: [2023-01-01] to [2023-09-30]     ━━━━━━━━━●━━ 75%        │
│  Testing Period:  [2023-10-01] to [2023-12-31]                              │
│                                                                             │
│  Train: 750 rows (75%)  |  Test: 250 rows (25%)                            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Recipe Builder

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ RECIPE BUILDER                                            [Templates ▼]     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ ┌───────────────────────┐  ┌───────────────────────────────────────────────┐│
│ │    STEP PALETTE       │  │              RECIPE PIPELINE                  ││
│ ├───────────────────────┤  ├───────────────────────────────────────────────┤│
│ │ 🔍 Search steps...    │  │                                               ││
│ │                       │  │  ┌─────────────────────────────────────────┐  ││
│ │ ▼ Imputation          │  │  │ 1. step_impute_median                   │  ││
│ │   • step_impute_mean  │  │  │    columns: all_numeric()               │  ││
│ │   • step_impute_median│  │  │    [Configure] [×]                      │  ││
│ │   • step_impute_knn   │  │  └─────────────────────────────────────────┘  ││
│ │   • step_impute_bag   │  │                      │                        ││
│ │                       │  │                      ▼                        ││
│ │ ▼ Normalization       │  │  ┌─────────────────────────────────────────┐  ││
│ │   • step_normalize    │  │  │ 2. step_normalize                       │  ││
│ │   • step_scale        │  │  │    columns: temp, promo                 │  ││
│ │   • step_center       │  │  │    [Configure] [×]                      │  ││
│ │   • step_range        │  │  └─────────────────────────────────────────┘  ││
│ │                       │  │                      │                        ││
│ │ ▼ Time Series         │  │                      ▼                        ││
│ │   • step_lag          │  │  ┌─────────────────────────────────────────┐  ││
│ │   • step_diff         │  │  │ 3. step_lag                             │  ││
│ │   • step_rolling      │  │  │    columns: sales                       │  ││
│ │   • step_fourier      │  │  │    lag: [1, 7, 14]                      │  ││
│ │   • step_date         │  │  │    [Configure] [×]                      │  ││
│ │                       │  │  └─────────────────────────────────────────┘  ││
│ │ ▼ Encoding            │  │                      │                        ││
│ │   • step_dummy        │  │                      ▼                        ││
│ │   • step_one_hot      │  │  ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐  ││
│ │   • step_ordinal      │  │    + Drop step here or click to add           ││
│ │   • step_target       │  │  └ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘  ││
│ │                       │  │                                               ││
│ │ ▼ Feature Engineering │  ├───────────────────────────────────────────────┤│
│ │   • step_poly         │  │ LIVE PREVIEW                     Rows: 750    ││
│ │   • step_interact     │  ├───────────────────────────────────────────────┤│
│ │   • step_spline       │  │ ┌───────┬───────┬───────┬───────┬───────────┐││
│ │   • step_pca          │  │ │ sales │temp_n │promo_n│sales_1│ sales_7   │││
│ │                       │  │ ├───────┼───────┼───────┼───────┼───────────┤││
│ │ ▼ Dimension Reduction │  │ │ 1250  │ 0.45  │ 1.00  │  NA   │    NA     │││
│ │   • step_pca          │  │ │ 1180  │ 0.52  │ 0.00  │ 1250  │    NA     │││
│ │   • step_ica          │  │ │ 1320  │ 0.38  │ 1.00  │ 1180  │    NA     │││
│ │   • step_pls          │  │ └───────┴───────┴───────┴───────┴───────────┘││
│ │   • step_kpca         │  │                                               ││
│ │                       │  │ Output columns: 12 (+5 from original)         ││
│ │ ▼ Feature Selection   │  │                                               ││
│ │   • step_select_shap  │  └───────────────────────────────────────────────┘│
│ │   • step_corr         │                                                   │
│ │   • step_zv           │                                                   │
│ │   • step_nzv          │                                                   │
│ └───────────────────────┘                                                   │
│                                                                             │
│  Recipe Name: [time_series_recipe_1    ]     [Save Recipe] [Clear All]     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### Step Categories (80+ steps from py_recipes)

| Category | Steps |
|----------|-------|
| **Imputation** | step_impute_mean, step_impute_median, step_impute_mode, step_impute_knn, step_impute_bag, step_impute_linear |
| **Normalization** | step_normalize, step_scale, step_center, step_range |
| **Encoding** | step_dummy, step_one_hot, step_ordinal, step_target, step_bin, step_date |
| **Feature Engineering** | step_poly, step_interact, step_spline, step_ns, step_bs |
| **Dimension Reduction** | step_pca, step_ica, step_pls, step_kpca |
| **Time Series** | step_lag, step_diff, step_rolling, step_fourier, step_holiday, step_date |
| **Feature Selection** | step_select_shap, step_select_permutation, step_corr, step_zv, step_nzv, step_select_vif |
| **Transformations** | step_log, step_sqrt, step_boxcox, step_yeojohnson, step_inverse |
| **Filters** | step_filter, step_sample, step_slice, step_naomit |
| **Financial** | step_returns, step_volatility, step_momentum, step_rsi |

#### Column Selectors
```typescript
type ColumnSelector =
  | { type: 'all_predictors' }
  | { type: 'all_numeric' }
  | { type: 'all_nominal' }
  | { type: 'all_outcomes' }
  | { type: 'starts_with', prefix: string }
  | { type: 'ends_with', suffix: string }
  | { type: 'contains', pattern: string }
  | { type: 'matches', regex: string }
  | { type: 'specific', columns: string[] }
  | { type: 'where', condition: string }
```

### 3.3 Model Builder

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ MODEL BUILDER                                                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │                           MODEL GALLERY                                 │ │
│ ├─────────────────────────────────────────────────────────────────────────┤ │
│ │                                                                         │ │
│ │ ▼ LINEAR & GLM                      ▼ TREE-BASED                        │ │
│ │ ┌─────────────┐ ┌─────────────┐     ┌─────────────┐ ┌─────────────┐     │ │
│ │ │ linear_reg  │ │ poisson_reg │     │decision_tree│ │ rand_forest │     │ │
│ │ │   📈        │ │     📊      │     │     🌳      │ │     🌲      │     │ │
│ │ │  sklearn    │ │ statsmodels │     │   sklearn   │ │   sklearn   │     │ │
│ │ │   [Add]     │ │    [Add]    │     │    [Add]    │ │    [Add]    │     │ │
│ │ └─────────────┘ └─────────────┘     └─────────────┘ └─────────────┘     │ │
│ │                                                                         │ │
│ │ ▼ GRADIENT BOOSTING                 ▼ SVM & INSTANCE-BASED              │ │
│ │ ┌─────────────┐ ┌─────────────┐     ┌─────────────┐ ┌─────────────┐     │ │
│ │ │ boost_tree  │ │ boost_tree  │     │   svm_rbf   │ │nearest_neigh│     │ │
│ │ │   xgboost   │ │  lightgbm   │     │     ⭕      │ │     📍      │     │ │
│ │ │     🚀      │ │     ⚡      │     │   sklearn   │ │   sklearn   │     │ │
│ │ │   [Add]     │ │    [Add]    │     │    [Add]    │ │    [Add]    │     │ │
│ │ └─────────────┘ └─────────────┘     └─────────────┘ └─────────────┘     │ │
│ │                                                                         │ │
│ │ ▼ TIME SERIES                       ▼ NEURAL NETWORKS                   │ │
│ │ ┌─────────────┐ ┌─────────────┐     ┌─────────────┐ ┌─────────────┐     │ │
│ │ │  arima_reg  │ │ prophet_reg │     │     mlp     │ │  mars       │     │ │
│ │ │     📉      │ │     🔮      │     │     🧠      │ │     📐      │     │ │
│ │ │ statsmodels │ │   prophet   │     │   sklearn   │ │  py-earth   │     │ │
│ │ │   [Add]     │ │    [Add]    │     │    [Add]    │ │    [Add]    │     │ │
│ │ └─────────────┘ └─────────────┘     └─────────────┘ └─────────────┘     │ │
│ │                                                                         │ │
│ │ ▼ HYBRID & ENSEMBLE                 ▼ BAYESIAN                          │ │
│ │ ┌─────────────┐ ┌─────────────┐     ┌─────────────┐ ┌─────────────┐     │ │
│ │ │ arima_boost │ │prophet_boost│     │poisson_bayes│ │logistic_bays│     │ │
│ │ │   📈+🚀     │ │   🔮+🚀     │     │     📊🎲    │ │    📈🎲     │     │ │
│ │ │  hybrid     │ │   hybrid    │     │    pymc     │ │    pymc     │     │ │
│ │ │   [Add]     │ │    [Add]    │     │    [Add]    │ │    [Add]    │     │ │
│ │ └─────────────┘ └─────────────┘     └─────────────┘ └─────────────┘     │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ SELECTED MODELS                                          [Clear All]       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │ 1. linear_reg (sklearn)                              [Configure] [×] │  │
│  │    penalty: none | mixture: null                                     │  │
│  ├──────────────────────────────────────────────────────────────────────┤  │
│  │ 2. boost_tree (xgboost)                              [Configure] [×] │  │
│  │    trees: tune() | learn_rate: tune() | tree_depth: 6               │  │
│  ├──────────────────────────────────────────────────────────────────────┤  │
│  │ 3. rand_forest (sklearn)                             [Configure] [×] │  │
│  │    trees: 500 | mtry: tune() | min_n: 5                              │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### Model Configuration Panel

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ CONFIGURE: boost_tree (xgboost)                                     [Done] │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ HYPERPARAMETERS                                                     │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │                                                                     │   │
│  │  trees (n_estimators)                                               │   │
│  │  ┌─────────────────────────────────────────────────────────────┐   │   │
│  │  │ (●) Fixed Value    ( ) Tune                                 │   │   │
│  │  │     [500        ]                                           │   │   │
│  │  │                                                             │   │   │
│  │  │ ( ) Fixed Value    (●) Tune                                 │   │   │
│  │  │     Range: [100    ] to [1000   ]  Step: [100  ]           │   │   │
│  │  └─────────────────────────────────────────────────────────────┘   │   │
│  │                                                                     │   │
│  │  learn_rate (eta)                                                   │   │
│  │  ┌─────────────────────────────────────────────────────────────┐   │   │
│  │  │ ( ) Fixed Value    (●) Tune                                 │   │   │
│  │  │     Range: [0.01   ] to [0.3    ]  Scale: [log   ▼]        │   │   │
│  │  └─────────────────────────────────────────────────────────────┘   │   │
│  │                                                                     │   │
│  │  tree_depth (max_depth)                                             │   │
│  │  ┌─────────────────────────────────────────────────────────────┐   │   │
│  │  │ (●) Fixed Value    ( ) Tune                                 │   │   │
│  │  │     [6          ]                                           │   │   │
│  │  └─────────────────────────────────────────────────────────────┘   │   │
│  │                                                                     │   │
│  │  min_n (min_child_weight)                                           │   │
│  │  ┌─────────────────────────────────────────────────────────────┐   │   │
│  │  │ (●) Fixed Value    ( ) Tune                                 │   │   │
│  │  │     [1          ]                                           │   │   │
│  │  └─────────────────────────────────────────────────────────────┘   │   │
│  │                                                                     │   │
│  │  loss_reduction (gamma)           sample_size (subsample)           │   │
│  │  [0.0         ]                   [1.0         ]                    │   │
│  │                                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Total tunable parameters: 2                                               │
│  Estimated grid size: 30 combinations                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### Available Models (32 from py_parsnip)

| Category | Models | Engines |
|----------|--------|---------|
| **Baseline** | null_model, naive_reg | - |
| **Linear & GLM** | linear_reg, poisson_reg, gen_additive_mod | sklearn, statsmodels, pygam |
| **Tree-Based** | decision_tree, rand_forest, bag_tree | sklearn |
| **Gradient Boosting** | boost_tree | xgboost, lightgbm, catboost |
| **SVM** | svm_rbf, svm_linear, svm_poly | sklearn |
| **Instance-Based** | nearest_neighbor, mars, mlp | sklearn, py-earth |
| **Time Series** | arima_reg, sarimax_reg, prophet_reg, exp_smoothing, seasonal_reg, varmax_reg | statsmodels, prophet |
| **Hybrid** | arima_boost, prophet_boost, hybrid_model | - |
| **Recursive** | recursive_reg, window_reg | skforecast |
| **Bayesian** | poisson_bayes, logistic_bayes | pymc |

### 3.4 Workflow Assembly (WorkflowSet Grid)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ WORKFLOW ASSEMBLY                                            [Auto-Cross]  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Mode: (●) WorkflowSet (cross all)  ( ) Individual Workflows               │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     WORKFLOW MATRIX                                 │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │                                                                     │   │
│  │              │ linear_reg │ boost_tree │ rand_forest │ prophet_reg │   │
│  │  ────────────┼────────────┼────────────┼─────────────┼─────────────│   │
│  │  basic_recipe│     ✓      │     ✓      │      ✓      │      ✓      │   │
│  │  ts_recipe   │     ✓      │     ✓      │      ✓      │      ✓      │   │
│  │  pca_recipe  │     ✓      │     ✓      │      ✓      │      -      │   │
│  │                                                                     │   │
│  │  Legend: ✓ = will run   - = incompatible   ○ = disabled            │   │
│  │                                                                     │   │
│  │  Total Workflows: 11                                                │   │
│  │                                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ FIT MODE                                                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ( ) Standard Fit      - Single model per workflow                         │
│  (●) Nested Fit        - One model per group (panel data)                  │
│  ( ) Global Fit        - All groups pooled, single model                   │
│                                                                             │
│  Group Column: [region ▼]                                                  │
│  Groups Found: North, South, East, West (4 groups)                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.5 Run Configuration & Execution

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ RUN CONFIGURATION                                                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌────────────────────────────────┐  ┌────────────────────────────────┐   │
│  │ CROSS-VALIDATION               │  │ TUNING METHOD                  │   │
│  ├────────────────────────────────┤  ├────────────────────────────────┤   │
│  │                                │  │                                │   │
│  │ Type: [Time Series CV ▼]      │  │ Method: [tune_grid ▼]         │   │
│  │                                │  │                                │   │
│  │ Initial:    [100    ] rows    │  │ • tune_grid (exhaustive)      │   │
│  │ Assess:     [30     ] rows    │  │ • tune_bayes (Gaussian Proc.) │   │
│  │ Skip:       [0      ] rows    │  │ • tune_race_anova (racing)    │   │
│  │ Slices:     [5      ]         │  │ • tune_race_win_loss          │   │
│  │                                │  │ • tune_sim_anneal             │   │
│  │ [ ] Cumulative (expanding)    │  │ • fit_resamples (no tuning)   │   │
│  │                                │  │                                │   │
│  │ ┌────────────────────────┐    │  │ Grid Levels: [5      ]        │   │
│  │ │▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░│    │  │ Max Iterations: [50   ]       │   │
│  │ │ Train     │ Test      │    │  │                                │   │
│  │ └────────────────────────┘    │  │                                │   │
│  └────────────────────────────────┘  └────────────────────────────────┘   │
│                                                                             │
│  ┌────────────────────────────────┐  ┌────────────────────────────────┐   │
│  │ METRICS                        │  │ EXECUTION                      │   │
│  ├────────────────────────────────┤  ├────────────────────────────────┤   │
│  │                                │  │                                │   │
│  │ [✓] RMSE    [✓] MAE           │  │ Parallel Jobs: [4    ▼]       │   │
│  │ [✓] SMAPE   [✓] R²            │  │                                │   │
│  │ [ ] MAPE    [ ] MDA           │  │ [ ] Save intermediate results │   │
│  │                                │  │ [✓] Generate SHAP values      │   │
│  │ Primary Metric: [SMAPE ▼]     │  │ [ ] Calculate conformal PI    │   │
│  │                                │  │                                │   │
│  └────────────────────────────────┘  └────────────────────────────────┘   │
│                                                                             │
│  Estimated Runtime: ~15 minutes (11 workflows × 5 folds × 30 params)       │
│                                                                             │
│           [💾 Save Configuration]     [▶ Run Workflow Set]                 │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.6 Execution Progress Panel

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ EXECUTION PROGRESS                                           [Cancel]      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Overall Progress: ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━●━━━━━━━━━━  67%        │
│                                                                             │
│  Current: wf_boost_ts_recipe | Fold 3/5 | Grid 18/30                       │
│  Elapsed: 10:23  |  Remaining: ~5:12  |  Speed: 2.3 models/min             │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ WORKFLOW STATUS                                                     │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │  ✅ wf_linear_basic      │ Complete │  SMAPE: 4.23  │  00:45       │   │
│  │  ✅ wf_linear_ts         │ Complete │  SMAPE: 3.89  │  00:52       │   │
│  │  ✅ wf_linear_pca        │ Complete │  SMAPE: 4.01  │  00:48       │   │
│  │  ✅ wf_boost_basic       │ Complete │  SMAPE: 3.45  │  02:34       │   │
│  │  🔄 wf_boost_ts          │ Running  │  Fold 3/5...  │  03:21       │   │
│  │  ⏳ wf_boost_pca         │ Pending  │               │              │   │
│  │  ⏳ wf_forest_basic      │ Pending  │               │              │   │
│  │  ⏳ wf_forest_ts         │ Pending  │               │              │   │
│  │  ⏳ wf_forest_pca        │ Pending  │               │              │   │
│  │  ⏳ wf_prophet_basic     │ Pending  │               │              │   │
│  │  ⏳ wf_prophet_ts        │ Pending  │               │              │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ LIVE LOG                                               [Auto-scroll]│   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ [10:23:45] Fitting boost_tree with params: trees=500, lr=0.1       │   │
│  │ [10:23:46] Training fold 3: 700 samples                            │   │
│  │ [10:23:52] Validation: SMAPE=3.67, RMSE=124.5                      │   │
│  │ [10:23:53] Starting grid point 19/30...                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Part 4: Model Health Dashboard (Results Visualization)

### 4.1 Dashboard Structure

The dashboard has **three main tabs** matching the existing Plotly Dash implementation:

1. **Model Details** - Single model deep-dive
2. **Model Comparison** - Multi-model comparison and analysis
3. **EDA** - Exploratory Data Analysis

### 4.2 Model Details Tab

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ MODEL HEALTH CHECK DASHBOARD                    py-tidymodels  🌙/☀️       │
├─────────────────────────────────────────────────────────────────────────────┤
│ [Model Details]  [Model Comparison]  [EDA]                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  GROUPED ANALYSIS [Toggle]                                                  │
│                                                                             │
│  Filters: [Workflow ▼] [Model ▼] [Group ▼] [Split ▼] [Date Range]         │
│                                                                             │
├───────────────────────┬─────────────────────────────────────────────────────┤
│ MODEL INFO      [Hide]│ MODEL FORMULA - wf_boost | North | boost_tree      │
├───────────────────────┤─────────────────────────────────────────────────────┤
│ Model: boost_tree     │ sales ~ temp + promo + holiday + sales_lag1 +      │
│ Workflow: wf_boost    │         sales_lag7 + temp_normalized               │
│ Group: North          │                                                     │
│ Train: 2023-01-01 to  ├─────────────────────────────────────────────────────┤
│        2023-09-30     │ Plot Aggregation: [D] [W] [M] [Q] [Y] [ML] [S]     │
│ Test:  2023-10-01 to  ├─────────────────────────────────────────────────────┤
│        2023-12-31     │                                                     │
├───────────────────────┤   ACTUALS, FITTED AND FORECAST OVER TIME           │
│ METRICS        [Hide] │                                                     │
├───────────────────────┤   ┌─────────────────────────────────────────────┐   │
│ Split │Train │ Test  │   │        📈 Interactive Plotly Chart          │   │
│───────┼──────┼───────│   │                                             │   │
│ RMSE  │ 98.5 │ 112.3 │   │   Actuals ━━━  Fitted ━━━  Forecast ━━━    │   │
│ MAE   │ 75.2 │ 88.9  │   │                                             │   │
│ SMAPE │ 3.45 │ 4.12  │   │   [Zoom] [Pan] [Reset] [Download]          │   │
│ R²    │ 0.92 │ 0.87  │   └─────────────────────────────────────────────┘   │
├───────────────────────┤                                                     │
│ COEFFICIENTS   [Hide] │   ─────────────────────────────────────────────    │
├───────────────────────┤   RESIDUALS                                         │
│ Variable    │Coef│Sig │   ┌─────────────────────────────────────────────┐   │
│─────────────┼────┼────│   │   📉 Residuals over time                    │   │
│ (Intercept) │10.5│*** │   └─────────────────────────────────────────────┘   │
│ temp        │ 2.3│**  │                                                     │
│ promo       │15.2│*** ├─────────────────────────────────────────────────────┤
│ sales_lag1  │ 0.8│*** │ Table Aggregation: [D] [W] [M] [Q] [Y] [ML] [S]    │
│ sales_lag7  │ 0.3│*   ├─────────────────────────────────────────────────────┤
├───────────────────────┤ DYNAMIC TABLE                                       │
│ RESIDUAL STATS [Hide] │ ┌─────────────────────────────────────────────────┐ │
├───────────────────────┤ │ Period  │ Actuals │ Fitted │ Residuals │ SMAPE │ │
│ Test       │Status    │ │─────────┼─────────┼────────┼───────────┼───────│ │
│────────────┼──────────│ │ 2023-10 │  12,450 │ 12,123 │     327   │  2.6% │ │
│ Durbin-Wat │ 🟢 1.98  │ │ 2023-11 │  13,200 │ 12,890 │     310   │  2.3% │ │
│ Ljung-Box  │ 🟢 Pass  │ │ 2023-12 │  15,800 │ 15,234 │     566   │  3.6% │ │
│ ARCH-LM    │ 🟡 0.08  │ └─────────────────────────────────────────────────┘ │
│ Shapiro-W  │ 🟢 Pass  │                                                     │
│ Max VIF    │ 🟢 2.3   │ DYNAMIC METRICS BY PERIOD                           │
│ Max P-Val  │ 🟢 0.03  │ Metric: [RMSE ▼]  Format: (●)Wide ( )Long          │
└───────────────────────┴─────────────────────────────────────────────────────┘
```

### 4.3 Model Comparison Tab

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ [Model Details]  [Model Comparison]  [EDA]                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ Quick Presets: [Top 5 by Test SMAPE ▼] [Apply]                             │
│ Custom Views:  [Saved views... ▼] [Load] [Save] [Delete]                   │
│ Decimals: [2 ▼]  Advanced Panels: [ ]  Grouped Analysis: [ ]               │
│                                           Filtered Models: 42 / 42          │
│                                                                             │
│ Filters: [Workflow] [Model Group] [Group] [Model] [Model Type] [Split]     │
│          [Year] [Month]                                                     │
│ Matching models: 42 of 42 total                    [Reset All Filters]     │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ PLOT DATE AGGREGATION                                                       │
│ [ ] Split  [ ] Year  [✓] Month  [ ] Week  [ ] Season  [ ] Month Name       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ MODEL COMPARISON                                              [Expand]      │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │                    📈 Multi-Model Time Series Comparison               │ │
│ │                                                                         │ │
│ │    ━━━ Model 1 (boost_tree)   ━━━ Model 2 (linear_reg)                │ │
│ │    ━━━ Model 3 (rand_forest)  ●●● Actuals                              │ │
│ │                                                                         │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│ RESIDUALS                                                 [Show/Hide] [▼]  │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │              📉 Multi-Model Residuals Comparison (collapsed)           │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ MODEL SELECTION                                   Selected: 3   [Collapse] │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ Slicer Metrics: [Test SMAPE ▼] [Test R² ▼] [Durbin-Watson ▼] [+ Add]      │
│ Select Best Models: Best [5] by [Test SMAPE ↓ ▼] [Go]  Rows/page: [10 ▼]  │
│                                                                             │
│ FILTER BY METRICS                                              [Collapse]  │
│ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐                │
│ │ Test SMAPE      │ │ Test R²         │ │ Durbin-Watson   │                │
│ │ ▁▂▃▅▇▅▃▂▁      │ │ ▁▂▃▅▇▅▃▂▁      │ │ ▁▂▃▅▇▅▃▂▁      │                │
│ │ [2.1]━━━━[8.5] │ │ [0.75]━━[0.95] │ │ [1.5]━━━[2.5]  │                │
│ └─────────────────┘ └─────────────────┘ └─────────────────┘                │
│                                                                             │
│ FILTER BY FORMULA VARIABLES                                    [Collapse]  │
│ Include: [temp ▼] [promo ▼]  Logic: (●)ANY ( )ALL                         │
│ Exclude: [holiday ▼]                                                       │
│                                                                             │
│ MODEL TABLE                                                    [Collapse]  │
│ 🔍 Search models...                                      Rows: [100 ▼]     │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ Model ID          │ Model       │ Workflow    │ Formula              │  │
│ ├───────────────────┼─────────────┼─────────────┼──────────────────────┤  │
│ │ wf_boost|North    │ boost_tree  │ wf_boost    │ sales ~ temp + ...   │  │
│ │ wf_linear|North   │ linear_reg  │ wf_linear   │ sales ~ temp + ...   │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ SUMMARY STATISTICS (models × metrics, split by train/test/cv)    [Export] │
├─────────────────────────────────────────────────────────────────────────────┤
│ [Select All] [Select Top 10] [Clear]  [ ] Show Formula  [ ] Show Params   │
│                                                                             │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ ☐ │ Model ID        │Train SMAPE│Test SMAPE│Train R²│Test R²│ D-W   │  │
│ ├───┼─────────────────┼───────────┼──────────┼────────┼───────┼───────┤  │
│ │ ☑ │ wf_boost|North  │   2.89    │   3.45   │  0.94  │ 0.91  │ 1.98  │  │
│ │ ☑ │ wf_linear|North │   3.12    │   3.89   │  0.91  │ 0.87  │ 2.05  │  │
│ │ ☑ │ wf_forest|North │   2.95    │   3.67   │  0.93  │ 0.89  │ 1.92  │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ METRICS BY AGGREGATION (select metric below)                     [Export] │
├─────────────────────────────────────────────────────────────────────────────┤
│ Metric: [RMSE ▼]  |  Aggregate By: [ ]Split [✓]Year [ ]Quarter [✓]Month   │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ Model ID        │ 2023-01 │ 2023-02 │ 2023-03 │ ... │ 2023-12 │       │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│ MODEL ANALYSIS (select exactly one model from Summary Statistics)          │
├─────────────────────────────────────────────────────────────────────────────┤
│ [Actual vs Fitted] [Resid vs Fitted] [ACF/PACF] [Residual Diag]           │
│ [Scatterplot] [Partial Resid] [SHAP Summary] [SHAP Temporal] [PDP]        │
│                                                                             │
│ ┌─────────────────────────┬─────────────────────────────────────────────┐  │
│ │ MODEL COEFFICIENTS      │         ANALYSIS VIEW                       │  │
│ ├─────────────────────────┤─────────────────────────────────────────────┤  │
│ │ Variable   │Coef │P-val │                                             │  │
│ │────────────┼─────┼──────│    ┌─────────────────────────────────────┐  │  │
│ │(Intercept) │10.5 │0.001 │    │                                     │  │  │
│ │temp        │ 2.3 │0.012 │    │   Selected Analysis Plot            │  │  │
│ │promo       │15.2 │0.000 │    │   (Actual vs Fitted, SHAP, etc.)   │  │  │
│ │sales_lag1  │ 0.8 │0.000 │    │                                     │  │  │
│ │            │     │      │    └─────────────────────────────────────┘  │  │
│ └─────────────────────────┴─────────────────────────────────────────────┘  │
│                                                                             │
│ [Advanced Panels: Model Ranking | Quick Compare | Variables Panel]         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.4 EDA Tab

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ [Model Details]  [Model Comparison]  [EDA]                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ EXPLORATORY DATA ANALYSIS                                                   │
│                                                                             │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ DATA SUMMARY                                                          │  │
│ ├───────────────────────────────────────────────────────────────────────┤  │
│ │ Rows: 1,000  │  Columns: 12  │  Numeric: 8  │  Categorical: 4        │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ DISTRIBUTION PLOTS                                                    │  │
│ ├───────────────────────────────────────────────────────────────────────┤  │
│ │ Variable: [sales ▼]                                                   │  │
│ │ ┌─────────────────────────────────────────────────────────────────┐   │  │
│ │ │               📊 Histogram + Box Plot                           │   │  │
│ │ └─────────────────────────────────────────────────────────────────┘   │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ CORRELATION MATRIX                                                    │  │
│ ├───────────────────────────────────────────────────────────────────────┤  │
│ │ ┌─────────────────────────────────────────────────────────────────┐   │  │
│ │ │               📊 Interactive Correlation Heatmap                │   │  │
│ │ └─────────────────────────────────────────────────────────────────┘   │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ SCATTER MATRIX                                                        │  │
│ ├───────────────────────────────────────────────────────────────────────┤  │
│ │ Variables: [sales] [temp] [promo] [+ Add]                            │  │
│ │ ┌─────────────────────────────────────────────────────────────────┐   │  │
│ │ │               📊 Pair Plot / Scatter Matrix                     │   │  │
│ │ └─────────────────────────────────────────────────────────────────┘   │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│ ┌───────────────────────────────────────────────────────────────────────┐  │
│ │ TIME SERIES DECOMPOSITION                                             │  │
│ ├───────────────────────────────────────────────────────────────────────┤  │
│ │ Variable: [sales ▼]  Period: [Auto-detect ▼]                         │  │
│ │ ┌─────────────────────────────────────────────────────────────────┐   │  │
│ │ │  Trend │ Seasonal │ Residual components                         │   │  │
│ │ └─────────────────────────────────────────────────────────────────┘   │  │
│ └───────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Part 5: JSON Configuration Schema

### 5.1 Complete Workflow Configuration

```typescript
interface WorkflowConfiguration {
  version: "1.0";
  metadata: {
    name: string;
    description?: string;
    created: string;
    modified: string;
  };

  data_source: {
    type: "upload" | "sample" | "url";
    path?: string;
    sample_name?: string;
    columns: {
      outcome: string;
      date: string;
      group?: string;
      id?: string;
      predictors: string[];
    };
    split: {
      type: "time" | "random" | "grouped";
      train_proportion: number;
      train_end_date?: string;
    };
  };

  recipes: Recipe[];
  models: ModelSpec[];

  workflow_set: {
    mode: "cross" | "individual";
    fit_mode: "standard" | "nested" | "global";
    group_column?: string;
    workflows?: WorkflowMapping[];
  };

  tuning: {
    method: "tune_grid" | "tune_bayes" | "tune_race_anova" |
            "tune_race_win_loss" | "tune_sim_anneal" | "fit_resamples";
    cv: {
      type: "time_series_cv" | "vfold_cv" | "time_series_nested_cv";
      initial?: number;
      assess?: number;
      skip?: number;
      slices?: number;
      cumulative?: boolean;
      v?: number;
    };
    grid_levels?: number;
    max_iterations?: number;
  };

  metrics: {
    primary: string;
    all: string[];
  };

  execution: {
    n_jobs: number;
    save_intermediate: boolean;
    generate_shap: boolean;
    conformal_intervals: boolean;
  };
}

interface Recipe {
  name: string;
  formula: string;
  steps: RecipeStep[];
}

interface RecipeStep {
  type: string;  // e.g., "step_normalize", "step_lag"
  columns: ColumnSelector;
  params: Record<string, any>;
}

interface ColumnSelector {
  type: "all_predictors" | "all_numeric" | "all_nominal" |
        "starts_with" | "ends_with" | "contains" | "specific";
  value?: string | string[];
}

interface ModelSpec {
  name: string;
  model_type: string;  // e.g., "boost_tree", "linear_reg"
  engine: string;      // e.g., "xgboost", "sklearn"
  params: Record<string, ParamValue>;
}

type ParamValue =
  | { type: "fixed"; value: any }
  | { type: "tune"; range: [number, number]; scale?: "linear" | "log" };
```

### 5.2 Example Configuration

```json
{
  "version": "1.0",
  "metadata": {
    "name": "Sales Forecasting Workflow",
    "description": "Multi-model comparison for regional sales",
    "created": "2024-01-15T10:30:00Z",
    "modified": "2024-01-15T14:22:00Z"
  },
  "data_source": {
    "type": "upload",
    "path": "sales_data.csv",
    "columns": {
      "outcome": "sales",
      "date": "date",
      "group": "region",
      "predictors": ["temp", "promo", "holiday", "trend"]
    },
    "split": {
      "type": "time",
      "train_proportion": 0.75,
      "train_end_date": "2023-09-30"
    }
  },
  "recipes": [
    {
      "name": "basic_recipe",
      "formula": "sales ~ .",
      "steps": [
        {
          "type": "step_impute_median",
          "columns": { "type": "all_numeric" },
          "params": {}
        },
        {
          "type": "step_normalize",
          "columns": { "type": "specific", "value": ["temp"] },
          "params": {}
        }
      ]
    },
    {
      "name": "ts_recipe",
      "formula": "sales ~ .",
      "steps": [
        {
          "type": "step_impute_median",
          "columns": { "type": "all_numeric" },
          "params": {}
        },
        {
          "type": "step_lag",
          "columns": { "type": "specific", "value": ["sales"] },
          "params": { "lag": [1, 7, 14] }
        },
        {
          "type": "step_normalize",
          "columns": { "type": "all_numeric" },
          "params": {}
        }
      ]
    }
  ],
  "models": [
    {
      "name": "linear",
      "model_type": "linear_reg",
      "engine": "sklearn",
      "params": {}
    },
    {
      "name": "xgb",
      "model_type": "boost_tree",
      "engine": "xgboost",
      "params": {
        "trees": { "type": "tune", "range": [100, 1000] },
        "learn_rate": { "type": "tune", "range": [0.01, 0.3], "scale": "log" },
        "tree_depth": { "type": "fixed", "value": 6 }
      }
    }
  ],
  "workflow_set": {
    "mode": "cross",
    "fit_mode": "nested",
    "group_column": "region"
  },
  "tuning": {
    "method": "tune_grid",
    "cv": {
      "type": "time_series_cv",
      "initial": 100,
      "assess": 30,
      "skip": 0,
      "slices": 5
    },
    "grid_levels": 5
  },
  "metrics": {
    "primary": "smape",
    "all": ["rmse", "mae", "smape", "rsq"]
  },
  "execution": {
    "n_jobs": 4,
    "save_intermediate": false,
    "generate_shap": true,
    "conformal_intervals": false
  }
}
```

---

## Part 6: FastAPI Backend Structure

### 6.1 API Endpoints

```python
# Workflow Builder Endpoints
POST   /api/data/upload              # Upload CSV/Parquet file
GET    /api/data/preview/{id}        # Preview uploaded data
GET    /api/data/samples             # List sample datasets
POST   /api/data/analyze             # Analyze columns, suggest types

POST   /api/recipes/validate         # Validate recipe configuration
GET    /api/recipes/steps            # List available steps with params
GET    /api/recipes/templates        # Get recipe templates

GET    /api/models                   # List available models
GET    /api/models/{type}/params     # Get model parameters schema
GET    /api/models/{type}/engines    # List available engines

POST   /api/workflow/validate        # Validate complete workflow config
POST   /api/workflow/run             # Execute workflow (returns job_id)
GET    /api/workflow/status/{job_id} # Get execution status
WS     /api/workflow/progress/{job_id}  # WebSocket for live progress

POST   /api/workflow/save            # Save workflow configuration
GET    /api/workflow/load/{id}       # Load saved configuration
GET    /api/workflow/list            # List saved configurations

# Dashboard Endpoints (results)
GET    /api/results/{job_id}/outputs      # Get outputs DataFrame
GET    /api/results/{job_id}/coefficients # Get coefficients DataFrame
GET    /api/results/{job_id}/stats        # Get stats DataFrame
GET    /api/results/{job_id}/cv           # Get CV results
GET    /api/results/{job_id}/shap/{model} # Get SHAP values for model
GET    /api/results/{job_id}/processed    # Get processed data for EDA
```

### 6.2 Backend File Structure

```
backend/
├── main.py                    # FastAPI app entry point
├── config.py                  # Configuration settings
├── requirements.txt
│
├── api/
│   ├── __init__.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── data.py           # Data upload/preview endpoints
│   │   ├── recipes.py        # Recipe builder endpoints
│   │   ├── models.py         # Model configuration endpoints
│   │   ├── workflow.py       # Workflow execution endpoints
│   │   └── results.py        # Results/dashboard endpoints
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── data.py           # Pydantic models for data
│   │   ├── recipe.py         # Pydantic models for recipes
│   │   ├── model.py          # Pydantic models for models
│   │   └── workflow.py       # Pydantic models for workflows
│   │
│   └── dependencies.py       # Shared dependencies
│
├── services/
│   ├── __init__.py
│   ├── data_service.py       # Data loading/processing
│   ├── recipe_service.py     # Recipe building
│   ├── model_service.py      # Model configuration
│   ├── workflow_service.py   # Workflow execution
│   └── results_service.py    # Results extraction
│
├── core/
│   ├── __init__.py
│   ├── executor.py           # Async workflow executor
│   ├── progress.py           # Progress tracking
│   └── storage.py            # File/result storage
│
└── tests/
    └── ...
```

---

## Part 7: Frontend File Structure

```
frontend/
├── package.json
├── tsconfig.json
├── tailwind.config.js
├── vite.config.ts
│
├── public/
│   └── ...
│
├── src/
│   ├── main.tsx
│   ├── App.tsx
│   ├── index.css              # Tailwind + theme variables
│   │
│   ├── components/
│   │   ├── ui/                # Reusable UI components
│   │   │   ├── Button.tsx
│   │   │   ├── Card.tsx
│   │   │   ├── Dropdown.tsx
│   │   │   ├── Slider.tsx
│   │   │   ├── Toggle.tsx
│   │   │   ├── DataTable.tsx
│   │   │   ├── Modal.tsx
│   │   │   └── ...
│   │   │
│   │   ├── layout/
│   │   │   ├── Header.tsx
│   │   │   ├── Sidebar.tsx
│   │   │   ├── TabNav.tsx
│   │   │   └── ThemeToggle.tsx
│   │   │
│   │   ├── workflow-builder/
│   │   │   ├── DataSourcePanel.tsx
│   │   │   ├── DataPreview.tsx
│   │   │   ├── ColumnRoles.tsx
│   │   │   ├── TrainTestSplit.tsx
│   │   │   ├── RecipeBuilder/
│   │   │   │   ├── RecipeBuilder.tsx
│   │   │   │   ├── StepPalette.tsx
│   │   │   │   ├── RecipePipeline.tsx
│   │   │   │   ├── StepCard.tsx
│   │   │   │   ├── StepConfigModal.tsx
│   │   │   │   └── LivePreview.tsx
│   │   │   ├── ModelBuilder/
│   │   │   │   ├── ModelBuilder.tsx
│   │   │   │   ├── ModelGallery.tsx
│   │   │   │   ├── ModelCard.tsx
│   │   │   │   ├── ModelConfigPanel.tsx
│   │   │   │   └── TuneParamInput.tsx
│   │   │   ├── WorkflowAssembly/
│   │   │   │   ├── WorkflowAssembly.tsx
│   │   │   │   ├── WorkflowMatrix.tsx
│   │   │   │   └── FitModeSelector.tsx
│   │   │   ├── RunConfig/
│   │   │   │   ├── RunConfig.tsx
│   │   │   │   ├── CVConfig.tsx
│   │   │   │   ├── TuningConfig.tsx
│   │   │   │   └── MetricsConfig.tsx
│   │   │   └── ExecutionProgress/
│   │   │       ├── ExecutionProgress.tsx
│   │   │       ├── WorkflowStatus.tsx
│   │   │       └── LiveLog.tsx
│   │   │
│   │   ├── dashboard/
│   │   │   ├── ModelDetails/
│   │   │   │   ├── ModelDetailsTab.tsx
│   │   │   │   ├── ModelInfoCard.tsx
│   │   │   │   ├── MetricsCard.tsx
│   │   │   │   ├── CoefficientsCard.tsx
│   │   │   │   ├── ResidualStatsCard.tsx
│   │   │   │   ├── TimeSeriesPlot.tsx
│   │   │   │   ├── ResidualsPlot.tsx
│   │   │   │   └── DynamicTable.tsx
│   │   │   ├── ModelComparison/
│   │   │   │   ├── ModelComparisonTab.tsx
│   │   │   │   ├── FilterBar.tsx
│   │   │   │   ├── PresetSelector.tsx
│   │   │   │   ├── MetricSlicers.tsx
│   │   │   │   ├── VariableFilter.tsx
│   │   │   │   ├── ModelTable.tsx
│   │   │   │   ├── SummaryStats.tsx
│   │   │   │   ├── MetricsByAggregation.tsx
│   │   │   │   ├── ComparisonPlot.tsx
│   │   │   │   ├── ModelAnalysis/
│   │   │   │   │   ├── ModelAnalysisPanel.tsx
│   │   │   │   │   ├── ActualVsFitted.tsx
│   │   │   │   │   ├── ResidVsFitted.tsx
│   │   │   │   │   ├── ACFPACFPlot.tsx
│   │   │   │   │   ├── ResidualDiagnostics.tsx
│   │   │   │   │   ├── ScatterPlot.tsx
│   │   │   │   │   ├── PartialResiduals.tsx
│   │   │   │   │   ├── SHAPSummary.tsx
│   │   │   │   │   ├── SHAPTemporal.tsx
│   │   │   │   │   └── PDPPlot.tsx
│   │   │   │   └── AdvancedPanels/
│   │   │   │       ├── ModelRanking.tsx
│   │   │   │       ├── QuickCompare.tsx
│   │   │   │       └── VariablesPanel.tsx
│   │   │   └── EDA/
│   │   │       ├── EDATab.tsx
│   │   │       ├── DataSummary.tsx
│   │   │       ├── DistributionPlots.tsx
│   │   │       ├── CorrelationMatrix.tsx
│   │   │       ├── ScatterMatrix.tsx
│   │   │       └── TimeSeriesDecomposition.tsx
│   │   │
│   │   └── charts/
│   │       ├── PlotlyChart.tsx       # Base Plotly wrapper
│   │       ├── TimeSeriesChart.tsx
│   │       ├── ResidualChart.tsx
│   │       ├── BarChart.tsx
│   │       ├── HeatmapChart.tsx
│   │       └── theme.ts              # Plotly theme config
│   │
│   ├── hooks/
│   │   ├── useTheme.ts
│   │   ├── useWorkflow.ts
│   │   ├── useResults.ts
│   │   ├── useWebSocket.ts
│   │   └── useFilters.ts
│   │
│   ├── store/
│   │   ├── index.ts
│   │   ├── workflowStore.ts         # Zustand workflow state
│   │   ├── dashboardStore.ts        # Zustand dashboard state
│   │   └── themeStore.ts
│   │
│   ├── api/
│   │   ├── client.ts                # Axios/fetch config
│   │   ├── data.ts                  # Data API calls
│   │   ├── recipes.ts               # Recipe API calls
│   │   ├── models.ts                # Model API calls
│   │   ├── workflow.ts              # Workflow API calls
│   │   └── results.ts               # Results API calls
│   │
│   ├── types/
│   │   ├── index.ts
│   │   ├── data.ts
│   │   ├── recipe.ts
│   │   ├── model.ts
│   │   ├── workflow.ts
│   │   └── results.ts
│   │
│   ├── utils/
│   │   ├── formatters.ts
│   │   ├── validators.ts
│   │   ├── plotlyHelpers.ts
│   │   └── constants.ts
│   │
│   └── pages/
│       ├── WorkflowBuilderPage.tsx
│       └── DashboardPage.tsx
│
└── tests/
    └── ...
```

---

## Part 8: Implementation Phases

### Phase 1: Foundation (Week 1-2)
- [ ] Set up React project with Vite, TypeScript, Tailwind
- [ ] Implement emerald dark/light theme system
- [ ] Create base UI components (Button, Card, Dropdown, etc.)
- [ ] Set up FastAPI backend structure
- [ ] Implement data upload and preview endpoints
- [ ] Create DataSourcePanel component

### Phase 2: Recipe Builder (Week 2-3)
- [ ] Implement StepPalette with all 80+ steps
- [ ] Create drag-and-drop RecipePipeline
- [ ] Build StepConfigModal for each step type
- [ ] Implement column selector UI
- [ ] Add LivePreview with backend validation
- [ ] Create recipe templates

### Phase 3: Model Builder (Week 3-4)
- [ ] Create ModelGallery with all 32 models
- [ ] Implement ModelConfigPanel with tune() support
- [ ] Build hyperparameter configuration UI
- [ ] Add model compatibility checking

### Phase 4: Workflow Assembly & Execution (Week 4-5)
- [ ] Implement WorkflowMatrix (cross product UI)
- [ ] Add FitModeSelector (standard/nested/global)
- [ ] Build RunConfig panel (CV, tuning, metrics)
- [ ] Implement async workflow execution
- [ ] Create WebSocket progress tracking
- [ ] Build ExecutionProgress panel

### Phase 5: Dashboard - Model Details (Week 5-6)
- [ ] Port Model Details tab from Plotly Dash
- [ ] Implement time series plots with Plotly.js
- [ ] Create metrics and coefficients cards
- [ ] Build residual diagnostics traffic lights
- [ ] Add dynamic aggregation tables

### Phase 6: Dashboard - Model Comparison (Week 6-8)
- [ ] Port Model Comparison tab
- [ ] Implement filter system with metric slicers
- [ ] Build Summary Statistics table
- [ ] Create model analysis views (SHAP, PDP, etc.)
- [ ] Add advanced panels (ranking, quick compare)

### Phase 7: Dashboard - EDA & Polish (Week 8-9)
- [ ] Implement EDA tab
- [ ] Add distribution plots and correlation matrix
- [ ] Polish responsive design
- [ ] Add export functionality
- [ ] Performance optimization

### Phase 8: Testing & Documentation (Week 9-10)
- [ ] Unit tests for components
- [ ] Integration tests for API
- [ ] E2E tests for workflows
- [ ] User documentation
- [ ] Deployment setup

---

## Part 9: Key UX Principles

1. **Progressive Disclosure** - Show basic options first, reveal advanced settings on demand
2. **Live Validation** - Validate configurations in real-time with helpful error messages
3. **Templates & Presets** - Provide starting points for common use cases
4. **Persistent State** - Save work automatically, support session recovery
5. **Visual Feedback** - Clear progress indicators, status badges, and confirmations
6. **Keyboard Navigation** - Support keyboard shortcuts for power users
7. **Responsive Design** - Work well on various screen sizes
8. **Accessibility** - Follow WCAG guidelines, support screen readers

---

## Part 10: Reference Files

### Key files from existing Plotly Dash implementation:
- `/home/user/py-tidymodels2/py_visualize/dash/app.py` - Main dashboard entry
- `/home/user/py-tidymodels2/py_visualize/dash/layouts/model_details.py` - Model Details tab
- `/home/user/py-tidymodels2/py_visualize/dash/layouts/model_comparison.py` - Model Comparison tab
- `/home/user/py-tidymodels2/py_visualize/dash/layouts/eda.py` - EDA tab
- `/home/user/py-tidymodels2/py_visualize/dash/assets/style.css` - Complete CSS theme
- `/home/user/py-tidymodels2/py_visualize/dash/themes.py` - Plotly theme helpers

### Key py-tidymodels files for API:
- `/home/user/py-tidymodels2/py_recipes/recipe.py` - Recipe class
- `/home/user/py-tidymodels2/py_recipes/steps/__init__.py` - All steps
- `/home/user/py-tidymodels2/py_parsnip/models/` - All model specifications
- `/home/user/py-tidymodels2/py_tune/tune.py` - Tuning functions
- `/home/user/py-tidymodels2/py_workflowsets/workflowset.py` - WorkflowSet class
- `/home/user/py-tidymodels2/py_rsample/time_series_cv.py` - CV classes

### Demo notebook reference:
- `/home/user/py-tidymodels2/_md/demo_model_health_dashboard.ipynb`

---

This specification provides a complete blueprint for building a production-ready React application that combines workflow building capabilities with comprehensive model health visualization, fully leveraging the py-tidymodels ecosystem.
