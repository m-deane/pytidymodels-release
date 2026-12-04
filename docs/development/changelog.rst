Changelog
=========

Version 0.9.9
-----------------------

**py_sensitivity + notebook back-compat fixes**

* **py_sensitivity package** — new first-class subsystem (20 packages total). Engines: PFI, PDP, ICE, ALE (vendored + PyALE), OAT, tornado, elasticity, scenario shocks, Morris elementary effects. Wired into ``WorkflowFit.sensitivity()``, ``WorkflowSet.sensitivity()``, ``compare_sensitivity()`` and MCP. New optional extra ``[sensitivity]`` (SALib + PyALE).
* ``py_story.analysis`` migrated to ``py_sensitivity`` shims for backward compatibility.
* ``Recipe.step_vip(top_n=N)`` — rank-based VIP selection; ``Recipe.step_boruta(n_estimators=N|"auto")`` — control internal RF size.
* ``tune_random(..., n=N)`` — legacy kwarg accepted (deprecated alias for ``size=``); ``param_info=None`` auto-discovers tunables.
* ``create_vintage_data`` / ``VintageCV`` / ``plot_decomposition`` / ``select_vintage`` — accept ``date_column=`` canonically; legacy ``date_col=`` deprecated.
* ``decision_tree`` default ``mode`` flipped ``"unknown"`` → ``"regression"`` (back-compat for the no-``set_mode`` pattern).
* **Dashboard:** removed the "Regime-shift warning" banner from Model Details. ``SecurityHeadersMiddleware`` now supports ``ALLOW_FRAME_EMBED=1`` for iframe embedding (HuggingFace Spaces).
* Notebook validation: 36 ``_md/*.ipynb`` notebooks executed — 34 pass, 0 fail, 1 pre-existing timeout, 1 known skip.
* Test count: 342 → 346 files (+4 notebook-fix regression suites; 34 new test cases).

Version 0.9.8
-----------------------

**Dashboard Phase 3 + Phase 4 Walkthroughs — Codegen, Schema, and FS-step Correctness**

Two post-release walkthroughs (Phase 3 feature engineering, Phase 4 feature selection) surfaced codegen snippet breakage + schema-drift bugs. Every Critical and High is now fixed, plus all Mediums and Lows. Library gets non-breaking kwargs for feature selection.

* Version bumped to 0.9.8 across all 18 packages
* **Library (non-breaking):** ``Recipe.step_vip(top_n=N)`` for rank-based selection; ``Recipe.step_boruta(n_estimators=N|"auto")`` for internal RF size control
* **Codegen:** handles object-form column selectors (no more ``[object Object]``); emits selectors as kwargs or drops them per step signature; coerces CSV string lags/leads to int lists
* **Schema correctness:** ``step_lag`` uses ``lags`` (library name); ``step_detect_regime`` uses library params (``model/n_bkps/penalty/min_size``); ``step_boruta/rfe/pvalue/vip/select_*`` require ``outcome``; ``cv_type`` enforces enum
* **Executor:** CV-resample stage gated on opt-in (3min → 10s for trivial runs); summary/formula rebuilds from post-bake predictors; thread-pool exhaustion marks job failed; per_group_prep default aligned FE/BE
* **UX:** tile-header contrast polish; per-group correlation heatmap; step-ordering hint when normalize+FS coexist; deprecation badge on sarimax_reg; inline validation on comma-separated text inputs
* Test count: 324 → 327 files; frontend 777 → 852; dashboard regression suite 62 → 84

See CHANGELOG.md for the full per-finding table and ``.claude_plans/dashboard_phase_3_findings_2026-04-19.md`` / ``dashboard_phase_4_findings_2026-04-19.md`` for commit SHAs.

Version 0.9.7
-----------------------

**Dashboard Review 2026-04-19 — Correctness, Security, Enhancements**

Three-cluster implementation of the dashboard review (D1 Correctness, D2 Security, D3 Enhancements). No library API changes.

* Version bumped to 0.9.7 across all 18 packages
* **Correctness:** `time_series_cv` codegen fix (slice_limit kwarg), test-split parity in generated snippets, exogenous-forecast 422 diagnostic, R²/VIF warning banners, `sarimax_reg` deprecation badge, `validate_safe_id` on all data-route handlers
* **Security:** explicit CORS methods/headers (env-configurable), SecurityHeadersMiddleware (nosniff, Referrer-Policy, Frame-DENY, Plotly-compatible CSP), 100 MB upload cap enforcement, production deployment kit (DEPLOYMENT.md, multi-stage Dockerfile, .env.production.example)
* **Enhancements:** tuner guardrails + raw-evaluator toggle, conformal calibration picker, classification-first metric defaults, axe-core a11y sweep (4 pages pass), MLflow round-trip test, folder-consolidation PoC, codegen round-trip CI, +27 chart/viz snapshot tests
* Test count: 318 → 324 files; frontend tests: 700 → 777

See CHANGELOG.md for the full per-finding table and ``.claude_plans/dashboard_review_2026-04-19_implementation.md`` for commit SHAs.

Version 0.9.6
-----------------------

**INT_PARAMS, Backtest Execution, MCP Enhancements, Dashboard UX**

* Version bumped to 0.9.6 across all 18 packages
* Centralized INT_PARAMS registry with auto-detect for tune_sim_anneal and tune_bayes
* Integer type support in ModelParam, code generator, and workflow inputs
* int() casts added to 12 engines for integer-only parameters
* Real backtest execution via py_backtest (replaced stubs)
* MCP enhancements: model-level filtering, diagnostics 4-panel plot, enhanced explore_dataset
* Dashboard UX: metrics sorting, ETA accuracy, Quick Docs popup, removed client-side timeout
* EDA Trelliscope Explorer notebook (41) with 37 displays
* MCP tools EDA + feature selection notebook (42)

Version 0.9.5
-----------------------

**lm_gam Model & rule_fit Fix**

* lm_gam model: two-stage hybrid (Linear Model + LinearGAM on residuals)
* hybrid_lm_gam engine with pygam backend
* rule_fit engine: fixed tree_generator parameter
* Model count: 43 to 44; Engine count: 50 to 51

Version 0.9.4
-----------------------

**Housekeeping & Dependency Consolidation**

* Version bumped to 0.9.4 across all 18 packages
* Added missing optional dependencies: dash, fastmcp, ruptures, econml
* New optional dependency groups: dashboard, mcp, regime
* Renamed dashboard to "Tidymodels Studio"
* Consolidated .claude_plans/ and cleaned stale references
* Documentation version sync across docs, README, all __init__.py files

Version 0.9.3
-----------------------

**Consolidation & New Recipe Steps**: 16 new step files (58 total), 4 new hybrid models

Version 0.9.2
-----------------------

**Bug Fixes & MCP Expansion**: 75 MCP tools, 96 engine fixes, E2E testing infrastructure

Version 0.9.1
-----------------------

**Phase 12 Complete**: Dataiku Parity, Causal Inference, NaN Handling

**New Features (v0.9.1)**:

* NaN target handling in py-rsample (target/drop_na_target params on all split functions)
* NaN awareness in py-hardhat mold/forge with warnings and dropped index tracking
* causal_forest model with econml CausalForestDML engine
* py_causal package for causal inference
* React Dashboard v2: data-aware smart presets, NaN handling UI, workflow error surfacing
* 55 new core library tests for NaN handling

**New Features (v0.9.0)**:

* 3 new models: extra_trees (regression + classification), naive_bayes (classification), stl_reg (STL time series)
* tune_random() for single-call random hyperparameter search
* AIC, BIC, HQIC information criteria metrics in py-yardstick
* plot_acf(), plot_pacf() ACF/PACF diagnostic plots in py-visualize
* naive_reg(seasonal_period=N) convenience shorthand
* linear_reg(penalty, mixture) Ridge/Lasso/ElasticNet confirmed and tested

**New Features (v0.8.0)**:

* 3 new time series models: tbats_reg, theta_reg, croston_reg (via statsforecast)
* py-reconcile package for hierarchical time series reconciliation (5 methods)
* forecast() method on WorkflowFit/NestedWorkflowFit for h-step ahead forecasting
* CRPS and pinball_loss probabilistic metrics in py-yardstick
* Quantile regression support in XGBoost and LightGBM engines
* TimeSeriesEngine ABC for standardized time series engine interface
* StepDetectRegime for changepoint/regime detection (via ruptures)
* sarimax_reg deprecated in favor of arima_reg

**New Features (v0.7.0)**:

* Migrated from patsy to formulaic for formula parsing (picklable ModelSpec)
* True multiprocessing via loky/joblib backend (3-6x speedup)
* n_jobs parameter on all fit methods for parallel execution
* py-story package for stakeholder-friendly model explanations
* py-mcp package: Model Context Protocol server (75 tools for AI integration)
* Advanced tuning methods (racing, simulated annealing, Bayesian optimization)
* Genetic algorithm feature selection (single and multi-objective NSGA-II)

**Earlier Features**:

* Conformal prediction (5 methods: split, cv+, jackknife+, enbpi, auto)
* Bayesian modeling (PyMC: linear, hierarchical, Poisson, logistic)
* SHAP-based model interpretability (5 visualization types)
* Vintage data backtesting and point-in-time CV
* MLflow integration (custom flavor, auto-logging, model registry)
* Panel/grouped modeling (nested and global approaches)
* Model ensembling via stacking (elastic net meta-learning)
* Interactive Plotly visualizations and Dash dashboards

**Statistics**:

* 40 production-ready models
* 43 engine implementations
* 120 preprocessing steps across 39 step files
* 242 test files
* 18 integrated packages

See Also
--------

* CHANGELOG.md - Detailed project changelog
* .claude_plans/ - Project planning documents
