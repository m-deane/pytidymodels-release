# Wave 3 integration REQUESTs (apply all at integration step)

## W3-C garch_multivariate_reg
- py_parsnip/__init__.py: `from py_parsnip.models.garch_multivariate_reg import garch_multivariate_reg` + __all__
- py_parsnip/engines/__init__.py: `from py_parsnip.engines import mgarch_dcc  # noqa: F401`
- catalog.json models: {"name": "garch_multivariate_reg", "engines": ["mgarch"], "category": "timeseries", "factory": "py_parsnip.garch_multivariate_reg", "description": "Multivariate GARCH with constant (CCC) or dynamic (DCC) conditional correlation (two-stage arch + scipy)"}; regen generatedCatalog.ts (MODEL_FACTORIES built from catalog)
- dashboard models.py: ModelDefinition type=garch_multivariate_reg, Time Series, engines ["mgarch"], params type select dcc|ccc (dcc), p/q/a_order/b_order int 1..3 default 1, distribution select normal|t
- modelDefinitions.ts: same params, vecm_reg entry shape, name 'Multivariate GARCH (DCC/CCC)', engine {name:'mgarch', label:'arch + scipy', package:'arch'}
- CLAUDE.md: add to Time Series row; raw-path multivariate `y1 + y2 ~ date`; predict types numeric/conf_int/correlation/covariance
- CHANGELOG: Added garch_multivariate_reg (CCC/DCC, mgarch engine; requires garch extra). GO-GARCH/copula DEFERRED.

## W3-A cubist_rules + C5_rules (spec file is C5_rules.py — stem must equal model_type)
- engines/__init__: `from py_parsnip.engines import cubist_rules_engine  # noqa: F401`; `... import c5_rules_engine`
- py_parsnip/__init__: `from py_parsnip.models.cubist_rules import cubist_rules`; `from py_parsnip.models.C5_rules import C5_rules` + __all__
- catalog.json models: {"name":"cubist_rules","engines":["cubist"],"category":"special","factory":"py_parsnip.cubist_rules","description":"Cubist rule-based model trees with committees and neighbour correction (cubist extra)"}; {"name":"C5_rules","engines":["c5"],"category":"classification","factory":"py_parsnip.C5_rules","description":"C5-style rule-set classifier with boosting (pure-Python re-implementation, not the C5.0 binary)"}
- pyproject: `cubist = ["cubist>=1.0,<2"]` extra (already in working tree pyproject.toml, uncommitted, together with W3-B's pymc-bart line)
- dashboard models.py like rule_fit: cubist_rules Special engines [cubist] committees int 1 (1-100 tunable), neighbors int 0 (0-9 tunable), max_rules int None (min1 tunable); C5_rules Special engines [c5] trees int 1 (1-100), min_n int 2 (1-100). modelDefinitions.ts same; cubist mode regression package cubist; C5 mode classification package sklearn. workflow_executor.py: add "C5_rules" to classification_only_models.
- py_interpret/rules.py: _model_kind: model_type in ("cubist_rules","C5_rules") -> "rule_table"; extract_rules: kind=="rule_table" -> mfit.fit_data["rules"].drop(columns=["terms"], errors="ignore").copy(); update error msg; add test.
- CHANGELOG: Added cubist_rules() (cubist extra); Added C5_rules() (C5-style, not the C5.0 binary).

## W3-D arfima_reg (committed 71cbad5) + case weights (committed 76347f0)
- py_parsnip/__init__: `from py_parsnip.models.arfima_reg import arfima_reg` + __all__
- engines/__init__: `from py_parsnip.engines import arfima_mle  # noqa: F401`
- catalog.json models: {"name": "arfima_reg", "engines": ["mle"], "category": "timeseries", "factory": "py_parsnip.arfima_reg", "description": "ARFIMA(p,d,q) long-memory model with fractional d (Whittle/CSS maximum likelihood)"}
- add "arfima_reg" to TS model sets: py_optimize/predict.py; react-dashboard/backend/api/routes/workflow.py (~l.831 set); routes/whatif.py ts_types (~l.1035); tests/test_architecture/test_dashboard_new_model_gates.py _DASHBOARD_TS_MODELS
- (likely same for garch_multivariate_reg & stoch_vol_reg — check those sets)
- dashboard models.py: arfima_reg Time Series engines [mle] params non_seasonal_ar int 0 (0-5), non_seasonal_ma int 0 (0-5), non_seasonal_differences int 0 (0-2), method select whittle|css; modelDefinitions.ts like nnetar_reg, engine {name:'mle', label:'MLE (Whittle/CSS)', package:'scipy'}
- CHANGELOG: Added arfima_reg(); filter steps + filter_scores accept case_weights= (no case-weight role yet: drop weight col from formula).

## W3-B pymc engines + stoch_vol_reg (committed 033bebe)
- engines/__init__ after pymc_dynamic_reg import: pymc_arima, pymc_garch, pymc_stoch_vol, pymc_exp_smoothing, pymc_gam, pymc_bart (# noqa: F401; lazy pymc imports)
- py_parsnip/__init__: `from py_parsnip.models.stoch_vol_reg import stoch_vol_reg` + __all__
- catalog.json: new {"name": "stoch_vol_reg", "engines": ["pymc"], "category": "timeseries", "factory": "py_parsnip.stoch_vol_reg", "description": "Bayesian stochastic volatility (AR(1) latent log-variance; PyMC)"}; append "pymc" to engines of arima_reg, garch_reg, exp_smoothing, mars, gen_additive_mod
- dashboard models.py: stoch_vol_reg Time Series engines [pymc] params mean select constant|zero, distribution normal|t, return_type none|log_return|diff; add "pymc" to engines of the 5 models; modelDefinitions.ts same (garch_reg shape, engine {name:'pymc',label:'PyMC',package:'pymc'})
- workflow_executor.py ENGINE_EXTRA_ARGS: draws/tune/chains/target_accept for these pymc engines; garch_in_mean (garch_reg), trend_type (exp_smoothing)
- TS model sets (see W3-D list): add stoch_vol_reg and garch_multivariate_reg where appropriate
- RESTORE py_bayes/utils/backend.py from commit 231c5039 (`git show 231c5039:py_bayes/utils/backend.py`) — imported by pymc_dynamic_reg.py:210, missing on main (verified). Add a test importing it.
- CHANGELOG: Bayesian PyMC engines for arima_reg/garch_reg/exp_smoothing/gen_additive_mod/mars(BART); new stoch_vol_reg.
