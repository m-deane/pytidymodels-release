# Priors — written before reading upstream source (2026-11-03)
Confidence is a word-level judgement, not a calibrated probability.

| Repo | Working assumption: material gap exists? | Confidence | Evidence that would overturn |
|---|---|---|---|
| garchmodels | Yes — multivariate GARCH (DCC/CCC) likely absent; univariate covered by garch_reg | medium | A multivariate GARCH spec/engine in py_parsnip |
| modeltime.ensemble | Partial — py_stacks covers stacking/averaging; panel/recursive ensemble + TS-aware weighting unclear | low | py_stacks supports weighted/median averaging over forecast fits, panel + forecast() |
| boostime | No — arima_boost/prophet_boost exist with XGBoost | medium | Missing catboost/lightgbm engines on hybrid boosts |
| lorax | Yes — extract_rules/active_predictors likely absent | medium | Rule extraction helper on tree fits |
| filtro | Partial — filter steps exist; score-combination/desirability over filters unclear | low | Multi-score filter combination in recipes |
| bayesmodels | Yes — Bayesian ARIMA/ETS/GARCH specs likely absent (py_bayes is regression + DLM) | medium | PyMC TS engines for arima/exp_smoothing |
| important | No — PFI exists in py_sensitivity | low | Original-vs-derived-feature importance absent; importance-based recipe step absent |
| auditor | Yes — REC/RROC/half-normal/Cook's likely absent | medium | Those diagnostics in py_yardstick/py_visualize |
| rules (added 2026-11-03) | Yes — Cubist and C5 rule models likely absent; rule_fit exists | medium | Cubist/C5-style rule engines in py_parsnip |
