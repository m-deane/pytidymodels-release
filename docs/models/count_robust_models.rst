Count, GLM and robust regression
===============================

``glm(family="gaussian", link=None, engine="statsmodels")``. Families: gaussian, poisson, gamma, binomial, inverse_gaussian, negative_binomial, tweedie.
Binomial accepts ``type="class"`` and ``type="prob"``. Outputs include ``leverage``, ``cooks_d``, ``student_resid``.

``huber_reg(epsilon=1.35, penalty=None, engine="sklearn")``.
``robust_reg(m_estimator="huber", engine="statsmodels")``.
``bayesian_ridge(alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, engine="sklearn")``.
``quantile_reg(quantile=0.5, penalty=None, engine="sklearn")``. Its ``pred_int`` is a residual quantile. It is not a conformal interval.

``zero_inflated_reg(dist="poisson", inflation="logit", engine="statsmodels")``. ``dist`` is poisson or negbin. ``inflation`` is logit or probit.
``hurdle_reg(dist="poisson", zerodist="poisson", engine="statsmodels")``.

``survival_reg(dist=None, penalty=None, engine="lifelines")`` has mode ``censored``.
``proportional_hazards(penalty=None, engine="lifelines")`` returns ``survival_reg(dist="cox")``.
``type="pred_int"`` returns ``.pred``, ``.pred_lower``, ``.pred_upper``.

On a 60-row line with one outlier (seed 2026) the first fitted value was 2.761 (Huber), 2.774 (RLM), 3.069 (Bayesian ridge), 2.741 (median) and 3.083 (Gaussian GLM).
