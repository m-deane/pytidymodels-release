Volatility, long memory and regime models
=========================================

``garch_reg(p=1, q=1, o=0, mean="constant", ar_lags=1, distribution="normal", return_type="none", vol="garch", power=2.0, ma_order=0, engine="arch")``.
Engines: ``arch`` and ``pymc``. ``predict`` returns ``.pred``, ``.pred_variance``, ``.pred_volatility``.
``type="conf_int"`` uses a single ``alpha`` (default 0.05). ``ma_order > 0`` is two-step ARMA-GARCH.

``garch_multivariate_reg(type="dcc", p=1, q=1, a_order=1, b_order=1, distribution="normal", engine="mgarch")``.
Predict types: ``numeric``, ``conf_int``, ``correlation``, ``covariance``.

``stoch_vol_reg(mean="constant", distribution="normal", return_type="none", engine="pymc")``.
In-sample conditional variance is the causal one-step particle filter (``filter_draws``, ``filter_particles``).

``arfima_reg(non_seasonal_ar=0, fractional_d="estimate", non_seasonal_ma=0, non_seasonal_differences=0, with_intercept=True, method="whittle", engine="mle")``.
``method`` is ``whittle`` or ``css``.

``markov_switch_reg(k_regimes=2, order=0, switching_variance=True, switching_exog=True, search_reps=10, engine="statsmodels")``.
Outputs add ``prob_regime_<k>`` and ``regime``.

``unobs_comp_reg(level="local level", seasonal_period=None, stochastic_seasonal=True, autoregressive=None, engine="statsmodels")``.

.. image:: ../_static/images/examples/ex_ws7_garch_volatility.png
   :alt: GARCH filtered volatility under a noisy return series
   :width: 100%

The smooth line is filtered volatility. The noisy line is the return.
