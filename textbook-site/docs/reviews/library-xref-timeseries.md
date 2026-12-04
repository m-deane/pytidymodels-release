# Library Cross-Reference Audit: Time Series Chapters

**Chapters audited:** 21, 23, 24, 28, 31
**Auditor:** textbook-timeseries agent
**Date:** 2026-03-06

**References consulted:**
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (FPP), 2nd ed.
- Wickramasuriya et al., *Advanced Forecast Reconciliation for Hierarchical and Grouped Time Series*
- *Machine Learning for Time Series with Python*
- *Modern Time Series Forecasting with Python*, 2nd ed.
- *Vector Autoregression (VAR): Comprehensive Guide with Examples in Python*
- *Time Series Econometrics*
- *Financial Econometrics with Python*
- *Advances in Financial Machine Learning* (de Prado)
- *Machine Learning for Algorithmic Trading* (Jansen)
- Course: *Feature Engineering for Time Series Forecasting*
- Course: *Forecasting with Machine Learning* (esp. section 04-backtesting)

**Severity scale:** CRITICAL = factually wrong or misleading; HIGH = significant gap or missing depth that could leave readers with an incomplete understanding; MEDIUM = enhancement opportunity or minor omission; LOW = nice-to-have polish.

---

## Chapter 21: Time Series Forecasting

### A. Factual Errors

**A21-1. Box-Jenkins methodology not described (HIGH)**
The chapter mentions ARIMA as "the workhorse of time series forecasting" but never describes the Box-Jenkins methodology (identify, estimate, diagnose). FPP Ch8 details a systematic 7-step procedure: (1) plot data, (2) transform to stabilize variance, (3) difference until stationary, (4) examine ACF/PACF, (5) fit candidates and select by AICc, (6) check residuals, (7) forecast. The textbook jumps straight to code without establishing this foundational workflow. A practitioner following only the textbook would not know how to determine appropriate ARIMA orders manually or verify model adequacy.

*Ref: FPP Ch8; Time Series Econometrics Ch1-2 (Box-Jenkins methodology)*

**A21-2. "ARIMA ... Captures autoregressive patterns, differencing for stationarity, and moving average components" -- incomplete (MEDIUM)**
This description, while not wrong, omits the key mathematical structure. The chapter never explains what p, d, q actually represent in terms of the backshift operator, nor the stationarity/invertibility constraints. FPP Ch8 defines ARIMA(p,d,q) as (1-phi_1*B-...-phi_p*B^p)*(1-B)^d*y_t = c + (1+theta_1*B+...+theta_q*B^q)*epsilon_t and explains the role of each component. The textbook's "auto_arima" convenience may lead users to treat ARIMA as a black box.

*Ref: FPP Ch8; Time Series Econometrics Ch2*

**A21-3. Exponential smoothing described as "state space models" without elaboration (MEDIUM)**
Line 95: "State space models for trend and seasonal patterns." ETS is an innovations state space model, but calling exp_smoothing a "state space model" without explaining the measurement/state equations or the ETS(Error,Trend,Seasonal) taxonomy is misleading. FPP Ch7 details 18 ETS models (9 methods x 2 error types), model selection via AICc, and the relationship between ETS and ARIMA. The textbook reduces this to a 3-parameter API call.

*Ref: FPP Ch7 (full ETS taxonomy and state space formulation)*

**A21-4. Additive vs multiplicative seasonality distinction not explained (HIGH)**
The chapter shows `season="multiplicative"` as an option (line 103) but never explains *when* to use additive vs multiplicative. FPP Ch6 is explicit: additive when seasonal variation is constant regardless of level; multiplicative when seasonal variation is proportional to the level. A log transform converts multiplicative to additive. This is fundamental knowledge for any time series practitioner and its omission is a significant gap.

*Ref: FPP Ch6 (decomposition); FPP Ch7 (ETS seasonal types)*

**A21-5. TBATS description incomplete (MEDIUM)**
Line 118: "TBATS: complex seasonality (e.g., daily + weekly + yearly)." The chapter omits what the acronym stands for (Trigonometric seasonality, Box-Cox transformation, ARMA errors, Trend and Seasonal components) and the key distinguishing feature -- that TBATS allows the seasonal pattern to change slowly over time, unlike dynamic harmonic regression where seasonality is fixed. FPP Ch11 notes that TBATS does not accommodate covariates and can produce overly wide prediction intervals.

*Ref: FPP Ch11 (TBATS definition and limitations)*

**A21-6. VARMAX description says "ARIMA" in heading but model is VAR (LOW)**
Line 128: "### VARMAX (Multivariate ARIMA)." VARMAX is a Vector Autoregressive Moving Average with eXogenous variables -- calling it "Multivariate ARIMA" is a simplification. VAR and ARIMA have different theoretical foundations (system of equations vs univariate differencing). The VAR reference emphasizes the system-of-equations nature and the bidirectional influence between variables. The "ARIMA" label could confuse readers about the fundamental structure.

*Ref: VAR Comprehensive Guide Ch1-2*

### B. Gaps & Missing Depth

**B21-1. No stationarity testing or discussion (HIGH)**
The chapter never mentions stationarity testing (ADF, KPSS, PP tests) or the concept of differencing to achieve stationarity. FPP Ch8 makes stationarity the "fundamental requirement for ARIMA modeling" and devotes significant space to unit root tests and differencing orders. The `ndiffs()` and `nsdiffs()` functions are standard tools. Without this, readers cannot assess whether their data meets model assumptions.

*Ref: FPP Ch8; Time Series Econometrics Ch1; Financial Econometrics Ch2*

**B21-2. No ACF/PACF discussion for model identification (HIGH)**
ACF and PACF are the primary diagnostic tools for time series model identification. FPP Ch8 explains that for pure AR(p), the PACF cuts off at lag p while ACF decays; for pure MA(q), the ACF cuts off at lag q while PACF decays. The textbook's Ch21 never mentions ACF or PACF despite py-visualize providing `plot_acf()` and `plot_pacf()`. This is a critical gap in time series pedagogy.

*Ref: FPP Ch8; Time Series Econometrics Ch2; Financial Econometrics Ch2*

**B21-3. STL decomposition theory missing (MEDIUM)**
The chapter shows a decomposition image (line 212) but never explains STL decomposition -- what it is, how it works, or when to use it. FPP Ch6 gives detailed treatment of STL (Seasonal and Trend decomposition using Loess), its parameters (t.window, s.window), its advantages over classical decomposition, and its role in forecasting via stlf(). The `stl_reg` model in py-tidymodels uses STL but the chapter does not explain the underlying method.

*Ref: FPP Ch6 (STL decomposition)*

**B21-4. No discussion of information criteria for model selection (MEDIUM)**
AIC, AICc, and BIC are standard tools for ARIMA model selection. FPP Ch8 explains their role and the Hyndman-Khandakar algorithm used by auto.arima(). The chapter mentions auto_arima as an engine but does not explain how it selects orders or what criteria it uses.

*Ref: FPP Ch8 (model selection); Time Series Econometrics Ch2 (information criteria)*

**B21-5. No spectral analysis or frequency domain concepts (LOW)**
The textbook does not mention spectral analysis, periodograms, or Fourier analysis of time series (beyond `step_fourier()` for feature engineering). While not essential for a practical textbook, FPP and the TS Econometrics references discuss Fourier terms for handling complex seasonality. The `step_fourier()` feature is shown but the underlying theory is not explained.

*Ref: FPP Ch9 (dynamic harmonic regression); Modern TS Forecasting Ch1*

**B21-6. No discussion of forecast combination (MEDIUM)**
FPP Ch12 demonstrates that simple averaging of multiple forecasting methods "is one of the simplest and most reliable ways to improve forecast accuracy" -- citing Bates & Granger (1969). The textbook shows how to compare models via WorkflowSet but never suggests combining forecasts, which is a well-established best practice. py-stacks could potentially be mentioned here.

*Ref: FPP Ch12 (forecast combination); Machine Learning for TS Ch7*

**B21-7. No discussion of prediction interval limitations (LOW)**
FPP repeatedly warns that ETS and ARIMA prediction intervals "tend to be too narrow because they only account for error uncertainty and not parameter or model uncertainty." The textbook shows `conf_level=0.95` but does not discuss what these intervals actually cover or their limitations.

*Ref: FPP Ch7-8 (prediction interval caveats)*

**B21-8. Missing: Neural network autoregression concepts (LOW)**
FPP Ch11 covers NNAR (Neural Network Autoregression) as an important nonlinear forecasting approach. py-tidymodels has `neural_prophet_reg` but the textbook does not discuss when nonlinear time series models are appropriate or how they differ from linear ARIMA/ETS.

*Ref: FPP Ch11 (NNAR); Modern TS Forecasting*

### C. Enhancement Opportunities

**C21-1. Add a "Time Series Diagnostics" section (HIGH)**
A section covering stationarity testing, ACF/PACF interpretation, residual diagnostics (Ljung-Box test, Durbin-Watson), and information criteria would bring the chapter in line with standard TS pedagogy. The tools already exist in py-tidymodels (py-yardstick has Ljung-Box, Durbin-Watson, Shapiro-Wilk, ADF; py-visualize has plot_acf/plot_pacf).

**C21-2. Add additive vs multiplicative seasonality guidance (MEDIUM)**
A brief subsection or callout box explaining when to use additive vs multiplicative decomposition/seasonality, with visual examples, would address gap A21-4.

**C21-3. Explain the Box-Jenkins workflow as a sidebar (MEDIUM)**
Even if the textbook focuses on auto_arima convenience, a sidebar showing the manual Box-Jenkins workflow would give readers the theoretical foundation to understand what auto_arima does internally.

**C21-4. Mention Croston's method in more detail (LOW)**
Croston's method for intermittent demand is mentioned (line 125) but the underlying idea (separate SES on demand sizes and inter-arrival times) is not explained. FPP Ch12 gives a concise explanation.

---

## Chapter 23: Hierarchical Reconciliation

### A. Factual Errors

**A23-1. MinTrace mathematical formulation not shown (MEDIUM)**
The chapter describes MinTrace conceptually ("finds reconciled forecasts that minimize the total forecast variance") but never shows the mathematical formulation. FPP Ch10 gives: P = (S'*W_h^{-1}*S)^{-1}*S'*W_h^{-1}, yielding reconciled forecasts tilde{y}_h = S*(S'*W_h^{-1}*S)^{-1}*S'*W_h^{-1}*hat{y}_h. The Advanced Reconciliation reference confirms this is the standard formulation. Without the math, readers cannot understand what MinTrace actually optimizes or why WLS weights by inverse residual variance.

*Ref: FPP Ch10 (MinT formula); Advanced Forecast Reconciliation Ch1-2*

**A23-2. OLS variant description slightly misleading (LOW)**
Line 133: "The 'ols' variant assumes equal variance across all series." More precisely, OLS uses W_h = k_h*I (identity matrix scaled by a constant), which means it not only assumes equal variance but also zero covariance between series. The distinction matters because "equal variance" alone does not imply independence of errors across series.

*Ref: FPP Ch10 (W_h approximations); Advanced Forecast Reconciliation Ch2*

**A23-3. OptimalCombination vs MinTrace distinction unclear (LOW)**
Lines 163-171: The chapter says OptimalCombination "uses a different estimator for the forecast error covariance matrix" and "the two methods often produce very similar results." This is technically correct but vague. The Advanced Reconciliation reference explains that OLS reconciliation is equivalent to the classical Optimal Combination approach of Hyndman et al. (2011), while MinTrace with different W_h estimators generalizes it. The relationship could be stated more precisely.

*Ref: Advanced Forecast Reconciliation Ch2 (relationship between methods)*

### B. Gaps & Missing Depth

**B23-1. No temporal reconciliation (HIGH)**
The chapter covers only cross-sectional reconciliation (series aggregating across hierarchy levels at the same temporal frequency). The Advanced Reconciliation reference devotes an entire section to **temporal hierarchies** (e.g., monthly data aggregating to quarterly, then annual) and **cross-temporal reconciliation** (combining both cross-sectional and temporal dimensions). These are increasingly important in practice -- e.g., reconciling daily/weekly/monthly forecasts. py-tidymodels does not implement temporal reconciliation, but the chapter should at least mention its existence as a limitation.

*Ref: Advanced Forecast Reconciliation Ch2 (temporal and cross-temporal hierarchies)*

**B23-2. No grouped time series distinction (MEDIUM)**
FPP Ch10 distinguishes between **hierarchical** time series (nested categories forming a tree) and **grouped** time series (crossed categories that can be aggregated along multiple paths). The textbook only shows hierarchical structures. Grouped structures are common in practice (e.g., sales by product AND by region, where products are not nested within regions). The `HierarchySpec.from_groups()` API supports this, but the chapter does not explain the distinction.

*Ref: FPP Ch10 (grouped vs hierarchical); Advanced Forecast Reconciliation Ch1*

**B23-3. No discussion of structural scaling (MEDIUM)**
FPP Ch10 lists four practical approximations for W_h: OLS (W=kI), WLS (diagonal residual variances), structural scaling (diagonal proportional to number of contributing bottom-level series), and full MinT (sample or shrinkage covariance). The textbook only shows OLS and WLS. Structural scaling is useful when no residuals are available.

*Ref: FPP Ch10 (four W_h approximations)*

**B23-4. No reconciliation of prediction intervals (MEDIUM)**
Exercise 5 asks about interval coherence after reconciliation but the chapter never discusses this topic. The Advanced Reconciliation reference discusses probabilistic reconciliation and the challenges of ensuring coherent prediction intervals. This is an active research area.

*Ref: Advanced Forecast Reconciliation Ch2 (probabilistic reconciliation)*

**B23-5. No mention of regularized or ML-based reconciliation (LOW)**
The Advanced Reconciliation reference covers L1-regularized reconciliation, coherence-based regularization, and ML-based reconciliation (encoder-decoder networks). These are cutting-edge methods that the chapter could mention as future directions.

*Ref: Advanced Forecast Reconciliation Ch2 (regularized and ML-based methods)*

**B23-6. Missing: in-built coherence approaches (LOW)**
State-space models with the Kalman filter can generate coherent forecasts directly without a separate reconciliation step. The Advanced Reconciliation reference discusses this as an alternative paradigm. This could be mentioned briefly.

*Ref: Advanced Forecast Reconciliation Ch2 (in-built coherence)*

### C. Enhancement Opportunities

**C23-1. Add the MinTrace formula (MEDIUM)**
Even a simplified version of the MinTrace formula would help readers understand the optimization. A callout box with P = (S'W^{-1}S)^{-1}S'W^{-1} and an explanation of what each term represents would suffice.

**C23-2. Add a temporal reconciliation "looking ahead" note (MEDIUM)**
A brief note acknowledging temporal reconciliation as a related but unsupported technique would set correct expectations and point readers to the literature.

**C23-3. Show the mapping matrix framework (LOW)**
FPP Ch10 unifies all methods under tilde{y}_h = S*P*hat{y}_h where different methods correspond to different P matrices. This unifying view would make the chapter more pedagogically sound.

---

## Chapter 24: Panel Data and Nested Modeling

### A. Factual Errors

**A24-1. No mention of the Hausman test (HIGH)**
The chapter discusses fixed effects and random effects through `panel_reg()` but never mentions the **Hausman test**, which is the standard statistical procedure for choosing between fixed and random effects models. The Time Series Econometrics reference and standard econometrics textbooks consider this test essential for panel data analysis. Without it, readers have no principled way to decide between `random_effects="intercept"` and `random_effects=None` (fixed effects via dummies).

*Ref: Time Series Econometrics (panel data sections); VAR Guide (panel VAR)*

**A24-2. Fixed effects vs random effects theory incomplete (MEDIUM)**
The chapter explains random effects well (lines 218-274) but does not clearly explain **fixed effects estimation**. Setting `random_effects=None` gives OLS with group dummies, which is the "Least Squares Dummy Variable" (LSDV) approach to fixed effects. But the chapter does not explain the **within estimator** (demeaning by group) which is the standard fixed effects estimator. More importantly, it does not explain the key assumption difference: fixed effects allow correlation between group effects and regressors; random effects assume independence. This assumption is what the Hausman test evaluates.

*Ref: Time Series Econometrics (panel data theory); Financial Econometrics Ch3*

**A24-3. panel_reg described as "the classic statistical approach" -- slightly overstated (LOW)**
Line 197: "the classic statistical approach to panel data." While mixed-effects models are indeed classic, the "classic" panel data approaches in econometrics are the within (fixed effects) and between (random effects) estimators, not necessarily mixed-effects models. Mixed-effects models are more associated with the biostatistics tradition. This is a minor terminology quibble.

*Ref: Time Series Econometrics*

### B. Gaps & Missing Depth

**B24-1. No Granger causality for panel data (MEDIUM)**
The VAR reference discusses Granger causality testing as a standard tool for understanding cross-series dynamics. For panel data with potentially interacting entities, Granger causality tests can reveal whether one entity's past values predict another's. py-recipes already has Granger causality steps (`step_granger` in advanced_selection.py). This could be mentioned in the context of panel data exploration.

*Ref: VAR Guide (Granger causality); Time Series Econometrics*

**B24-2. No impulse response functions or variance decomposition (LOW)**
For panel VAR models, impulse response functions (IRFs) and forecast error variance decomposition (FEVD) are standard analytical tools. These help understand how shocks to one entity propagate through the system. The VAR reference devotes significant attention to these. While py-tidymodels does not implement these directly, their existence should be mentioned for completeness.

*Ref: VAR Guide (IRF and FEVD); Time Series Econometrics*

**B24-3. No discussion of dynamic panel models (LOW)**
Dynamic panel models (where lagged dependent variables appear as regressors) introduce the Nickell bias problem. Arellano-Bond (GMM) estimation is the standard solution. This is mentioned in the Time Series Econometrics reference. While likely out of scope for this textbook, a brief mention would signal awareness.

*Ref: Time Series Econometrics*

**B24-4. No cointegration discussion for panel data (LOW)**
Panel cointegration tests (Pedroni, Kao) are standard in panel data econometrics. The Time Series Econometrics reference mentions panel unit root tests. When modeling panel data with time series structure, stationarity and cointegration are relevant concerns.

*Ref: Time Series Econometrics (panel unit root tests); VAR Guide (cointegration)*

**B24-5. Missing: mixed-effects model assumptions and diagnostics (MEDIUM)**
The chapter shows how to fit `panel_reg()` and interpret ICC but does not discuss model assumptions (normality of random effects, homoscedasticity within groups) or diagnostic procedures (residual plots, likelihood ratio tests for random effects significance). Standard panel data references emphasize these diagnostics.

*Ref: Time Series Econometrics; Financial Econometrics Ch3 (regression diagnostics)*

### C. Enhancement Opportunities

**C24-1. Add a Hausman test discussion or sidebar (HIGH)**
Even if py-tidymodels does not implement the Hausman test directly, explaining the concept and providing a statsmodels code snippet would be valuable. The test is: H0: random effects consistent and efficient vs H1: fixed effects consistent, random effects inconsistent.

**C24-2. Add a "choosing between approaches" decision framework (MEDIUM)**
A flowchart or decision tree: (1) Is N (groups) large relative to T (time periods)? (2) Are group effects correlated with regressors? (Hausman test) (3) Is data sufficient per group? This would help readers navigate the nested/global/panel_reg decision more rigorously.

**C24-3. Mention between-group vs within-group variation (MEDIUM)**
The ICC discussion (lines 240-256) is good but could be enhanced by explaining the decomposition of total variation into between-group and within-group components, which is fundamental to panel data analysis.

---

## Chapter 28: Vintage Backtesting

### A. Factual Errors

**A28-1. No distinction between expanding and sliding window (MEDIUM)**
The chapter mentions `cumulative=True` for time_series_cv (Ch21 line 207) and describes vintage CV with rolling forecast splits, but does not clearly distinguish between **expanding window** (cumulative=True, training grows) and **sliding/rolling window** (cumulative=False, fixed training size) backtesting. The Forecasting with ML course (04-backtesting) dedicates separate notebooks to each strategy (02-expanding-training-window, 03-rolling-training-window) and explains when each is appropriate. This is a fundamental distinction in backtesting methodology.

*Ref: Forecasting with ML course 04-backtesting; FPP Ch12*

**A28-2. No gap/embargo between training and test (MEDIUM)**
The VintageCV shows `lag=0` (line 92) but does not explain when a non-zero lag (gap between training and test periods) is needed. In financial backtesting, embargo periods are critical to prevent information leakage from serial correlation. De Prado's *Advances in Financial Machine Learning* Ch7 introduces the embargo concept as essential for financial time series CV. The `lag` parameter exists but its importance is understated.

*Ref: Advances in Financial Machine Learning Ch7 (embargo periods); Forecasting with ML course 04-05*

### B. Gaps & Missing Depth

**B28-1. No purged cross-validation (HIGH)**
De Prado's purged k-fold CV is specifically designed for financial time series where observations have overlapping information sets (e.g., labels computed from overlapping future windows). The technique removes ("purges") training observations informationally linked to test observations. This is arguably the most important contribution of *Advances in Financial Machine Learning* to backtesting methodology, and it is not mentioned anywhere in the textbook. While vintage backtesting addresses data revision issues, purged CV addresses information leakage -- a different and equally important concern.

*Ref: Advances in Financial Machine Learning Ch7 (purged k-fold CV)*

**B28-2. No combinatorial purged CV (MEDIUM)**
De Prado also introduces combinatorial purged CV (CPCV), which generates multiple backtest paths from a single dataset, allowing assessment of strategy variance. This is more advanced but worth mentioning as a technique.

*Ref: Advances in Financial Machine Learning Ch7 (CPCV)*

**B28-3. No discussion of backtesting with refitting vs without refitting (MEDIUM)**
The Forecasting with ML course distinguishes between backtesting with and without model refitting at each step. Without refitting, the model is trained once and evaluated on multiple test windows. With refitting, the model is retrained at each step. The computational cost difference is significant, and the choice affects results. The textbook's `fit_backtests()` presumably refits, but this is not discussed.

*Ref: Forecasting with ML course 04-01 through 04-04*

**B28-4. No intermittent refitting strategy (LOW)**
The Forecasting with ML course (04-04) covers intermittent refitting -- refitting the model every N steps rather than every step. This is a practical compromise between full refitting (expensive) and no refitting (potentially stale).

*Ref: Forecasting with ML course 04-04*

**B28-5. Missing: walk-forward optimization (LOW)**
Walk-forward optimization (WFO) is a standard backtesting methodology in quantitative finance where hyperparameters are re-optimized at each step. This extends the concept of refitting to include hyperparameter tuning within each window.

*Ref: ML for Algorithmic Trading*

**B28-6. No discussion of backtesting biases beyond vintage (MEDIUM)**
The chapter focuses on data revision bias but does not discuss other backtesting biases: survivorship bias (only including assets that survived), look-ahead bias (using data not available at decision time beyond vintages), and selection bias (trying many strategies and reporting the best). These are well-documented in de Prado and Jansen.

*Ref: Advances in Financial Machine Learning (multiple backtest bias types); ML for Algorithmic Trading Ch1*

### C. Enhancement Opportunities

**C28-1. Add a "Backtesting Best Practices" section (HIGH)**
Cover: (1) expanding vs sliding window and when to use each, (2) the importance of embargo/gap periods, (3) refitting strategies, (4) common biases. This would make the chapter a more complete backtesting reference.

**C28-2. Mention purged CV as a complementary technique (MEDIUM)**
Even if py-tidymodels does not implement purged CV, mentioning it as an important technique for financial time series (where vintage backtesting addresses data revisions and purged CV addresses information leakage) would show awareness of the broader literature.

**C28-3. Add expanding vs sliding window comparison (MEDIUM)**
A visual comparison showing expanding window (training grows over time) vs sliding window (fixed training size moves forward) would clarify the distinction.

---

## Chapter 31: Financial Time Series Analysis

### A. Factual Errors

**A31-1. No GARCH/ARCH volatility models (CRITICAL)**
The chapter covers Bollinger Bands and ATR as "volatility measures" but completely omits GARCH (Generalized Autoregressive Conditional Heteroscedasticity) -- the standard volatility model in financial econometrics. GARCH(1,1) is arguably the single most important model in financial time series analysis. *Financial Econometrics with Python* Ch2 covers ARCH/GARCH in detail, including the `arch` library in Python. *Advances in Financial Machine Learning* and *ML for Algorithmic Trading* both rely on GARCH-type models. Bollinger Bands are descriptive statistics; GARCH is a generative model that captures **volatility clustering** -- the empirical phenomenon that large changes tend to follow large changes. This is a critical omission for a chapter titled "Financial Time Series Analysis."

*Ref: Financial Econometrics Ch2 (ARCH/GARCH); Time Series Econometrics (volatility clustering); Advances in Financial ML*

**A31-2. No regime-switching models (HIGH)**
The chapter covers `step_detect_regime()` for changepoint detection but does not mention **regime-switching models** (Markov-switching, Hamilton 1989) which are formal statistical models where model parameters change depending on a latent state variable. These are fundamentally different from changepoint detection: changepoint detection finds structural breaks post-hoc, while regime-switching models estimate transition probabilities and can be used for forecasting. *Financial Econometrics with Python* specifically discusses regime-switching and copula models.

*Ref: Financial Econometrics Ch2 (regime-switching); Advances in Financial ML*

**A31-3. No fractional differentiation (HIGH)**
De Prado's *Advances in Financial Machine Learning* Ch5 introduces **fractional differentiation** as a technique for making financial time series stationary while preserving memory. Standard integer differencing (d=1) makes series stationary but destroys all memory; fractional differentiation (0 < d < 1) achieves stationarity with minimal memory loss. The FFD (Fixed-Width Window Fractional Differentiation) method is the recommended implementation. This is increasingly recognized as an important preprocessing step for financial ML and is entirely absent from the textbook.

*Ref: Advances in Financial Machine Learning Ch5 (fractional differentiation)*

**A31-4. RSI description technically imprecise (LOW)**
Line 51: "RSI measures the magnitude of recent price changes." More precisely, RSI = 100 - 100/(1 + RS), where RS = average gain over N periods / average loss over N periods. The "magnitude of recent price changes" could describe many indicators. The chapter provides the conceptual interpretation but not the formula.

*Ref: ML for Algorithmic Trading (technical indicator formulas)*

### B. Gaps & Missing Depth

**B31-1. No returns vs prices distinction (HIGH)**
The chapter works with price data throughout but never discusses the fundamental distinction between **prices** (non-stationary) and **returns** (approximately stationary). Financial econometrics universally works with log returns or simple returns rather than raw prices. *Financial Econometrics with Python* Ch1-2 establishes this as the first step in any financial analysis. The `returns_5d` target (line 340) is mentioned but the concept of returns and why they are used is not explained.

*Ref: Financial Econometrics Ch1; Advances in Financial ML Ch2; ML for Algorithmic Trading Ch2*

**B31-2. No volatility clustering discussion (HIGH)**
Volatility clustering -- the empirical phenomenon that periods of high volatility tend to follow periods of high volatility -- is perhaps the most important stylized fact of financial time series. The chapter mentions volatility through Bollinger Bands and ATR but treats it as a static feature rather than a dynamic process. Understanding volatility clustering motivates GARCH models (gap A31-1).

*Ref: Financial Econometrics Ch2; Time Series Econometrics (volatility clustering)*

**B31-3. No discussion of non-standard data sampling (MEDIUM)**
*Advances in Financial Machine Learning* Ch2 and *ML for Algorithmic Trading* Ch2 discuss volume bars, dollar bars, and tick imbalance bars as alternatives to time-based sampling. These alternative bar types can produce more statistically well-behaved series and are important for high-frequency financial analysis.

*Ref: Advances in Financial ML Ch2 (alternative bar types); ML for Algorithmic Trading Ch2*

**B31-4. No pairs trading or cointegration application (MEDIUM)**
Cointegration is one of the most important concepts for financial time series, underlying pairs trading strategies. The VAR reference and Financial Econometrics reference both cover cointegration extensively. py-recipes has `step_cointegration()` but it is not mentioned in this chapter. A financial TS chapter should at least mention the concept.

*Ref: VAR Guide Ch2 (cointegration); Financial Econometrics Ch2 (VECM)*

**B31-5. No risk-adjusted performance metrics (MEDIUM)**
The chapter evaluates financial models with RMSE/MAE/MAPE (standard forecasting metrics) but does not discuss financial-specific evaluation metrics: Sharpe ratio, Sortino ratio, maximum drawdown, Calmar ratio, or risk-adjusted returns. *ML for Algorithmic Trading* emphasizes these throughout.

*Ref: ML for Algorithmic Trading; Financial Econometrics Ch1*

**B31-6. No discussion of market microstructure considerations (LOW)**
For high-frequency or intraday data, market microstructure effects (bid-ask bounce, non-synchronous trading, quote stuffing) can significantly affect analysis. These are covered in *Advances in Financial ML* and *ML for Algorithmic Trading*.

*Ref: Advances in Financial ML Ch1; ML for Algorithmic Trading Ch2*

**B31-7. Missing: the "zoo of factors" (LOW)**
Financial ML increasingly focuses on factor models (Fama-French 3/5 factor model, momentum, quality, etc.) rather than purely technical indicators. *ML for Algorithmic Trading* covers alpha factors extensively. The chapter focuses on technical analysis indicators but does not mention factor-based approaches.

*Ref: ML for Algorithmic Trading Ch4-5*

**B31-8. No data leakage warnings specific to financial data (MEDIUM)**
The chapter warns about NaN warm-up periods but does not discuss financial-specific leakage concerns: using future prices to compute current indicators (look-ahead bias), using end-of-day data for intraday strategies, or using adjusted prices that incorporate future corporate actions. *Advances in Financial ML* considers these critical pitfalls.

*Ref: Advances in Financial ML; ML for Algorithmic Trading Ch2 (look-ahead bias)*

### C. Enhancement Opportunities

**C31-1. Add a "Volatility Modeling" section with GARCH (CRITICAL)**
At minimum, add a section explaining volatility clustering and mentioning GARCH as the standard volatility model. Even if py-tidymodels does not wrap the `arch` library, the concept is essential for a chapter on financial time series. Include the GARCH(1,1) equation and a pointer to the `arch` Python library.

**C31-2. Add returns vs prices discussion (HIGH)**
A brief section explaining why financial analysis works with returns (stationarity, aggregation properties, interpretability) rather than raw prices would be valuable. Include log returns vs simple returns.

**C31-3. Mention fractional differentiation as an alternative to standard differencing (MEDIUM)**
Even a paragraph noting that fractional differentiation preserves more memory than integer differencing would acknowledge this important technique from de Prado.

**C31-4. Add a "Financial Evaluation Metrics" subsection (MEDIUM)**
Mention Sharpe ratio, maximum drawdown (which step_risk already computes), and other risk-adjusted metrics. These are more relevant than RMSE for evaluating financial models.

**C31-5. Add cointegration for pairs trading (LOW)**
A brief example using `step_cointegration()` to identify cointegrated pairs would demonstrate a practical financial application of a py-recipes feature already available.

---

## Cross-Cutting Issues

### X-1. Theory-practice gap (HIGH, affects Ch21, Ch23, Ch31)
The chapters consistently prioritize API usage over theoretical understanding. While the textbook is practical in nature, time series analysis requires more theoretical grounding than tabular ML because temporal structure imposes constraints that must be understood. Adding concise "Theory Box" sidebars (like the existing warning boxes) would address this without disrupting the practical flow.

### X-2. Diagnostics consistently underemphasized (HIGH, affects Ch21, Ch24, Ch28)
Across all audited chapters, model diagnostics (residual checks, assumption verification, goodness-of-fit assessment) receive minimal attention. FPP makes diagnostics a core part of every modeling workflow. Adding a "Verify Your Model" section to each chapter would improve rigor.

### X-3. No forecast combination discussed anywhere (MEDIUM, affects Ch21)
Forecast combination is one of the most robust findings in forecasting research. It should be mentioned in at least one chapter, ideally Ch21 or the WorkflowSet chapters.

### X-4. Financial chapters underrepresent modern financial ML (HIGH, affects Ch28, Ch31)
De Prado's contributions (purged CV, fractional differentiation, triple-barrier labeling, information-driven bars) represent the state of the art in financial ML. The textbook's financial coverage is limited to traditional technical analysis indicators. A brief "Modern Financial ML" section or chapter would significantly enhance the financial content.

---

## Summary Statistics

| Severity | Ch21 | Ch23 | Ch24 | Ch28 | Ch31 | Cross | Total |
|----------|------|------|------|------|------|-------|-------|
| CRITICAL | 0 | 0 | 0 | 0 | 1 | 0 | **1** |
| HIGH | 3 | 1 | 1 | 1 | 3 | 3 | **12** |
| MEDIUM | 5 | 4 | 2 | 4 | 5 | 1 | **21** |
| LOW | 3 | 4 | 3 | 2 | 4 | 0 | **16** |
| **Total** | **11** | **9** | **6** | **7** | **13** | **4** | **50** |

**Top priority fixes:**
1. Ch31 A31-1: Add GARCH/ARCH volatility models (CRITICAL)
2. Ch21 B21-1/B21-2: Add stationarity testing and ACF/PACF discussion (HIGH)
3. Ch21 A21-1: Add Box-Jenkins methodology (HIGH)
4. Ch21 A21-4: Explain additive vs multiplicative seasonality (HIGH)
5. Ch24 A24-1: Add Hausman test discussion (HIGH)
6. Ch28 B28-1: Mention purged cross-validation (HIGH)
7. Ch31 A31-2/A31-3: Add regime-switching models and fractional differentiation (HIGH)
8. Ch31 B31-1/B31-2: Add returns vs prices and volatility clustering (HIGH)
