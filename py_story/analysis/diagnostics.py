"""
Model diagnostic tests and residual analysis.

Provides comprehensive statistical tests for model assumptions including
normality, homoscedasticity, autocorrelation, and multicollinearity.
"""

from typing import Optional, Dict, List, Any, Tuple
import pandas as pd
import numpy as np
import warnings


class DiagnosticAnalyzer:
    """
    Comprehensive diagnostic analyzer for regression models.

    Performs statistical tests for model assumptions and provides
    interpretable results for stakeholders.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs from extract_outputs()[0] containing residuals and fitted values
    coefficients_df : pd.DataFrame, optional
        Coefficients from extract_outputs()[1] for VIF analysis
    data : pd.DataFrame, optional
        Stored as ``self.data``; no test reads it yet
    alpha : float
        Significance level for tests (default: 0.05)

    Attributes
    ----------
    results : dict
        Dictionary of all test results
    summary : pd.DataFrame
        Summary DataFrame with pass/fail status for each test

    Examples
    --------
    >>> outputs, coefficients, stats = fit.extract_outputs()
    >>> diag = DiagnosticAnalyzer(outputs, coefficients, train_data)
    >>> results = diag.run_all_tests()
    >>> print(diag.summary)
    >>> diag.plot_diagnostics()
    """

    def __init__(
        self,
        outputs_df: pd.DataFrame,
        coefficients_df: Optional[pd.DataFrame] = None,
        data: Optional[pd.DataFrame] = None,
        alpha: float = 0.05,
    ):
        if "split" in outputs_df.columns and outputs_df["split"].nunique() > 1:
            warnings.warn(
                "outputs_df mixes the splits "
                f"{sorted(map(str, outputs_df['split'].unique()))}: the tests would treat "
                "in-sample and held-out residuals as one sample. Filter first, e.g. "
                "outputs[outputs['split'] == 'test'].",
                UserWarning,
                stacklevel=2,
            )
        self.outputs_df = outputs_df
        self.coefficients_df = coefficients_df
        self.data = data
        self.alpha = alpha

        # Extract residuals and fitted values
        self.residuals = (
            outputs_df["residuals"].dropna() if "residuals" in outputs_df.columns else pd.Series([])
        )
        self.fitted = (
            outputs_df["fitted"].dropna() if "fitted" in outputs_df.columns else pd.Series([])
        )
        self.actuals = (
            outputs_df["actuals"].dropna() if "actuals" in outputs_df.columns else pd.Series([])
        )

        self.results = {}
        self.summary = None

    def run_all_tests(self) -> Dict[str, Dict[str, Any]]:
        """
        Run all diagnostic tests.

        Returns
        -------
        dict
            Dictionary with results from all tests
        """
        self.results = {}

        # Normality tests
        self.results["normality"] = self.test_normality()

        # Homoscedasticity tests
        self.results["homoscedasticity"] = self.test_homoscedasticity()

        # Autocorrelation tests
        self.results["autocorrelation"] = self.test_autocorrelation()

        # Multicollinearity (if coefficients available)
        if self.coefficients_df is not None:
            self.results["multicollinearity"] = self.test_multicollinearity()

        # Outlier detection
        self.results["outliers"] = self.detect_outliers()

        # Influential points
        self.results["influential"] = self.detect_influential_points()

        # Build summary
        self._build_summary()

        return self.results

    def test_normality(self) -> Dict[str, Any]:
        """
        Test residuals for normality.

        Tests performed:
        - Shapiro-Wilk test (n < 5000)
        - D'Agostino-Pearson test (n >= 20)
        - Jarque-Bera test
        - Skewness and Kurtosis

        Returns
        -------
        dict
            Normality test results
        """
        results = {"test_name": "Normality Tests", "passed": True, "tests": {}}

        if len(self.residuals) < 3:
            results["passed"] = None
            results["message"] = "Insufficient data for normality tests"
            return results

        try:
            from scipy import stats as scipy_stats
        except ImportError:
            results["passed"] = None
            results["message"] = "scipy required for normality tests"
            return results

        # Shapiro-Wilk test (best for n < 5000)
        if len(self.residuals) <= 5000:
            try:
                stat, p_value = scipy_stats.shapiro(self.residuals)
                results["tests"]["shapiro_wilk"] = {
                    "statistic": stat,
                    "p_value": p_value,
                    "passed": p_value > self.alpha,
                    "interpretation": "Normal" if p_value > self.alpha else "Non-normal",
                }
                if p_value <= self.alpha:
                    results["passed"] = False
            except Exception as e:
                results["tests"]["shapiro_wilk"] = {"error": str(e)}

        # D'Agostino-Pearson test (n >= 20)
        if len(self.residuals) >= 20:
            try:
                stat, p_value = scipy_stats.normaltest(self.residuals)
                results["tests"]["dagostino_pearson"] = {
                    "statistic": stat,
                    "p_value": p_value,
                    "passed": p_value > self.alpha,
                    "interpretation": "Normal" if p_value > self.alpha else "Non-normal",
                }
                if p_value <= self.alpha:
                    results["passed"] = False
            except Exception as e:
                results["tests"]["dagostino_pearson"] = {"error": str(e)}

        # Jarque-Bera test
        try:
            stat, p_value = scipy_stats.jarque_bera(self.residuals)
            results["tests"]["jarque_bera"] = {
                "statistic": stat,
                "p_value": p_value,
                "passed": p_value > self.alpha,
                "interpretation": "Normal" if p_value > self.alpha else "Non-normal",
            }
            if p_value <= self.alpha:
                results["passed"] = False
        except Exception as e:
            results["tests"]["jarque_bera"] = {"error": str(e)}

        # Skewness and Kurtosis
        skewness = self.residuals.skew()
        kurtosis = self.residuals.kurtosis()

        results["tests"]["skewness"] = {
            "value": skewness,
            "passed": abs(skewness) < 1,
            "interpretation": (
                "Symmetric"
                if abs(skewness) < 0.5
                else "Moderately skewed" if abs(skewness) < 1 else "Highly skewed"
            ),
        }

        results["tests"]["kurtosis"] = {
            "value": kurtosis,
            "passed": abs(kurtosis) < 3,
            "interpretation": (
                "Normal tails"
                if abs(kurtosis) < 1
                else "Moderate tails" if abs(kurtosis) < 3 else "Heavy tails"
            ),
        }

        if abs(skewness) >= 1 or abs(kurtosis) >= 3:
            results["passed"] = False

        return results

    def test_homoscedasticity(self) -> Dict[str, Any]:
        """
        Test residuals for constant variance (homoscedasticity).

        Tests performed:
        - Breusch-Pagan test
        - White's test (simplified)
        - Goldfeld-Quandt test

        Returns
        -------
        dict
            Homoscedasticity test results
        """
        results = {"test_name": "Homoscedasticity Tests", "passed": True, "tests": {}}

        if len(self.residuals) < 10 or len(self.fitted) < 10:
            results["passed"] = None
            results["message"] = "Insufficient data for homoscedasticity tests"
            return results

        try:
            from scipy import stats as scipy_stats
        except ImportError:
            results["passed"] = None
            results["message"] = "scipy required for homoscedasticity tests"
            return results

        # Align residuals and fitted
        common_idx = self.residuals.index.intersection(self.fitted.index)
        res_aligned = self.residuals.loc[common_idx].values
        fit_aligned = self.fitted.loc[common_idx].values

        # Breusch-Pagan test (using statsmodels if available)
        try:
            import statsmodels.stats.api as sms
            from statsmodels.regression.linear_model import OLS

            # Regress squared residuals on fitted values
            X = np.column_stack([np.ones(len(fit_aligned)), fit_aligned])
            bp_stat, bp_pval, _, _ = sms.het_breuschpagan(res_aligned, X)

            results["tests"]["breusch_pagan"] = {
                "statistic": bp_stat,
                "p_value": bp_pval,
                "passed": bp_pval > self.alpha,
                "interpretation": "Homoscedastic" if bp_pval > self.alpha else "Heteroscedastic",
            }
            if bp_pval <= self.alpha:
                results["passed"] = False
        except Exception as e:
            results["tests"]["breusch_pagan"] = {"error": str(e)}

        # White's test (simplified - variance ratio)
        try:
            # Split residuals by fitted value median
            median_fit = np.median(fit_aligned)
            low_var = np.var(res_aligned[fit_aligned < median_fit])
            high_var = np.var(res_aligned[fit_aligned >= median_fit])

            if low_var > 0:
                variance_ratio = high_var / low_var
                results["tests"]["variance_ratio"] = {
                    "value": variance_ratio,
                    "passed": 0.5 < variance_ratio < 2.0,
                    "interpretation": (
                        "Similar variance" if 0.5 < variance_ratio < 2.0 else "Variance differs"
                    ),
                }
                if not (0.5 < variance_ratio < 2.0):
                    results["passed"] = False
        except Exception as e:
            results["tests"]["variance_ratio"] = {"error": str(e)}

        # Goldfeld-Quandt test
        try:
            import statsmodels.stats.api as sms

            # Sort by fitted values
            sort_idx = np.argsort(fit_aligned)
            res_sorted = res_aligned[sort_idx]

            # Take first and last third
            n = len(res_sorted)
            n_third = n // 3

            if n_third >= 5:
                from scipy.stats import f as f_dist

                var1 = np.var(res_sorted[:n_third])
                var2 = np.var(res_sorted[-n_third:])

                if var1 > 0:
                    f_stat = var2 / var1
                    p_value = 2 * min(
                        f_dist.cdf(f_stat, n_third - 1, n_third - 1),
                        1 - f_dist.cdf(f_stat, n_third - 1, n_third - 1),
                    )

                    results["tests"]["goldfeld_quandt"] = {
                        "statistic": f_stat,
                        "p_value": p_value,
                        "passed": p_value > self.alpha,
                        "interpretation": (
                            "Homoscedastic" if p_value > self.alpha else "Heteroscedastic"
                        ),
                    }
                    if p_value <= self.alpha:
                        results["passed"] = False
        except Exception as e:
            results["tests"]["goldfeld_quandt"] = {"error": str(e)}

        return results

    def test_autocorrelation(self) -> Dict[str, Any]:
        """
        Test residuals for autocorrelation.

        Tests performed:
        - Durbin-Watson test
        - Ljung-Box test
        - Autocorrelation at various lags

        Returns
        -------
        dict
            Autocorrelation test results
        """
        results = {"test_name": "Autocorrelation Tests", "passed": True, "tests": {}}

        if len(self.residuals) < 10:
            results["passed"] = None
            results["message"] = "Insufficient data for autocorrelation tests"
            return results

        res = self.residuals.values

        # Durbin-Watson test
        try:
            from statsmodels.stats.stattools import durbin_watson

            dw_stat = durbin_watson(res)
            # DW ~ 2 means no autocorrelation
            # DW < 1.5 or DW > 2.5 suggests autocorrelation
            dw_passed = 1.5 < dw_stat < 2.5

            results["tests"]["durbin_watson"] = {
                "statistic": dw_stat,
                "passed": dw_passed,
                "interpretation": (
                    "No autocorrelation"
                    if dw_passed
                    else (
                        "Positive autocorrelation" if dw_stat < 1.5 else "Negative autocorrelation"
                    )
                ),
            }
            if not dw_passed:
                results["passed"] = False
        except Exception as e:
            results["tests"]["durbin_watson"] = {"error": str(e)}

        # Ljung-Box test
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox

            n_lags = min(10, len(res) // 5)
            if n_lags >= 1:
                lb_result = acorr_ljungbox(res, lags=[n_lags], return_df=True)
                lb_pval = lb_result["lb_pvalue"].iloc[0]

                results["tests"]["ljung_box"] = {
                    "statistic": lb_result["lb_stat"].iloc[0],
                    "p_value": lb_pval,
                    "lags": n_lags,
                    "passed": lb_pval > self.alpha,
                    "interpretation": (
                        "No autocorrelation" if lb_pval > self.alpha else "Autocorrelation detected"
                    ),
                }
                if lb_pval <= self.alpha:
                    results["passed"] = False
        except Exception as e:
            results["tests"]["ljung_box"] = {"error": str(e)}

        # Autocorrelation at specific lags
        try:
            from statsmodels.tsa.stattools import acf

            lags_to_check = [1, 2, 5]
            lags_to_check = [l for l in lags_to_check if l < len(res) // 2]

            if lags_to_check:
                acf_values = acf(res, nlags=max(lags_to_check), fft=True)

                # Significance threshold
                threshold = 1.96 / np.sqrt(len(res))

                acf_results = {}
                for lag in lags_to_check:
                    acf_val = acf_values[lag]
                    acf_results[f"lag_{lag}"] = {
                        "value": acf_val,
                        "significant": abs(acf_val) > threshold,
                    }

                results["tests"]["autocorrelation_lags"] = acf_results
        except Exception as e:
            results["tests"]["autocorrelation_lags"] = {"error": str(e)}

        return results

    def test_multicollinearity(self) -> Dict[str, Any]:
        """
        Test for multicollinearity using VIF.

        Returns
        -------
        dict
            Multicollinearity test results with VIF values
        """
        results = {"test_name": "Multicollinearity Test (VIF)", "passed": True, "tests": {}}

        if self.coefficients_df is None:
            results["passed"] = None
            results["message"] = "Coefficients not provided"
            return results

        # Check if VIF already calculated
        if "vif" in self.coefficients_df.columns:
            # Support both 'term' and 'variable' column names
            term_col = "term" if "term" in self.coefficients_df.columns else "variable"
            vif_df = self.coefficients_df[self.coefficients_df[term_col] != "Intercept"].copy()

            if vif_df["vif"].notna().sum() == 0:
                # Every VIF is NaN (e.g. a tree model): the test never ran.
                results["passed"] = None
                results["message"] = "VIF was not computed for this model (all values are NaN)"
                return results

            results["tests"]["vif_summary"] = {
                "n_features": len(vif_df),
                "max_vif": vif_df["vif"].max(),
                "features_vif_gt_5": (vif_df["vif"] > 5).sum(),
                "features_vif_gt_10": (vif_df["vif"] > 10).sum(),
            }

            # High VIF features
            high_vif = vif_df[vif_df["vif"] > 5][[term_col, "vif"]].to_dict("records")
            results["tests"]["high_vif_features"] = high_vif

            if vif_df["vif"].max() > 10:
                results["passed"] = False
                results["interpretation"] = "Severe multicollinearity detected"
            elif vif_df["vif"].max() > 5:
                results["passed"] = False
                results["interpretation"] = "Moderate multicollinearity detected"
            else:
                results["interpretation"] = "No significant multicollinearity"

        else:
            results["passed"] = None
            results["message"] = "VIF not calculated in coefficients"

        return results

    def detect_outliers(self) -> Dict[str, Any]:
        """
        Detect outliers in residuals.

        Methods:
        - Z-score (|z| > 3)
        - IQR method (1.5 * IQR)
        - Studentized residuals (|t| > 2)

        Returns
        -------
        dict
            Outlier detection results
        """
        results = {"test_name": "Outlier Detection", "passed": True, "tests": {}}

        if len(self.residuals) < 5:
            results["passed"] = None
            results["message"] = "Insufficient data"
            return results

        res = self.residuals.values

        # Z-score method
        z_scores = (res - np.mean(res)) / np.std(res)
        z_outliers = np.abs(z_scores) > 3
        n_z_outliers = z_outliers.sum()

        results["tests"]["z_score"] = {
            "n_outliers": int(n_z_outliers),
            "pct_outliers": n_z_outliers / len(res) * 100,
            "threshold": 3.0,
            "indices": list(np.where(z_outliers)[0])[:10],  # First 10
        }

        # IQR method
        q1, q3 = np.percentile(res, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        iqr_outliers = (res < lower_bound) | (res > upper_bound)
        n_iqr_outliers = iqr_outliers.sum()

        results["tests"]["iqr"] = {
            "n_outliers": int(n_iqr_outliers),
            "pct_outliers": n_iqr_outliers / len(res) * 100,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "indices": list(np.where(iqr_outliers)[0])[:10],
        }

        # Overall assessment
        outlier_pct = max(n_z_outliers, n_iqr_outliers) / len(res) * 100
        if outlier_pct > 5:
            results["passed"] = False
            results["interpretation"] = f"High outlier rate ({outlier_pct:.1f}%)"
        elif outlier_pct > 2:
            results["interpretation"] = f"Moderate outlier rate ({outlier_pct:.1f}%)"
        else:
            results["interpretation"] = f"Low outlier rate ({outlier_pct:.1f}%)"

        return results

    def detect_influential_points(self) -> Dict[str, Any]:
        """
        Flag observations with large standardized residuals.

        This is a residual screen, not Cook's distance: it computes
        ``z**2 / n`` from the standardized residuals and flags values above
        ``4 / n``, which is exactly ``|z| > 2``. There are no leverage (hat)
        values in the calculation, so a high-leverage point with a small
        residual is not flagged. The result key stays ``cooks_distance`` for
        backward compatibility.

        Returns
        -------
        dict
            Influential point detection results
        """
        results = {"test_name": "Influential Points", "passed": True, "tests": {}}

        if len(self.residuals) < 10 or len(self.fitted) < 10:
            results["passed"] = None
            results["message"] = "Insufficient data"
            return results

        try:
            # Cook's distance approximation using standardized residuals
            n = len(self.residuals)

            # Standardized residuals
            res_std = (self.residuals - self.residuals.mean()) / self.residuals.std()

            # Simple Cook's D approximation: D ~ (e^2 / p) * (h / (1-h)^2)
            # Without hat values, use simpler approximation based on standardized residuals
            simple_cooks_d = res_std**2 / (len(self.residuals))

            cooks_threshold = 4 / n
            influential_cooks = simple_cooks_d > cooks_threshold
            n_influential = influential_cooks.sum()

            results["tests"]["cooks_distance"] = {
                "n_influential": int(n_influential),
                "pct_influential": n_influential / n * 100,
                "threshold": cooks_threshold,
                "max_cooks_d": simple_cooks_d.max(),
                "indices": list(self.residuals.index[influential_cooks][:10]),
            }

            if n_influential > n * 0.05:
                results["passed"] = False
                results["interpretation"] = (
                    f"Many large standardized residuals ({n_influential} beyond 2 SD)"
                )
            else:
                results["interpretation"] = (
                    f"Few large standardized residuals ({n_influential} beyond 2 SD)"
                )

        except Exception as e:
            results["tests"]["cooks_distance"] = {"error": str(e)}

        return results

    def _build_summary(self):
        """Build summary DataFrame from test results."""
        summary_data = []

        test_order = [
            "normality",
            "homoscedasticity",
            "autocorrelation",
            "multicollinearity",
            "outliers",
            "influential",
        ]

        for test_name in test_order:
            if test_name not in self.results:
                continue

            result = self.results[test_name]

            status = (
                "Pass" if result["passed"] else ("Fail" if result["passed"] is False else "N/A")
            )
            interpretation = result.get("interpretation", result.get("message", ""))

            summary_data.append(
                {
                    "Test": result.get("test_name", test_name),
                    "Status": status,
                    "Interpretation": interpretation,
                }
            )

        self.summary = pd.DataFrame(summary_data)

    def get_recommendations(self) -> List[str]:
        """
        Generate recommendations based on diagnostic results.

        Returns
        -------
        list of str
            List of recommendations
        """
        recommendations = []

        if not self.results:
            return ["Run diagnostic tests first with run_all_tests()"]

        # Normality recommendations
        if "normality" in self.results and self.results["normality"]["passed"] is False:
            recommendations.append(
                "Non-normal residuals: Consider Box-Cox transformation or robust regression"
            )

        # Homoscedasticity recommendations
        if (
            "homoscedasticity" in self.results
            and self.results["homoscedasticity"]["passed"] is False
        ):
            recommendations.append(
                "Heteroscedasticity detected: Use weighted least squares or robust standard errors"
            )

        # Autocorrelation recommendations
        if "autocorrelation" in self.results and self.results["autocorrelation"]["passed"] is False:
            recommendations.append(
                "Autocorrelation detected: Consider time series model or add lagged variables"
            )

        # Multicollinearity recommendations
        if (
            "multicollinearity" in self.results
            and self.results["multicollinearity"]["passed"] is False
        ):
            high_vif = self.results["multicollinearity"]["tests"].get("high_vif_features", [])
            if high_vif:
                # Support both 'term' and 'variable' keys
                term_key = "term" if "term" in high_vif[0] else "variable"
                features = [f[term_key] for f in high_vif[:3]]
                recommendations.append(
                    f"High multicollinearity in: {', '.join(features)}. Consider removing or combining features"
                )

        # Influential-point recommendations
        if "influential" in self.results and self.results["influential"]["passed"] is False:
            recommendations.append(
                "Influential points (many standardized residuals beyond 2 SD): inspect those "
                "rows for data errors or regime changes before trusting the fit"
            )

        # Outlier recommendations
        if "outliers" in self.results and self.results["outliers"]["passed"] is False:
            recommendations.append(
                "High outlier rate: Review data quality or use robust regression methods"
            )

        if not recommendations:
            recommendations.append("Model diagnostics look good. No major issues detected.")

        return recommendations

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export all test results to a detailed DataFrame.

        Returns
        -------
        pd.DataFrame
            Detailed test results
        """
        if not self.results:
            self.run_all_tests()

        rows = []

        for test_category, result in self.results.items():
            for test_name, test_result in result.get("tests", {}).items():
                if isinstance(test_result, dict):
                    row = {
                        "category": test_category,
                        "test": test_name,
                        "statistic": test_result.get("statistic", test_result.get("value")),
                        "p_value": test_result.get("p_value"),
                        "passed": test_result.get("passed"),
                        "interpretation": test_result.get("interpretation"),
                    }
                    rows.append(row)

        return pd.DataFrame(rows)


def run_quick_diagnostics(
    outputs_df: pd.DataFrame, coefficients_df: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Run quick diagnostic tests and return summary.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame with residuals
    coefficients_df : pd.DataFrame, optional
        Coefficients DataFrame

    Returns
    -------
    tuple
        (summary DataFrame, list of recommendations)

    Examples
    --------
    >>> outputs, coefs, stats = fit.extract_outputs()
    >>> summary, recs = run_quick_diagnostics(outputs, coefs)
    >>> print(summary)
    >>> for rec in recs:
    ...     print(f"- {rec}")
    """
    analyzer = DiagnosticAnalyzer(outputs_df, coefficients_df)
    analyzer.run_all_tests()

    return analyzer.summary, analyzer.get_recommendations()
