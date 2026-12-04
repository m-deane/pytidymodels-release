"""
PyMC engine for Hierarchical Bayesian Linear Regression.

Implements partial pooling for grouped/panel data where each group gets
its own parameters drawn from common hyperprior distributions.
"""

from typing import Dict, Any, Literal, Tuple, Optional, List
import pandas as pd
import numpy as np
import warnings

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_bayes.priors import parse_prior, get_default_priors
from py_bayes.utils import (
    validate_n_samples,
    compute_ic_stats,
    stats_dict_to_long,
    posterior_sample_indices,
)


@register_engine("linear_reg", "pymc_hierarchical")
class PymcHierarchicalEngine(Engine):
    """
    PyMC engine for Hierarchical Bayesian linear regression.

    Implements partial pooling where each group has its own parameters
    drawn from common hyperprior distributions. This approach:
    - Shares information across groups (shrinks toward global mean)
    - Adapts to group-specific patterns
    - Handles imbalanced group sizes gracefully

    Supports:
    - Group-varying intercepts
    - Group-varying slopes (for specified predictors)
    - Hyperpriors on global mean and variance
    - MCMC sampling with comprehensive diagnostics

    Args in spec.args:
        group_col: Column name for grouping variable (REQUIRED)
        group_varying_intercept: Whether to use group-varying intercepts (default: True)
        group_varying_slopes: List of predictor names for group-varying slopes (default: [])
        prior_group_intercept_mean: Prior for global intercept mean (default: "normal(0, 2.5)")
        prior_group_intercept_sd: Prior for intercept SD across groups (default: "half_cauchy(2.5)")
        prior_group_slope_mean: Prior for global slope mean (default: "normal(0, 2.5)")
        prior_group_slope_sd: Prior for slope SD across groups (default: "half_cauchy(2.5)")
        prior_fixed_coefs: Prior for non-varying coefficients (default: "normal(0, 2.5)")
        prior_sigma: Prior for error SD (default: "half_cauchy(2.5)")
        draws: Number of MCMC draws (default: 2000)
        tune: Number of tuning steps (default: 1000)
        chains: Number of MCMC chains (default: 4)
        target_accept: Target acceptance probability (default: 0.95)
        random_seed: Random seed for reproducibility (default: None)
        progressbar: Show MCMC progress bar (default: True)

    Examples:
        >>> # Group-varying intercepts only
        >>> spec = linear_reg().set_engine(
        ...     "pymc_hierarchical",
        ...     group_varying_intercept=True,
        ...     prior_group_intercept_sd="half_cauchy(5)"
        ... )
        >>> fit = spec.fit_global(data, "y ~ x1 + x2", group_col="store_id")

        >>> # Group-varying intercepts AND slopes for x1
        >>> spec = linear_reg().set_engine(
        ...     "pymc_hierarchical",
        ...     group_varying_intercept=True,
        ...     group_varying_slopes=["x1"],
        ...     prior_group_slope_sd="half_cauchy(3)"
        ... )
        >>> fit = spec.fit_global(data, "y ~ x1 + x2", group_col="region")
    """

    param_map = {
        "penalty": None,  # Not applicable for Bayesian
        "mixture": None,  # Not applicable for Bayesian
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit hierarchical Bayesian linear regression via PyMC.

        IMPORTANT: This engine requires original_training_data to access the
        group column, which is NOT included in the molded predictors.

        The workflow's fit_global() method ensures the group column is passed
        as part of original_training_data.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors (NO group column)
            original_training_data: Original training DataFrame (REQUIRED, contains group column)

        Returns:
            Dict containing:
                - model: PyMC model object
                - posterior_samples: Posterior samples (arviz.InferenceData)
                - summary: Posterior summary statistics
                - diagnostics: Convergence diagnostics
                - group_mapping: Dict mapping group names to integer indices
                - group_col: Name of the group column
                - y_train: Training outcomes
                - fitted: Posterior mean predictions
                - residuals: Training residuals
                - X_train: Training predictors
                - feature_names: Predictor column names
                - group_varying_intercept: Boolean flag
                - group_varying_slopes: List of varying slope names
        """
        try:
            import pymc as pm
            import arviz as az
        except ImportError:
            raise ImportError(
                "PyMC and ArviZ are required for Bayesian models. "
                "Install with: pip install pymc>=5.10.0 arviz>=0.16.0"
            )

        # Validate group_col is provided
        group_col = spec.args.get("group_col")
        if group_col is None:
            raise ValueError(
                "Hierarchical models require 'group_col' argument. "
                "Use: spec.set_engine('pymc_hierarchical', group_col='column_name')"
            )

        # Validate original_training_data is provided
        if original_training_data is None:
            raise ValueError(
                "Hierarchical models require original_training_data to access group column. "
                "This should be passed automatically by workflow.fit_global()."
            )

        # Validate group column exists
        if group_col not in original_training_data.columns:
            raise ValueError(f"Group column '{group_col}' not found in original_training_data")

        # Extract data
        X = molded.predictors
        y = molded.outcomes

        # Flatten y if it's a DataFrame with single column
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Remove Intercept column if present (PyMC will handle it separately)
        feature_names = list(X.columns)
        if "Intercept" in feature_names:
            X = X.drop(columns=["Intercept"])
            feature_names = [f for f in feature_names if f != "Intercept"]

        # Convert to numpy arrays
        X_array = X.values
        y_array = y.values if isinstance(y, pd.Series) else y

        # Extract group indices
        # IMPORTANT: The group column should be in original_training_data, NOT in molded predictors
        groups = original_training_data[group_col].values
        unique_groups = sorted(set(groups))
        group_to_idx = {g: i for i, g in enumerate(unique_groups)}
        group_idx = np.array([group_to_idx[g] for g in groups])
        n_groups = len(unique_groups)

        # Parse configuration
        group_varying_intercept = spec.args.get("group_varying_intercept", True)
        group_varying_slopes = spec.args.get("group_varying_slopes", [])

        # Validate group_varying_slopes
        if not isinstance(group_varying_slopes, list):
            raise ValueError(
                f"group_varying_slopes must be a list, got {type(group_varying_slopes)}"
            )

        # Check that varying slope names are in feature_names
        for slope_name in group_varying_slopes:
            if slope_name not in feature_names:
                raise ValueError(
                    f"group_varying_slopes contains '{slope_name}' which is not in predictors. "
                    f"Available: {feature_names}"
                )

        # Parse prior specifications
        priors = self._parse_priors(spec.args, feature_names, group_varying_slopes)

        # Build PyMC hierarchical model
        with pm.Model() as model:
            # ================
            # HYPERPRIORS
            # ================

            # Intercept hyperpriors (if varying)
            if group_varying_intercept:
                mu_alpha = self._create_prior("mu_alpha", priors["group_intercept_mean"])
                sigma_alpha = self._create_prior("sigma_alpha", priors["group_intercept_sd"])

                # Group-varying intercepts
                alpha = pm.Normal("alpha", mu=mu_alpha, sigma=sigma_alpha, shape=n_groups)
            else:
                # Fixed intercept
                alpha = self._create_prior("alpha", priors["fixed_intercept"])

            # Slope hyperpriors (if varying)
            beta_varying = {}
            beta_fixed = []

            for i, col in enumerate(feature_names):
                if col in group_varying_slopes:
                    # Group-varying slope
                    mu_beta_col = self._create_prior(
                        f"mu_beta_{col}", priors["group_slope_mean"][col]
                    )
                    sigma_beta_col = self._create_prior(
                        f"sigma_beta_{col}", priors["group_slope_sd"][col]
                    )
                    beta_col = pm.Normal(
                        f"beta_{col}", mu=mu_beta_col, sigma=sigma_beta_col, shape=n_groups
                    )
                    beta_varying[col] = (beta_col, i)
                else:
                    # Fixed slope
                    beta_col = self._create_prior(f"beta_{col}", priors["fixed_coefs"][col])
                    beta_fixed.append((beta_col, i))

            # Prior for error standard deviation
            sigma = self._create_prior("sigma", priors["sigma"])

            # ================
            # LIKELIHOOD
            # ================

            # Compute linear predictor
            if group_varying_intercept:
                mu = alpha[group_idx]
            else:
                mu = alpha

            # Add varying slopes
            for col, (beta_col, idx) in beta_varying.items():
                mu += beta_col[group_idx] * X_array[:, idx]

            # Add fixed slopes
            for beta_col, idx in beta_fixed:
                mu += beta_col * X_array[:, idx]

            # Likelihood
            y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_array)

            # Sample posterior
            draws = spec.args.get("draws", 2000)
            tune = spec.args.get("tune", 1000)
            chains = spec.args.get("chains", 4)
            target_accept = spec.args.get("target_accept", 0.95)
            random_seed = spec.args.get("random_seed", None)
            progressbar = spec.args.get("progressbar", True)

            trace = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                random_seed=random_seed,
                progressbar=progressbar,
                return_inferencedata=True,
                idata_kwargs={"log_likelihood": True},
            )

        # Compute fitted values (posterior mean)
        posterior_mean = trace.posterior.mean(dim=["chain", "draw"])

        # Intercept
        if group_varying_intercept:
            alpha_mean = posterior_mean["alpha"].values  # Shape: (n_groups,)
            fitted = alpha_mean[group_idx]
        else:
            alpha_mean = float(posterior_mean["alpha"].values)
            fitted = np.full(len(y_array), alpha_mean)

        # Slopes (varying)
        for col, (_, idx) in beta_varying.items():
            beta_mean = posterior_mean[f"beta_{col}"].values  # Shape: (n_groups,)
            fitted += beta_mean[group_idx] * X_array[:, idx]

        # Slopes (fixed)
        for beta_col, idx in beta_fixed:
            beta_mean = float(posterior_mean[f"beta_{feature_names[idx]}"].values)
            fitted += beta_mean * X_array[:, idx]

        residuals = y_array - fitted

        # Store results
        fit_data = {
            "model": model,
            "posterior_samples": trace,
            "summary": az.summary(trace),
            "diagnostics": {
                "rhat": az.rhat(trace),
                "ess_bulk": az.ess(trace, method="bulk"),
                "ess_tail": az.ess(trace, method="tail"),
                "divergences": (
                    int(trace.sample_stats.diverging.sum().item())
                    if hasattr(trace, "sample_stats")
                    else 0
                ),
            },
            "group_mapping": group_to_idx,
            "unique_groups": unique_groups,
            "group_col": group_col,
            "y_train": y_array,
            "fitted": fitted,
            "residuals": residuals,
            "X_train": X_array,
            "feature_names": feature_names,
            "group_varying_intercept": group_varying_intercept,
            "group_varying_slopes": group_varying_slopes,
            "original_training_data": original_training_data,
            "n_obs": len(y_array),
            "n_features": X_array.shape[1],
            "n_groups": n_groups,
            "n_updates": 0,
        }

        return fit_data

    def update(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        previous_fit_data: Dict[str, Any],
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Sequentially update a fitted hierarchical model with a new batch of
        data.

        Moment-matches the previous posterior into new priors, then samples
        on ONLY the new batch:
        - Non-varying (fixed) parameters and `sigma`: moment-matched exactly
          like py_bayes.engines.pymc_linear_reg's update() (Normal for
          real-valued params, Gamma for sigma).
        - Group-varying parameters (alpha if group_varying_intercept, and
          each group_varying_slopes column): each PREVIOUSLY SEEN group's own
          per-group posterior (mean/std) becomes that group's new prior
          directly (informative, group-specific) -- while the shared
          HYPERPRIOR (mu_alpha/sigma_alpha, or mu_beta_X/sigma_beta_X) is
          ALSO moment-matched and used as the prior for any BRAND-NEW group
          appearing in this batch that was never seen before. This mirrors
          how a hierarchical model treats an unseen group at fit time --
          drawing from the population-level distribution -- rather than
          silently reusing the whole group vector's shape/order, which would
          break the moment new groups are added at all.

        Args:
            spec: ModelSpec (same spec used for the original fit)
            molded: MoldedData for the new batch (predictors/outcomes only --
                the group column itself is NOT in molded, same contract as
                fit())
            previous_fit_data: The prior fit's fit_data dict
            original_training_data: The new batch's ORIGINAL (unpreprocessed)
                data -- REQUIRED, must contain the group column (same
                contract as fit()/fit_global())

        Returns:
            Dict with the same shape as fit()'s return value. y_train/
            X_train/fitted/residuals/n_obs/n_groups describe the FULL
            history (previous batches + this one, plus any brand-new
            groups), even though the MCMC likelihood only processes the new
            batch.
        """
        try:
            import pymc as pm
            import arviz as az
        except ImportError:
            raise ImportError(
                "PyMC and ArviZ are required for Bayesian models. "
                "Install with: pip install pymc>=5.10.0 arviz>=0.16.0"
            )

        group_col = previous_fit_data["group_col"]
        if original_training_data is None:
            raise ValueError(
                "Hierarchical models require original_training_data to access the group "
                "column for update(), same as fit()/fit_global()."
            )
        if group_col not in original_training_data.columns:
            raise ValueError(f"Group column '{group_col}' not found in original_training_data")

        X = molded.predictors
        y = molded.outcomes
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        feature_names = previous_fit_data["feature_names"]
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])
        X = X[feature_names]
        X_array = X.values
        y_array = y.values if isinstance(y, pd.Series) else y

        group_varying_intercept = previous_fit_data["group_varying_intercept"]
        group_varying_slopes = previous_fit_data["group_varying_slopes"]
        old_group_mapping = previous_fit_data["group_mapping"]
        old_unique_groups = list(previous_fit_data["unique_groups"])

        # Extend the group mapping: previously seen groups KEEP their index
        # (their per-group posterior stays valid); brand-new groups get
        # appended new indices (sorted for determinism).
        new_groups_raw = original_training_data[group_col].values
        brand_new_groups = sorted({g for g in new_groups_raw if g not in old_group_mapping})
        group_mapping = dict(old_group_mapping)
        unique_groups = list(old_unique_groups)
        for g in brand_new_groups:
            group_mapping[g] = len(unique_groups)
            unique_groups.append(g)
        n_groups = len(unique_groups)
        n_new_groups = len(brand_new_groups)

        group_idx = np.array([group_mapping[g] for g in new_groups_raw])

        prev_trace = previous_fit_data["posterior_samples"]
        post_mean = prev_trace.posterior.mean(dim=["chain", "draw"])
        post_std = prev_trace.posterior.std(dim=["chain", "draw"])

        # An update model has no hyperprior variables of its own (group effects
        # are moment-matched directly), so a previous update()'s fit_data keeps
        # the hyper means/sds it used in "hyper_carry". Look a hyper value up in
        # the posterior first (original fit) and fall back to the carried value
        # (chained update) so update() can be applied repeatedly.
        carried_hyper = dict(previous_fit_data.get("hyper_carry", {}))

        def _hyper_value(name):
            if name in post_mean:
                value = float(post_mean[name].values)
            elif name in carried_hyper:
                value = float(carried_hyper[name])
            else:
                raise KeyError(
                    f"hyperprior '{name}' is in neither the previous posterior nor the "
                    "carried hyper values; cannot extend the group vector"
                )
            carried_hyper[name] = value
            return value

        def _extend_group_vector(param_name, hyper_mean_name, hyper_sd_name):
            """(mu, sigma) arrays of length n_groups for a group-varying
            parameter: previously-seen groups get their OWN moment-matched
            posterior; brand-new groups get the moment-matched HYPERPRIOR
            (population mean, between-group sd) as their prior."""
            old_vals_mean = post_mean[param_name].values
            old_vals_std = np.clip(post_std[param_name].values, 1e-6, None)
            hyper_mean = _hyper_value(hyper_mean_name)
            # Between-group spread (sigma_X's OWN posterior mean) is the right
            # prior uncertainty for an unseen group -- not sigma_X's posterior
            # STD (how precisely we know the spread), which would be far too
            # narrow.
            between_group_sd = max(_hyper_value(hyper_sd_name), 1e-6)

            mu_arr = np.concatenate([old_vals_mean, np.full(n_new_groups, hyper_mean)])
            sigma_arr = np.concatenate([old_vals_std, np.full(n_new_groups, between_group_sd)])
            return mu_arr, sigma_arr

        with pm.Model() as model:
            if group_varying_intercept:
                mu_arr, sigma_arr = _extend_group_vector("alpha", "mu_alpha", "sigma_alpha")
                alpha = pm.Normal("alpha", mu=mu_arr, sigma=sigma_arr, shape=n_groups)
            else:
                alpha = pm.Normal(
                    "alpha",
                    mu=float(post_mean["alpha"].values),
                    sigma=max(float(post_std["alpha"].values), 1e-6),
                )

            beta_varying = {}
            beta_fixed = []
            for i, col in enumerate(feature_names):
                if col in group_varying_slopes:
                    mu_arr, sigma_arr = _extend_group_vector(
                        f"beta_{col}", f"mu_beta_{col}", f"sigma_beta_{col}"
                    )
                    beta_col = pm.Normal(f"beta_{col}", mu=mu_arr, sigma=sigma_arr, shape=n_groups)
                    beta_varying[col] = (beta_col, i)
                else:
                    beta_col = pm.Normal(
                        f"beta_{col}",
                        mu=float(post_mean[f"beta_{col}"].values),
                        sigma=max(float(post_std[f"beta_{col}"].values), 1e-6),
                    )
                    beta_fixed.append((beta_col, i))

            sigma_mean_prev = float(post_mean["sigma"].values)
            sigma_var_prev = max(float(post_std["sigma"].values) ** 2, 1e-8)
            gamma_alpha = sigma_mean_prev**2 / sigma_var_prev
            gamma_beta = sigma_mean_prev / sigma_var_prev
            sigma = pm.Gamma("sigma", alpha=gamma_alpha, beta=gamma_beta)

            if group_varying_intercept:
                mu = alpha[group_idx]
            else:
                mu = alpha
            for col, (beta_col, idx) in beta_varying.items():
                mu = mu + beta_col[group_idx] * X_array[:, idx]
            for beta_col, idx in beta_fixed:
                mu = mu + beta_col * X_array[:, idx]

            y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_array)

            draws = spec.args.get("draws", 2000)
            tune = spec.args.get("tune", 1000)
            chains = spec.args.get("chains", 4)
            target_accept = spec.args.get("target_accept", 0.95)
            random_seed = spec.args.get("random_seed", None)
            progressbar = spec.args.get("progressbar", True)

            trace = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                random_seed=random_seed,
                progressbar=progressbar,
                return_inferencedata=True,
                idata_kwargs={"log_likelihood": True},
            )

        posterior_mean_new = trace.posterior.mean(dim=["chain", "draw"])
        if group_varying_intercept:
            alpha_mean = posterior_mean_new["alpha"].values
            fitted = alpha_mean[group_idx]
        else:
            alpha_mean = float(posterior_mean_new["alpha"].values)
            fitted = np.full(len(y_array), alpha_mean)

        for col, (_, idx) in beta_varying.items():
            beta_mean = posterior_mean_new[f"beta_{col}"].values
            fitted = fitted + beta_mean[group_idx] * X_array[:, idx]
        for beta_col, idx in beta_fixed:
            beta_mean = float(posterior_mean_new[f"beta_{feature_names[idx]}"].values)
            fitted = fitted + beta_mean * X_array[:, idx]

        residuals = y_array - fitted

        # Cumulative history for reporting: recompute old rows' group indices
        # (previously seen groups keep the same index, so this is valid) and
        # combine with the new batch, using the LATEST posterior mean for
        # every row -- mirrors pymc_linear_reg's update().
        prev_X = previous_fit_data.get("X_train")
        prev_y = previous_fit_data.get("y_train")
        prev_original_data = previous_fit_data.get("original_training_data")
        if prev_X is not None and prev_y is not None and prev_original_data is not None:
            old_group_idx = np.array(
                [group_mapping[g] for g in prev_original_data[group_col].values]
            )
            X_train_full = np.vstack([prev_X, X_array])
            y_train_full = np.concatenate([prev_y, y_array])
            group_idx_full = np.concatenate([old_group_idx, group_idx])

            if group_varying_intercept:
                fitted_full = alpha_mean[group_idx_full]
            else:
                fitted_full = np.full(len(y_train_full), alpha_mean)
            for col, (_, idx) in beta_varying.items():
                beta_mean = posterior_mean_new[f"beta_{col}"].values
                fitted_full = fitted_full + beta_mean[group_idx_full] * X_train_full[:, idx]
            for beta_col, idx in beta_fixed:
                beta_mean = float(posterior_mean_new[f"beta_{feature_names[idx]}"].values)
                fitted_full = fitted_full + beta_mean * X_train_full[:, idx]
            residuals_full = y_train_full - fitted_full
        else:
            X_train_full, y_train_full = X_array, y_array
            fitted_full, residuals_full = fitted, residuals

        # original_training_data for the combined history: concatenate the
        # previous batch's raw rows with this batch's, so a FUTURE update()
        # can recover old group indices the same way.
        combined_original_data = (
            pd.concat([prev_original_data, original_training_data], ignore_index=True)
            if prev_original_data is not None
            else original_training_data
        )

        return {
            "model": model,
            "posterior_samples": trace,
            "summary": az.summary(trace),
            "diagnostics": {
                "rhat": az.rhat(trace),
                "ess_bulk": az.ess(trace, method="bulk"),
                "ess_tail": az.ess(trace, method="tail"),
                "divergences": (
                    int(trace.sample_stats.diverging.sum().item())
                    if hasattr(trace, "sample_stats")
                    else 0
                ),
            },
            "group_mapping": group_mapping,
            "unique_groups": unique_groups,
            "group_col": group_col,
            "y_train": y_train_full,
            "fitted": fitted_full,
            "residuals": residuals_full,
            "X_train": X_train_full,
            "feature_names": feature_names,
            "group_varying_intercept": group_varying_intercept,
            "group_varying_slopes": group_varying_slopes,
            "original_training_data": combined_original_data,
            "n_obs": len(y_train_full),
            "n_obs_this_update": len(y_array),
            "n_features": X_array.shape[1],
            "n_groups": n_groups,
            "n_new_groups_this_update": n_new_groups,
            "n_updates": previous_fit_data.get("n_updates", 0) + 1,
            "hyper_carry": carried_hyper,
        }

    def _parse_priors(
        self, args: Dict[str, Any], feature_names: List[str], group_varying_slopes: List[str]
    ) -> Dict[str, Any]:
        """Parse prior specifications from model args."""
        defaults = get_default_priors()

        # Hyperpriors for group-varying intercept
        prior_group_intercept_mean_str = args.get("prior_group_intercept_mean", "normal(0, 2.5)")
        prior_group_intercept_sd_str = args.get("prior_group_intercept_sd", "half_cauchy(2.5)")

        # Hyperpriors for group-varying slopes
        prior_group_slope_mean_str = args.get("prior_group_slope_mean", "normal(0, 2.5)")
        prior_group_slope_sd_str = args.get("prior_group_slope_sd", "half_cauchy(2.5)")

        # Prior for fixed coefficients
        prior_fixed_coefs_str = args.get("prior_fixed_coefs", defaults["prior_coefs"])

        # Prior for fixed intercept (if not varying)
        prior_fixed_intercept_str = args.get("prior_intercept", defaults["prior_intercept"])

        # Prior for sigma
        prior_sigma_str = args.get("prior_sigma", defaults["prior_sigma"])

        # Parse priors
        result = {
            "group_intercept_mean": parse_prior(prior_group_intercept_mean_str),
            "group_intercept_sd": parse_prior(prior_group_intercept_sd_str),
            "group_slope_mean": {},
            "group_slope_sd": {},
            "fixed_coefs": {},
            "fixed_intercept": parse_prior(prior_fixed_intercept_str),
            "sigma": parse_prior(prior_sigma_str),
        }

        # Parse priors for each feature
        for feature in feature_names:
            if feature in group_varying_slopes:
                # Group-varying slope
                result["group_slope_mean"][feature] = parse_prior(prior_group_slope_mean_str)
                result["group_slope_sd"][feature] = parse_prior(prior_group_slope_sd_str)
            else:
                # Fixed slope
                result["fixed_coefs"][feature] = parse_prior(prior_fixed_coefs_str)

        return result

    def _create_prior(self, name: str, prior_spec: Dict[str, Any], shape: Optional[int] = None):
        """Create PyMC prior distribution from parsed specification."""
        import pymc as pm

        dist_name = prior_spec["dist"]

        if dist_name == "normal":
            return pm.Normal(name, mu=prior_spec["mu"], sigma=prior_spec["sigma"], shape=shape)
        elif dist_name == "student_t":
            return pm.StudentT(
                name,
                nu=prior_spec["nu"],
                mu=prior_spec["mu"],
                sigma=prior_spec["sigma"],
                shape=shape,
            )
        elif dist_name == "half_cauchy":
            return pm.HalfCauchy(name, beta=prior_spec["beta"], shape=shape)
        elif dist_name == "exponential":
            return pm.Exponential(name, lam=prior_spec["lam"], shape=shape)
        elif dist_name == "gamma":
            return pm.Gamma(name, alpha=prior_spec["alpha"], beta=prior_spec["beta"], shape=shape)
        elif dist_name == "beta":
            return pm.Beta(name, alpha=prior_spec["alpha"], beta=prior_spec["beta"], shape=shape)
        elif dist_name == "uniform":
            return pm.Uniform(
                name, lower=prior_spec["lower"], upper=prior_spec["upper"], shape=shape
            )
        else:
            raise ValueError(f"Unsupported distribution: {dist_name}")

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "conf_int", "posterior", "predictive"],
        prediction_data: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate predictions from hierarchical Bayesian model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors (NO group column)
            type: Prediction type
                - "numeric": Posterior mean
                - "conf_int": Credible intervals
                - "posterior": Posterior samples (no error term)
                - "predictive": Posterior predictive samples (with error)
            prediction_data: Original prediction DataFrame (contains group column)

        Returns:
            DataFrame with predictions
        """
        try:
            import pymc as pm  # noqa: F401
        except ImportError:
            raise ImportError("PyMC is required. Install with: pip install pymc>=5.10.0")

        # Extract test data
        X_test = molded.predictors

        # Remove Intercept column if present
        if "Intercept" in X_test.columns:
            X_test = X_test.drop(columns=["Intercept"])

        X_test_array = X_test.values

        # Extract group indices from prediction_data
        group_col = fit.fit_data["group_col"]

        if prediction_data is None:
            raise ValueError(
                "Hierarchical models require prediction_data to access group column. "
                "This should be passed automatically by workflow prediction methods."
            )

        if group_col not in prediction_data.columns:
            raise ValueError(f"Group column '{group_col}' not found in prediction_data")

        groups_test = prediction_data[group_col].values
        group_mapping = fit.fit_data["group_mapping"]

        # Map test groups to indices (handle new groups).
        # Fabrication-sibling fix: previously unseen groups were silently mapped
        # to index 0 (the FIRST training group) while the warning falsely claimed
        # "global mean parameters". We now flag those rows in unseen_mask and, at
        # prediction time, substitute the genuine population mean (mean across the
        # group axis) for them — never an arbitrary single group.
        group_idx_test = []
        unseen_mask = []
        unseen_groups = []
        for g in groups_test:
            if g in group_mapping:
                group_idx_test.append(group_mapping[g])
                unseen_mask.append(False)
            else:
                group_idx_test.append(0)  # safe placeholder; overwritten below
                unseen_mask.append(True)
                unseen_groups.append(g)

        group_idx_test = np.array(group_idx_test)
        unseen_mask = np.array(unseen_mask, dtype=bool)
        if unseen_mask.any():
            warnings.warn(
                f"Groups not seen in training: {sorted(set(unseen_groups))}. "
                f"Predicting these with the population-mean (across-group average) "
                f"parameters.",
                stacklevel=2,
            )

        def _gather_group_param(param_array):
            """param_array shape (n_groups,) → (n_test,), unseen rows use group mean."""
            out = param_array[group_idx_test]
            if unseen_mask.any():
                out = np.array(out, dtype=float)
                out[unseen_mask] = float(np.mean(param_array))
            return out

        def _gather_group_samples(sample_array):
            """sample_array shape (n_samples, n_groups) → (n_samples, n_test)."""
            out = sample_array[:, group_idx_test]
            if unseen_mask.any():
                out = np.array(out, dtype=float)
                pop_mean = sample_array.mean(axis=1)  # (n_samples,)
                out[:, unseen_mask] = pop_mean[:, None]
            return out

        # Extract posterior and metadata
        trace = fit.fit_data["posterior_samples"]
        feature_names = fit.fit_data["feature_names"]
        group_varying_intercept = fit.fit_data["group_varying_intercept"]
        group_varying_slopes = fit.fit_data["group_varying_slopes"]

        # Build index mapping for features
        varying_info = {}
        fixed_info = {}
        for i, col in enumerate(feature_names):
            if col in group_varying_slopes:
                varying_info[col] = i
            else:
                fixed_info[col] = i

        # Posterior mean prediction
        if type == "numeric":
            posterior_mean = trace.posterior.mean(dim=["chain", "draw"])

            # Intercept
            if group_varying_intercept:
                alpha_mean = posterior_mean["alpha"].values
                pred = _gather_group_param(alpha_mean)
            else:
                alpha_mean = float(posterior_mean["alpha"].values)
                pred = np.full(len(group_idx_test), alpha_mean)

            # Varying slopes
            for col, idx in varying_info.items():
                beta_mean = posterior_mean[f"beta_{col}"].values
                pred += _gather_group_param(beta_mean) * X_test_array[:, idx]

            # Fixed slopes
            for col, idx in fixed_info.items():
                beta_mean = float(posterior_mean[f"beta_{col}"].values)
                pred += beta_mean * X_test_array[:, idx]

            return pd.DataFrame({".pred": pred})

        # Credible intervals
        elif type == "conf_int":
            level = fit.spec.args.get("level", 0.95)
            lower_q = (1 - level) / 2
            upper_q = 1 - lower_q

            # Get posterior samples
            if group_varying_intercept:
                alpha_samples = trace.posterior["alpha"].values  # Shape: (chains, draws, n_groups)
                alpha_samples = alpha_samples.reshape(
                    -1, alpha_samples.shape[-1]
                )  # (n_samples, n_groups)
            else:
                alpha_samples = trace.posterior["alpha"].values.flatten()  # (n_samples,)

            # Initialize predictions with intercepts
            if group_varying_intercept:
                pred_samples = _gather_group_samples(alpha_samples)  # (n_samples, n_test)
            else:
                pred_samples = alpha_samples[:, None] * np.ones(
                    (1, len(group_idx_test))
                )  # Broadcast

            # Add varying slopes
            for col, idx in varying_info.items():
                beta_samples = trace.posterior[f"beta_{col}"].values
                beta_samples = beta_samples.reshape(
                    -1, beta_samples.shape[-1]
                )  # (n_samples, n_groups)
                pred_samples += _gather_group_samples(beta_samples) * X_test_array[:, idx]

            # Add fixed slopes
            for col, idx in fixed_info.items():
                beta_samples = trace.posterior[f"beta_{col}"].values.flatten()  # (n_samples,)
                pred_samples += beta_samples[:, None] * X_test_array[:, idx]

            # Compute quantiles
            pred_mean = pred_samples.mean(axis=0)
            pred_lower = np.percentile(pred_samples, lower_q * 100, axis=0)
            pred_upper = np.percentile(pred_samples, upper_q * 100, axis=0)

            return pd.DataFrame(
                {".pred": pred_mean, ".pred_lower": pred_lower, ".pred_upper": pred_upper}
            )

        # Posterior samples (no error term)
        elif type == "posterior":
            predict_kwargs = fit.fit_data.get("_predict_kwargs", {})
            n_samples = predict_kwargs.get("n_samples", fit.spec.args.get("n_samples", 1000))
            # Validate n_samples against available posterior samples
            n_samples = validate_n_samples(n_samples, trace, "sigma")

            # Compute shared random indices so all parameters are subsampled
            # at the same positions, preserving joint posterior structure and
            # avoiding early-chain bias (trace.posterior[...].flatten() is
            # chain-major, so a plain [:n_samples] slice draws exclusively
            # from the first chain(s) whenever n_samples <= draws-per-chain).
            _flat_sigma = trace.posterior["sigma"].values.flatten()
            _idx = posterior_sample_indices(len(_flat_sigma), n_samples)

            # Get posterior samples
            if group_varying_intercept:
                alpha_samples = trace.posterior["alpha"].values
                alpha_samples = alpha_samples.reshape(-1, alpha_samples.shape[-1])
                alpha_samples = alpha_samples if _idx is None else alpha_samples[_idx]
            else:
                _a = trace.posterior["alpha"].values.flatten()
                alpha_samples = _a if _idx is None else _a[_idx]

            # Initialize predictions
            if group_varying_intercept:
                pred_samples = alpha_samples[:, group_idx_test]
            else:
                pred_samples = alpha_samples[:, None] * np.ones((1, len(group_idx_test)))

            # Add varying slopes
            for col, idx in varying_info.items():
                beta_samples = trace.posterior[f"beta_{col}"].values
                beta_samples = beta_samples.reshape(-1, beta_samples.shape[-1])
                beta_samples = beta_samples if _idx is None else beta_samples[_idx]
                pred_samples += beta_samples[:, group_idx_test] * X_test_array[:, idx]

            # Add fixed slopes
            for col, idx in fixed_info.items():
                _b = trace.posterior[f"beta_{col}"].values.flatten()
                beta_samples = _b if _idx is None else _b[_idx]
                pred_samples += beta_samples[:, None] * X_test_array[:, idx]

            # Return as wide DataFrame
            cols = {f".pred_sample_{i+1}": pred_samples[i] for i in range(n_samples)}
            return pd.DataFrame(cols)

        # Posterior predictive (with error term)
        elif type == "predictive":
            predict_kwargs = fit.fit_data.get("_predict_kwargs", {})
            n_samples = predict_kwargs.get("n_samples", fit.spec.args.get("n_samples", 500))
            # Validate n_samples against available posterior samples
            n_samples = validate_n_samples(n_samples, trace, "sigma")

            # Shared random indices for unbiased subsampling (see note above).
            _flat_sigma = trace.posterior["sigma"].values.flatten()
            _idx = posterior_sample_indices(len(_flat_sigma), n_samples)

            # Get posterior samples
            if group_varying_intercept:
                alpha_samples = trace.posterior["alpha"].values
                alpha_samples = alpha_samples.reshape(-1, alpha_samples.shape[-1])
                alpha_samples = alpha_samples if _idx is None else alpha_samples[_idx]
            else:
                _a = trace.posterior["alpha"].values.flatten()
                alpha_samples = _a if _idx is None else _a[_idx]

            # Initialize predictions
            if group_varying_intercept:
                mu_samples = alpha_samples[:, group_idx_test]
            else:
                mu_samples = alpha_samples[:, None] * np.ones((1, len(group_idx_test)))

            # Add varying slopes
            for col, idx in varying_info.items():
                beta_samples = trace.posterior[f"beta_{col}"].values
                beta_samples = beta_samples.reshape(-1, beta_samples.shape[-1])
                beta_samples = beta_samples if _idx is None else beta_samples[_idx]
                mu_samples += beta_samples[:, group_idx_test] * X_test_array[:, idx]

            # Add fixed slopes
            for col, idx in fixed_info.items():
                _b = trace.posterior[f"beta_{col}"].values.flatten()
                beta_samples = _b if _idx is None else _b[_idx]
                mu_samples += beta_samples[:, None] * X_test_array[:, idx]

            # Sample sigma
            sigma_samples = _flat_sigma if _idx is None else _flat_sigma[_idx]

            # Add error term using a local RNG to avoid polluting global state
            rng = np.random.default_rng(42)
            pred_samples = mu_samples + rng.normal(0, 1, mu_samples.shape) * sigma_samples[:, None]

            cols = {f".pred_sample_{i+1}": pred_samples[i] for i in range(n_samples)}
            return pd.DataFrame(cols)

        else:
            raise ValueError(
                f"Unsupported prediction type: {type}. "
                f"Supported: numeric, conf_int, posterior, predictive"
            )

    def extract_outputs(self, fit: ModelFit) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output for hierarchical Bayesian models.

        Returns:
            Tuple of (outputs, coefficients, stats)

        Coefficients DataFrame includes:
            - Global hyperparameters (mu_alpha, sigma_alpha, etc.)
            - Group-specific parameters (alpha[group], beta_x1[group], etc.)
        """
        try:
            import arviz as az
        except ImportError:
            raise ImportError("ArviZ is required. Install with: pip install arviz>=0.16.0")

        trace = fit.fit_data["posterior_samples"]
        summary = fit.fit_data["summary"]
        feature_names = fit.fit_data["feature_names"]
        group_varying_intercept = fit.fit_data["group_varying_intercept"]
        group_varying_slopes = fit.fit_data["group_varying_slopes"]
        unique_groups = fit.fit_data["unique_groups"]
        group_col = fit.fit_data["group_col"]

        # Honor the requested credible level consistently across fitted bands and
        # coefficient CIs (F-025). The same level must flow to predict()'s conf_int.
        level = fit.spec.args.get("level", 0.95)
        lower_pct = (1 - level) / 2 * 100
        upper_pct = (1 + level) / 2 * 100

        # ===============
        # OUTPUTS
        # ===============
        X_train = fit.fit_data["X_train"]
        y_train = fit.fit_data["y_train"]
        fitted = fit.fit_data["fitted"]
        residuals = fit.fit_data["residuals"]

        # Get group indices for training data
        original_training_data = fit.fit_data["original_training_data"]
        groups_train = original_training_data[group_col].values
        group_mapping = fit.fit_data["group_mapping"]
        group_idx_train = np.array([group_mapping[g] for g in groups_train])

        # Compute credible intervals for fitted values
        posterior_mean = trace.posterior.mean(dim=["chain", "draw"])

        # Build fitted samples for CI computation
        if group_varying_intercept:
            alpha_samples = trace.posterior["alpha"].values
            alpha_samples = alpha_samples.reshape(-1, alpha_samples.shape[-1])
            fitted_samples = alpha_samples[:, group_idx_train]
        else:
            alpha_samples = trace.posterior["alpha"].values.flatten()
            fitted_samples = alpha_samples[:, None] * np.ones((1, len(y_train)))

        # Add slopes
        for i, col in enumerate(feature_names):
            if col in group_varying_slopes:
                beta_samples = trace.posterior[f"beta_{col}"].values
                beta_samples = beta_samples.reshape(-1, beta_samples.shape[-1])
                fitted_samples += beta_samples[:, group_idx_train] * X_train[:, i]
            else:
                beta_samples = trace.posterior[f"beta_{col}"].values.flatten()
                fitted_samples += beta_samples[:, None] * X_train[:, i]

        fitted_lower = np.percentile(fitted_samples, lower_pct, axis=0)
        fitted_upper = np.percentile(fitted_samples, upper_pct, axis=0)

        # Create forecast
        forecast_train = pd.Series(y_train).combine_first(pd.Series(fitted)).values

        outputs = pd.DataFrame(
            {
                "actuals": y_train,
                "fitted": fitted,
                "fitted_lower": fitted_lower,
                "fitted_upper": fitted_upper,
                "forecast": forecast_train,
                "residuals": residuals,
                "split": "train",
                "model": fit.spec.model_type,
                "model_group_name": fit.spec.engine,
                "group": groups_train,
            }
        )

        # Add test data if available
        if "evaluation_data" in fit.__dict__ and "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            # Credible intervals
            if ".pred_lower" in test_preds.columns:
                test_lower = test_preds[".pred_lower"].values
                test_upper = test_preds[".pred_upper"].values
            else:
                test_lower = np.full_like(test_predictions, np.nan)
                test_upper = np.full_like(test_predictions, np.nan)

            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            # Get test groups
            groups_test = (
                test_data[group_col].values
                if group_col in test_data.columns
                else np.full(len(test_data), None)
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "fitted_lower": test_lower,
                    "fitted_upper": test_upper,
                    "forecast": forecast_test,
                    "residuals": test_residuals,
                    "split": "test",
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": groups_test,
                }
            )

            outputs = pd.concat([outputs, test_df], ignore_index=True)

        # ===============
        # COEFFICIENTS
        # ===============
        coef_rows = []

        # Global hyperparameters
        if group_varying_intercept:
            # mu_alpha
            if "mu_alpha" in summary.index:
                mu_alpha_summary = summary.loc["mu_alpha"]
                mu_alpha_samples = trace.posterior["mu_alpha"].values.flatten()
                coef_rows.append(
                    {
                        "term": "mu_alpha",
                        "estimate": mu_alpha_summary["mean"],
                        "std_error": mu_alpha_summary["sd"],
                        # CIs from posterior samples at the requested level (F-025).
                        "lower_ci": np.percentile(mu_alpha_samples, lower_pct),
                        "upper_ci": np.percentile(mu_alpha_samples, upper_pct),
                        "rhat": mu_alpha_summary["r_hat"],
                        "ess_bulk": mu_alpha_summary["ess_bulk"],
                        "ess_tail": mu_alpha_summary["ess_tail"],
                        "prob_positive": float((mu_alpha_samples > 0).mean()),
                        "model": fit.spec.model_type,
                        "model_group_name": fit.spec.engine,
                        "group": None,
                    }
                )

            # sigma_alpha
            if "sigma_alpha" in summary.index:
                sigma_alpha_summary = summary.loc["sigma_alpha"]
                sigma_alpha_samples = trace.posterior["sigma_alpha"].values.flatten()
                coef_rows.append(
                    {
                        "term": "sigma_alpha",
                        "estimate": sigma_alpha_summary["mean"],
                        "std_error": sigma_alpha_summary["sd"],
                        "lower_ci": np.percentile(sigma_alpha_samples, lower_pct),
                        "upper_ci": np.percentile(sigma_alpha_samples, upper_pct),
                        "rhat": sigma_alpha_summary["r_hat"],
                        "ess_bulk": sigma_alpha_summary["ess_bulk"],
                        "ess_tail": sigma_alpha_summary["ess_tail"],
                        "prob_positive": float((sigma_alpha_samples > 0).mean()),
                        "model": fit.spec.model_type,
                        "model_group_name": fit.spec.engine,
                        "group": None,
                    }
                )

        # Group-varying hyperparameters for slopes
        for col in group_varying_slopes:
            mu_name = f"mu_beta_{col}"
            sigma_name = f"sigma_beta_{col}"

            if mu_name in summary.index:
                mu_summary = summary.loc[mu_name]
                mu_samples = trace.posterior[mu_name].values.flatten()
                coef_rows.append(
                    {
                        "term": mu_name,
                        "estimate": mu_summary["mean"],
                        "std_error": mu_summary["sd"],
                        "lower_ci": np.percentile(mu_samples, lower_pct),
                        "upper_ci": np.percentile(mu_samples, upper_pct),
                        "rhat": mu_summary["r_hat"],
                        "ess_bulk": mu_summary["ess_bulk"],
                        "ess_tail": mu_summary["ess_tail"],
                        "prob_positive": float((mu_samples > 0).mean()),
                        "model": fit.spec.model_type,
                        "model_group_name": fit.spec.engine,
                        "group": None,
                    }
                )

            if sigma_name in summary.index:
                sigma_summary = summary.loc[sigma_name]
                sigma_samples = trace.posterior[sigma_name].values.flatten()
                coef_rows.append(
                    {
                        "term": sigma_name,
                        "estimate": sigma_summary["mean"],
                        "std_error": sigma_summary["sd"],
                        "lower_ci": np.percentile(sigma_samples, lower_pct),
                        "upper_ci": np.percentile(sigma_samples, upper_pct),
                        "rhat": sigma_summary["r_hat"],
                        "ess_bulk": sigma_summary["ess_bulk"],
                        "ess_tail": sigma_summary["ess_tail"],
                        "prob_positive": float((sigma_samples > 0).mean()),
                        "model": fit.spec.model_type,
                        "model_group_name": fit.spec.engine,
                        "group": None,
                    }
                )

        # Group-specific parameters
        for i, group in enumerate(unique_groups):
            # Intercept
            if group_varying_intercept:
                alpha_name = f"alpha[{i}]"
                if alpha_name in summary.index:
                    alpha_summary = summary.loc[alpha_name]
                    alpha_i_samples = trace.posterior["alpha"].values[:, :, i].flatten()
                    coef_rows.append(
                        {
                            "term": "Intercept",
                            "estimate": alpha_summary["mean"],
                            "std_error": alpha_summary["sd"],
                            "lower_ci": np.percentile(alpha_i_samples, lower_pct),
                            "upper_ci": np.percentile(alpha_i_samples, upper_pct),
                            "rhat": alpha_summary["r_hat"],
                            "ess_bulk": alpha_summary["ess_bulk"],
                            "ess_tail": alpha_summary["ess_tail"],
                            "prob_positive": float((alpha_i_samples > 0).mean()),
                            "model": fit.spec.model_type,
                            "model_group_name": fit.spec.engine,
                            "group": group,
                        }
                    )

            # Varying slopes
            for col in group_varying_slopes:
                beta_name = f"beta_{col}[{i}]"
                if beta_name in summary.index:
                    beta_summary = summary.loc[beta_name]
                    beta_i_samples = trace.posterior[f"beta_{col}"].values[:, :, i].flatten()
                    coef_rows.append(
                        {
                            "term": col,
                            "estimate": beta_summary["mean"],
                            "std_error": beta_summary["sd"],
                            "lower_ci": np.percentile(beta_i_samples, lower_pct),
                            "upper_ci": np.percentile(beta_i_samples, upper_pct),
                            "rhat": beta_summary["r_hat"],
                            "ess_bulk": beta_summary["ess_bulk"],
                            "ess_tail": beta_summary["ess_tail"],
                            "prob_positive": float((beta_i_samples > 0).mean()),
                            "model": fit.spec.model_type,
                            "model_group_name": fit.spec.engine,
                            "group": group,
                        }
                    )

        # Fixed coefficients (shared across groups)
        for col in feature_names:
            if col not in group_varying_slopes:
                beta_name = f"beta_{col}"
                if beta_name in summary.index:
                    beta_summary = summary.loc[beta_name]
                    beta_samples = trace.posterior[beta_name].values.flatten()
                    coef_rows.append(
                        {
                            "term": col,
                            "estimate": beta_summary["mean"],
                            "std_error": beta_summary["sd"],
                            "lower_ci": np.percentile(beta_samples, lower_pct),
                            "upper_ci": np.percentile(beta_samples, upper_pct),
                            "rhat": beta_summary["r_hat"],
                            "ess_bulk": beta_summary["ess_bulk"],
                            "ess_tail": beta_summary["ess_tail"],
                            "prob_positive": float((beta_samples > 0).mean()),
                            "model": fit.spec.model_type,
                            "model_group_name": fit.spec.engine,
                            "group": None,  # Fixed across all groups
                        }
                    )

        coefficients = pd.DataFrame(coef_rows)

        # ===============
        # STATS
        # ===============
        # Training metrics
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        r_squared = 1 - np.var(residuals) / np.var(y_train)

        # Extract diagnostics safely
        rhat_data = fit.fit_data["diagnostics"]["rhat"]
        ess_bulk_data = fit.fit_data["diagnostics"]["ess_bulk"]
        ess_tail_data = fit.fit_data["diagnostics"]["ess_tail"]

        # Convert xarray Datasets to scalar summaries
        max_rhat = float(np.max(rhat_data.to_array().values))
        min_ess_bulk = float(np.min(ess_bulk_data.to_array().values))
        min_ess_tail = float(np.min(ess_tail_data.to_array().values))

        stats_dict = {
            "split": "train",
            "n_obs": len(y_train),
            "n_groups": fit.fit_data["n_groups"],
            "rmse": rmse,
            "mae": mae,
            "r_squared": r_squared,
            "n_divergences": fit.fit_data["diagnostics"]["divergences"],
            "max_rhat": max_rhat,
            "min_ess_bulk": min_ess_bulk,
            "min_ess_tail": min_ess_tail,
            "model": fit.spec.model_type,
            "model_group_name": fit.spec.engine,
            "group": None,
        }

        # Compute WAIC and LOO — scale="deviance" already returns deviance-scaled values;
        # compute_ic_stats stores them directly (no extra * -2 / * 2).
        ic = compute_ic_stats(trace)
        if ic["waic"] is not None:
            stats_dict["waic"] = ic["waic"]
            stats_dict["waic_se"] = ic["waic_se"]
        if ic["loo"] is not None:
            stats_dict["loo"] = ic["loo"]
            stats_dict["loo_se"] = ic["loo_se"]
            stats_dict["loo_p"] = ic["loo_p"]

        # Emit long-format stats (metric/value) per the three-DataFrame contract.
        stats = stats_dict_to_long(stats_dict)

        return outputs, coefficients, stats
