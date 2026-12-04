"""
Racing infrastructure for efficient hyperparameter tuning.

Provides core utilities for racing methods that eliminate poor configurations
early during cross-validation.
"""

from dataclasses import dataclass
from typing import Optional, List, Any, Union
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import warnings


def _is_maximize_metric(metric_name: str) -> bool:
    """Return True if the metric should be maximized.

    Delegates to ``py_yardstick.directions.resolve_metric_direction`` (registry,
    then metric ``.direction`` attribute, then built-in table; unknown names
    minimize with a ``UserWarning``).
    """
    from py_yardstick.directions import resolve_metric_direction

    return resolve_metric_direction(metric_name) == "maximize"


@dataclass
class RaceControl:
    """
    Control parameters for racing methods.

    Racing methods evaluate all configurations on an initial set of resamples
    (burn-in), then eliminate poor configurations based on statistical tests.

    Attributes:
        burn_in: Number of initial resamples to evaluate before elimination starts
        alpha: Significance level for statistical tests (0.05 = 5%)
        randomize: Whether to randomize resample order
        verbose_elim: Whether to log elimination messages
        num_ties: Maximum number of ties before forcing tie-break
        parallel_over: Parallelization strategy ('resamples' or 'everything')
        save_pred: Whether to save out-of-sample predictions
        save_workflow: Whether to save fitted workflows
        pkgs: Additional packages required (populated automatically)

    Examples:
        >>> control = control_race(burn_in=3, alpha=0.05, verbose_elim=True)
        >>> results = tune_race_anova(workflow, resamples, grid, control=control)
    """

    burn_in: int = 3
    alpha: float = 0.05
    randomize: bool = True
    verbose_elim: bool = False
    num_ties: int = 2
    parallel_over: str = "resamples"
    save_pred: bool = False
    save_workflow: bool = False
    pkgs: List[str] = None

    def __post_init__(self):
        if self.pkgs is None:
            self.pkgs = []

        # Validate inputs
        if self.burn_in < 1:
            raise ValueError(f"burn_in must be >= 1, got {self.burn_in}")
        if not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {self.alpha}")
        if self.num_ties < 1:
            raise ValueError(f"num_ties must be >= 1, got {self.num_ties}")
        if self.parallel_over not in ["resamples", "everything"]:
            raise ValueError(
                f"parallel_over must be 'resamples' or 'everything', got '{self.parallel_over}'"
            )


def control_race(
    burn_in: int = 3,
    alpha: float = 0.05,
    randomize: bool = True,
    verbose_elim: bool = False,
    num_ties: int = 2,
    parallel_over: str = "resamples",
    save_pred: bool = False,
    save_workflow: bool = False,
) -> RaceControl:
    """
    Create racing control object.

    Args:
        burn_in: Number of initial resamples before elimination
        alpha: Significance level for tests
        randomize: Randomize resample order
        verbose_elim: Log elimination messages
        num_ties: Max ties before tie-breaking
        parallel_over: Parallelization strategy
        save_pred: Save predictions
        save_workflow: Save workflows

    Returns:
        RaceControl object

    Examples:
        >>> ctrl = control_race(burn_in=5, alpha=0.01)
        >>> ctrl.burn_in
        5
    """
    return RaceControl(
        burn_in=burn_in,
        alpha=alpha,
        randomize=randomize,
        verbose_elim=verbose_elim,
        num_ties=num_ties,
        parallel_over=parallel_over,
        save_pred=save_pred,
        save_workflow=save_workflow,
    )


def filter_parameters_anova(
    results: Any, alpha: float, metric_name: str, eval_time: Optional[float] = None
) -> pd.DataFrame:
    """
    Filter parameter configurations using repeated measures ANOVA.

    Fits a mixed linear model: metric ~ config + (1|resample_id)
    to determine which configurations are statistically different from the best.

    Args:
        results: TuneResults object with metric evaluations
        alpha: Significance level for filtering
        metric_name: Name of metric to optimize (e.g., 'rmse', 'accuracy')
        eval_time: Specific evaluation time for dynamic metrics (optional)

    Returns:
        DataFrame with columns:
            - .config: Configuration ID
            - mean: Mean performance across resamples
            - pass: Boolean indicating if config passes filter

    Examples:
        >>> from py_tune import tune_grid
        >>> results = tune_grid(workflow, resamples, grid)
        >>> filtered = test_parameters_anova(results, alpha=0.05, metric_name='rmse')
        >>> passing_configs = filtered[filtered['pass']]
    """
    # Extract metrics
    metrics_df = results.metrics.copy()

    # Filter for specific metric (handle long format with 'metric' column)
    if "metric" in metrics_df.columns:
        metrics_df = metrics_df[metrics_df["metric"] == metric_name]
        value_col = "value"
    else:
        # Wide format - metric is a column name
        value_col = metric_name

    # Filter by eval_time if specified
    if eval_time is not None and ".eval_time" in metrics_df.columns:
        metrics_df = metrics_df[metrics_df[".eval_time"] == eval_time]

    # Use .resample as the resample ID
    if ".resample" not in metrics_df.columns:
        raise ValueError("Metrics DataFrame must have '.resample' column")
    if ".config" not in metrics_df.columns:
        raise ValueError("Metrics DataFrame must have '.config' column")

    # Rename for consistency
    metrics_df = metrics_df.rename(columns={".resample": "id", value_col: "mean"})

    # Get unique configurations
    configs = metrics_df[".config"].unique()

    if len(configs) == 1:
        # Only one config - always passes
        config_means = metrics_df.groupby(".config")["mean"].mean()
        return pd.DataFrame({".config": configs, "mean": config_means.values, "pass": [True]})

    # Determine if we're maximizing or minimizing from metric properties
    maximize = _is_maximize_metric(metric_name)
    config_means = metrics_df.groupby(".config")["mean"].mean()
    best_config = config_means.idxmax() if maximize else config_means.idxmin()

    # Prepare data for mixed model
    # Create numeric config IDs for model matrix
    config_to_num = {config: i for i, config in enumerate(configs)}
    metrics_df["config_num"] = metrics_df[".config"].map(config_to_num)

    # Create contrast matrix (each config vs. best)
    n_configs = len(configs)
    contrasts = np.zeros((len(metrics_df), n_configs - 1))

    best_num = config_to_num[best_config]
    contrast_idx = 0
    for config_num in range(n_configs):
        if config_num != best_num:
            mask = metrics_df["config_num"] == config_num
            contrasts[mask, contrast_idx] = 1
            contrast_idx += 1

    # Add an intercept (constant) column so the reference (best) config is
    # absorbed into the intercept. Without it, each contrast coefficient tests
    # "config mean == 0" (scale-dependent) instead of "config mean == best
    # config mean". With the intercept, each contrast coefficient directly tests
    # config-vs-best, which is the statistically correct racing comparison and
    # is invariant to a constant offset applied to every metric value.
    # sm.add_constant prepends the constant at column 0, so the contrast for the
    # k-th non-best config now lives at exog column k+1 (and its p-value at
    # index k+1).
    contrasts = sm.add_constant(contrasts)

    # Fit mixed linear model
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)

            model = MixedLM(
                endog=metrics_df["mean"].values, exog=contrasts, groups=metrics_df["id"].values
            )
            fitted = model.fit(method="lbfgs", maxiter=100)

        # Extract p-values. pvalues is an ndarray ordered as
        # [intercept, contrast_0, contrast_1, ..., variance_param], so the
        # k-th non-best config's contrast p-value is at positional index k+1
        # (the +1 skips the intercept now at index 0).
        p_values = fitted.pvalues

        # Determine which configs pass
        # Best config always passes
        passes = {best_config: True}

        # Other configs pass if p-value > alpha (not significantly different)
        contrast_idx = 0
        for config in configs:
            if config != best_config:
                passes[config] = p_values[contrast_idx + 1] > alpha
                contrast_idx += 1

    except Exception as e:
        # H-W3: fallback must respect optimization direction.
        # For maximize metrics (r_squared, accuracy, ...), keep configs with
        # means within 10% BELOW the best (>= best * 0.9).
        # For minimize metrics (rmse, mae, ...), keep configs with means
        # within 10% ABOVE the best (<= best * 1.1).
        best_mean = config_means[best_config]
        if maximize:
            threshold = best_mean * 0.9  # Within 10% below best
            passes = {config: (config_means[config] >= threshold) for config in configs}
        else:
            threshold = best_mean * 1.1  # Within 10% above best
            passes = {config: (config_means[config] <= threshold) for config in configs}

    # Create result DataFrame
    result = pd.DataFrame(
        {
            ".config": configs,
            "mean": [config_means[config] for config in configs],
            "pass": [passes[config] for config in configs],
        }
    )

    return result


def filter_parameters_bt(
    results: Any, alpha: float, metric_name: str, eval_time: Optional[float] = None
) -> pd.DataFrame:
    """
    Filter parameter configurations using Bradley-Terry win/loss model.

    Computes pairwise win/loss records and fits a Bradley-Terry model to
    estimate "winning ability" of each configuration.

    Args:
        results: TuneResults object with metric evaluations
        alpha: Significance level for confidence intervals
        metric_name: Name of metric to optimize
        eval_time: Specific evaluation time for dynamic metrics

    Returns:
        DataFrame with columns:
            - .config: Configuration ID
            - mean: Mean performance
            - ability: Estimated winning ability
            - pass: Boolean filter

    Examples:
        >>> from py_tune import tune_grid
        >>> results = tune_grid(workflow, resamples, grid)
        >>> filtered = test_parameters_bt(results, alpha=0.05, metric_name='rmse')
    """
    from scipy import stats

    # Extract metrics
    metrics_df = results.metrics.copy()

    # Filter for specific metric
    if "metric" in metrics_df.columns:
        metrics_df = metrics_df[metrics_df["metric"] == metric_name]
        value_col = "value"
    else:
        value_col = metric_name

    if eval_time is not None and ".eval_time" in metrics_df.columns:
        metrics_df = metrics_df[metrics_df[".eval_time"] == eval_time]

    # Rename for consistency
    metrics_df = metrics_df.rename(columns={".resample": "id", value_col: "mean"})

    configs = metrics_df[".config"].unique()

    if len(configs) == 1:
        # Only one config
        config_means = metrics_df.groupby(".config")["mean"].mean()
        return pd.DataFrame(
            {".config": configs, "mean": config_means.values, "ability": [0.0], "pass": [True]}
        )

    # Determine optimization direction (mirrors filter_parameters_anova).
    # For maximize metrics (r_squared, accuracy, ...) a higher metric value is
    # better; for minimize metrics (rmse, mae, ...) a lower value is better.
    # The pairwise win outcome is signed by this so that a "win" (outcome=1)
    # always means BETTER per the metric, not merely "higher raw value".
    maximize = _is_maximize_metric(metric_name)

    # Compute pairwise wins/losses across resamples
    # For each resample, compare all pairs of configs
    comparisons = []

    for resample_id in metrics_df["id"].unique():
        resample_data = metrics_df[metrics_df["id"] == resample_id]

        # Get performance for each config in this resample
        config_perf = {}
        for idx, row in resample_data.iterrows():
            config_perf[row[".config"]] = row["mean"]

        # Create pairwise comparisons
        for i, config_i in enumerate(configs):
            for j, config_j in enumerate(configs):
                if i < j and config_i in config_perf and config_j in config_perf:
                    perf_i = config_perf[config_i]
                    perf_j = config_perf[config_j]

                    # A config "wins" when it is BETTER per the metric direction:
                    # higher for maximize, lower for minimize.
                    if maximize:
                        i_better = perf_i > perf_j
                        j_better = perf_j > perf_i
                    else:
                        i_better = perf_i < perf_j
                        j_better = perf_j < perf_i

                    if i_better:
                        winner = config_i
                        outcome = 1
                    elif j_better:
                        winner = config_j
                        outcome = 0
                    else:
                        # Tie - count as 0.5 for each
                        comparisons.append(
                            {"config_i": config_i, "config_j": config_j, "outcome": 0.5}
                        )
                        continue

                    comparisons.append(
                        {"config_i": config_i, "config_j": config_j, "outcome": outcome}
                    )

    if not comparisons:
        # No valid comparisons - keep all
        config_means = metrics_df.groupby(".config")["mean"].mean()
        return pd.DataFrame(
            {
                ".config": configs,
                "mean": config_means.values,
                "ability": np.zeros(len(configs)),
                "pass": [True] * len(configs),
            }
        )

    comp_df = pd.DataFrame(comparisons)
    n_configs = len(configs)

    # The Bradley-Terry reference is the BEST config (mirrors
    # filter_parameters_anova), not the arbitrary first config in appearance
    # order. For maximize metrics the best mean is the largest; for minimize
    # metrics (rmse, mae, ...) it is the smallest. Elimination is anchored to
    # this best config: a config is removed only when it is significantly WORSE
    # than the best, never "different from an arbitrary reference".
    config_means = metrics_df.groupby(".config")["mean"].mean()
    best_config = config_means.idxmax() if maximize else config_means.idxmin()

    # For each config, tally paired wins/losses against the best config. The
    # win outcome is already direction-signed above (outcome=1 means config_i
    # was BETTER per the metric), so these counts are invariant to any constant
    # additive shift applied to every metric value.
    wins_vs_best = {cfg: 0 for cfg in configs}
    losses_vs_best = {cfg: 0 for cfg in configs}
    for _, row in comp_df.iterrows():
        ci, cj, outcome = row["config_i"], row["config_j"], row["outcome"]
        if ci == best_config:
            # outcome=1 -> best (config_i) beat cj -> cj loses; outcome=0 -> cj wins.
            if outcome == 1:
                losses_vs_best[cj] += 1
            elif outcome == 0:
                wins_vs_best[cj] += 1
        elif cj == best_config:
            # outcome=1 -> config_i beat best -> ci wins; outcome=0 -> ci loses.
            if outcome == 1:
                wins_vs_best[ci] += 1
            elif outcome == 0:
                losses_vs_best[ci] += 1

    # Ability is a stable win-rate-against-best score in [-1, 1]: 0 means it
    # matches the best, positive means it beats the best more often than not,
    # negative means it loses to the best more often. The best config's ability
    # is 0 by construction. This replaces the numerically unstable penalized
    # logistic-regression coefficients (which were not anchored at the best and
    # could flip under perfect separation / constant offsets).
    abilities = np.zeros(n_configs)
    passes = np.ones(n_configs, dtype=bool)
    for k, cfg in enumerate(configs):
        if cfg == best_config:
            abilities[k] = 0.0
            passes[k] = True  # Best config always passes.
            continue
        w = wins_vs_best[cfg]
        l = losses_vs_best[cfg]
        n = w + l
        if n == 0:
            # No head-to-head comparisons with the best -> keep (cannot judge).
            abilities[k] = 0.0
            passes[k] = True
            continue
        abilities[k] = (w - l) / n
        # Eliminate only if significantly WORSE than the best: a one-sided
        # binomial test of "win-rate < 0.5". If the probability of seeing this
        # few wins (or fewer) under a fair coin is below alpha AND it lost more
        # than it won, the config is significantly worse and is dropped.
        if w < l:
            p_worse = stats.binom.cdf(w, n, 0.5)
            passes[k] = p_worse >= alpha
        else:
            passes[k] = True

    # Create result
    result = pd.DataFrame(
        {
            ".config": configs,
            "mean": [config_means[cfg] for cfg in configs],
            "ability": abilities,
            "pass": passes,
        }
    )

    return result


def restore_rset(resamples: Any, indices: Union[int, List[int]]) -> Any:
    """
    Extract subset of resamples by index.

    Args:
        resamples: Original resamples object (VFoldCV, DataFrame, or list-like)
        indices: List or range of indices to extract

    Returns:
        Subset of resamples (list of RSplit objects for VFoldCV)

    Examples:
        >>> from py_rsample import vfold_cv
        >>> folds = vfold_cv(data, v=10)
        >>> first_three = restore_rset(folds, [0, 1, 2])
    """
    if hasattr(indices, "__iter__") and not isinstance(indices, (str, int)):
        indices = list(indices)
    else:
        indices = [indices]

    # Handle VFoldCV and similar rsample objects
    if hasattr(resamples, "splits"):
        # Return list of RSplit objects
        return [resamples[i] for i in indices]
    elif isinstance(resamples, pd.DataFrame):
        return resamples.iloc[indices].reset_index(drop=True)
    elif hasattr(resamples, "__getitem__"):
        # List-like object
        return [resamples[i] for i in indices]
    else:
        raise TypeError(f"Unsupported resamples type: {type(resamples)}")


def check_race_seed(seed: Any) -> Optional[int]:
    """
    Validate the ``seed=`` of a racing tuner and return it as an ``int`` (or ``None``).

    Raises:
        ValueError: If ``seed`` is not ``None`` or a non-negative int.
    """
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(
            f"seed must be a non-negative int or None, got {seed!r}. Pass an int to fix the "
            "order resamples are raced in, or None for a fresh random order."
        )
    return int(seed)


def randomize_resamples(resamples: Any, seed: Optional[int] = None) -> Any:
    """
    Randomize the order of resamples.

    Args:
        resamples: Resamples object (VFoldCV, DataFrame, or list-like)
        seed: Optional seed for reproducible randomization. The order comes
            from a local ``np.random.default_rng(seed)``, so two calls with the
            same seed return identical orders in any process. With ``None`` the
            generator is seeded from OS entropy: the order differs from call to
            call and ``np.random.seed`` does not pin it.

    Returns:
        Resamples in random order (list for VFoldCV)

    Examples:
        >>> folds_random = randomize_resamples(folds)
        >>> folds_same = randomize_resamples(folds, seed=42)
    """
    n = len(resamples)
    # L-W2: a local Generator, never the global np.random state. The racing
    # tuners (tune_race_anova / tune_race_win_loss) pass their seed= here.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()

    if isinstance(resamples, pd.DataFrame):
        return resamples.iloc[indices].reset_index(drop=True)
    elif hasattr(resamples, "splits") or hasattr(resamples, "__getitem__"):
        # VFoldCV or list-like - return randomized list
        return [resamples[i] for i in indices]
    else:
        raise TypeError(f"Unsupported resamples type: {type(resamples)}")
