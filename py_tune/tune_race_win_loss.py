"""
Efficient grid search via racing with Bradley-Terry win/loss statistics.

Racing eliminates poor parameter configurations early during cross-validation
using Bradley-Terry models to estimate "winning ability" of each configuration.
"""

from typing import Optional, Union, Dict, Any, Callable
import pandas as pd

from .racing import (
    RaceControl,
    control_race,
    filter_parameters_bt,
    restore_rset,
    check_race_seed,
    randomize_resamples,
    _is_maximize_metric,
)
from .tune import tune_grid, TuneResults


def tune_race_win_loss(
    workflow,
    resamples,
    grid: Optional[Union[int, pd.DataFrame]] = None,
    metrics: Optional[Callable] = None,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    eval_time: Optional[float] = None,
    control: Optional[RaceControl] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    seed: Optional[int] = None,
) -> TuneResults:
    """
    Efficient grid search via racing with Bradley-Terry win/loss models.

    Racing methods evaluate all parameter configurations on an initial set of
    resamples (burn-in period), then use Bradley-Terry models to estimate the
    "winning ability" of each configuration and eliminate those unlikely to win.

    Algorithm:
    1. Evaluate all configs on burn_in resamples (e.g., first 3 CV folds)
    2. Compute pairwise win/loss records across resamples
    3. Fit Bradley-Terry model to estimate winning abilities
    4. Eliminate configs whose confidence interval indicates poor performance
    5. Evaluate remaining configs on next resample
    6. Repeat steps 2-5 until one config remains or all resamples used

    The Bradley-Terry model estimates the probability that configuration i
    beats configuration j as: P(i beats j) = ability_i / (ability_i + ability_j)

    Args:
        workflow: Workflow object with tune() parameters
        resamples: Cross-validation resamples (from py_rsample)
        grid: Grid size (int) or explicit grid (DataFrame)
        metrics: Metric set or list of metrics (from py_yardstick)
        param_info: Parameter specifications (required if grid is int)
        eval_time: Evaluation time for dynamic metrics (optional)
        control: Racing control parameters (RaceControl object)
        n_jobs: Number of parallel jobs for fold evaluation within each racing iteration.
                None or 1 for sequential, -1 for all CPU cores.
        verbose: If True, display progress messages
        seed: Seed for the order resamples are raced in when
            ``control.randomize`` is True (the default). The same seed gives the
            same order, and so the same fits and eliminations, in any process;
            the shuffle does not use the global ``np.random`` state. With
            ``None`` (default) the order is drawn from OS entropy and differs
            from call to call: ``np.random.seed`` does not pin it. Ignored when
            ``control.randomize`` is False.

    Returns:
        TuneResults object with metrics and elimination history

    Examples:
        >>> from py_tune import tune_race_win_loss, control_race
        >>> from py_workflows import workflow
        >>> from py_parsnip import linear_reg
        >>> from py_rsample import vfold_cv
        >>> from py_yardstick import metric_set, rmse, mae
        >>>
        >>> # Create workflow with tunable parameters
        >>> from py_tune import tune
        >>> spec = linear_reg(penalty=tune(), mixture=tune())
        >>> wf = workflow().add_formula("y ~ .").add_model(spec)
        >>>
        >>> # Define parameter space
        >>> param_info = {
        ...     'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        ...     'mixture': {'range': (0, 1)}
        ... }
        >>>
        >>> # Create resamples
        >>> folds = vfold_cv(train_data, v=10)
        >>>
        >>> # Run racing with Bradley-Terry
        >>> ctrl = control_race(burn_in=3, alpha=0.05, verbose_elim=True)
        >>> results = tune_race_win_loss(
        ...     wf, folds, param_info=param_info, grid=20,
        ...     metrics=metric_set(rmse, mae), control=ctrl
        ... )
        >>>
        >>> # View best configurations
        >>> results.show_best('rmse', n=5)

    References:
        Kuhn, M. (2014). "Futility Analysis in the Cross-Validation of Machine
        Learning Models." arXiv:1405.6974.

        Bradley, R. A., & Terry, M. E. (1952). "Rank Analysis of Incomplete
        Block Designs: I. The Method of Paired Comparisons." Biometrika, 39(3/4).
    """
    # Initialize control
    if control is None:
        control = control_race()
    seed = check_race_seed(seed)

    # Validate inputs
    n_resamples = len(resamples)
    if n_resamples <= control.burn_in:
        raise ValueError(
            f"Number of resamples ({n_resamples}) must be greater than "
            f"burn_in ({control.burn_in}): racing needs at least "
            f"{control.burn_in + 1} resamples. Use more resamples"
            + (
                f", or lower burn_in via control_race(burn_in=...) to at most "
                f"{n_resamples - 1}."
                if n_resamples >= 2
                else "."
            )
        )

    # Randomize resample order if requested
    if control.randomize:
        resamples = randomize_resamples(resamples, seed=seed)

    # Initialize with burn-in resamples
    burn_in_resamples = restore_rset(resamples, list(range(control.burn_in)))

    if control.verbose_elim:
        print(f"ℹ Evaluating all configurations on {control.burn_in} burn-in resamples...")

    # Evaluate all configs on burn-in resamples
    results = tune_grid(
        workflow=workflow,
        resamples=burn_in_resamples,
        grid=grid,
        metrics=metrics,
        param_info=param_info,
        control={"save_pred": control.save_pred},
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # Determine optimization metric
    if results.metrics.empty:
        raise ValueError("No metrics calculated - check workflow and data")

    if "metric" in results.metrics.columns:
        # Long format
        metric_names = results.metrics["metric"].unique()
        opt_metric_name = metric_names[0]
    else:
        # Wide format - use first metric column
        metric_cols = [
            c for c in results.metrics.columns if c not in [".config", ".resample", "id"]
        ]
        opt_metric_name = metric_cols[0]

    # Determine if maximizing or minimizing from metric properties
    maximize = _is_maximize_metric(opt_metric_name)

    if control.verbose_elim:
        direction = "maximizing" if maximize else "minimizing"
        print(f"ℹ Optimizing metric: {opt_metric_name} ({direction})")

    # Track history
    n_grid = len(results.grid)
    num_ties = 0

    # L-W4: initialize last_filter_results so the post-loop summary can
    # never raise NameError if the loop skipped (defensive, paired with
    # the burn_in > n_resamples - 1 guard earlier in the function).
    last_filter_results = None

    # Racing loop - iterate through remaining resamples
    for resample_idx in range(control.burn_in, n_resamples):
        # Filter current results with Bradley-Terry
        filter_results = filter_parameters_bt(
            results, alpha=control.alpha, metric_name=opt_metric_name, eval_time=eval_time
        )
        last_filter_results = filter_results

        # Check for ties
        n_passing = filter_results["pass"].sum()

        if n_passing == 2:
            num_ties += 1
        else:
            num_ties = 0  # Reset tie counter

        # Determine which configs to continue evaluating
        passing_configs = filter_results[filter_results["pass"]]

        if control.verbose_elim:
            n_eliminated = n_grid - len(passing_configs)
            if n_eliminated > 0:
                print(
                    f"✓ Resample {resample_idx + 1}/{n_resamples}: "
                    f"Eliminated {n_eliminated} configs, "
                    f"{len(passing_configs)} remaining"
                )

        # Check if we can stop early
        if len(passing_configs) == 1:
            if control.verbose_elim:
                print(f"✓ Racing complete: 1 configuration remaining")

            # Evaluate final config on all remaining resamples
            final_config = passing_configs[".config"].iloc[0]
            final_grid = results.grid[results.grid[".config"] == final_config]

            remaining_resamples = restore_rset(resamples, list(range(resample_idx, n_resamples)))

            final_results = tune_grid(
                workflow=workflow,
                resamples=remaining_resamples,
                grid=final_grid,
                metrics=metrics,
                param_info=None,
                control={"save_pred": control.save_pred},
                n_jobs=n_jobs,
                verbose=verbose,
                # The first fold of remaining_resamples is the true resample at
                # position resample_idx; offset so each fold's .resample label stays
                # unique. The win/loss dict keys per-resample results by this label, so
                # colliding labels would silently overwrite earlier resamples' records.
                fold_offset=resample_idx,
            )

            # Combine with existing results
            results = _combine_results(results, final_results)
            break

        # Extract grid for passing configs
        new_grid = results.grid[results.grid[".config"].isin(passing_configs[".config"])]

        # Evaluate passing configs on next resample
        next_resample = restore_rset(resamples, [resample_idx])

        next_results = tune_grid(
            workflow=workflow,
            resamples=next_resample,
            grid=new_grid,
            metrics=metrics,
            param_info=None,
            control={"save_pred": control.save_pred},
            n_jobs=n_jobs,
            verbose=verbose,
            # This single fold is the true resample at position resample_idx. Without
            # the offset tune_grid re-labels it Fold01, so each post-burn-in resample
            # would overwrite the prior one in the win/loss-by-resample tally. The
            # offset gives it its real, unique label Fold{resample_idx+1}.
            fold_offset=resample_idx,
        )

        # Combine results
        results = _combine_results(results, next_results)

        # Tie-breaking: if stuck with 2 configs for too long, keep both
        if n_passing == 2 and num_ties >= control.num_ties:
            if control.verbose_elim:
                print(
                    f"ℹ Tie detected for {num_ties} iterations - "
                    f"evaluating both configs on remaining resamples"
                )

            # Evaluate both on all remaining resamples
            remaining_resamples = restore_rset(
                resamples, list(range(resample_idx + 1, n_resamples))
            )

            if len(remaining_resamples) > 0:
                tie_results = tune_grid(
                    workflow=workflow,
                    resamples=remaining_resamples,
                    grid=new_grid,
                    metrics=metrics,
                    param_info=None,
                    control={"save_pred": control.save_pred},
                    n_jobs=n_jobs,
                    verbose=verbose,
                    # remaining_resamples starts at true position resample_idx + 1
                    # (the resample_idx fold was already evaluated above), so offset by
                    # resample_idx + 1 to keep every fold's win/loss key unique.
                    fold_offset=resample_idx + 1,
                )

                results = _combine_results(results, tie_results)

            break

    # L-W4: reference last_filter_results (initialized above) instead of
    # the loop-local filter_results, which is undefined on zero-iteration
    # paths.
    if control.verbose_elim and last_filter_results is not None:
        n_final = len(last_filter_results[last_filter_results["pass"]])
        print(f"✓ Racing complete: {n_final} configurations fully evaluated")

    # Add racing metadata to results
    results.method = "race_win_loss"

    return results


def _combine_results(results1: TuneResults, results2: TuneResults) -> TuneResults:
    """
    Combine two TuneResults objects.

    Args:
        results1: First results object
        results2: Second results object

    Returns:
        Combined TuneResults
    """
    # Combine metrics
    combined_metrics = pd.concat([results1.metrics, results2.metrics], ignore_index=True)

    # Combine predictions
    if not results1.predictions.empty and not results2.predictions.empty:
        combined_predictions = pd.concat(
            [results1.predictions, results2.predictions], ignore_index=True
        )
    elif not results1.predictions.empty:
        combined_predictions = results1.predictions
    else:
        combined_predictions = results2.predictions

    # Grid remains the same
    combined_grid = results1.grid

    return TuneResults(
        metrics=combined_metrics,
        predictions=combined_predictions,
        workflow=results1.workflow,
        resamples=results1.resamples,
        grid=combined_grid,
    )
