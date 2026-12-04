py-tune: Hyperparameter Tuning
================================

The ``py_tune`` package provides comprehensive hyperparameter optimization including grid search, racing methods, simulated annealing, and Bayesian optimization.

Overview
--------

**8 Tuning Methods:**

1. ``tune_grid()``: Exhaustive grid search
2. ``fit_resamples()``: Evaluate without tuning
3. ``tune_random()``: Random hyperparameter search
4. ``tune_race_anova()``: Statistical racing with ANOVA elimination
5. ``tune_race_win_loss()``: Bradley-Terry racing model
6. ``tune_sim_anneal()``: Simulated annealing optimization
7. ``tune_bayes()``: Gaussian Process Bayesian optimization
8. ``tune_genetic()``: Genetic-algorithm hyperparameter search

Core Classes
------------

.. autoclass:: py_tune.TuneResults
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_tune.RaceControl
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_tune.SimAnnealControl
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_tune.BayesControl
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

Grid Search
~~~~~~~~~~~

.. autofunction:: py_tune.tune

.. autofunction:: py_tune.tune_grid

.. autofunction:: py_tune.fit_resamples

Random Search
~~~~~~~~~~~~~

.. autofunction:: py_tune.tune_random

Random hyperparameter search. Generates a random grid via ``grid_random()`` and evaluates
it with :func:`tune_grid`. Returns :class:`TuneResults` identical to ``tune_grid`` output.

**Example:**

.. code-block:: python

   from py_tune import tune_random

   results = tune_random(
       workflow=wf,
       resamples=cv_folds,
       param_info={
           "trees": {"type": "int", "min": 50, "max": 500},
           "min_n": {"type": "int", "min": 2, "max": 20},
       },
       size=20,
       seed=42,
   )
   results.show_best(metric="rmse")

Racing Methods
~~~~~~~~~~~~~~

.. autofunction:: py_tune.tune_race_anova

.. autofunction:: py_tune.tune_race_win_loss

.. autofunction:: py_tune.control_race

Iterative Search
~~~~~~~~~~~~~~~~

.. autofunction:: py_tune.tune_sim_anneal

.. autofunction:: py_tune.tune_bayes

Grid Generation
~~~~~~~~~~~~~~~

.. autofunction:: py_tune.grid_regular

.. autofunction:: py_tune.grid_random

Finalization
~~~~~~~~~~~~

.. autofunction:: py_tune.finalize_workflow

Examples
--------

Basic Tuning
~~~~~~~~~~~~

.. code-block:: python

   from py_tune import tune, tune_grid, grid_regular, finalize_workflow
   from py_workflows import workflow
   from py_parsnip import linear_reg
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, r_squared

   # Mark parameters for tuning
   spec = linear_reg(penalty=tune(), mixture=tune())

   # Create workflow
   wf = workflow().add_formula("y ~ .").add_model(spec)

   # Create parameter grid
   grid = grid_regular({
       "penalty": {"range": (0.001, 1.0), "trans": "log"},
       "mixture": {"range": (0, 1)}
   }, levels=5)

   # Create resamples
   folds = vfold_cv(train_data, v=5)

   # Tune grid search
   results = tune_grid(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse, r_squared)
   )

Analyze Results
~~~~~~~~~~~~~~~

.. code-block:: python

   # Show best models
   best = results.show_best("rmse", n=5, maximize=False)
   print(best)

   # Select best by metric
   best_params = results.select_best("rmse", maximize=False)

   # Select by one-std-error rule
   simple_params = results.select_by_one_std_err(
       "rmse",
       maximize=False,
       metric="penalty"
   )

Finalize Workflow
~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Apply best parameters
   final_wf = finalize_workflow(wf, best_params)

   # Fit on full training data
   final_fit = final_wf.fit(train_data)

   # Evaluate on test data
   final_fit = final_fit.evaluate(test_data)
   outputs, coefs, stats = final_fit.extract_outputs()

Random Grid
~~~~~~~~~~~

.. code-block:: python

   from py_tune import grid_random

   # Random parameter sampling
   grid = grid_random({
       "penalty": {"range": (0.001, 1.0), "trans": "log"},
       "mixture": {"range": (0, 1)},
       "tree_depth": {"range": (3, 10)}
   }, size=20, seed=123)

   # Tune with random grid
   results = tune_grid(wf, resamples=folds, grid=grid, metrics=metrics)

Fit Resamples Without Tuning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_tune import fit_resamples

   # Evaluate fixed model across resamples
   spec = linear_reg()  # No tune() markers
   wf = workflow().add_formula("y ~ .").add_model(spec)

   results = fit_resamples(
       wf,
       resamples=folds,
       metrics=metric_set(rmse, mae, r_squared)
   )

   # Aggregate metrics
   mean_metrics = results.collect_metrics()

Racing with ANOVA
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_tune import tune_race_anova, control_race

   # Configure racing
   ctrl = control_race(
       burn_in=3,           # Evaluate all configs on first 3 folds
       alpha=0.05,          # Significance level for elimination
       randomize_order=True # Randomize fold order
   )

   # Run ANOVA racing
   results = tune_race_anova(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       control=ctrl
   )

   # 50-80% faster than grid search for large grids
   best = results.select_best("rmse", maximize=False)

Racing with Bradley-Terry
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_tune import tune_race_win_loss, control_race

   # Win/loss racing is more robust to outliers
   results = tune_race_win_loss(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       control=control_race(burn_in=3)
   )

Simulated Annealing
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_tune import tune_sim_anneal, SimAnnealControl

   # Configure simulated annealing
   ctrl = SimAnnealControl(
       no_improve=10,       # Stop after 10 iterations without improvement
       restart=5,           # Restart from best after 5 non-improvements
       cooling_coef=0.02    # Temperature decay rate
   )

   # Run simulated annealing
   results = tune_sim_anneal(
       wf,
       resamples=folds,
       iter=50,
       metrics=metric_set(rmse),
       control=ctrl
   )

Bayesian Optimization
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_tune import tune_bayes, BayesControl

   # Configure Bayesian optimization
   ctrl = BayesControl(
       no_improve=15,       # Stop after 15 iterations without improvement
       uncertain=5          # Explore uncertain regions
   )

   # Run Bayesian optimization (best for expensive evaluations)
   results = tune_bayes(
       wf,
       resamples=folds,
       iter=30,
       metrics=metric_set(rmse),
       control=ctrl
   )

   # Uses Gaussian Process surrogate model
   best = results.select_best("rmse", maximize=False)

Parallel Processing
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # All tuning methods support parallel processing
   results = tune_grid(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       n_jobs=-1  # Use all CPU cores
   )

   # Racing methods also support n_jobs
   results = tune_race_anova(
       wf,
       resamples=folds,
       grid=grid,
       metrics=metric_set(rmse),
       control=control_race(burn_in=3),
       n_jobs=4
   )

Read next
---------

..
   api-read-next:start

Seven tuners share one result shape. ``nested_tune`` scores the tune-then-select procedure on an outer split.

* :doc:`Tuning <../user_guide/tuning>`
* Textbook chapter ``12-model-tuning-and-overfitting`` (Model tuning and overfitting)
* Textbook chapter ``13-grid-search`` (Grid search)
* Textbook chapter ``102-nested-tuning-with-every-tuner`` (Nested tuning with every tuner)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   tune(id: Optional[str] = None) -> py_tune.tune.TuneParameter
       Mark a parameter for tuning. Args: id: Optional identifier for the parameter Returns: TuneParameter marker object Examples: >>> spec = linear_reg(penalty=tune(), mixture=tune())
   TuneParameter(id: Optional[str] = None)
       Marker for parameters to be tuned. Use tune() to mark model or recipe parameters for hyperparameter optimization. Examples: >>> from py_parsnip import linear_reg >>> from py_tune import tune >>> >>> # Mark penalty par...
   grid_regular(param_info: Dict[str, Dict[str, Any]], levels: int = 3) -> pandas.core.frame.DataFrame
       Create a regular grid of parameter values. Args: param_info: Dictionary mapping parameter names to their specifications Each spec should have 'range' or 'values' key Optionally include 'type': 'int' to convert to inte...
   grid_random(param_info: Dict[str, Dict[str, Any]], size: int = 10, seed: Optional[int] = None) -> pandas.core.frame.DataFrame
       Create a random grid of parameter values. Args: param_info: Dictionary mapping parameter names to their specifications size: Number of random combinations to generate seed: Random seed for reproducibility Returns: Dat...
   fit_resamples(workflow, resamples, metrics=None, control: Optional[Dict[str, Any]] = None, n_jobs: Optional[int] = None, verbose: bool = False, suppress_warnings: bool = False, mlflow_tracking: bool = False, mlflow_experiment_name: Optional[str] = None) -> py_tune.tune.TuneResults
       Fit a workflow to resamples without tuning. Evaluates a single workflow configuration across multiple resamples (e.g., cross-validation folds). Args: workflow: Workflow object to fit resamples: Resampling object (from...
   tune_grid(workflow, resamples, grid: Union[int, pandas.core.frame.DataFrame, NoneType] = None, metrics=None, param_info: Optional[Dict[str, Dict[str, Any]]] = None, control: Optional[Dict[str, Any]] = None, n_jobs: Optional[int] = None, verbose: bool = False, suppress_warnings: bool = False, mlflow_tracking: bool = False, mlflow_experiment_name: Optional[str] = None, fold_offset: int = 0, raise_on_all_failed: bool = True) -> py_tune.tune.TuneResults
       Tune workflow hyperparameters via grid search. Args: workflow: Workflow object with tune() placeholders resamples: Resampling object grid: Either integer (number of levels) or DataFrame of parameter combinations metri...
   tune_random(workflow, resamples, param_info: Optional[Dict[str, Dict[str, Any]]] = None, size: int = 20, metrics=None, n_jobs: Optional[int] = None, verbose: bool = False, seed: Optional[int] = None, *, n: Optional[int] = None) -> py_tune.tune.TuneResults
       Tune workflow hyperparameters with a random parameter grid. Convenience wrapper that combines ''grid_random()'' and ''tune_grid()'' into a single call. Generates ''size'' random parameter combinations and evaluates ea...
   tune_race_anova(workflow, resamples, grid: Union[int, pandas.core.frame.DataFrame, NoneType] = None, metrics: Optional[Callable] = None, param_info: Optional[Dict[str, Dict[str, Any]]] = None, eval_time: Optional[float] = None, control: Optional[py_tune.racing.RaceControl] = None, n_jobs: Optional[int] = None, verbose: bool = False, seed: Optional[int] = None) -> py_tune.tune.TuneResults
       Efficient grid search via racing with ANOVA statistical tests. Racing methods evaluate all parameter configurations on an initial set of resamples (burn-in period), then use repeated measures ANOVA to identify and eli...
   tune_race_win_loss(workflow, resamples, grid: Union[int, pandas.core.frame.DataFrame, NoneType] = None, metrics: Optional[Callable] = None, param_info: Optional[Dict[str, Dict[str, Any]]] = None, eval_time: Optional[float] = None, control: Optional[py_tune.racing.RaceControl] = None, n_jobs: Optional[int] = None, verbose: bool = False, seed: Optional[int] = None) -> py_tune.tune.TuneResults
       Efficient grid search via racing with Bradley-Terry win/loss models. Racing methods evaluate all parameter configurations on an initial set of resamples (burn-in period), then use Bradley-Terry models to estimate the...
   tune_sim_anneal(workflow: Any, resamples: Any, param_info: Optional[Dict[str, Dict[str, Any]]] = None, initial: Optional[Dict[str, Any]] = None, metrics: Optional[Callable] = None, control: Optional[py_tune.sim_anneal.SimAnnealControl] = None, n_jobs: Optional[int] = None, verbose: bool = False, seed: Optional[int] = None) -> py_tune.tune.TuneResults
       Hyperparameter tuning via simulated annealing. Sequential optimization that explores parameter space using simulated annealing. Starts from an initial configuration and iteratively generates neighbors, accepting bette...
   tune_bayes(workflow: Any, resamples: Any, param_info: Optional[Dict[str, Dict[str, Any]]] = None, metrics: Optional[Callable] = None, control: Optional[py_tune.bayes.BayesControl] = None, n_jobs: Optional[int] = None, verbose: bool = False, seed: Optional[int] = None) -> py_tune.tune.TuneResults
       Hyperparameter tuning via Bayesian optimization. Sequential optimization using Gaussian Process surrogate models and acquisition functions. Efficiently explores parameter space by balancing exploration (uncertain regi...
   TuneResults(metrics: pandas.core.frame.DataFrame = <factory>, predictions: pandas.core.frame.DataFrame = <factory>, workflow: Any = None, resamples: Any = None, grid: pandas.core.frame.DataFrame = <factory>, method: str = 'grid') -> None
       Results from hyperparameter tuning. Stores metrics, predictions, and parameter configurations from tuning. Attributes: metrics: DataFrame with performance metrics predictions: DataFrame with out-of-sample predictions...
   RaceControl(burn_in: int = 3, alpha: float = 0.05, randomize: bool = True, verbose_elim: bool = False, num_ties: int = 2, parallel_over: str = 'resamples', save_pred: bool = False, save_workflow: bool = False, pkgs: List[str] = None) -> None
       Control parameters for racing methods. Racing methods evaluate all configurations on an initial set of resamples (burn-in), then eliminate poor configurations based on statistical tests. Attributes: burn_in: Number of...
   control_race(burn_in: int = 3, alpha: float = 0.05, randomize: bool = True, verbose_elim: bool = False, num_ties: int = 2, parallel_over: str = 'resamples', save_pred: bool = False, save_workflow: bool = False) -> py_tune.racing.RaceControl
       Create racing control object. Args: burn_in: Number of initial resamples before elimination alpha: Significance level for tests randomize: Randomize resample order verbose_elim: Log elimination messages num_ties: Max...
   filter_parameters_anova(results: Any, alpha: float, metric_name: str, eval_time: Optional[float] = None) -> pandas.core.frame.DataFrame
       Filter parameter configurations using repeated measures ANOVA. Fits a mixed linear model: metric ~ config + (1|resample_id) to determine which configurations are statistically different from the best. Args: results: T...
   filter_parameters_bt(results: Any, alpha: float, metric_name: str, eval_time: Optional[float] = None) -> pandas.core.frame.DataFrame
       Filter parameter configurations using Bradley-Terry win/loss model. Computes pairwise win/loss records and fits a Bradley-Terry model to estimate "winning ability" of each configuration. Args: results: TuneResults obj...
   SimAnnealControl(initial_temp: float = 1.0, cooling_schedule: str = 'exponential', cooling_rate: float = 0.95, max_iter: int = 50, restart_after: Optional[int] = None, no_improve: int = 20, verbose: bool = False, save_pred: bool = False, save_workflow: bool = False) -> None
       Control parameters for simulated annealing. Parameters ---------- initial_temp : float Starting temperature for annealing (default: 1.0) cooling_schedule : str Cooling schedule: 'exponential', 'linear', 'logarithmic'...
   control_sim_anneal(initial_temp: float = 1.0, cooling_schedule: str = 'exponential', cooling_rate: float = 0.95, max_iter: int = 50, restart_after: Optional[int] = None, no_improve: int = 20, verbose: bool = False, save_pred: bool = False, save_workflow: bool = False) -> py_tune.sim_anneal.SimAnnealControl
       Create SimAnnealControl object with validation. Factory function for creating simulated annealing control parameters. Parameters ---------- initial_temp : float Starting temperature (default: 1.0) cooling_schedule : s...
   BayesControl(n_initial: int = 5, n_iter: int = 25, acquisition: str = 'ei', kappa: float = 2.576, xi: float = 0.01, no_improve: int = 10, verbose: bool = False, save_pred: bool = False, save_workflow: bool = False) -> None
       Control parameters for Bayesian optimization. Parameters ---------- n_initial : int Number of initial random samples (default: 5) n_iter : int Number of Bayesian optimization iterations (default: 25) acquisition : str...
   control_bayes(n_initial: int = 5, n_iter: int = 25, acquisition: str = 'ei', kappa: float = 2.576, xi: float = 0.01, no_improve: int = 10, verbose: bool = False, save_pred: bool = False, save_workflow: bool = False) -> py_tune.bayes.BayesControl
       Create BayesControl object with validation. Factory function for creating Bayesian optimization control parameters. Parameters ---------- n_initial : int Initial random samples (default: 5) n_iter : int BO iterations...
   GeneticControl(population_size: int = 50, n_generations: int = 25, crossover_rate: float = 0.8, mutation_rate: float = 0.1, mutation_scale: float = 0.2, elite_count: int = 2, selection_method: str = 'tournament', tournament_size: int = 3, crossover_method: str = 'uniform', blend_alpha: float = 0.5, no_improve: int = 10, verbose: bool = False, save_pred: bool = False, save_workflow: bool = False) -> None
       Control parameters for genetic algorithm optimization. Parameters ---------- population_size : int Number of individuals per generation (default: 50) n_generations : int Maximum number of generations (default: 25) cro...
   control_genetic(population_size: int = 50, n_generations: int = 25, crossover_rate: float = 0.8, mutation_rate: float = 0.1, mutation_scale: float = 0.2, elite_count: int = 2, selection_method: str = 'tournament', tournament_size: int = 3, crossover_method: str = 'uniform', blend_alpha: float = 0.5, no_improve: int = 10, verbose: bool = False, save_pred: bool = False, save_workflow: bool = False) -> py_tune.genetic.GeneticControl
       Create GeneticControl object with validation. Factory function for creating genetic algorithm control parameters. Parameters ---------- population_size : int Individuals per generation (default: 50) n_generations : in...
   tune_genetic(workflow: Any, resamples: Any, param_info: Optional[Dict[str, Dict[str, Any]]] = None, metrics: Optional[Callable] = None, control: Optional[py_tune.genetic.GeneticControl] = None, n_jobs: Optional[int] = None, verbose: bool = False, seed: Optional[int] = None, use_raw_evaluator: bool = False) -> py_tune.tune.TuneResults
       Hyperparameter tuning via genetic algorithm. Population-based optimization using evolutionary operators. Maintains a population of candidate configurations that evolve over generations through selection, crossover, an...
   finalize_workflow(workflow, best_params: Dict[str, Any])
       Finalize a workflow with the best parameters. Args: workflow: Original workflow with tune() placeholders best_params: Dictionary or one-row DataFrame of best parameter values. ''tune()'' ids are accepted as well as ar...
   finalize_model(x: 'Any', parameters: 'Any') -> 'ModelSpec'
       Replace ''tune()'' placeholders in a model specification. Args: x: A parsnip ''ModelSpec''. parameters: A dict or a one-row DataFrame. Keys are argument names (''penalty'') or the id passed to ''tune("id")''. Columns...
   finalize_recipe(x: 'Any', parameters: 'Any') -> 'Recipe'
       Replace ''tune()'' placeholders in recipe steps. Args: x: A ''Recipe''. parameters: A dict or a one-row DataFrame. Explicit keys use the tuning name ''recipe_{index}_{field}''. A ''tune("id")'' id or a field name that...
   fit_best(x: 'Any', parameters: 'Any' = None, metric: 'Optional[str]' = None, verbose: 'bool' = False) -> 'Any'
       Fit the workflow at the best tuning parameters on the full training data. This is the shortcut for ''select_best'' → ''finalize_workflow'' → ''workflow.fit'' on the data the resamples were drawn from (the original fra...
   tunable(x: 'Any') -> 'pd.DataFrame'
       List tunable arguments of a model spec, recipe step, recipe, or workflow. Args: x: A parsnip ''ModelSpec'', a recipe step, a ''Recipe'', or a ''Workflow''. Returns: DataFrame with columns ''name'', ''call_info'', ''so...
   add_resample_weights(rset: 'Any', weights: 'Sequence[float]') -> 'Any'
       Attach per-resample weights used when summarized tuning metrics are computed. Args: rset: An rsample object (''vfold_cv'', ''time_series_cv'', or another object with a ''splits'' sequence). weights: One non-negative w...
   calculate_resample_weights(rset: 'Any') -> 'List[float]'
       Weights proportional to each resample's analysis-set size. Larger analysis sets get a larger share. The result sums to 1. Pass it to :func:'add_resample_weights' to use it during metric aggregation. Equal sizes stay e...
   extract_resample_weights(x: 'Any') -> 'Optional[List[float]]'
       Return resample weights from an rset or from tuning results. Args: x: An rset passed through :func:'add_resample_weights', or tuning results whose ''resamples'' carry those weights. Returns: The normalized weights, or...
   last_fit(object: 'Any', *args: 'Any', split: 'Any' = None, preprocessor: 'Any' = None, metrics: 'Any' = None, control: 'Optional[Any]' = None, add_validation_set: 'bool' = False) -> 'LastFitResults'
       Fit on the analysis set and evaluate on the assessment set. Calling forms: * ''last_fit(workflow, split)'' * ''last_fit(model_spec, preprocessor, split)'' where ''preprocessor'' is a formula string or a recipe * ''las...
   control_last_fit(verbose: 'bool' = False, event_level: 'str' = 'first', allow_par: 'bool' = False) -> 'LastFitControl'
       Build a :class:'LastFitControl'. Args: verbose: Print the last-fit event after the assessment set is scored. event_level: ''"first"'' or ''"second"''. Reserved for class metrics. allow_par: Accepted and ignored. ''las...
   LastFitControl(verbose: 'bool' = False, event_level: 'str' = 'first', allow_par: 'bool' = False) -> None
       Controls for :func:'last_fit'. ''event_level'' is accepted for parity with ''control_last_fit'' (''"first"'' or ''"second"''). Regression metrics do not use it. ''allow_par'' is stored and ignored: a last fit is one s...
   LastFitResults(metrics: 'pd.DataFrame', predictions: 'pd.DataFrame', workflow: 'Any', split: 'Any', notes: 'pd.DataFrame', id: 'str' = 'train/test split', config: 'str' = 'pre0_mod0_post0', analysis_n: 'int' = 0, assessment_n: 'int' = 0) -> None
       One-split result of :func:'last_fit'. Attributes: metrics: Assessment-set metrics (''metric'', ''value'', ''.resample'', ''.config''). ''.resample'' is ''"train/test split"''. predictions: Assessment-set predictions,...
   SelectionRule(rule: "Literal['best', 'one_std_err', 'pct_loss', 'desirability']" = 'best', metric: 'Optional[str]' = None, maximize: 'Optional[bool]' = None, order_by: 'Optional[Sequence[str]]' = None, descending: 'Optional[Sequence[bool]]' = None, limit: 'Optional[float]' = None, goals: 'Optional[Any]' = None) -> None
       How to pick one parameter combination from a tuning run. Attributes: rule: ''"best"'' (:meth:'TuneResults.select_best'), ''"one_std_err"'' (:meth:'TuneResults.select_by_one_std_err'), ''"pct_loss"'' (:meth:'TuneResult...
   DesirabilityGoal(name: 'str', goal: "Literal['minimize', 'maximize']" = 'minimize', low: 'Optional[float]' = None, high: 'Optional[float]' = None, scale: 'float' = 1.0) -> None
       One goal of the ''"desirability"'' rule (desirability2's ''minimize''/''maximize''). Attributes: name: A metric name, or a tuned parameter column of the grid. goal: ''"minimize"'' or ''"maximize"''. low, high: The ram...
   select_by_desirability(results: 'TuneResults', goals: 'GoalsInput', details: 'bool' = False) -> 'Union[Dict[str, Any], pd.DataFrame]'
       Pick the candidate with the highest overall desirability. Mirrors ''desirability2::select_best_desirability()'': each goal maps a metric's per-candidate mean (or a tuned parameter's value) onto ''[0, 1]'' with a ''min...
   TUNERS <set>
       set() -> new empty set object set(iterable) -> new set object Build an unordered collection of unique elements.
   NestedFoldRecord(outer_id: 'str', completed: 'bool', selected: 'Dict[str, Any]', outer_metrics: 'pd.DataFrame', outer_predictions: 'pd.DataFrame', inner: 'Optional[TuneResults]', notes: 'pd.DataFrame', tuning_seed: 'Optional[int]', outer_fit_seed: 'Optional[int]', elapsed_s: 'float') -> None
       What happened on one outer fold. Attributes: outer_id: Id of the outer split. completed: ''False'' when tuning, selection or the outer fit failed. selected: Parameters the selection rule picked (''{}'' if the fold fai...
   NestedTuneResults(folds: 'Tuple[NestedFoldRecord, ...]', resamples: 'NestedResamples', workflow: 'Any', procedure: 'Dict[str, Any]') -> None
       Per-fold records of a nested tuning run. Attributes: folds: One :class:'NestedFoldRecord' per outer split, in outer order. resamples: The :class:'py_rsample.NestedResamples' design. workflow: The workflow that was tun...
   nested_tune(workflow, resamples: 'NestedResamples', *, tuner: 'str' = 'grid', tuner_args: 'Optional[dict]' = None, metrics=None, select: 'Optional[SelectionRule]' = None, seed: 'Optional[int]' = None, n_jobs: 'Optional[int]' = None, inner_n_jobs: 'Optional[int]' = None, on_fold_error: "Literal['record', 'raise']" = 'record', verbose: 'bool' = False) -> 'NestedTuneResults'
       Tune on every inner rset and score the selection on its outer split. Args: workflow: Unfitted workflow with at least one ''tune()'' placeholder. resamples: A :class:'py_rsample.NestedResamples' design. Its nested chec...
   nested_tune_grid(workflow, resamples, *, grid=None, param_info=None, **kw)
       Nested :func:'tune_grid'. Driver options (''metrics'', ''select'', ''seed'', ''n_jobs'', ''inner_n_jobs'', ''on_fold_error'', ''verbose'') go to :func:'nested_tune'; any other keyword goes to ''tune_grid''.
   nested_tune_random(workflow, resamples, *, param_info=None, size=20, **kw)
       Nested :func:'tune_random'; ''seed='' is the master seed.
   nested_tune_bayes(workflow, resamples, *, param_info, control=None, **kw)
       Nested :func:'tune_bayes'; ''seed='' is the master seed.
   nested_tune_race_anova(workflow, resamples, *, grid=None, param_info=None, control=None, **kw)
       Nested :func:'tune_race_anova'. Every inner rset needs more splits than ''control.burn_in''; this is checked before any fit. ''seed='' is the master seed; it also fixes the order each fold's resamples are raced in.
   nested_tune_race_win_loss(workflow, resamples, *, grid=None, param_info=None, control=None, **kw)
       Nested :func:'tune_race_win_loss'. Every inner rset needs more splits than ''control.burn_in''; this is checked before any fit. ''seed='' is the master seed; it also fixes the order each fold's resamples are raced in.
   nested_tune_sim_anneal(workflow, resamples, *, param_info, initial=None, control=None, **kw)
       Nested :func:'tune_sim_anneal'. ''initial'' is a parameter dict (py), not a count as in R; ''seed='' is the master seed.
   nested_tune_genetic(workflow, resamples, *, param_info, control=None, **kw)
       Nested :func:'tune_genetic'; ''seed='' is the master seed.
   nested_fit_resamples(workflow, resamples: 'NestedResamples', *, metrics=None, seed: 'Optional[int]' = None, n_jobs: 'Optional[int]' = None, on_fold_error: "Literal['record', 'raise']" = 'record') -> 'NestedTuneResults'
       Fit an untuned workflow on every outer split; the inner level is unused. The result has the same shape as :func:'nested_tune''s, so a tuned and an untuned workflow can be compared on the same outer splits. ''selected'...
   NestedFinalFit(workflow_fit: 'Any', selected: 'Dict[str, Any]', tuning: 'Optional[TuneResults]', tuning_seed: 'Optional[int]', fit_seed: 'Optional[int]', procedure: 'Dict[str, Any]') -> None
       The model to deploy after a nested run: the procedure replayed on all rows. Attributes: workflow_fit: The fitted, finalized ''WorkflowFit''. selected: Parameters the selection rule chose on all rows (''{}'' when nothi...
   NestedWorkflowMismatchError <type>
       The workflow handed to :func:'nested_final_fit' is not the one the nested run tuned. R: ''nestedtune_workflow_mismatch'' (''check_workflow_identity()'').
   nested_final_fit(results, workflow, data: 'Optional[pd.DataFrame]' = None, *, inside: 'Optional[Callable[..., Any]]' = None, n_jobs: 'Optional[int]' = None) -> 'NestedFinalFit'
       Fit the model to deploy: replay the nested run's procedure on all rows. The nested estimate (''results.collect_metrics()'') describes a procedure: resample by the inner spec, tune, select, fit. This runs that procedur...
   extract_procedure(x) -> 'Dict[str, Any]'
       The tuning procedure recorded on a nested run or a final fit. R: ''extract_procedure()''. Returns a copy of the ''procedure'' dict (''tuner'', ''tuner_args'', ''metrics'', ''metric_set'', ''select'', ''seed'', ''inner...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_tune.TuneParameter
   :no-members:
   :no-inherited-members:

.. autofunction:: py_tune.filter_parameters_anova

.. autofunction:: py_tune.filter_parameters_bt

.. autofunction:: py_tune.control_sim_anneal

.. autofunction:: py_tune.control_bayes

.. autoclass:: py_tune.GeneticControl
   :no-members:
   :no-inherited-members:

.. autofunction:: py_tune.control_genetic

.. autofunction:: py_tune.tune_genetic

.. autofunction:: py_tune.finalize_model

.. autofunction:: py_tune.finalize_recipe

.. autofunction:: py_tune.fit_best

.. autofunction:: py_tune.tunable

.. autofunction:: py_tune.add_resample_weights

.. autofunction:: py_tune.calculate_resample_weights

.. autofunction:: py_tune.extract_resample_weights

.. autofunction:: py_tune.last_fit

.. autofunction:: py_tune.control_last_fit

.. autoclass:: py_tune.LastFitControl
   :no-members:
   :no-inherited-members:

.. autoclass:: py_tune.LastFitResults
   :no-members:
   :no-inherited-members:

.. autoclass:: py_tune.SelectionRule
   :no-members:
   :no-inherited-members:

.. autoclass:: py_tune.DesirabilityGoal
   :no-members:
   :no-inherited-members:

.. autofunction:: py_tune.select_by_desirability

.. autoclass:: py_tune.NestedFoldRecord
   :no-members:
   :no-inherited-members:

.. autoclass:: py_tune.NestedTuneResults
   :no-members:
   :no-inherited-members:

.. autofunction:: py_tune.nested_tune

.. autofunction:: py_tune.nested_tune_grid

.. autofunction:: py_tune.nested_tune_random

.. autofunction:: py_tune.nested_tune_bayes

.. autofunction:: py_tune.nested_tune_race_anova

.. autofunction:: py_tune.nested_tune_race_win_loss

.. autofunction:: py_tune.nested_tune_sim_anneal

.. autofunction:: py_tune.nested_tune_genetic

.. autofunction:: py_tune.nested_fit_resamples

.. autoclass:: py_tune.NestedFinalFit
   :no-members:
   :no-inherited-members:

.. autoexception:: py_tune.NestedWorkflowMismatchError
   :no-members:
   :no-inherited-members:

.. autofunction:: py_tune.nested_final_fit

.. autofunction:: py_tune.extract_procedure

..
   api-autodoc-missing:end
