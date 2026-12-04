py-rsample: Resampling & Cross-Validation
===========================================

The ``py_rsample`` package provides train/test splitting and cross-validation for time series and general data.

Core Classes
------------

.. autoclass:: py_rsample.Split
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_rsample.RSplit
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_rsample.TimeSeriesCV
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

Train/Test Split
~~~~~~~~~~~~~~~~

.. autofunction:: py_rsample.initial_split

.. autofunction:: py_rsample.initial_time_split

.. autofunction:: py_rsample.training

.. autofunction:: py_rsample.testing

Cross-Validation
~~~~~~~~~~~~~~~~

.. autofunction:: py_rsample.vfold_cv

.. autofunction:: py_rsample.time_series_cv

Examples
--------

Basic Split
~~~~~~~~~~~

.. code-block:: python

   from py_rsample import initial_split, training, testing

   # Create 75/25 split
   split = initial_split(data, prop=0.75, seed=123)
   train = training(split)
   test = testing(split)

Time Series Split
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_rsample import initial_time_split

   # Absolute dates
   split = initial_time_split(
       data,
       date_column="date",
       train_start="2022-01-01",
       train_end="2023-12-01",
       test_start="2024-01-01",
       test_end="2024-06-01"
   )

   # Relative periods
   split = initial_time_split(
       data,
       date_column="date",
       train_start="start",
       train_end="start + 18 months",
       test_start="end - 6 months",
       test_end="end"
   )

K-Fold Cross-Validation
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_rsample import vfold_cv

   # Standard k-fold
   folds = vfold_cv(data, v=5, seed=123)

   # Stratified k-fold
   folds = vfold_cv(data, v=5, strata="target", seed=123)

   # Repeated k-fold
   folds = vfold_cv(data, v=5, repeats=3, seed=123)

Time Series Cross-Validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_rsample import time_series_cv

   # Rolling window CV
   folds = time_series_cv(
       data,
       date_column="date",
       initial="6 months",
       assess="1 month",
       skip="0 months",
       cumulative=False
   )

   # Expanding window CV
   folds = time_series_cv(
       data,
       date_column="date",
       initial="6 months",
       assess="1 month",
       cumulative=True
   )

Read next
---------

..
   api-read-next:start

``initial_time_split`` and ``time_series_cv`` take ``initial``, ``assess`` and ``slice_limit``.

* :doc:`Resampling <../user_guide/resampling>`
* Textbook chapter ``10-resampling-for-evaluating-performance`` (Resampling for evaluating performance)
* Textbook chapter ``91-purged-and-combinatorial-cv`` (Purged and combinatorial CV)
* Textbook chapter ``82-nested-cross-validation`` (Nested cross-validation)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   Split(data: pandas.core.frame.DataFrame, in_id: numpy.ndarray, out_id: numpy.ndarray, id: str) -> None
       Immutable split containing train/test indices. A Split represents a single train/test division of data, storing: - The original data - Training indices (in_id) - Testing indices (out_id) - Split identifier Attributes:...
   RSplit(split: py_rsample.split.Split, extra_class: Optional[str] = None, *, rsplit_class: Optional[str] = None, split_args: Optional[dict] = None)
       rsample split object for extracting training/testing data. RSplit wraps a Split to provide convenient methods for accessing training and testing DataFrames. This matches R's rsample interface. Attributes: split: Under...
   training(split: py_rsample.split.RSplit) -> pandas.core.frame.DataFrame
       Extract training data from an RSplit object. Helper function that matches R's rsample API for extracting training data from a split object. Args: split: RSplit object Returns: DataFrame with training observations Exam...
   testing(split: py_rsample.split.RSplit) -> pandas.core.frame.DataFrame
       Extract testing data from an RSplit object. Helper function that matches R's rsample API for extracting testing data from a split object. Args: split: RSplit object Returns: DataFrame with testing observations Example...
   analysis(split: py_rsample.split.RSplit) -> pandas.core.frame.DataFrame
       Extract the analysis set (rsample's ''analysis()''). On an :class:'RSplit' this is the training rows. On an initial validation split it raises: that object has training, validation, and testing roles.
   assessment(split: py_rsample.split.RSplit) -> pandas.core.frame.DataFrame
       Extract the assessment set (rsample's ''assessment()''). On an :class:'RSplit' this is the testing rows. On an initial validation split it raises: that object has training, validation, and testing roles.
   validation(split)
       Extract the validation rows from a three-way split or a validation rset split.
   initial_split(data: pandas.core.frame.DataFrame, prop: Optional[float] = None, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, date_column: Optional[str] = None, train_start: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, train_end: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, test_start: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, test_end: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>, **kwargs) -> py_rsample.split.RSplit
       Create initial chronological train/test split for time series. Supports two modes: 1. Proportion-based (prop/lag): Simple percentage split 2. Explicit dates: Specify exact date ranges for train/test Args: data: DataFr...
   initial_time_split(data: pandas.core.frame.DataFrame, prop: Optional[float] = None, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, date_column: Optional[str] = None, train_start: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, train_end: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, test_start: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, test_end: Union[str, datetime.datetime, pandas._libs.tslibs.timestamps.Timestamp, NoneType] = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>, **kwargs) -> py_rsample.split.RSplit
       Create initial chronological train/test split for time series. Supports two modes: 1. Proportion-based (prop/lag): Simple percentage split 2. Explicit dates: Specify exact date ranges for train/test Args: data: DataFr...
   initial_validation_split(data: 'pd.DataFrame', prop: 'Sequence[float]' = (0.6, 0.2), strata: 'Optional[str]' = None, breaks: 'int' = 4, pool: 'float' = 0.1, seed: 'Optional[int]' = None) -> 'InitialValidationSplit'
       Random three-way split into training, validation, and test. ''prop[0]'' is the share of rows assigned to training and ''prop[1]'' the share assigned to validation. The rest are the test set. Sampling is without replac...
   initial_validation_time_split(data: 'pd.DataFrame', prop: 'Sequence[float]' = (0.6, 0.2), date_column: 'Optional[str]' = None) -> 'InitialValidationSplit'
       Ordered three-way split: earliest rows train, then validation, then test. Matches ''rsample::initial_validation_time_split'': assignment follows current row order. It does not sort the frame. Pass ''date_column'' to r...
   InitialValidationSplit(data: 'pd.DataFrame', train_id: 'np.ndarray', val_id: 'np.ndarray', test_id: 'np.ndarray', prop: 'Tuple[float, float]', strata: 'Optional[str]' = None, breaks: 'int' = 4, pool: 'float' = 0.1, time_ordered: 'bool' = False, id: 'str' = 'split') -> None
       Random or ordered train / validation / test split. Attributes: data: Source frame. Row positions are ''iloc'' positions into this frame. train_id: Positional indices of the training rows (sorted). val_id: Positional i...
   validation_set(split: 'InitialValidationSplit') -> 'ValidationSet'
       Build the one-split rset used to tune on the validation rows. The rset's data is training rows stacked on validation rows (the test rows are left behind, as in ''rsample::validation_set''). ''training()'' on the split...
   ValidationSet(splits: 'list', id: 'str' = 'validation', prop: 'Tuple[float, float]' = (0.6, 0.2), strata: 'Optional[str]' = None, time_ordered: 'bool' = False) -> None
       One-split rset whose assessment set is the validation data. Iterable of :class:'ValSplit'. Pass it to ''fit_resamples'' or the tune functions the same way as ''vfold_cv''.
   ValSplit(split: py_rsample.split.Split, extra_class: Optional[str] = None, *, rsplit_class: Optional[str] = None, split_args: Optional[dict] = None)
       Analysis/assessment split produced by ''validation_set''. ''training()'' / ''analysis()'' return the training rows. ''testing()'' / ''assessment()'' / ''validation()'' return the validation rows. The original three-wa...
   make_splits(x: 'Union[Mapping[str, Sequence], pd.DataFrame]', data: 'Optional[pd.DataFrame]' = None, assessment: 'Optional[pd.DataFrame]' = None, split_class: 'Optional[str]' = None) -> 'RSplit'
       Build one rsplit from indices or from analysis and assessment frames. Two forms, matching ''rsample::make_splits'': * Mapping form: ''make_splits({"analysis": [...], "assessment": [...]}, data)''. Indices are 0-based...
   manual_rset(splits, ids) -> 'ManualRSet'
       Collect rsplit objects into an rset with one id per split. Args: splits: Sequence of :class:'~py_rsample.split.RSplit' (usually from ''make_splits''). A bare split is not accepted. ids: Sequence of ids, the same lengt...
   ManualRSet(splits: 'list', ids: 'list') -> None
       rset built from caller-supplied splits. Iterable of :class:'~py_rsample.split.RSplit', so ''fit_resamples'' and the tune functions accept it the same way they accept ''vfold_cv''.
   time_series_cv(data: pandas.core.frame.DataFrame, date_column: str, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, cumulative: bool = True, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, slice_limit: int = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>) -> py_rsample.time_series_cv.TimeSeriesCV
       Create time series cross-validation splits. Creates multiple chronological train/test splits for time series validation. Supports both rolling window (fixed training size) and expanding window (growing training size)....
   time_series_nested_cv(data: pandas.core.frame.DataFrame, group_col: str, date_column: str, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, cumulative: bool = True, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, slice_limit: int = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>) -> Dict[str, py_rsample.time_series_cv.TimeSeriesCV]
       Create time series cross-validation splits per group (group-aware CV). This is per-group single-level CV, not nested CV: each group gets one level of splits. For outer x inner nested cross-validation use :func:'py_rsa...
   time_series_global_cv(data: pandas.core.frame.DataFrame, group_col: str, date_column: str, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, cumulative: bool = True, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, slice_limit: int = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>) -> Dict[str, py_rsample.time_series_cv.TimeSeriesCV]
       Create time series cross-validation splits on full dataset for global modeling. This function creates CV splits on the FULL dataset (not per-group), then returns a dictionary where each group gets the same CV splits....
   TimeSeriesCV(data: pandas.core.frame.DataFrame, date_column: str, initial: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], assess: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta], skip: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, cumulative: bool = True, lag: Union[str, int, pandas._libs.tslibs.timedeltas.Timedelta] = 0, slice_limit: int = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>)
       Time series cross-validation with rolling or expanding windows. Creates multiple chronological train/test splits for time series validation. Supports both rolling window (fixed training size) and expanding window (gro...
   vfold_cv(data: pandas.core.frame.DataFrame, v: int = 10, repeats: int = 1, strata: Optional[str] = None, seed: Optional[int] = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>) -> py_rsample.vfold_cv.VFoldCV
       Create V-fold cross-validation splits. Randomly splits data into v groups (folds) for cross-validation. Each fold serves as the test set once while the remaining folds form the training set. Args: data: DataFrame to s...
   group_vfold_cv(data: pandas.core.frame.DataFrame, group_col: str, v: int = 5, seed: Optional[int] = None, target: Optional[str] = None, drop_na_target: bool = <sentinel>) -> py_rsample.vfold_cv.VFoldCV
       Create group-aware V-fold cross-validation splits. Ensures all observations from a group appear in the same fold. Uses sklearn's GroupKFold under the hood. Args: data: DataFrame to split group_col: Column defining gro...
   VFoldCV(splits: List[py_rsample.split.RSplit], v: int, stratified: bool = False, strata: Optional[str] = None) -> None
       Container for V-fold cross-validation splits. Provides k-fold cross-validation where data is randomly partitioned into v groups (folds). Each fold serves as the assessment/test set once while the remaining folds form...
   purged_cv(data: pandas.core.frame.DataFrame, date_column: Optional[str] = None, v: int = 5, purge: Union[int, str, pandas._libs.tslibs.timedeltas.Timedelta] = 0, embargo: Union[int, str, pandas._libs.tslibs.timedeltas.Timedelta] = 0, target: Optional[str] = None, drop_na_target: bool = <sentinel>) -> py_rsample.purged_cv.PurgedCV
       Create purged and embargoed blocked K-fold splits for time series. Args: data: DataFrame ordered chronologically. date_column: Datetime column (validated sorted). If None, row order is used. v: Number of contiguous te...
   PurgedCV(splits: List[py_rsample.split.RSplit], v: int, purge: int, embargo: int)
       Iterable container of purged/embargoed RSplit folds.
   combinatorial_purged_cv(data: 'pd.DataFrame', date_column: 'str', n_groups: 'int' = 6, k_test: 'int' = 2, horizon: 'int' = 0, embargo: 'int' = 0, target: 'Optional[str]' = None, drop_na_target: 'bool' = <sentinel>) -> 'CombinatorialPurgedCV'
       Purged combinatorial splits over the unique dates in ''data''. Every row sharing a date is kept together: a date is entirely in training, entirely in the test groups, or entirely in the purge/embargo gap. On a single...
   CombinatorialPurgedCV(splits: 'List[RSplit]', n_groups: 'int', k_test: 'int', horizon: 'int', embargo: 'int', test_groups: 'List[tuple[int, ...]]', path_map: 'List[dict[int, int]]')
       Iterable of purged combinatorial ''RSplit'' folds, plus the path map.
   CPCVSplit(index: 'int', test_groups: 'tuple[int, ...]', train_dates: 'pd.DatetimeIndex', test_dates: 'pd.DatetimeIndex') -> None
       One combinatorial split: ''k'' test groups plus purged training dates.
   cpcv_groups(dates: 'Union[pd.DatetimeIndex, pd.Series, np.ndarray]', n_groups: 'int') -> 'List[pd.DatetimeIndex]'
       Split sorted unique ''dates'' into ''n_groups'' contiguous, near-equal blocks.
   cpcv_splits(dates: 'Union[pd.DatetimeIndex, pd.Series, np.ndarray]', n_groups: 'int', k_test: 'int', horizon: 'int', embargo: 'int') -> 'List[CPCVSplit]'
       All ''C(N, k)'' purged and embargoed splits over a trading calendar. ''horizon'' and ''embargo'' are trading dates (positions in the sorted unique ''dates''). For a test group spanning positions ''[s, e]'' the trainin...
   cpcv_path_map(n_groups: 'int', k_test: 'int') -> 'List[dict[int, int]]'
       Assign each test group on each split to one backtest path. Returns ''phi'' dicts, one per path. Path ''p'' maps group ''g'' to the index of the split (in :func:'cpcv_splits' order) whose test block fills group ''g'' o...
   n_cpcv_paths(n_groups: 'int', k_test: 'int') -> 'int'
       Number of complete backtest paths, ''phi = k * C(N, k) / N = C(N - 1, k - 1)''.
   walk_forward_cv(data: 'pd.DataFrame', date_column: 'str', rebalance: 'Union[str, int]' = 'monthly', embargo: 'Union[int, str, pd.Timedelta]' = 0, retrain_every: 'int' = 1, min_train: 'Union[int, str, pd.Timedelta]' = 0, target: 'Optional[str]' = None, drop_na_target: 'bool' = <sentinel>) -> 'WalkForwardCV'
       Expanding walk-forward: one full cross-section per rebalance date. Training rows are every observation on dates up to the anchor cutoff. Assessment rows are every observation on the rebalance date (one symbol×date cro...
   WalkForwardCV(splits: 'List[RSplit]', rebalance: 'Union[str, int]', embargo: 'Union[int, str, pd.Timedelta]', retrain_every: 'int', min_train: 'Union[int, str, pd.Timedelta]', rebalance_dates: 'List[pd.Timestamp]', anchors: 'List[pd.Timestamp]', embargo_dates: 'Optional[int]')
       Expanding walk-forward folds, one assessment cross-section each.
   sliding_window(data: 'pd.DataFrame', *, lookback: 'Union[int, float]' = 0, assess_start: 'Union[int, float]' = 1, assess_stop: 'Union[int, float]' = 1, complete: 'bool' = True, step: 'int' = 1, skip: 'int' = 0, target: 'Optional[str]' = None, drop_na_target: 'bool' = <sentinel>) -> 'SlidingResamples'
       Slide a fixed-width row window across ''data''. The current row is always in the analysis set, plus ''lookback'' rows before it. The assessment set is rows ''assess_start'' through ''assess_stop'' after the current ro...
   sliding_index(data: 'pd.DataFrame', index: 'str', *, lookback: 'Any' = 0, assess_start: 'Any' = 1, assess_stop: 'Any' = 1, complete: 'bool' = True, step: 'int' = 1, skip: 'int' = 0, target: 'Optional[str]' = None, drop_na_target: 'bool' = <sentinel>) -> 'SlidingResamples'
       Slide relative to an index column. Analysis rows are those with index in ''[anchor - lookback, anchor]''. Assessment rows are those in ''[anchor + assess_start, anchor + assess_stop]''. Rows that share an index value...
   sliding_period(data: 'pd.DataFrame', index: 'str', period: 'str', *, lookback: 'Union[int, float]' = 0, assess_start: 'Union[int, float]' = 1, assess_stop: 'Union[int, float]' = 1, complete: 'bool' = True, step: 'int' = 1, skip: 'int' = 0, every: 'int' = 1, origin: 'Any' = None, target: 'Optional[str]' = None, drop_na_target: 'bool' = <sentinel>) -> 'SlidingResamples'
       Slide over datetime periods, one split per period group. ''period'' is one of ''year'', ''quarter'', ''month'', ''week'', ''day'', ''hour'', ''minute'', ''second'', ''millisecond''. ''every'' joins that many periods i...
   SlidingResamples(splits: 'List[RSplit]', *, kind: 'str', params: 'Dict[str, Any]')
       Iterable of ''RSplit'' objects produced by a sliding resampler. ''fit_resamples'' and the other tune loops iterate this the same way they iterate ''TimeSeriesCV''. ''audit_resamples'' treats it as a forward scheme.
   audit_resamples(splits: 'Iterable', date_column: 'Optional[str]' = None, target_horizon: 'int' = 0, *, scheme: 'Optional[str]' = None, group_column: 'Optional[str]' = None) -> 'ResampleAudit'
       Audit resampling folds for look-ahead and overlap leakage. Args: splits: Iterable of ''RSplit'' (a ''TimeSeriesCV'', ''SlidingResamples'', ''WalkForwardCV'', ''PurgedCV'', ''CombinatorialPurgedCV'', ''VFoldCV'', ''Val...
   ResampleAudit(scheme: 'str', n_folds: 'int', findings: 'List[AuditFinding]' = <factory>) -> None
       Result of :func:'audit_resamples'.
   AuditFinding(severity: 'str', code: 'str', fold: 'Optional[str]', message: 'str') -> None
       One problem found in one fold (''fold'' is None for scheme-wide findings).
   nested_resamples(data: 'pd.DataFrame', outside: 'Any', inside: 'Callable[..., Any]', *, outside_args: 'Optional[dict]' = None, inside_args: 'Optional[dict]' = None, validate: "Literal['raise', 'warn', 'off']" = 'raise', date_column: 'Optional[str]' = None) -> 'NestedResamples'
       Build a nested (outer x inner) resampling design on ''data''. Args: data: The parent frame. Its index must have unique labels. outside: An rset already built on ''data'' (''TimeSeriesCV'', ''SlidingResamples'' from ''...
   NestedResamples(data: 'pd.DataFrame', outer: 'Any', inner: 'List[Any]', outer_ids: 'List[str]', inside_spec: 'Dict[str, Any]', date_column: 'Optional[str]' = None) -> None
       An outer rset plus one inner rset per outer split, all indexed on ''data''. Attributes: data: The parent frame. Every ''in_id''/''out_id'' in ''outer'' and ''inner'' is a row position in this frame. outer: The outer r...
   NestedDesignError(message: 'str', findings: 'Optional[List[Tuple[str, str, str]]]' = None)
       Raised when a nested resampling design is unsafe or cannot be built. ''findings'' holds ''(code, offender, detail)'' tuples for every failing check.
   internal_calibration_split(x, split_args=None, *, seed=None)
       Carve an analysis set into an inner analysis set and a calibration set. ''x'' is one rsplit, or an :class:'~py_rsample.validation_split.InitialValidationSplit'. A resample collection (''vfold_cv'', ''sliding_window'',...
   InternalCalibrationSplit(split: 'Split', *, classes: 'Tuple[str, ...]', extra_class: 'Optional[str]' = None)
       Analysis/calibration split produced by ''internal_calibration_split''. ''analysis()'' / ''training()'' return the rows the model may train on. ''calibration()'' returns the rows a post-processor may fit on. ''assessme...
   calibration(x) -> 'pd.DataFrame'
       Return the calibration rows of an internal calibration split. Args: x: Result of ''internal_calibration_split''. Returns: Calibration rows, in ascending position within the inner split. Raises: TypeError: ''x'' has no...
   get_split_args(x) -> 'dict'
       Return the resample arguments ''internal_calibration_split'' consumes. On a collection this is the shared rule (''v'', ''prop'', ''lookback'', ...). On one stamped split it is that split's copy. ''manual_rset'' has no...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autofunction:: py_rsample.analysis

.. autofunction:: py_rsample.assessment

.. autofunction:: py_rsample.validation

.. autofunction:: py_rsample.initial_validation_split

.. autofunction:: py_rsample.initial_validation_time_split

.. autoclass:: py_rsample.InitialValidationSplit
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.validation_set

.. autoclass:: py_rsample.ValidationSet
   :no-members:
   :no-inherited-members:

.. autoclass:: py_rsample.ValSplit
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.make_splits

.. autofunction:: py_rsample.manual_rset

.. autoclass:: py_rsample.ManualRSet
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.time_series_nested_cv

.. autofunction:: py_rsample.time_series_global_cv

.. autofunction:: py_rsample.group_vfold_cv

.. autoclass:: py_rsample.VFoldCV
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.purged_cv

.. autoclass:: py_rsample.PurgedCV
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.combinatorial_purged_cv

.. autoclass:: py_rsample.CombinatorialPurgedCV
   :no-members:
   :no-inherited-members:

.. autoclass:: py_rsample.CPCVSplit
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.cpcv_groups

.. autofunction:: py_rsample.cpcv_splits

.. autofunction:: py_rsample.cpcv_path_map

.. autofunction:: py_rsample.n_cpcv_paths

.. autofunction:: py_rsample.walk_forward_cv

.. autoclass:: py_rsample.WalkForwardCV
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.sliding_window

.. autofunction:: py_rsample.sliding_index

.. autofunction:: py_rsample.sliding_period

.. autoclass:: py_rsample.SlidingResamples
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.audit_resamples

.. autoclass:: py_rsample.ResampleAudit
   :no-members:
   :no-inherited-members:

.. autoclass:: py_rsample.AuditFinding
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.nested_resamples

.. autoclass:: py_rsample.NestedResamples
   :no-members:
   :no-inherited-members:

.. autoexception:: py_rsample.NestedDesignError
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.internal_calibration_split

.. autoclass:: py_rsample.InternalCalibrationSplit
   :no-members:
   :no-inherited-members:

.. autofunction:: py_rsample.calibration

.. autofunction:: py_rsample.get_split_args

..
   api-autodoc-missing:end
