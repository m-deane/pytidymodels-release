py-hardhat: Data Preprocessing
================================

The ``py_hardhat`` package provides low-level data preprocessing abstraction for consistent transformations between training and prediction.

Core Classes
------------

.. autoclass:: py_hardhat.Blueprint
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_hardhat.MoldedData
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

.. autofunction:: py_hardhat.mold

.. autofunction:: py_hardhat.forge

Data Ingestion (SQL/DuckDB)
------------------------------

.. autofunction:: py_hardhat.read_sql

Runs a user-supplied SQL query (joins, CTEs, anything the engine accepts)
against a DuckDB connection/file or a SQLAlchemy-style connection and
returns a plain ``pandas.DataFrame`` ready for ``mold()``. DuckDB is an
optional dependency (extra ``sql``: ``pip install "py-tidymodels[sql]"``);
``engine="sqlalchemy"`` requires an explicit connection (cannot be ``None``).

.. code-block:: python

   import duckdb
   from py_hardhat import read_sql, mold

   con = duckdb.connect(":memory:")
   con.execute(
       "CREATE TABLE orders AS SELECT * FROM "
       "(VALUES (1, 100.0, 'A'), (2, 200.0, 'B')) AS t(id, amount, region)"
   )
   df = read_sql("SELECT * FROM orders", con)
   molded = mold("amount ~ id", df)

Data Lineage (Immutable Dataset Snapshots)
---------------------------------------------

.. autoclass:: py_hardhat.SnapshotInfo
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: py_hardhat.snapshot_dataset

.. autofunction:: py_hardhat.load_snapshot

.. autofunction:: py_hardhat.list_snapshots

``snapshot_dataset()`` writes a timestamped, content-hashed copy of a
DataFrame to disk (parquet + a JSON sidecar recording the hash, timestamp,
shape, and column names) so a later run can prove exactly which data a fit
used. ``load_snapshot()`` recomputes the content hash on reload and raises
``ValueError`` if it doesn't match the recorded one (corruption/tampering
detection). ``list_snapshots()`` lists all recorded versions of a named
dataset, oldest first. This is distinct from ``py_backtest``'s "vintage"
concept (``VintageCV``), which selects point-in-time data for CV folds —
lineage snapshots are an immutable, on-disk audit record of a dataset at a
moment in time, independent of any resampling scheme. See
:doc:`../user_guide/data_lineage` for the full guide.

.. code-block:: python

   from py_hardhat import snapshot_dataset, load_snapshot, list_snapshots

   info = snapshot_dataset(train_data, "sales_train", snapshot_dir=".snapshots")
   info.version          # e.g. '20260810T160757294300_5962032960ca'

   list_snapshots("sales_train", snapshot_dir=".snapshots")

   reloaded = load_snapshot("sales_train", snapshot_dir=".snapshots")  # "latest" by default
   reloaded_v1 = load_snapshot("sales_train", version=info.version, snapshot_dir=".snapshots")

Examples
--------

Basic Mold/Forge
~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_hardhat import mold, forge

   # Mold training data
   molded = mold("y ~ x1 + x2", train_data)

   # Access components
   X_train = molded.predictors
   y_train = molded.outcomes
   blueprint = molded.blueprint

   # Forge test data with same blueprint
   forged = forge(test_data, blueprint)
   X_test = forged.predictors

Formula Transformations
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_hardhat import mold

   # Patsy formula with interactions
   molded = mold("y ~ x1 + x2 + I(x1*x2)", train_data)

   # Polynomial features
   molded = mold("y ~ x1 + I(x1**2) + I(x1**3)", train_data)

   # Categorical encoding (automatic)
   molded = mold("y ~ x1 + category", train_data)

Categorical Handling
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_hardhat import mold, forge

   # Mold creates factor levels from training data
   molded = mold("y ~ category", train_data)
   # category has levels: ['A', 'B', 'C']

   # Forge validates test data has same levels
   forged = forge(test_data, molded.blueprint)
   # Raises error if test has unseen level 'D'

   # Missing levels get zero columns
   # If test only has ['A', 'B'], column for 'C' is added with zeros


.. figure:: api_hardhat_mold_forge.png
   :alt: Train rows, mold, blueprint, forge

   Training rows go through mold. Forge reads the blueprint mold stored.

Formula Safety
~~~~~~~~~~~~~~

Added in v1.0.2: ``py_hardhat.formula_safety`` provides validation helpers that
catch common formula mistakes before they propagate to the model.

.. code-block:: python

   from py_hardhat.formula_safety import validate_formula

   # Raises informative errors for malformed formulas
   validate_formula("y ~ x1 + x2")  # OK
   validate_formula("y ~ .")         # OK — wildcard (excludes datetime cols automatically)

Datetime columns are automatically excluded from wildcard formulas; use
explicit names to include them as ordinal-day numerics.

``mold()`` itself checks every evaluated term (``I(...)``, ``log(x)``, ``{...}``)
before formulaic runs it. Columns, constants, arithmetic, formulaic's transforms
and numpy maths (``np.log``, ``np.sqrt``, ...) are allowed; any other call,
attribute access or subscript raises ``UnsafeFormulaError`` (a ``ValueError``)
and nothing is evaluated. This covers ``ModelSpec.fit`` and ``Workflow.fit``,
which go through ``mold()``.

.. code-block:: python

   from py_hardhat import mold, allow_unsafe_formulas, UnsafeFormulaError

   mold("y ~ I(x1**2) + log(x1)", data)        # OK
   mold("y ~ x1.shift(1)", data)               # UnsafeFormulaError
   with allow_unsafe_formulas():               # opt out for a formula you wrote
       mold("y ~ x1.shift(1)", data)

``allow_unsafe_formulas()`` is a context variable: it does not reach other
threads or worker processes, so use ``n_jobs=1`` inside it. For formulas that
come from outside (a web form, an agent), keep using ``validate_formula``, which
is stricter and rejects every ``I(...)``.

Read next
---------

..
   api-read-next:start

Training rows go through ``mold``. ``forge`` applies the blueprint ``mold`` stored.

* :doc:`Core concepts <../user_guide/concepts>`
* :doc:`Data lineage <../user_guide/data_lineage>`
* Textbook chapter ``37-submodule-deep-dives`` (Submodule deep dives)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   Blueprint(formula: str, roles: Mapping[str, Tuple[str, ...]], factor_levels: Mapping[str, Tuple[Any, ...]], column_order: Tuple[str, ...], ptypes: Mapping[str, str], intercept: bool = True, indicators: str = 'traditional', model_spec: Optional[Any] = None, outcome_spec: Optional[Any] = None) -> None
       Immutable preprocessing blueprint created by mold(). Stores all metadata needed to consistently transform new data: - Formula specification - Column roles (outcome, predictor, time_index, group) - Factor levels for ca...
   TSBlueprint(formula: str, roles: Mapping[str, Tuple[str, ...]], factor_levels: Mapping[str, Tuple[Any, ...]], column_order: Tuple[str, ...], ptypes: Mapping[str, str], intercept: bool = True, indicators: str = 'traditional', model_spec: Optional[Any] = None, outcome_spec: Optional[Any] = None, date_col: Optional[str] = None, frequency: Optional[str] = None, order: Optional[Tuple[int, ...]] = None, seasonal_order: Optional[Tuple[int, ...]] = None, training_end_date: Optional[Any] = None, training_length: Optional[int] = None) -> None
       Blueprint extension for time series models. Adds time-series-specific metadata that raw-path engines need, such as date column, frequency, ARIMA orders, and training boundaries. All fields are immutable (frozen datacl...
   MoldedData(outcomes: Optional[pandas.core.frame.DataFrame], predictors: pandas.core.frame.DataFrame, blueprint: py_hardhat.blueprint.Blueprint, extras: Dict[str, Any] = <factory>) -> None
       Container for model-ready data produced by mold() or forge(). Contains separate DataFrames for outcomes and predictors, plus metadata. Attributes: outcomes: DataFrame with outcome variable(s) - None for prediction dat...
   mold(formula: str, data: pandas.core.frame.DataFrame, intercept: bool = True, indicators: str = 'traditional') -> py_hardhat.blueprint.MoldedData
       Convert formula + data into model-ready format with Blueprint. Args: formula: R-style formula string (e.g., "y ~ x1 + x2") Supports: - Dot notation: "y ~ ." (all columns except outcome) - Interactions: "y ~ x1 * x2" o...
   forge(new_data: pandas.core.frame.DataFrame, blueprint: py_hardhat.blueprint.Blueprint, outcomes: bool = False) -> py_hardhat.blueprint.MoldedData
       Apply Blueprint to new data for prediction. Args: new_data: pandas DataFrame with new data to process blueprint: Blueprint created by mold() during training outcomes: Whether to expect outcome variables in new_data (d...
   UnsafeFormulaError <type>
       A formula contains an expression that ''mold()'' refuses to evaluate. Raised by :func:'check_formula_expressions' (and so by ''mold()'', ''ModelSpec.fit'' and ''Workflow.fit'') *before* formulaic evaluates anything. S...
   allow_unsafe_formulas() -> 'Iterator[None]'
       Let ''mold()'' evaluate any formula expression inside the ''with'' block. Inside the block :func:'check_formula_expressions' is skipped, so a formula is evaluated by formulaic exactly as before the check existed -- in...
   check_formula_expressions(formula: 'str', data_columns: 'Iterable[Any]') -> 'None'
       Refuse formula terms that would run arbitrary Python when evaluated. formulaic evaluates every factor that is not a plain column lookup or a literal (''I(...)'', ''log(x)'', ''{x + 1}'', ''C(cat)'' ...) with ''eval''....
   read_sql(query: str, connection_or_path: Union[str, Any, NoneType] = None, engine: str = 'duckdb') -> pandas.core.frame.DataFrame
       Run a SQL query and return a plain pandas DataFrame ready for mold(). Args: query: SQL query string. Supports joins, CTEs, and any SQL the underlying engine accepts. connection_or_path: - engine="duckdb": a ''duckdb.D...
   SnapshotInfo(name: str, version: str, content_hash: str, timestamp: str, n_rows: int, n_cols: int, columns: List[str], parquet_path: str, sidecar_path: str) -> None
       Metadata returned by ''snapshot_dataset()'' describing the snapshot written.
   snapshot_dataset(data: pandas.core.frame.DataFrame, name: str, snapshot_dir: str = '.snapshots') -> py_hardhat.lineage.SnapshotInfo
       Write an immutable, timestamped, content-hashed copy of ''data'' to disk. Args: data: DataFrame to snapshot. name: Logical dataset name (snapshots of the same name are versioned together under ''snapshot_dir/name/'')....
   load_snapshot(name: str, version: str = 'latest', snapshot_dir: str = '.snapshots') -> pandas.core.frame.DataFrame
       Load a previously written snapshot back into a DataFrame. Verifies the reloaded content against the hash recorded at snapshot time and raises if they disagree (the parquet file was modified or corrupted since it was w...
   list_snapshots(name: str, snapshot_dir: str = '.snapshots') -> pandas.core.frame.DataFrame
       List metadata for every snapshot of ''name'', oldest first. Args: name: Logical dataset name. snapshot_dir: Root directory for all snapshots (default ".snapshots"). Returns: DataFrame with columns [name, version, cont...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_hardhat.TSBlueprint
   :no-members:
   :no-inherited-members:

.. autoexception:: py_hardhat.UnsafeFormulaError
   :no-members:
   :no-inherited-members:

.. autofunction:: py_hardhat.allow_unsafe_formulas

.. autofunction:: py_hardhat.check_formula_expressions

..
   api-autodoc-missing:end
