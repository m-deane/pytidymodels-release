Data Lineage & Reproducibility
================================

.. note::

   New page added 2026-08-10. ``py_hardhat.lineage`` had zero documentation
   anywhere in ``docs/``, ``textbook-site/``, or ``textbook/textbook/``
   before this pass — this genuinely new topic (a Layer-1/``py_hardhat``
   reproducibility concern, distinct from any existing chapter) warranted a
   new page rather than a cramped subsection of an unrelated one.

Why Lineage Snapshots
----------------------

A model fit is only as reproducible as the data it was trained on. If
``train_data`` is re-queried from a live source (a database, an API, a file
that gets overwritten) between when a model was fit and when someone tries
to reproduce the result, there is no way to prove — after the fact — that
the "same" data was actually used. ``py_hardhat.lineage`` closes that gap
with three functions:

* :func:`~py_hardhat.lineage.snapshot_dataset` — writes an immutable,
  timestamped, content-hashed copy of a DataFrame to disk (parquet + a JSON
  sidecar).
* :func:`~py_hardhat.lineage.load_snapshot` — reloads a snapshot by name and
  version (or ``"latest"``), and **verifies** the reloaded content's hash
  against the one recorded at snapshot time, raising ``ValueError`` on any
  mismatch.
* :func:`~py_hardhat.lineage.list_snapshots` — lists every recorded version
  of a named dataset, oldest first.

This is **not** a cross-validation mechanism. It is distinct from
``py_backtest``'s "vintage" concept (:class:`~py_backtest.VintageCV`), which
selects point-in-time data for CV folds during model evaluation. A lineage
snapshot is an immutable, on-disk audit record of a dataset at one moment
in time — independent of any resampling scheme, and useful even for a
single, non-time-series fit.

Basic Usage
-----------

.. code-block:: python

   import pandas as pd
   from py_hardhat import snapshot_dataset, load_snapshot, list_snapshots

   train_data = pd.DataFrame({"x1": [1, 2, 3], "y": [10, 20, 30]})

   # Write a snapshot before fitting -- name is a logical dataset identifier;
   # snapshots of the same name are versioned together under snapshot_dir/name/
   info = snapshot_dataset(train_data, "sales_train", snapshot_dir=".snapshots")
   print(info.version)       # e.g. '20260810T160757294300_5962032960ca'
   print(info.content_hash)  # sha256 of the DataFrame's values + column names

   # ... later, in a different process/session ...
   list_snapshots("sales_train", snapshot_dir=".snapshots")
   # DataFrame: [name, version, content_hash, timestamp, n_rows, n_cols, columns, dtypes, parquet_file]

   # Reload the most recent snapshot (hash re-verified automatically)
   reloaded = load_snapshot("sales_train", snapshot_dir=".snapshots")

   # Or a specific historical version
   reloaded_v1 = load_snapshot("sales_train", version=info.version, snapshot_dir=".snapshots")

Recommended Pattern: Snapshot Before Fit
-------------------------------------------

.. code-block:: python

   from py_hardhat import snapshot_dataset
   from py_workflows import workflow
   from py_parsnip import linear_reg

   # 1. Snapshot the exact data about to be used for training
   info = snapshot_dataset(train_data, "sales_train_20260810", snapshot_dir=".snapshots")

   # 2. Fit as normal
   fit = (
       workflow()
       .add_formula("y ~ x1 + x2")
       .add_model(linear_reg())
       .fit(train_data)
   )

   # 3. Persist info.version (or info.content_hash) alongside the fitted
   #    model -- e.g. as an MLflow run tag, or in your own metadata store --
   #    so "which exact data produced this model?" is answerable later:
   #    load_snapshot("sales_train_20260810", version=info.version) reproduces it.

Corruption / Tampering Detection
-----------------------------------

``load_snapshot()`` recomputes the content hash of the reloaded parquet file
and compares it to the hash recorded in the sidecar JSON at snapshot time.
If the file was replaced with different-but-validly-formed data (e.g. an
accidental re-run overwrote it), the hash mismatch raises ``ValueError``
rather than silently returning altered data. (If the file's *bytes* are
corrupted badly enough to break the Parquet format itself, pandas/pyarrow
raise their own parse error, e.g. ``pyarrow.lib.ArrowInvalid``, before the
hash check ever runs — verified 2026-08-10 by testing both failure modes
directly. Either way, ``load_snapshot()`` never returns silently-altered
data.)

.. code-block:: python

   from py_hardhat import load_snapshot

   try:
       data = load_snapshot("sales_train", snapshot_dir=".snapshots")
   except ValueError as e:
       print(f"Snapshot integrity check failed: {e}")

A dataset name with no snapshots at all raises ``FileNotFoundError`` instead
(distinguishing "never snapshotted" from "snapshotted but corrupted").

See Also
--------

* :doc:`../api/hardhat` — full parameter reference for
  ``snapshot_dataset()``/``load_snapshot()``/``list_snapshots()`` and
  ``SnapshotInfo``
* :doc:`mlflow_tracking` — MLflow run tags are a natural place to record a
  snapshot's ``version``/``content_hash`` alongside a logged model
* :doc:`quickstart` — ``read_sql()`` for pulling a DataFrame out of a
  database in the first place, before snapshotting it
