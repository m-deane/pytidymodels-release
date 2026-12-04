"""
py_hardhat.io: SQL/DuckDB ingestion connector

Thin, documented entry point that runs a user-supplied SQL query (joins,
CTEs, etc. all included) against either a DuckDB connection/file or a
SQLAlchemy-style connection, and returns a plain pandas.DataFrame ready
to hand to mold(). This is not a new query engine -- it is one line of
glue (duckdb's own ``.sql(query).df()`` or ``pandas.read_sql``) wrapped
as a documented, tested function so callers don't have to know that
duckdb/pandas.read_sql exist and how to wire them.

duckdb is an optional dependency (extra ``sql``: ``pip install
"py-tidymodels[sql]"``). Import is guarded so the rest of py_hardhat
works without it installed; engine="duckdb" raises a clear ImportError
if it's missing.
"""

from typing import Any, Optional, Union

import pandas as pd

try:
    import duckdb as _duckdb
except ImportError:
    _duckdb = None


def read_sql(
    query: str,
    connection_or_path: Optional[Union[str, Any]] = None,
    engine: str = "duckdb",
) -> pd.DataFrame:
    """
    Run a SQL query and return a plain pandas DataFrame ready for mold().

    Args:
        query: SQL query string. Supports joins, CTEs, and any SQL the
            underlying engine accepts.
        connection_or_path:
            - engine="duckdb": a ``duckdb.DuckDBPyConnection``, a path to a
              ``.duckdb`` file, or None for an ephemeral in-memory connection
              (created and closed for this call only).
            - engine="sqlalchemy": a SQLAlchemy Engine/Connection (or any
              DBAPI2 connection accepted by ``pandas.read_sql``). Required
              (cannot be None).
        engine: "duckdb" (default) or "sqlalchemy".

    Returns:
        pandas.DataFrame with the query result, ready for ``mold(formula, df)``.

    Raises:
        ImportError: engine="duckdb" but the duckdb package is not installed.
        ValueError: engine is not one of "duckdb"/"sqlalchemy", or
            engine="sqlalchemy" was called with connection_or_path=None.

    Example:
        >>> import duckdb
        >>> con = duckdb.connect(":memory:")
        >>> con.execute(
        ...     "CREATE TABLE orders AS SELECT * FROM "
        ...     "(VALUES (1, 100.0, 'A'), (2, 200.0, 'B')) AS t(id, amount, region)"
        ... )
        >>> df = read_sql("SELECT * FROM orders", con)
        >>> molded = mold("amount ~ id", df)

        >>> # Query a DuckDB file directly, with a join, no connection needed
        >>> df = read_sql(
        ...     "SELECT o.*, c.region FROM orders o JOIN customers c USING (customer_id)",
        ...     "warehouse.duckdb",
        ... )

        >>> # Via a SQLAlchemy engine
        >>> from sqlalchemy import create_engine
        >>> eng = create_engine("postgresql://user:pass@host/db")
        >>> df = read_sql("SELECT * FROM sales", eng, engine="sqlalchemy")
    """
    if engine == "duckdb":
        return _read_sql_duckdb(query, connection_or_path)
    elif engine == "sqlalchemy":
        if connection_or_path is None:
            raise ValueError(
                "engine='sqlalchemy' requires connection_or_path to be a "
                "SQLAlchemy Engine/Connection (or DBAPI2 connection); got None."
            )
        return pd.read_sql(query, connection_or_path)
    else:
        raise ValueError(f"Unknown engine '{engine}'. Must be 'duckdb' or 'sqlalchemy'.")


def _read_sql_duckdb(query: str, connection_or_path: Optional[Union[str, Any]]) -> pd.DataFrame:
    if _duckdb is None:
        raise ImportError(
            "duckdb is required for read_sql(engine='duckdb') but is not installed. "
            'Install it with: pip install "py-tidymodels[sql]" or pip install duckdb'
        )

    owns_connection = False
    if connection_or_path is None:
        con = _duckdb.connect(":memory:")
        owns_connection = True
    elif isinstance(connection_or_path, str):
        con = _duckdb.connect(connection_or_path)
        owns_connection = True
    else:
        con = connection_or_path

    try:
        return con.sql(query).df()
    finally:
        if owns_connection:
            con.close()
