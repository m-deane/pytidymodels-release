"""
Tests for py_hardhat.io.read_sql()

Uses a real in-memory DuckDB database with actual data and runs actual
SQL queries (including a join) -- no mocking.
"""

import os

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from py_hardhat import mold, read_sql
from py_hardhat.io import read_sql as read_sql_direct


@pytest.fixture
def duckdb_con():
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE orders AS SELECT * FROM (VALUES "
        "(1, 100.0, 10), (2, 200.0, 20), (3, 300.0, 20), (4, 400.0, 10)"
        ") AS t(order_id, amount, customer_id)"
    )
    con.execute(
        "CREATE TABLE customers AS SELECT * FROM (VALUES "
        "(10, 'north'), (20, 'south')"
        ") AS t(customer_id, region)"
    )
    yield con
    con.close()


class TestReadSqlDuckdbConnection:
    def test_simple_select(self, duckdb_con):
        df = read_sql("SELECT * FROM orders", duckdb_con)

        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["order_id", "amount", "customer_id"]
        assert len(df) == 4
        assert sorted(df["amount"].tolist()) == [100.0, 200.0, 300.0, 400.0]

    def test_join_query(self, duckdb_con):
        df = read_sql(
            "SELECT o.order_id, o.amount, c.region "
            "FROM orders o JOIN customers c USING (customer_id) "
            "ORDER BY o.order_id",
            duckdb_con,
        )

        assert list(df.columns) == ["order_id", "amount", "region"]
        assert df["region"].tolist() == ["north", "south", "south", "north"]

    def test_aggregate_query(self, duckdb_con):
        df = read_sql(
            "SELECT customer_id, SUM(amount) AS total FROM orders "
            "GROUP BY customer_id ORDER BY customer_id",
            duckdb_con,
        )

        assert df["total"].tolist() == [500.0, 500.0]

    def test_result_feeds_mold(self, duckdb_con):
        df = read_sql(
            "SELECT o.amount, o.customer_id, c.region "
            "FROM orders o JOIN customers c USING (customer_id)",
            duckdb_con,
        )

        molded = mold("amount ~ customer_id + region", df)

        assert "Intercept" in molded.predictors.columns
        assert len(molded.outcomes) == len(df)

    def test_connection_not_closed_by_read_sql(self, duckdb_con):
        read_sql("SELECT * FROM orders", duckdb_con)
        # A caller-supplied connection is not owned by read_sql and must
        # still be usable afterward.
        df_again = read_sql("SELECT * FROM orders", duckdb_con)
        assert len(df_again) == 4

    def test_default_export_matches_module_function(self, duckdb_con):
        df1 = read_sql("SELECT * FROM orders", duckdb_con)
        df2 = read_sql_direct("SELECT * FROM orders", duckdb_con)
        pd.testing.assert_frame_equal(df1, df2)


class TestReadSqlDuckdbInMemoryDefault:
    def test_none_connection_uses_ephemeral_in_memory_db(self):
        df = read_sql("SELECT 1 AS a, 2 AS b")

        assert list(df.columns) == ["a", "b"]
        assert df.iloc[0]["a"] == 1
        assert df.iloc[0]["b"] == 2

    def test_none_connection_does_not_see_other_databases(self):
        # Each None-connection call opens (and closes) its own ephemeral
        # in-memory database, so a table created in an unrelated duckdb
        # connection must not be visible through read_sql(None, ...).
        other_con = duckdb.connect(":memory:")
        other_con.execute("CREATE TABLE t AS SELECT 1 AS x")
        try:
            with pytest.raises(Exception):
                read_sql("SELECT * FROM t")
        finally:
            other_con.close()


class TestReadSqlDuckdbFilePath:
    def test_file_path_persists_and_reads_back(self, tmp_path):
        db_path = os.path.join(str(tmp_path), "warehouse.duckdb")

        con = duckdb.connect(db_path)
        con.execute("CREATE TABLE sales AS SELECT * FROM (VALUES (1, 50.0)) AS t(id, amount)")
        con.close()

        df = read_sql("SELECT * FROM sales", db_path)

        assert df["amount"].tolist() == [50.0]


class TestReadSqlSqlalchemy:
    def test_sqlalchemy_engine(self, tmp_path):
        sqlalchemy = pytest.importorskip("sqlalchemy")

        db_path = os.path.join(str(tmp_path), "test.sqlite")
        engine = sqlalchemy.create_engine(f"sqlite:///{db_path}")

        seed_df = pd.DataFrame({"id": [1, 2, 3], "value": [10.0, 20.0, 30.0]})
        seed_df.to_sql("items", engine, index=False)

        df = read_sql("SELECT * FROM items ORDER BY id", engine, engine="sqlalchemy")

        assert df["value"].tolist() == [10.0, 20.0, 30.0]

    def test_sqlalchemy_requires_connection(self):
        with pytest.raises(ValueError, match="requires connection_or_path"):
            read_sql("SELECT 1", None, engine="sqlalchemy")


class TestReadSqlErrors:
    def test_unknown_engine_raises(self, duckdb_con):
        with pytest.raises(ValueError, match="Unknown engine"):
            read_sql("SELECT * FROM orders", duckdb_con, engine="bogus")

    def test_bad_sql_raises(self, duckdb_con):
        with pytest.raises(Exception):
            read_sql("SELECT * FROM this_table_does_not_exist", duckdb_con)
