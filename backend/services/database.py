"""Phase 4: In-memory database service supporting DuckDB and SQLite.

Design principle:
Both engines run strictly in memory against a copy of the uploaded DataFrame
registered as table `data`. Neither engine touches arbitrary files on disk.
"""

from __future__ import annotations

import sqlite3
from typing import Literal

import pandas as pd

from backend.utils.logger import get_logger

logger = get_logger(__name__)

SQLEngine = Literal["duckdb", "sqlite"]
DEFAULT_TABLE_NAME = "data"


def execute_duckdb_query(df: pd.DataFrame, sql: str, table_name: str = DEFAULT_TABLE_NAME) -> pd.DataFrame:
    """Execute a pre-validated read-only SQL query against a DataFrame in DuckDB."""
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "Missing package 'duckdb'. Run: pip install -r requirements.txt"
        ) from exc

    con = duckdb.connect(database=":memory:")
    try:
        con.register(table_name, df)
        # Harden session: prevent reading arbitrary local files via DuckDB functions
        con.execute("SET enable_external_access = false;")
        result_df = con.execute(sql).fetchdf()
        logger.info("DuckDB query executed successfully (%d rows returned).", len(result_df))
        return result_df
    finally:
        con.close()


def execute_sqlite_query(df: pd.DataFrame, sql: str, table_name: str = DEFAULT_TABLE_NAME) -> pd.DataFrame:
    """Execute a pre-validated read-only SQL query against a DataFrame in SQLite."""
    con = sqlite3.connect(":memory:")
    try:
        df.to_sql(table_name, con, index=False, if_exists="replace")
        result_df = pd.read_sql_query(sql, con)
        logger.info("SQLite query executed successfully (%d rows returned).", len(result_df))
        return result_df
    finally:
        con.close()


def run_in_memory_sql(
    df: pd.DataFrame,
    sql: str,
    engine: SQLEngine = "duckdb",
    table_name: str = DEFAULT_TABLE_NAME,
) -> pd.DataFrame:
    """Dispatch a validated read-only SQL query to the chosen in-memory engine."""
    if engine == "duckdb":
        return execute_duckdb_query(df, sql, table_name=table_name)
    if engine == "sqlite":
        return execute_sqlite_query(df, sql, table_name=table_name)
    raise ValueError(f"Unsupported SQL engine '{engine}'. Use 'duckdb' or 'sqlite'.")
