"""Unit tests for Phase 4 read-only SQL security validator and DuckDB/SQLite engines."""

import pytest

from backend.tools.data_loader import load_sample_dataset
from backend.tools.sql_tools import SQLValidationError, run_safe_sql, validate_read_only_sql


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE data",
        "DELETE FROM data WHERE 1=1",
        "UPDATE data SET revenue = 0",
        "INSERT INTO data VALUES (1)",
        "ALTER TABLE data ADD COLUMN x INT",
        "CREATE TABLE hack AS SELECT 1",
        "SELECT * FROM data; DROP TABLE data",
        "SELECT * FROM data -- comment",
        "SELECT * FROM /* comment */ data",
        "SELECT * FROM read_csv_auto('sales.csv')",
        "SELECT * FROM 'secret.csv'",
        "COPY data TO 'out.csv'",
    ],
)
def test_blocks_unsafe_sql(bad_sql):
    with pytest.raises(SQLValidationError):
        validate_read_only_sql(bad_sql)


def test_duckdb_and_sqlite_return_matching_results():
    df = load_sample_dataset().df
    sql = "SELECT state, ROUND(SUM(revenue), 2) AS total_rev FROM data GROUP BY state ORDER BY total_rev DESC"

    duck = run_safe_sql(df, sql, engine="duckdb")
    sqlt = run_safe_sql(df, sql, engine="sqlite")

    assert duck.row_count == 5
    assert sqlt.row_count == 5
    assert duck.result_df.iloc[0]["state"] == sqlt.result_df.iloc[0]["state"]
    assert duck.result_df.iloc[0]["total_rev"] == pytest.approx(sqlt.result_df.iloc[0]["total_rev"])


def test_allows_cte_with_query():
    df = load_sample_dataset().df
    sql = "WITH totals AS (SELECT state, SUM(revenue) AS rev FROM data GROUP BY state) SELECT * FROM totals ORDER BY rev DESC"
    res = run_safe_sql(df, sql, engine="duckdb")
    assert res.row_count == 5
