"""Phase 4: Secure, read-only SQL validation and execution tool.

Security rules:
- Only single SELECT or WITH (CTE) statements are allowed.
- Blocks mutating, DDL, admin, comment-injection, and file-access keywords.
- Enforces a row limit when none is present to avoid runaway results.
- Uses in-memory DuckDB (with external access disabled) or SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd

from backend.services.database import DEFAULT_TABLE_NAME, SQLEngine, run_in_memory_sql
from backend.utils.logger import get_logger

logger = get_logger(__name__)

MAX_SQL_ROWS = 200

# Keywords strictly prohibited anywhere in user or LLM-generated SQL
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "truncate",
    "replace",
    "merge",
    "grant",
    "revoke",
    "attach",
    "detach",
    "copy",
    "export",
    "import",
    "pragma",
    "call",
    "execute",
    "install",
    "load",
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "glob",
    "sqlite_master",
)


class SQLValidationError(ValueError):
    """Raised when a SQL query violates read-only security rules."""


@dataclass(frozen=True)
class SQLQueryResult:
    """Structured result of a validated SQL execution."""

    sql: str
    engine: SQLEngine
    result_df: pd.DataFrame
    row_count: int
    truncated: bool


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Remove string literals so keyword checks don't false-positive on data values."""
    # Reject SQL comments outright to avoid obfuscated injection patterns
    if "--" in sql or "/*" in sql or "*/" in sql:
        raise SQLValidationError("SQL comments (-- or /* */) are not permitted.")
    # Replace single-quoted string literals with empty quotes
    return re.sub(r"'(?:''|[^'])*'", "''", sql)


def validate_read_only_sql(sql: str) -> str:
    """Validate and normalize a single read-only SELECT / WITH SQL query."""
    if not sql or not sql.strip():
        raise SQLValidationError("SQL query is empty.")

    cleaned = sql.strip()
    # Allow a single trailing semicolon, reject multiple statements
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements separated by ';' are not allowed.")

    unquoted = _strip_sql_comments_and_strings(cleaned)
    lowered = unquoted.lower()

    if not (lowered.startswith("select ") or lowered.startswith("with ")):
        raise SQLValidationError("Only read-only SELECT or WITH (CTE) queries are allowed.")

    for keyword in FORBIDDEN_KEYWORDS:
        pattern = rf"\b{re.escape(keyword)}\b"
        if re.search(pattern, lowered):
            logger.warning("Blocked forbidden SQL keyword '%s' in query.", keyword)
            raise SQLValidationError(
                f"Forbidden SQL keyword '{keyword.upper()}' detected. Only read-only queries are allowed."
            )

    # Guard against direct file references (bare or with paths) in SQL queries
    if re.search(
        r"['\"][^'\"]*\.(?:csv|xlsx|xls|parquet|json|db|sqlite)['\"]",
        cleaned,
        re.IGNORECASE,
    ):
        raise SQLValidationError("Direct file references inside SQL are not allowed. Query table `data`.")

    return cleaned


def run_safe_sql(
    df: pd.DataFrame,
    sql: str,
    engine: SQLEngine = "duckdb",
    max_rows: int = MAX_SQL_ROWS,
) -> SQLQueryResult:
    """Validate a SQL query for read-only safety and execute it against `data`."""
    safe_sql = validate_read_only_sql(sql)
    try:
        result_df = run_in_memory_sql(df, safe_sql, engine=engine, table_name=DEFAULT_TABLE_NAME)
    except Exception as exc:
        raise RuntimeError(f"SQL execution failed ({engine}): {exc}") from exc

    truncated = len(result_df) > max_rows
    if truncated:
        result_df = result_df.head(max_rows).copy()

    return SQLQueryResult(
        sql=safe_sql,
        engine=engine,
        result_df=result_df,
        row_count=len(result_df),
        truncated=truncated,
    )
