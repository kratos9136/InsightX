"""Phase 5: Data Analysis Agent node.

Executes validated Pandas tools AND safe read-only DuckDB SQL queries (with one
automatic SQL self-correction retry if DuckDB reports a syntax/column error).
"""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd

from backend.services.llm_service import LLMServiceError, generate_text
from backend.tools.pandas_tools import (
    compare_latest_period_drivers,
    compare_time_periods,
    group_and_aggregate,
    summarize_numeric_kpi,
)
from backend.tools.sql_tools import SQLValidationError, run_safe_sql
from backend.utils.logger import get_logger
from backend.workflows.state import AnalystState

logger = get_logger(__name__)

SQL_SYSTEM_PROMPT = """You are a senior analytics engineer writing DuckDB SQL.
The dataset is registered as a single read-only table named `data`.

STRICT RULES:
1. Output ONLY a single valid read-only SELECT or WITH SQL query.
2. Do NOT include markdown fences, comments (-- or /* */), or explanations.
3. NEVER use DROP, DELETE, INSERT, UPDATE, ALTER, CREATE, COPY, ATTACH, or file paths.
4. Use ONLY the exact column names and string values listed in the prompt.
5. Limit output to at most 25 rows when returning detail rows.
"""


def _clean_sql_output(raw: str) -> str:
    """Strip accidental markdown code fences around LLM-generated SQL."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _generate_and_run_sql(
    df: pd.DataFrame,
    question: str,
    du: dict[str, Any],
    plan: dict[str, Any],
) -> tuple[str, pd.DataFrame | None, str]:
    """Generate a DuckDB SELECT query, validate read-only safety, execute, and retry once on error."""
    base_prompt = (
        f"USER QUESTION: {question}\n"
        f"TABLE NAME: data\n"
        f"COLUMNS & DTYPES:\n{du.get('report').column_profile[['Column', 'Data Type', 'Semantic Role']].to_string(index=False)}\n"
        f"DATETIME COLUMNS: {du.get('datetime_columns', [])}\n"
        f"CATEGORICAL VALUES: {du.get('categorical_values', {})}\n"
        f"PLAN HINT: intent={plan.get('intent')}, metric={plan.get('metric_column')}, "
        f"filter={plan.get('filter_column')}={plan.get('filter_value')}\n"
        "Write one DuckDB SELECT query on table `data` that directly gathers evidence for the question."
    )

    last_sql = ""
    last_error = ""
    for attempt in range(2):
        prompt = (
            base_prompt
            if attempt == 0
            else (
                f"{base_prompt}\n\nPREVIOUS SQL FAILED:\n{last_sql}\n"
                f"ERROR: {last_error}\nFix the SQL query and return ONLY the corrected SELECT query."
            )
        )
        try:
            resp = generate_text(prompt=prompt, system_instruction=SQL_SYSTEM_PROMPT, temperature=0.0)
            candidate_sql = _clean_sql_output(resp.text)
            last_sql = candidate_sql
            sql_res = run_safe_sql(df, candidate_sql, engine="duckdb")
            return sql_res.sql, sql_res.result_df, ""
        except (SQLValidationError, LLMServiceError, RuntimeError) as exc:
            last_error = str(exc)
            logger.warning("SQL attempt %d failed: %s", attempt + 1, last_error)

    return last_sql, None, last_error


def data_analysis_node(state: AnalystState) -> dict[str, Any]:
    """Run predefined Pandas tools and validated read-only SQL to gather hard evidence."""
    start = time.perf_counter()
    df: pd.DataFrame = state["df"]
    question = state["question"]
    du = state.get("data_understanding", {})
    plan = state.get("plan", {})

    logs = list(state.get("execution_log", []))
    errors = list(state.get("errors", []))
    tables: dict[str, pd.DataFrame] = {}
    summary_parts: list[str] = []

    metric = plan.get("metric_column", "")
    date_col = plan.get("date_column", "")
    filter_col = plan.get("filter_column", "")
    filter_val = plan.get("filter_value", "")
    group_by = plan.get("group_by", "")
    intent = plan.get("intent", "kpi_summary")

    filters = {filter_col: filter_val} if filter_col and filter_val else None

    # 1. KPI Summary via Pandas tool
    if metric:
        try:
            kpi = summarize_numeric_kpi(df, metric, filters=filters)
            summary_parts.append(f"KPI SUMMARY ({metric}, filters={filters or 'None'}): {kpi}")
            logs.append(
                {
                    "agent": "Data Analysis Agent",
                    "tool": "tools.pandas_tools.summarize_numeric_kpi",
                    "status": "ok",
                    "summary": f"Computed {metric} stats ({kpi.get('row_count', 0)} matching rows)",
                    "latency_ms": "0",
                }
            )
        except ValueError as exc:
            errors.append(f"KPI summary error: {exc}")

    # 2. Month-over-month driver breakdown when analyzing change/decline/increase
    if intent == "driver_analysis" and metric and date_col:
        try:
            t0 = time.perf_counter()
            period_df = compare_time_periods(df, date_col, metric, filters=filters, freq="M", agg="sum")
            tables["Monthly Trend"] = period_df
            summary_parts.append(f"\nMONTHLY TREND ({metric}, filters={filters or 'None'}):\n{period_df.to_string(index=False)}")

            drivers = compare_latest_period_drivers(df, date_col, metric, filters=filters)
            if "error" not in drivers:
                summary_parts.append(
                    f"\nLATEST MONTH CHANGE: {drivers['prev_month']} ({drivers['prev_total']:,.2f}) -> "
                    f"{drivers['curr_month']} ({drivers['curr_total']:,.2f}) | "
                    f"change={drivers['abs_change']:+,.2f} ({drivers['pct_change']:+.2f}%)"
                )
                if drivers.get("deduplicated_check"):
                    dd = drivers["deduplicated_check"]
                    summary_parts.append(
                        f"DEDUPLICATED CHECK ({dd['duplicate_rows_in_slice']} duplicate row(s) in slice): "
                        f"{dd['dedup_prev_total']:,.2f} -> {dd['dedup_curr_total']:,.2f} "
                        f"({dd['dedup_abs_change']:+,.2f}, {dd['dedup_pct_change']:+.2f}%)"
                    )

                num_drv = drivers.get("numeric_drivers")
                if isinstance(num_drv, pd.DataFrame) and not num_drv.empty:
                    tables["Numeric Driver Comparison"] = num_drv
                    summary_parts.append(f"\nNUMERIC DRIVERS (mean & sum change):\n{num_drv.to_string(index=False)}")

                for dim, comp_df in drivers.get("dimension_breakdowns", {}).items():
                    tables[f"Breakdown by {dim}"] = comp_df
                    summary_parts.append(f"\nBREAKDOWN BY {dim}:\n{comp_df.to_string(index=False)}")

                logs.append(
                    {
                        "agent": "Data Analysis Agent",
                        "tool": "tools.pandas_tools.compare_latest_period_drivers",
                        "status": "ok",
                        "summary": (
                            f"{drivers['prev_month']} -> {drivers['curr_month']}: "
                            f"{drivers['pct_change']:+.2f}% ({len(drivers.get('dimension_breakdowns', {}))} dimensions)"
                        ),
                        "latency_ms": str(int((time.perf_counter() - t0) * 1000)),
                    }
                )
        except Exception as exc:
            errors.append(f"Driver analysis error: {exc}")

    # 3. Group-by aggregation via Pandas when helpful
    if group_by and metric and group_by != filter_col:
        try:
            grouped = group_and_aggregate(df, group_by, metric, agg="sum", filters=filters, top_n=10)
            tables[f"{metric} by {group_by}"] = grouped
            summary_parts.append(f"\nGROUP BY {group_by} (sum of {metric}):\n{grouped.to_string(index=False)}")
        except ValueError as exc:
            errors.append(f"Group-by error: {exc}")

    # 4. Natural-language -> read-only DuckDB SQL tool call (with 1 auto-retry)
    sql_executed = ""
    sql_error = ""
    if plan.get("use_sql", True):
        t0 = time.perf_counter()
        sql_executed, sql_df, sql_error = _generate_and_run_sql(df, question, du, plan)
        sql_ms = int((time.perf_counter() - t0) * 1000)
        if sql_df is not None:
            tables["SQL Query Result (DuckDB)"] = sql_df
            summary_parts.append(
                f"\nDUCKDB SQL EXECUTED:\n{sql_executed}\n\nSQL RESULT ({len(sql_df)} rows):\n{sql_df.head(25).to_string(index=False)}"
            )
            logs.append(
                {
                    "agent": "Data Analysis Agent",
                    "tool": "tools.sql_tools.run_safe_sql (DuckDB)",
                    "status": "ok",
                    "summary": f"Validated read-only SQL returned {len(sql_df)} row(s)",
                    "latency_ms": str(sql_ms),
                }
            )
        else:
            errors.append(f"SQL tool failed: {sql_error}")
            logs.append(
                {
                    "agent": "Data Analysis Agent",
                    "tool": "tools.sql_tools.run_safe_sql (DuckDB)",
                    "status": "error",
                    "summary": sql_error[:140],
                    "latency_ms": str(sql_ms),
                }
            )

    total_ms = int((time.perf_counter() - start) * 1000)
    logger.info("Data Analysis Agent completed in %d ms (%d tables).", total_ms, len(tables))

    return {
        "analysis_summary": "\n".join(summary_parts).strip(),
        "analysis_tables": tables,
        "sql_executed": sql_executed,
        "sql_error": sql_error,
        "errors": errors,
        "execution_log": logs,
    }
