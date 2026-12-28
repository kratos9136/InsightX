"""Phase 5: Shared LangGraph state definition for InsightX agents."""

from __future__ import annotations

from typing import Any, Sequence, TypedDict

import pandas as pd


class AnalystState(TypedDict, total=False):
    """Shared memory passed between every node in the LangGraph workflow."""

    # Input context
    question: str
    dataset_name: str
    df: pd.DataFrame
    chat_history: Sequence[dict[str, str]]

    # Supervisor plan
    plan: dict[str, Any]
    needs_ml: bool
    ml_task: str  # "none" | "anomaly" | "forecast" | "drivers"

    # Outputs from specialized agents
    data_understanding: dict[str, Any]
    analysis_summary: str
    analysis_tables: dict[str, pd.DataFrame]
    sql_executed: str
    sql_error: str
    ml_results: dict[str, Any]
    charts: list[dict[str, Any]]
    pdf_charts: list[dict[str, Any]]

    # Final synthesized business response & validation audit
    final_answer: str
    llm_meta: str
    validation_report: dict[str, Any]

    # Observability & safety
    execution_log: list[dict[str, str]]
    errors: list[str]
