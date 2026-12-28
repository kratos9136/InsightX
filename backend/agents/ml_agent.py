"""Phase 5 & 6: Machine Learning Agent node.

Executed conditionally ONLY when the Supervisor determines ML is truly needed
(anomaly detection, forecasting, or predictive driver importance).
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from backend.tools.ml_tools import (
    analyze_driver_importance,
    detect_anomalies_isolation_forest,
    forecast_time_series,
)
from backend.utils.logger import get_logger
from backend.workflows.state import AnalystState

logger = get_logger(__name__)


def ml_agent_node(state: AnalystState) -> dict[str, Any]:
    """Run the appropriate Scikit-learn model and record metrics + limitations."""
    start = time.perf_counter()
    df: pd.DataFrame = state["df"]
    plan = state.get("plan", {})
    ml_task = state.get("ml_task", "none")

    metric = plan.get("metric_column", "")
    date_col = plan.get("date_column", "")
    filter_col = plan.get("filter_column", "")
    filter_val = plan.get("filter_value", "")
    filters = {filter_col: filter_val} if filter_col and filter_val else None

    results: dict[str, Any] = {}
    tool_name = "none"

    if ml_task == "anomaly":
        tool_name = "tools.ml_tools.detect_anomalies_isolation_forest"
        results = detect_anomalies_isolation_forest(df)
    elif ml_task == "forecast":
        tool_name = "tools.ml_tools.forecast_time_series"
        if not date_col or not metric:
            results = {"error": "Forecasting requires both a datetime column and a numeric target column."}
        else:
            # Use weekly frequency automatically when dataset spans < 6 distinct months
            months_count = pd.to_datetime(df[date_col], errors="coerce").dt.to_period("M").nunique()
            freq = "M" if months_count >= 6 else "W"
            horizon = 3 if freq == "M" else 4
            results = forecast_time_series(
                df,
                date_column=date_col,
                target_column=metric,
                freq=freq,
                horizon=horizon,
                filters=filters,
            )
    elif ml_task == "drivers":
        tool_name = "tools.ml_tools.analyze_driver_importance"
        if not metric:
            results = {"error": "Driver importance analysis requires a numeric target column."}
        else:
            results = analyze_driver_importance(df, target_column=metric)

    latency_ms = int((time.perf_counter() - start) * 1000)
    status = "error" if "error" in results else "ok"
    summary = (
        results.get("error", "")
        if status == "error"
        else f"Ran {results.get('model', ml_task)} successfully"
    )
    logger.info("ML Agent (%s) finished with status=%s in %d ms.", ml_task, status, latency_ms)

    return {
        "ml_results": results,
        "execution_log": [
            *state.get("execution_log", []),
            {
                "agent": "Machine Learning Agent",
                "tool": tool_name,
                "status": status,
                "summary": summary,
                "latency_ms": str(latency_ms),
            },
        ],
    }
