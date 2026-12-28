"""Phase 7: Visualization Agent node.

Selects and generates suitable Plotly interactive charts and static PNG charts
(for PDF export) directly from the active analysis results and dataset.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from backend.tools.chart_tools import auto_generate_pdf_charts, build_plotly_chart
from backend.utils.logger import get_logger
from backend.workflows.state import AnalystState

logger = get_logger(__name__)


def visualization_node(state: AnalystState) -> dict[str, Any]:
    """Generate evidence-aligned interactive and PDF-ready charts."""
    start = time.perf_counter()
    df: pd.DataFrame = state["df"]
    plan = state.get("plan", {})
    tables = state.get("analysis_tables", {}) or {}
    ml_results = state.get("ml_results", {}) or {}

    metric = plan.get("metric_column", "")
    date_col = plan.get("date_column", "")
    filter_col = plan.get("filter_column", "")
    filter_val = plan.get("filter_value", "")
    group_by = plan.get("group_by", "")

    work_df = df.copy()
    if filter_col and filter_val and filter_col in work_df.columns:
        filtered = work_df[work_df[filter_col].astype(str).str.lower() == filter_val.lower()]
        if not filtered.empty:
            work_df = filtered

    chart_specs: list[dict[str, Any]] = []
    if metric and date_col and date_col in work_df.columns:
        try:
            fig, explanation = build_plotly_chart(
                work_df,
                chart_type="line",
                x_col=date_col,
                y_col=metric,
                title=f"{metric.title()} Trend" + (f" ({filter_val})" if filter_val else ""),
            )
            chart_specs.append({"title": fig.layout.title.text, "figure": fig, "explanation": explanation})
        except Exception as exc:
            logger.warning("Trend chart skipped: %s", exc)

    cat_col = group_by if group_by and group_by in work_df.columns else None
    if not cat_col:
        for col in work_df.columns:
            if col not in {date_col, filter_col} and not pd.api.types.is_numeric_dtype(work_df[col].dtype):
                if 2 <= work_df[col].nunique(dropna=True) <= 15:
                    cat_col = col
                    break

    if metric and cat_col:
        try:
            fig, explanation = build_plotly_chart(
                work_df,
                chart_type="bar",
                x_col=cat_col,
                y_col=metric,
                title=f"Total {metric.title()} by {cat_col.title()}" + (f" ({filter_val})" if filter_val else ""),
            )
            chart_specs.append({"title": fig.layout.title.text, "figure": fig, "explanation": explanation})
        except Exception as exc:
            logger.warning("Category bar chart skipped: %s", exc)

    # Fallback histogram when no category/date chart was created
    if not chart_specs:
        num_cols = work_df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            try:
                fig, explanation = build_plotly_chart(work_df, chart_type="histogram", x_col=num_cols[0])
                chart_specs.append({"title": fig.layout.title.text, "figure": fig, "explanation": explanation})
            except Exception as exc:
                logger.warning("Histogram skipped: %s", exc)

    pdf_charts = auto_generate_pdf_charts(
        analysis_tables=tables,
        ml_results=ml_results,
        metric_name=metric or "Metric",
    )

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "Visualization Agent built %d interactive chart(s) and %d PDF chart(s) in %d ms.",
        len(chart_specs),
        len(pdf_charts),
        latency_ms,
    )

    return {
        "charts": chart_specs,
        "pdf_charts": pdf_charts,
        "execution_log": [
            *state.get("execution_log", []),
            {
                "agent": "Visualization Agent",
                "tool": "tools.chart_tools (Plotly + Matplotlib)",
                "status": "ok",
                "summary": f"Generated {len(chart_specs)} interactive and {len(pdf_charts)} PDF chart(s)",
                "latency_ms": str(latency_ms),
            },
        ],
    }
