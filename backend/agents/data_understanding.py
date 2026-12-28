"""Phase 5: Data Understanding Agent node.

Inspects the uploaded dataset using Phase 2 tools (zero LLM guessing) so every
downstream agent sees verified column names, types, date columns, and quality risks.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from backend.tools.data_quality import format_context_for_llm, generate_data_quality_report
from backend.workflows.state import AnalystState


def data_understanding_node(state: AnalystState) -> dict[str, Any]:
    """Profile the active DataFrame and append verified metadata to graph state."""
    start = time.perf_counter()
    df: pd.DataFrame = state["df"]
    dataset_name = state.get("dataset_name", "dataset")

    report = generate_data_quality_report(df)

    # Collect compact sample values for low-cardinality categorical columns
    # so Supervisor & SQL generation use exact spellings (e.g., "Maharashtra").
    categorical_values: dict[str, list[str]] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col].dtype) or col in report.datetime_columns:
            continue
        uniq = df[col].dropna().astype(str).unique().tolist()
        if 1 <= len(uniq) <= 20:
            categorical_values[str(col)] = sorted(uniq)

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    context_text = format_context_for_llm(
        report=report,
        dataset_name=dataset_name,
        df=df,
        include_sample_rows=True,
        max_sample_rows=3,
    )

    latency_ms = int((time.perf_counter() - start) * 1000)
    log_entry = {
        "agent": "Data Understanding Agent",
        "tool": "tools.data_quality.generate_data_quality_report",
        "status": "ok",
        "summary": (
            f"Profiled {report.overview['rows']} rows × {report.overview['columns']} cols, "
            f"quality={report.quality_score}/100, "
            f"duplicates={report.duplicate_count}, "
            f"dates={report.datetime_columns}"
        ),
        "latency_ms": str(latency_ms),
    }

    return {
        "data_understanding": {
            "report": report,
            "context_text": context_text,
            "columns": [str(c) for c in df.columns],
            "numeric_columns": [str(c) for c in numeric_columns],
            "datetime_columns": report.datetime_columns,
            "categorical_values": categorical_values,
            "duplicate_count": report.duplicate_count,
            "quality_score": report.quality_score,
        },
        "execution_log": [*state.get("execution_log", []), log_entry],
    }
