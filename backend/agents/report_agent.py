"""Phase 9: Report Generation Agent.

Packages an approved LangGraph analysis state into a downloadable, executive-ready
ReportLab PDF report including findings, charts, SQL, ML limits, and audit log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.tools.report_tools import generate_pdf_report_bytes, save_report_to_disk


def generate_report_from_record(
    record: dict[str, Any],
    save_to_disk: bool = False,
) -> tuple[bytes, str, Path | None]:
    """Generate a PDF report from a completed analysis record.

    Returns (pdf_bytes, suggested_filename, saved_path_or_None).
    """
    question = record.get("question", "InsightX Analysis")
    dataset_name = record.get("dataset_name", "dataset")
    final_answer = record.get("answer", "")
    details = record.get("details", {})

    pdf_bytes = generate_pdf_report_bytes(
        question=question,
        dataset_name=dataset_name,
        final_answer=final_answer,
        plan=details.get("plan"),
        quality_score=details.get("quality_score"),
        validation_report=details.get("validation_report"),
        sql_executed=details.get("sql_executed", ""),
        pdf_charts=details.get("pdf_charts"),
        execution_log=details.get("execution_log"),
        ml_results=details.get("ml_results"),
    )

    saved_path: Path | None = None
    if save_to_disk:
        saved_path = save_report_to_disk(pdf_bytes, label=f"insightx_{dataset_name}")
        suggested_name = saved_path.name
    else:
        suggested_name = "insightx_analysis_report.pdf"

    return pdf_bytes, suggested_name, saved_path
