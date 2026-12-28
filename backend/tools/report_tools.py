"""Phase 9: Automated PDF business report generator using ReportLab.

Design principle:
Generates clean, executive-ready PDF bytes in memory and optionally saves them
strictly inside `reports/` (sanitized filename, path traversal blocked).
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.utils.config import REPORTS_DIR
from backend.utils.logger import get_logger

logger = get_logger(__name__)

BRAND_BLUE = colors.HexColor("#1E3A8A")
ACCENT_TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")


def _md_inline_to_xml(text: str) -> str:
    """Convert basic markdown bold/code to safe ReportLab Paragraph XML."""
    safe = escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", safe)
    return safe


def _sanitize_filename(name: str) -> str:
    """Strip unsafe path characters from a report filename."""
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return (base[:48] or "insightx_report") + ".pdf"


def generate_pdf_report_bytes(
    question: str,
    dataset_name: str,
    final_answer: str,
    plan: dict[str, Any] | None = None,
    quality_score: float | None = None,
    validation_report: dict[str, Any] | None = None,
    sql_executed: str = "",
    pdf_charts: list[dict[str, Any]] | None = None,
    execution_log: list[dict[str, str]] | None = None,
    ml_results: dict[str, Any] | None = None,
) -> bytes:
    """Build a polished executive PDF report and return its raw bytes."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="InsightX Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IXTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=BRAND_BLUE,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "IXSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=TEXT_MUTED,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "IXH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=BRAND_BLUE,
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "IXBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=TEXT_DARK,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "IXBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
    )
    code_style = ParagraphStyle(
        "IXCode",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
        backColor=LIGHT_BG,
        leftIndent=6,
        rightIndent=6,
        spaceBefore=4,
        spaceAfter=6,
    )

    story: list[Any] = []

    # Header
    story.append(Paragraph("InsightX", title_style))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(Paragraph(f"Automated Business Analysis Report · Generated {timestamp}", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BRAND_BLUE, spaceAfter=10))

    # Metadata summary grid
    val_status = (validation_report or {}).get("status", "N/A").upper()
    val_conf = (validation_report or {}).get("confidence", "N/A").upper()
    q_score = f"{quality_score}/100" if quality_score is not None else "N/A"
    meta_data = [
        ["Dataset", escape(dataset_name), "Data Quality Score", q_score],
        ["Validation Status", f"{val_status} ({val_conf})", "ML Routed", str(bool((plan or {}).get("needs_ml", False)))],
    ]
    meta_table = Table(meta_data, colWidths=[1.35 * inch, 2.25 * inch, 1.45 * inch, 1.85 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Question
    story.append(Paragraph("1. Business Question", h2_style))
    story.append(Paragraph(_md_inline_to_xml(question), body_style))

    # Methodology
    if plan and plan.get("plan_steps"):
        story.append(Paragraph("2. Methodology & Supervisor Plan", h2_style))
        for idx, step in enumerate(plan["plan_steps"], start=1):
            story.append(Paragraph(f"{idx}. {_md_inline_to_xml(str(step))}", bullet_style))

    # Findings & Recommendations
    story.append(Paragraph("3. Key Findings & Recommendations", h2_style))
    for raw_line in final_answer.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        if line.startswith("### "):
            story.append(Paragraph(f"<b>{escape(line[4:])}</b>", body_style))
        elif line.startswith("## "):
            story.append(Paragraph(f"<b>{escape(line[3:])}</b>", body_style))
        elif line.startswith(("* ", "- ")):
            story.append(Paragraph("• " + _md_inline_to_xml(line[2:]), bullet_style))
        elif re.match(r"^\d+\.\s+", line):
            story.append(Paragraph(_md_inline_to_xml(line), bullet_style))
        else:
            story.append(Paragraph(_md_inline_to_xml(line), body_style))

    # Charts
    if pdf_charts:
        story.append(Paragraph("4. Visualizations", h2_style))
        for ch in pdf_charts:
            png = ch.get("png_bytes")
            if not png:
                continue
            story.append(Paragraph(f"<b>{escape(ch.get('title', 'Chart'))}</b>", body_style))
            img = Image(BytesIO(png), width=6.5 * inch, height=3.0 * inch, kind="proportional")
            story.append(img)
            story.append(Spacer(1, 8))

    # ML Summary (only if ML ran)
    if ml_results and "error" not in ml_results:
        story.append(Paragraph("5. Machine Learning Summary & Limitations", h2_style))
        story.append(Paragraph(f"<b>Model:</b> {escape(str(ml_results.get('model', 'ML')))}", body_style))
        if ml_results.get("metrics"):
            story.append(Paragraph(f"<b>Evaluation Metrics:</b> {escape(str(ml_results['metrics']))}", body_style))
        for lim in ml_results.get("limitations", []):
            story.append(Paragraph("• " + escape(lim), bullet_style))

    # SQL executed
    if sql_executed:
        story.append(Paragraph("6. Executed Read-Only DuckDB SQL", h2_style))
        story.append(Paragraph(escape(sql_executed).replace("\n", "<br/>"), code_style))

    # Validation Checks
    if validation_report and validation_report.get("checks"):
        story.append(Paragraph("7. Validation Audit", h2_style))
        rows = [["Check", "Result", "Detail"]]
        for chk in validation_report["checks"]:
            rows.append(
                [
                    str(chk.get("Check", "")),
                    "PASS" if chk.get("Passed") else "FLAG",
                    str(chk.get("Detail", ""))[:75],
                ]
            )
        vt = Table(rows, colWidths=[1.8 * inch, 0.8 * inch, 4.3 * inch])
        vt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                    ("PADDING", (0, 0), (-1, -1), 4),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(vt)

    # Execution log
    if execution_log:
        story.append(Paragraph("8. Agent Execution Trace", h2_style))
        lrows = [["Agent", "Tool", "Status", "Time (ms)"]]
        for entry in execution_log:
            lrows.append(
                [
                    str(entry.get("agent", "")),
                    str(entry.get("tool", ""))[:42],
                    str(entry.get("status", "")),
                    str(entry.get("latency_ms", "")),
                ]
            )
        lt = Table(lrows, colWidths=[1.75 * inch, 3.25 * inch, 0.9 * inch, 1.0 * inch])
        lt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), ACCENT_TEAL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(lt)

    doc.build(story)
    buf.seek(0)
    return buf.read()


def save_report_to_disk(pdf_bytes: bytes, label: str = "insightx_report") -> Path:
    """Safely save a generated PDF strictly inside reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = _sanitize_filename(f"{label}_{ts}")
    base_dir = REPORTS_DIR.resolve()
    target = (base_dir / filename).resolve()
    if base_dir not in target.parents:
        raise ValueError("Invalid report output path.")
    target.write_bytes(pdf_bytes)
    logger.info("Saved PDF report to %s (%d bytes)", target.name, len(pdf_bytes))
    return target
