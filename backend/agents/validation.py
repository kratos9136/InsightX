"""Phase 8: Validation Agent node.

Verifies analytical findings against source data & evidence tables, checks for
unsupported assumptions, flags missing-data / duplicate-row caveats, and assigns
an honest verification status before results reach the user or PDF report.
"""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd

from backend.utils.logger import get_logger
from backend.workflows.state import AnalystState

logger = get_logger(__name__)


def _extract_numbers_from_text(text: str) -> list[float]:
    """Extract numeric tokens (ignoring years like 2026 and short list indices)."""
    cleaned = re.sub(r"[$,₹€£]", "", text)
    matches = re.findall(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", cleaned)
    values: list[float] = []
    for token in matches:
        try:
            num = float(token.replace(",", ""))
        except ValueError:
            continue
        # Ignore small list numbering (1, 2, 3) and calendar years
        if num in {1.0, 2.0, 3.0, 4.0, 5.0, 2024.0, 2025.0, 2026.0, 2027.0}:
            continue
        values.append(num)
    return values


def _collect_evidence_numbers(
    analysis_summary: str,
    tables: dict[str, pd.DataFrame],
    ml_results: dict[str, Any],
) -> list[float]:
    """Collect numeric values directly present in tool outputs (source of truth)."""
    pool: list[float] = _extract_numbers_from_text(analysis_summary)

    for tbl in tables.values():
        if isinstance(tbl, pd.DataFrame):
            for col in tbl.select_dtypes(include=["number"]).columns:
                for val in tbl[col].dropna().tolist():
                    pool.append(abs(float(val)))

    if isinstance(ml_results, dict):
        for k in ("anomaly_count", "total_rows", "anomaly_pct", "slope_per_period"):
            if isinstance(ml_results.get(k), (int, float)):
                pool.append(abs(float(ml_results[k])))
        metrics = ml_results.get("metrics")
        if isinstance(metrics, dict):
            for val in metrics.values():
                if isinstance(val, (int, float)):
                    pool.append(abs(float(val)))

    return pool


def _is_close_to_any(target: float, pool: list[float], rel_tol: float = 0.02, abs_tol: float = 0.5) -> bool:
    """Return True if target matches any number in evidence pool within tolerance."""
    for candidate in pool:
        if abs(target - candidate) <= max(abs_tol, rel_tol * max(abs(target), abs(candidate))):
            return True
    return False


def validation_node(state: AnalystState) -> dict[str, Any]:
    """Audit the synthesized answer against source evidence and quality risks."""
    start = time.perf_counter()
    du = state.get("data_understanding", {})
    tables = state.get("analysis_tables", {}) or {}
    analysis_summary = state.get("analysis_summary", "")
    ml_results = state.get("ml_results", {}) or {}
    answer = state.get("final_answer", "")
    sql_error = state.get("sql_error", "")
    errors = state.get("errors", []) or []

    checks: list[dict[str, Any]] = []
    flagged: list[str] = []

    # Check 1: Evidence tables produced
    has_evidence = bool(tables) or bool(ml_results and "error" not in ml_results)
    checks.append(
        {
            "Check": "Evidence Backing",
            "Passed": has_evidence,
            "Detail": f"{len(tables)} analytical table(s) available" if has_evidence else "No tool evidence tables produced",
        }
    )
    if not has_evidence:
        flagged.append("Insufficient quantitative evidence tables were produced to verify conclusions.")

    # Check 2: SQL execution status
    sql_ok = not bool(sql_error)
    checks.append(
        {
            "Check": "SQL Execution",
            "Passed": sql_ok,
            "Detail": "Read-only SQL succeeded" if sql_ok else f"SQL failed after retry: {sql_error[:100]}",
        }
    )
    if not sql_ok:
        flagged.append("SQL query failed; analysis relied solely on predefined Pandas tools.")

    # Check 3: Numeric grounding spot-check against tool evidence
    answer_nums = _extract_numbers_from_text(answer)
    evidence_nums = _collect_evidence_numbers(analysis_summary, tables, ml_results)
    unmatched: list[float] = []
    if answer_nums and evidence_nums:
        for num in answer_nums:
            if not _is_close_to_any(num, evidence_nums):
                unmatched.append(num)
        match_rate = ((len(answer_nums) - len(unmatched)) / len(answer_nums)) * 100
        grounded_ok = match_rate >= 70.0
        checks.append(
            {
                "Check": "Numeric Grounding",
                "Passed": grounded_ok,
                "Detail": f"{match_rate:.0f}% of {len(answer_nums)} cited numbers matched tool outputs",
            }
        )
        if not grounded_ok:
            flagged.append(
                f"{len(unmatched)} cited number(s) could not be directly matched in tool outputs: "
                f"{unmatched[:5]}"
            )
    else:
        checks.append(
            {
                "Check": "Numeric Grounding",
                "Passed": bool(evidence_nums),
                "Detail": "Limited numeric claims to verify" if evidence_nums else "No numeric evidence pool found",
            }
        )

    # Check 4: Duplicate-row transparency caveat
    dup_count = int(du.get("duplicate_count", 0) or 0)
    if dup_count > 0:
        mentioned_dup = "duplicate" in answer.lower()
        checks.append(
            {
                "Check": "Duplicate Caveat Disclosed",
                "Passed": mentioned_dup,
                "Detail": (
                    f"Disclosed {dup_count} duplicate row(s)"
                    if mentioned_dup
                    else f"Dataset has {dup_count} duplicate row(s) not mentioned in narrative"
                ),
            }
        )
        if not mentioned_dup:
            flagged.append(f"Dataset contains {dup_count} exact duplicate row(s); deduplicated totals may differ.")

    # Check 5: ML limitation transparency
    if ml_results and "error" not in ml_results:
        mentioned_lim = any(w in answer.lower() for w in ("limit", "caution", "small sample", "unsupervised", "direction"))
        checks.append(
            {
                "Check": "ML Limitations Disclosed",
                "Passed": mentioned_lim,
                "Detail": "Model caveats included" if mentioned_lim else "Model limitations not clearly noted",
            }
        )
        if not mentioned_lim:
            flagged.append("ML insights should always include model limitations and sample-size caveats.")

    passed_count = sum(1 for c in checks if c["Passed"])
    total_checks = max(len(checks), 1)
    score_pct = round((passed_count / total_checks) * 100, 0)

    if not has_evidence:
        status = "insufficient_data"
        confidence = "low"
    elif passed_count == total_checks and not errors:
        status = "verified"
        confidence = "high"
    else:
        status = "caution"
        confidence = "medium" if score_pct >= 60 else "low"

    report = {
        "status": status,
        "confidence": confidence,
        "score_pct": score_pct,
        "checks": checks,
        "flagged_issues": flagged,
    }

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "Validation Agent completed: status=%s, confidence=%s, score=%.0f%% (%d/%d passed)",
        status,
        confidence,
        score_pct,
        passed_count,
        total_checks,
    )

    return {
        "validation_report": report,
        "execution_log": [
            *state.get("execution_log", []),
            {
                "agent": "Validation Agent",
                "tool": "agents.validation.validation_node",
                "status": "ok" if status == "verified" else "warning",
                "summary": f"status={status}, confidence={confidence} ({passed_count}/{total_checks} checks passed)",
                "latency_ms": str(latency_ms),
            },
        ],
    }
