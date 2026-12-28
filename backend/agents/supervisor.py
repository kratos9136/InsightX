"""Phase 5: Supervisor Agent node.

Reads the user's question + verified schema from the Data Understanding Agent,
creates a structured analysis plan, and decides whether ML is actually needed.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from backend.services.llm_service import LLMServiceError, generate_text
from backend.utils.logger import get_logger
from backend.workflows.state import AnalystState

logger = get_logger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """You are the Supervisor Agent of InsightX, an autonomous AI Data Analyst.
Your job is to inspect the user's question and dataset schema, then output ONLY a valid JSON object
describing the exact analysis plan. Do NOT include markdown fences or commentary outside JSON.

JSON schema:
{
  "intent": "driver_analysis" | "kpi_summary" | "sql_query" | "anomaly" | "forecast" | "drivers",
  "metric_column": "<exact numeric column name from schema or empty string>",
  "date_column": "<exact datetime column name from schema or empty string>",
  "filter_column": "<exact column name to filter on, or empty string>",
  "filter_value": "<exact value from categorical_values matching the question, or empty string>",
  "group_by": "<exact column name to group by, or empty string>",
  "use_sql": true | false,
  "needs_ml": true | false,
  "ml_task": "none" | "anomaly" | "forecast" | "drivers",
  "plan_steps": ["short step 1", "short step 2", "short step 3"]
}

Rules:
- NEVER set needs_ml=true for simple totals, averages, filtering, rankings, or period comparisons.
- Set needs_ml=true with ml_task="anomaly" when the user asks about anomalies, unusual orders, or outliers.
- Set needs_ml=true with ml_task="forecast" when the user asks to forecast, predict future values, or project ahead.
- Set needs_ml=true with ml_task="drivers" when the user asks which features/factors predict or drive a numeric metric using ML.
- For "why did X decrease/increase last month" questions, use intent="driver_analysis", set use_sql=true, and keep needs_ml=false unless anomalies/forecasting are also requested.
- Only use column names and categorical values that actually exist in the provided schema.
"""


def _extract_json(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object even if the LLM wrapped it in code fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in supervisor response.")
    return json.loads(match.group(0))


def _fallback_plan(question: str, du: dict[str, Any]) -> dict[str, Any]:
    """Deterministic fallback planner if the LLM returns invalid JSON or fails."""
    q = question.lower()
    numeric_cols: list[str] = du.get("numeric_columns", [])
    date_cols: list[str] = du.get("datetime_columns", [])
    cat_vals: dict[str, list[str]] = du.get("categorical_values", {})

    # Pick likely metric column
    metric = ""
    for candidate in ("revenue", "sales", "profit", "units_sold", "amount"):
        for col in numeric_cols:
            if candidate in col.lower():
                metric = col
                break
        if metric:
            break
    if not metric and numeric_cols:
        metric = numeric_cols[0]

    date_col = date_cols[0] if date_cols else ""

    # Match any categorical value mentioned verbatim in the question
    filter_col, filter_val = "", ""
    for col, vals in cat_vals.items():
        for val in vals:
            if val.lower() in q:
                filter_col, filter_val = col, val
                break
        if filter_col:
            break

    needs_ml = False
    ml_task = "none"
    intent = "kpi_summary"

    if any(w in q for w in ("anomal", "unusual", "outlier", "suspicious", "weird")):
        needs_ml, ml_task, intent = True, "anomaly", "anomaly"
    elif any(w in q for w in ("forecast", "predict", "next month", "next week", "future", "project")):
        needs_ml, ml_task, intent = True, "forecast", "forecast"
    elif any(w in q for w in ("why", "decrease", "drop", "decline", "increase", "reason", "last month")):
        intent = "driver_analysis" if date_col else "sql_query"
    elif any(w in q for w in ("feature importance", "what drives", "key drivers")):
        needs_ml, ml_task, intent = True, "drivers", "drivers"

    return {
        "intent": intent,
        "metric_column": metric,
        "date_column": date_col,
        "filter_column": filter_col,
        "filter_value": filter_val,
        "group_by": filter_col or (next(iter(cat_vals.keys()), "")),
        "use_sql": True,
        "needs_ml": needs_ml,
        "ml_task": ml_task,
        "plan_steps": [
            "Inspect schema and data-quality risks",
            f"Run {'driver comparison + ' if intent == 'driver_analysis' else ''}SQL/Pandas analysis on `{metric}`",
            *(
                [f"Run ML tool ({ml_task}) with metrics and limitations"]
                if needs_ml
                else ["Skip ML (not required for this question)"]
            ),
            "Synthesize evidence-based business answer",
        ],
    }


def _sanitize_plan(plan: dict[str, Any], du: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    """Validate LLM plan fields strictly against actual dataset columns."""
    columns = set(du.get("columns", []))
    numeric_cols = set(du.get("numeric_columns", []))
    date_cols = set(du.get("datetime_columns", []))

    metric = str(plan.get("metric_column") or "")
    if metric not in numeric_cols:
        metric = fallback["metric_column"]

    date_col = str(plan.get("date_column") or "")
    if date_col not in date_cols:
        date_col = fallback["date_column"]

    filter_col = str(plan.get("filter_column") or "")
    filter_val = str(plan.get("filter_value") or "")
    if filter_col not in columns:
        filter_col, filter_val = fallback["filter_column"], fallback["filter_value"]

    group_by = str(plan.get("group_by") or "")
    if group_by and group_by not in columns:
        group_by = ""

    ml_task = str(plan.get("ml_task") or "none").lower()
    if ml_task not in {"none", "anomaly", "forecast", "drivers"}:
        ml_task = "none"
    needs_ml = bool(plan.get("needs_ml", False)) and ml_task != "none"

    steps = plan.get("plan_steps")
    if not isinstance(steps, list) or not steps:
        steps = fallback["plan_steps"]

    return {
        "intent": str(plan.get("intent") or fallback["intent"]),
        "metric_column": metric,
        "date_column": date_col,
        "filter_column": filter_col,
        "filter_value": filter_val,
        "group_by": group_by,
        "use_sql": bool(plan.get("use_sql", True)),
        "needs_ml": needs_ml,
        "ml_task": ml_task if needs_ml else "none",
        "plan_steps": [str(s) for s in steps[:6]],
    }


def supervisor_node(state: AnalystState) -> dict[str, Any]:
    """Create the analysis plan and routing flags for the LangGraph workflow."""
    start = time.perf_counter()
    question = state["question"]
    du = state.get("data_understanding", {})
    fallback = _fallback_plan(question, du)
    errors = list(state.get("errors", []))
    source = "LLM"

    prompt = (
        f"USER QUESTION: {question}\n\n"
        f"AVAILABLE COLUMNS: {du.get('columns', [])}\n"
        f"NUMERIC COLUMNS: {du.get('numeric_columns', [])}\n"
        f"DATETIME COLUMNS: {du.get('datetime_columns', [])}\n"
        f"CATEGORICAL VALUES (exact spellings): {json.dumps(du.get('categorical_values', {}))}\n"
    )

    try:
        resp = generate_text(
            prompt=prompt,
            system_instruction=SUPERVISOR_SYSTEM_PROMPT,
            temperature=0.0,
        )
        raw_plan = _extract_json(resp.text)
        plan = _sanitize_plan(raw_plan, du, fallback)
    except (LLMServiceError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Supervisor LLM planning failed; using deterministic fallback: %s", exc)
        plan = fallback
        source = "deterministic fallback"
        errors.append(f"Supervisor used fallback planner: {exc}")

    latency_ms = int((time.perf_counter() - start) * 1000)
    log_entry = {
        "agent": "Supervisor Agent",
        "tool": f"analysis_planner ({source})",
        "status": "ok",
        "summary": (
            f"intent={plan['intent']}, metric={plan['metric_column']}, "
            f"filter={plan['filter_column']}={plan['filter_value'] or 'ALL'}, "
            f"needs_ml={plan['needs_ml']} ({plan['ml_task']})"
        ),
        "latency_ms": str(latency_ms),
    }

    return {
        "plan": plan,
        "needs_ml": plan["needs_ml"],
        "ml_task": plan["ml_task"],
        "errors": errors,
        "execution_log": [*state.get("execution_log", []), log_entry],
    }
