"""Phase 5, 7 & 8: Complete LangGraph multi-agent workflow for InsightX.

Workflow graph:
  data_understanding -> supervisor -> data_analysis
      |-- (needs_ml == True)  --> ml_agent --> visualization
      |-- (needs_ml == False) ---------------> visualization
  visualization -> synthesizer -> validation -> END
"""

from __future__ import annotations

import time
from typing import Any, Literal, Sequence

import pandas as pd
from langgraph.graph import END, START, StateGraph

from backend.agents.data_analysis import data_analysis_node
from backend.agents.data_understanding import data_understanding_node
from backend.agents.ml_agent import ml_agent_node
from backend.agents.supervisor import supervisor_node
from backend.agents.validation import validation_node
from backend.agents.visualization import visualization_node
from backend.services.llm_service import LLMServiceError, generate_text
from backend.utils.logger import get_logger
from backend.workflows.state import AnalystState

logger = get_logger(__name__)

SYNTHESIZER_SYSTEM_PROMPT = """You are InsightX, a Senior AI Data Analyst presenting findings to a business leader.

STRICT EVIDENCE RULES:
1. Base EVERY number, percentage, date, product, city, and trend STRICTLY on the TOOL EVIDENCE below.
2. NEVER invent metrics or root causes not supported by the evidence.
3. If the data shows duplicate rows or missing values in the analyzed slice, explicitly mention them as a caveat and report the deduplicated numbers if provided.
4. When ML results are included, clearly explain the evaluation metrics AND the model limitations.
5. Structure your response cleanly using plain headings and dash bullets (avoid bold asterisk clutter):
   - Direct Answer (2–3 concise sentences with verified numbers)
   - Key Evidence & Drivers (bullet points backed by numbers)
   - Data Caveats / Limitations (if any duplicates, small sample size, or missing values exist)
   - Recommended Business Actions (3 concrete, evidence-linked actions when relevant)
"""


def _format_ml_evidence(ml_results: dict[str, Any]) -> str:
    """Convert ML tool dictionary into a clean text block for final synthesis."""
    if not ml_results:
        return "ML was not needed for this question."
    if "error" in ml_results:
        return f"ML Error: {ml_results['error']}"

    model = ml_results.get("model", "ML Model")
    parts = [f"ML MODEL: {model}"]

    if model == "IsolationForest":
        parts.append(
            f"Flagged {ml_results['anomaly_count']} anomalies out of {ml_results['total_rows']} rows "
            f"({ml_results['anomaly_pct']}%)."
        )
        adf = ml_results.get("anomalies_df")
        if isinstance(adf, pd.DataFrame) and not adf.empty:
            cols = [c for c in adf.columns if c not in {"is_anomaly"}]
            parts.append("TOP ANOMALIES:\n" + adf[cols].head(10).to_string(index=False))
    elif "forecast_df" in ml_results:
        parts.append(
            f"Target={ml_results['target_column']}, freq={ml_results['freq']}, "
            f"trend={ml_results['trend_direction']} (slope={ml_results['slope_per_period']}/period)"
        )
        parts.append(f"Holdout metrics: {ml_results['metrics']}")
        parts.append("FORECAST:\n" + ml_results["forecast_df"].to_string(index=False))
    elif "importance_df" in ml_results:
        parts.append(f"Target={ml_results['target_column']}, metrics={ml_results['metrics']}")
        parts.append("FEATURE IMPORTANCE:\n" + ml_results["importance_df"].to_string(index=False))

    if ml_results.get("limitations"):
        parts.append("MODEL LIMITATIONS: " + " | ".join(ml_results["limitations"]))
    return "\n".join(parts)


def synthesizer_node(state: AnalystState) -> dict[str, Any]:
    """Synthesize all verified Pandas, SQL, Quality, Chart, and ML outputs."""
    start = time.perf_counter()
    du = state.get("data_understanding", {})
    plan = state.get("plan", {})
    analysis_summary = state.get("analysis_summary", "")
    ml_results = state.get("ml_results", {})

    prompt = (
        f"USER QUESTION:\n{state['question']}\n\n"
        f"DATA QUALITY OVERVIEW:\n"
        f"- Score: {du.get('quality_score')}/100\n"
        f"- Exact duplicate rows in dataset: {du.get('duplicate_count')}\n"
        f"- Detected datetime columns: {du.get('datetime_columns')}\n\n"
        f"SUPERVISOR PLAN:\n{plan.get('plan_steps', [])}\n\n"
        f"TOOL EVIDENCE (Pandas + DuckDB SQL):\n{analysis_summary or 'No quantitative tables produced.'}\n\n"
        f"ML EVIDENCE:\n{_format_ml_evidence(ml_results)}\n"
    )

    llm_meta = ""
    try:
        resp = generate_text(
            prompt=prompt,
            system_instruction=SYNTHESIZER_SYSTEM_PROMPT,
            temperature=0.2,
        )
        answer = resp.text
        llm_meta = f"{resp.provider} · {resp.model} · {resp.latency_ms} ms"
        status = "ok"
    except LLMServiceError as exc:
        answer = (
            "Could not synthesize a natural-language summary due to an LLM error: "
            f"{exc}\n\nReview the executed Pandas/SQL tables below."
        )
        status = "error"

    latency_ms = int((time.perf_counter() - start) * 1000)
    return {
        "final_answer": answer,
        "llm_meta": llm_meta,
        "execution_log": [
            *state.get("execution_log", []),
            {
                "agent": "Business Synthesis Node",
                "tool": "services.llm_service.generate_text",
                "status": status,
                "summary": "Generated evidence-based business explanation",
                "latency_ms": str(latency_ms),
            },
        ],
    }


def route_after_analysis(state: AnalystState) -> Literal["ml_agent", "visualization"]:
    """Conditional edge: invoke ML Agent ONLY when actually needed."""
    if state.get("needs_ml") and state.get("ml_task", "none") != "none":
        return "ml_agent"
    return "visualization"


def build_analyst_graph():
    """Compile and return the full LangGraph StateGraph for InsightX."""
    graph = StateGraph(AnalystState)

    graph.add_node("data_understanding", data_understanding_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("data_analysis", data_analysis_node)
    graph.add_node("ml_agent", ml_agent_node)
    graph.add_node("visualization", visualization_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("validation", validation_node)

    graph.add_edge(START, "data_understanding")
    graph.add_edge("data_understanding", "supervisor")
    graph.add_edge("supervisor", "data_analysis")
    graph.add_conditional_edges(
        "data_analysis",
        route_after_analysis,
        {
            "ml_agent": "ml_agent",
            "visualization": "visualization",
        },
    )
    graph.add_edge("ml_agent", "visualization")
    graph.add_edge("visualization", "synthesizer")
    graph.add_edge("synthesizer", "validation")
    graph.add_edge("validation", END)

    return graph.compile()


_COMPILED_GRAPH = None


def run_analyst_workflow(
    question: str,
    df: pd.DataFrame,
    dataset_name: str,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> AnalystState:
    """Execute the full multi-agent LangGraph workflow for one user question."""
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_analyst_graph()

    initial_state: AnalystState = {
        "question": question,
        "dataset_name": dataset_name,
        "df": df,
        "chat_history": chat_history or [],
        "execution_log": [],
        "errors": [],
    }
    logger.info("Starting LangGraph analyst workflow for question: %s", question[:100])
    result: AnalystState = _COMPILED_GRAPH.invoke(initial_state)
    return result
