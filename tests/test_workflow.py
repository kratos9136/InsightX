"""Tests for Phase 5 LangGraph routing, Phase 7 charts, Phase 8 validation, and Phase 9 PDFs."""

from unittest.mock import patch

from backend.agents.report_agent import generate_report_from_record
from backend.agents.validation import validation_node
from backend.tools.chart_tools import build_plotly_chart, render_bar_png
from backend.tools.data_loader import load_sample_dataset
from backend.workflows.analyst_graph import build_analyst_graph, route_after_analysis


def test_conditional_routing_skips_or_runs_ml():
    assert route_after_analysis({"needs_ml": False, "ml_task": "none"}) == "visualization"
    assert route_after_analysis({"needs_ml": True, "ml_task": "anomaly"}) == "ml_agent"
    assert route_after_analysis({"needs_ml": True, "ml_task": "forecast"}) == "ml_agent"


def test_graph_compiles_with_all_nodes():
    compiled = build_analyst_graph()
    nodes = set(compiled.get_graph().nodes.keys())
    expected = {
        "data_understanding",
        "supervisor",
        "data_analysis",
        "ml_agent",
        "visualization",
        "synthesizer",
        "validation",
    }
    assert expected.issubset(nodes)


def test_validation_flags_missing_duplicate_caveat():
    state = {
        "data_understanding": {"duplicate_count": 1},
        "analysis_tables": {},
        "analysis_summary": "",
        "ml_results": {},
        "final_answer": "Sales dropped cleanly.",
        "sql_error": "",
        "errors": [],
        "execution_log": [],
    }
    out = validation_node(state)
    report = out["validation_report"]
    assert report["status"] == "insufficient_data"
    assert any("duplicate" in msg.lower() for msg in report["flagged_issues"])


def test_chart_and_pdf_generation():
    df = load_sample_dataset().df
    fig, explanation = build_plotly_chart(df, "bar", x_col="state", y_col="revenue")
    assert fig is not None
    assert "Maharashtra" in explanation

    png = render_bar_png(["A", "B"], [100.0, 200.0], title="Test Bar")
    assert png.startswith(b"\x89PNG")

    record = {
        "question": "Which state leads revenue?",
        "dataset_name": "sales_data.csv",
        "answer": "### Direct Answer\nMaharashtra leads total revenue.",
        "details": {
            "plan": {"needs_ml": False, "plan_steps": ["Aggregate revenue by state."]},
            "quality_score": 86.8,
            "validation_report": {
                "status": "verified",
                "confidence": "high",
                "checks": [{"Check": "Evidence Backing", "Passed": True, "Detail": "1 table"}],
            },
            "pdf_charts": [{"title": "Revenue by State", "png_bytes": png}],
            "sql_executed": "SELECT state, SUM(revenue) FROM data GROUP BY state",
            "execution_log": [{"agent": "Supervisor", "tool": "planner", "status": "ok", "latency_ms": "12"}],
        },
    }
    pdf_bytes, filename, saved = generate_report_from_record(record, save_to_disk=False)
    assert pdf_bytes.startswith(b"%PDF")
    assert filename.endswith(".pdf")
    assert saved is None


def test_end_to_end_graph_with_mocked_llm():
    df = load_sample_dataset().df
    mock_plan = (
        '{"intent": "kpi_summary", "metric_column": "revenue", "date_column": "order_date", '
        '"filter_column": "", "filter_value": "", "group_by": "state", '
        '"use_sql": false, "needs_ml": false, "ml_task": "none", "plan_steps": ["Sum revenue by state."]}'
    )
    mock_answer = "Total revenue is led by Maharashtra. Note: 1 duplicate row exists in the dataset."

    class FakeResp:
        def __init__(self, text):
            self.text = text
            self.provider = "mock"
            self.model = "mock-llm"
            self.latency_ms = 1

    with patch("backend.agents.supervisor.generate_text", return_value=FakeResp(mock_plan)), patch(
        "backend.workflows.analyst_graph.generate_text", return_value=FakeResp(mock_answer)
    ):
        graph = build_analyst_graph()
        out = graph.invoke(
            {
                "question": "Which state has the highest revenue?",
                "dataset_name": "sales_data.csv",
                "df": df,
                "execution_log": [],
                "errors": [],
            }
        )
    assert out["needs_ml"] is False
    assert out["validation_report"]["status"] == "verified"
    assert len(out["charts"]) >= 1
    assert out["final_answer"] == mock_answer
