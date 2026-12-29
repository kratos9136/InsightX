"""InsightX (Complete Application: Phases 1–11).

10-section Streamlit interface backed by a 7-node LangGraph multi-agent workflow:
  Data Understanding -> Supervisor -> Data Analysis (Pandas + read-only DuckDB SQL)
      -> [conditional ML Agent] -> Visualization -> Synthesizer -> Validation -> END
plus Human-in-the-Loop approvals for data cleaning and PDF report export.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import Any

# Ensure the project root is importable when running `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from backend.agents.report_agent import generate_report_from_record
from backend.tools.chart_tools import build_plotly_chart
from backend.tools.data_loader import (
    DataLoadError,
    get_excel_sheet_names,
    load_dataset_from_bytes,
    load_sample_dataset,
)
from backend.tools.data_quality import DataQualityReport, generate_data_quality_report
from backend.tools.ml_tools import (
    analyze_driver_importance,
    detect_anomalies_isolation_forest,
    forecast_time_series,
)
from backend.tools.pandas_tools import compare_time_periods, compute_correlations, group_and_aggregate
from backend.tools.sql_tools import SQLValidationError, run_safe_sql
from backend.utils.config import APP_NAME, MAX_UPLOAD_SIZE_MB, get_llm_status
from backend.utils.logger import get_logger
from backend.workflows.analyst_graph import run_analyst_workflow

logger = get_logger(__name__)

FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "favicon.png"
PAGE_ICON = str(FAVICON_PATH) if FAVICON_PATH.is_file() else "📊"

st.set_page_config(
    page_title="InsightX",
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Home Dashboard",
    "Upload Dataset",
    "Dataset Overview",
    "Ask AI Analyst",
    "Data Quality Analysis",
    "Business Insights",
    "ML Predictions",
    "Visualizations",
    "Download Reports",
    "Analysis History",
]


def init_session_state() -> None:
    """Initialize persistent session keys across Streamlit reruns."""
    defaults: dict[str, Any] = {
        "dataset_df": None,
        "dataset_metadata": None,
        "dataset_source": None,
        "quality_report": None,
        "chat_history": [],
        "analysis_history": [],
        "cleaning_log": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def store_loaded_dataset(df: pd.DataFrame, metadata: dict, source: str) -> None:
    """Store a newly loaded dataset, compute its quality report, and reset chat."""
    st.session_state.dataset_df = df
    st.session_state.dataset_metadata = metadata
    st.session_state.dataset_source = source
    st.session_state.quality_report = generate_data_quality_report(df)
    st.session_state.chat_history = []
    st.session_state.cleaning_log = []


def clear_dataset() -> None:
    """Reset active dataset state."""
    for key in ("dataset_df", "dataset_metadata", "dataset_source", "quality_report"):
        st.session_state[key] = None
    st.session_state.chat_history = []
    st.session_state.cleaning_log = []
    logger.info("Cleared active dataset from session state.")


def ensure_quality_report() -> DataQualityReport | None:
    """Return cached quality report for the active dataset."""
    df: pd.DataFrame | None = st.session_state.dataset_df
    if df is None:
        return None
    if st.session_state.quality_report is None:
        st.session_state.quality_report = generate_data_quality_report(df)
    return st.session_state.quality_report


def render_sidebar() -> str:
    """Sidebar navigation, active dataset summary, and LLM configuration badge."""
    with st.sidebar:
        if FAVICON_PATH.is_file():
            logo_col, title_col = st.columns([1, 3], vertical_alignment="center")
            with logo_col:
                st.image(str(FAVICON_PATH), width=46)
            with title_col:
                st.title("InsightX")
        else:
            st.title("InsightX")
        st.divider()

        page = st.radio("Navigation", PAGES, index=0)
        st.divider()

        llm_status = get_llm_status()
        if llm_status["configured"]:
            st.success(str(llm_status["message"]))
        else:
            st.warning(str(llm_status["message"]))

        if st.session_state.dataset_metadata:
            meta = st.session_state.dataset_metadata
            report = ensure_quality_report()
            st.markdown("Active Dataset")
            st.write(f"File: `{meta['filename']}`")
            st.write(f"Shape: `{len(st.session_state.dataset_df)} × {meta['columns']}`")
            if report:
                st.write(f"Quality: `{report.quality_score}/100`")
            st.write(f"Analyses Saved: `{len(st.session_state.analysis_history)}`")
            if st.button("Clear Loaded Dataset", width="stretch"):
                clear_dataset()
                st.rerun()
        else:
            st.info("No dataset loaded yet.")

    return page


# ---------------------------------------------------------------------------
# 1. Home Dashboard
# ---------------------------------------------------------------------------
def render_home_page() -> None:
    st.title(APP_NAME)
    st.markdown(
        "An end-to-end Agentic AI Data Analyst built with LangGraph, Gemini/OpenAI, "
        "DuckDB, Pandas, Scikit-learn, Plotly, Matplotlib, and ReportLab."
    )

    df = st.session_state.dataset_df
    report = ensure_quality_report()
    llm_status = get_llm_status()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Rows", f"{len(df):,}" if df is not None else "—")
    c2.metric("Quality Score", f"{report.quality_score}/100" if report else "—")
    c3.metric("Analyses Completed", len(st.session_state.analysis_history))
    c4.metric("LLM Engine", f"{llm_status['provider'].upper()}" if llm_status["configured"] else "Not Set")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Quick Start")
        st.markdown(
            """
            1. Load a CSV/Excel file (or click the button on the right).
            2. Review Dataset Overview and Data Quality Analysis.
            3. Ask business questions in Ask AI Analyst — watch the multi-agent workflow plan, execute SQL/Pandas, run ML when needed, plot charts, and validate every claim!
            4. Review and export a polished PDF in Download Reports.
            """
        )
    with col_b:
        st.subheader("Load Sample Sales Data")
        st.write("54-row multi-state dataset (`Sep–Nov 2026`) with realistic Maharashtra sales dip, 2 missing cells, 1 duplicate row, and discount outliers.")
        if st.button("Load Sample Sales Data Now", type="primary", width="stretch"):
            loaded = load_sample_dataset("sales_data.csv")
            store_loaded_dataset(loaded.df, loaded.metadata, "Sample Dataset")
            st.success("Loaded sales_data.csv! Pick any section from the sidebar.")
            st.rerun()


# ---------------------------------------------------------------------------
# 2. Upload Dataset
# ---------------------------------------------------------------------------
def render_upload_page() -> None:
    st.title("Upload Dataset")
    st.write(
        f"Upload a `.csv` or `.xlsx` file (max {MAX_UPLOAD_SIZE_MB} MB), "
        "or load the built-in `sample_data/sales_data.csv`."
    )

    upload_col, sample_col = st.columns([2, 1], gap="large")

    with upload_col:
        uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            selected_sheet = None
            try:
                if uploaded_file.name.lower().endswith(".xlsx"):
                    sheet_names = get_excel_sheet_names(raw_bytes)
                    selected_sheet = st.selectbox("Select Excel sheet", sheet_names) if len(sheet_names) > 1 else sheet_names[0]
                if st.button("Load Uploaded Dataset", type="primary"):
                    loaded = load_dataset_from_bytes(raw_bytes, uploaded_file.name, sheet_name=selected_sheet)
                    store_loaded_dataset(loaded.df, loaded.metadata, "Uploaded File")
                    st.success(f"Loaded {loaded.metadata['filename']}!")
            except DataLoadError as exc:
                st.error(f"Could not load file: {exc}")

    with sample_col:
        st.markdown("##### Sample Dataset")
        if st.button("Load Sample Sales Data", width="stretch"):
            loaded = load_sample_dataset("sales_data.csv")
            store_loaded_dataset(loaded.df, loaded.metadata, "Sample Dataset")
            st.success("Loaded sales_data.csv!")

    df = st.session_state.dataset_df
    meta = st.session_state.dataset_metadata
    if df is not None and meta is not None:
        st.divider()
        st.subheader("Quick Preview")
        max_preview = min(50, len(df))
        if max_preview <= 1:
            rows = max_preview
        else:
            min_preview = 1 if max_preview <= 5 else 5
            rows = st.slider(
                "Preview rows",
                min_value=min_preview,
                max_value=max_preview,
                value=min(10, max_preview),
            )
        st.dataframe(df.head(rows), width="stretch")


# ---------------------------------------------------------------------------
# 3. Dataset Overview
# ---------------------------------------------------------------------------
def render_overview_page() -> None:
    st.title("Dataset Overview")
    report = ensure_quality_report()
    meta = st.session_state.dataset_metadata
    if report is None or meta is None:
        st.info("Load a dataset first from Home Dashboard or Upload Dataset.")
        return

    ov = report.overview
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{ov['rows']:,}")
    c2.metric("Columns", f"{ov['columns']:,}")
    c3.metric("Numeric", ov["numeric_columns"])
    c4.metric("Categorical", ov["categorical_columns"])
    c5.metric("Datetime", ov["datetime_columns"])

    st.subheader("Column Profile")
    st.dataframe(report.column_profile, width="stretch", hide_index=True)

    tab_num, tab_cat = st.tabs(["Numeric Statistics", "Categorical Summary"])
    with tab_num:
        st.dataframe(report.numeric_stats, width="stretch", hide_index=True) if not report.numeric_stats.empty else st.info("No numeric columns.")
    with tab_cat:
        st.dataframe(report.categorical_stats, width="stretch", hide_index=True) if not report.categorical_stats.empty else st.info("No categorical columns.")


# ---------------------------------------------------------------------------
# 4. Ask AI Analyst (Full 7-Node LangGraph Workflow)
# ---------------------------------------------------------------------------
def _render_validation_banner(val_report: dict[str, Any] | None) -> None:
    if not val_report:
        return
    status = val_report.get("status", "caution")
    conf = val_report.get("confidence", "medium").upper()
    score = val_report.get("score_pct", 0)
    if status == "verified":
        st.success(f"Validation: VERIFIED · Confidence: {conf} ({score:.0f}% checks passed)")
    elif status == "insufficient_data":
        st.error(f"Validation: INSUFFICIENT DATA · Confidence: {conf}")
    else:
        st.warning(f"Validation: CAUTION · Confidence: {conf} ({score:.0f}% checks passed)")


def _render_agent_details(details: dict[str, Any]) -> None:
    charts = details.get("charts") or []
    if charts:
        st.markdown("Generated Visualizations")
        for ch in charts:
            st.plotly_chart(ch["figure"], width="stretch")
            st.caption(ch["explanation"])

    val_report = details.get("validation_report")
    if val_report:
        with st.expander("Validation Audit Checks", expanded=False):
            st.dataframe(pd.DataFrame(val_report.get("checks", [])), width="stretch", hide_index=True)
            for issue in val_report.get("flagged_issues", []):
                st.warning(issue)

    plan = details.get("plan")
    if plan:
        with st.expander("Supervisor Plan & Routing", expanded=False):
            st.write(
                f"Intent: `{plan.get('intent')}` · "
                f"Metric: `{plan.get('metric_column') or 'N/A'}` · "
                f"Filter: `{plan.get('filter_column')}={plan.get('filter_value') or 'ALL'}` · "
                f"ML Routed: `{plan.get('needs_ml')} ({plan.get('ml_task')})`"
            )
            for idx, step in enumerate(plan.get("plan_steps", []), start=1):
                st.write(f"{idx}. {step}")

    if details.get("sql_executed"):
        with st.expander("Read-Only DuckDB SQL Executed", expanded=False):
            st.code(details["sql_executed"], language="sql")

    tables = details.get("analysis_tables") or {}
    if tables:
        with st.expander(f"Evidence Tables ({len(tables)})", expanded=False):
            for name, tbl in tables.items():
                st.markdown(f"{name}")
                st.dataframe(tbl, width="stretch", hide_index=True)

    ml_results = details.get("ml_results") or {}
    if ml_results:
        with st.expander(f"Machine Learning Output ({ml_results.get('model', 'ML')})", expanded=False):
            if "error" in ml_results:
                st.error(ml_results["error"])
            elif ml_results.get("model") == "IsolationForest":
                st.dataframe(ml_results["anomalies_df"], width="stretch", hide_index=True)
            elif "forecast_df" in ml_results:
                st.write("Metrics:", ml_results["metrics"])
                st.dataframe(ml_results["forecast_df"], width="stretch", hide_index=True)
            elif "importance_df" in ml_results:
                st.write("Metrics:", ml_results["metrics"])
                st.dataframe(ml_results["importance_df"], width="stretch", hide_index=True)
            for lim in ml_results.get("limitations", []):
                st.caption(f"Limitation: {lim}")

    if details.get("execution_log"):
        with st.expander("Agent Execution Log", expanded=False):
            st.dataframe(pd.DataFrame(details["execution_log"]), width="stretch", hide_index=True)


def render_ask_ai_page() -> None:
    st.title("Ask AI Analyst")
    df = st.session_state.dataset_df
    meta = st.session_state.dataset_metadata
    if df is None or meta is None:
        st.info("Load a dataset first from Home Dashboard or Upload Dataset.")
        return

    llm_status = get_llm_status()
    if not llm_status["configured"]:
        st.error(str(llm_status["message"]))
        return

    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.info(
            "Pipeline: `Data Understanding → Supervisor → Data Analysis (Pandas + DuckDB SQL) "
            "→ [ML Agent?] → Visualization → Synthesizer → Validation`."
        )
    with top_r:
        if st.button("Clear Chat", width="stretch"):
            st.session_state.chat_history = []
            st.rerun()

    suggestions = [
        "Why did sales decrease in Maharashtra last month? Identify the major reasons and suggest three business improvements.",
        "Detect unusual or anomalous orders in this dataset and explain why they stand out.",
        "Forecast future revenue trend and explain model metrics and limitations.",
    ]
    s_cols = st.columns(len(suggestions))
    clicked = None
    for idx, text in enumerate(suggestions):
        if s_cols[idx].button(text, key=f"ask_sugg_{idx}", width="stretch"):
            clicked = text

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg.get("details", {}).get("validation_report"):
                _render_validation_banner(msg["details"]["validation_report"])
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("details"):
                _render_agent_details(msg["details"])

    user_input = st.chat_input("Ask a question about your dataset...")
    active_question = clicked or user_input

    if active_question:
        st.session_state.chat_history.append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.spinner("Running 7-node LangGraph multi-agent workflow..."):
                out = run_analyst_workflow(
                    question=active_question,
                    df=df,
                    dataset_name=meta["filename"],
                    chat_history=st.session_state.chat_history[:-1],
                )
            answer = out.get("final_answer", "No answer generated.")
            meta_line = out.get("llm_meta", "")
            val_report = out.get("validation_report")
            du = out.get("data_understanding", {})
            details = {
                "plan": out.get("plan"),
                "sql_executed": out.get("sql_executed"),
                "analysis_tables": out.get("analysis_tables"),
                "ml_results": out.get("ml_results"),
                "charts": out.get("charts"),
                "pdf_charts": out.get("pdf_charts"),
                "validation_report": val_report,
                "execution_log": out.get("execution_log"),
                "quality_score": du.get("quality_score"),
            }
            _render_validation_banner(val_report)
            st.markdown(answer)
            if meta_line:
                st.caption(meta_line)
            _render_agent_details(details)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer, "meta": meta_line, "details": details}
            )
            st.session_state.analysis_history.append(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": meta["filename"],
                    "question": active_question,
                    "answer": answer,
                    "meta": meta_line,
                    "details": details,
                }
            )


# ---------------------------------------------------------------------------
# 5. Data Quality Analysis (with Human-in-the-Loop Cleaning Approval)
# ---------------------------------------------------------------------------
def render_quality_page() -> None:
    st.title("Data Quality Analysis")
    df = st.session_state.dataset_df
    report = ensure_quality_report()
    if df is None or report is None:
        st.info("Load a dataset first from Home Dashboard or Upload Dataset.")
        return

    ov = report.overview
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality Score", f"{report.quality_score}/100")
    c2.metric("Grade", report.quality_grade)
    c3.metric("Missing Cells", f"{ov['missing_cells']:,} ({ov['missing_pct']}%)")
    c4.metric("Duplicate Rows", f"{ov['duplicate_rows']:,} ({ov['duplicate_pct']}%)")
    st.progress(int(round(report.quality_score)))

    st.subheader("Automated Findings")
    for w in report.warnings_list:
        st.success(w) if "No major data quality issues" in w else st.warning(w)

    st.subheader("Missing Values")
    st.dataframe(report.missing_summary, width="stretch", hide_index=True) if not report.missing_summary.empty else st.success("Zero missing values.")

    st.subheader("Exact Duplicate Rows")
    st.dataframe(report.duplicate_samples, width="stretch") if report.duplicate_count > 0 else st.success("No duplicate rows.")

    st.subheader("Potential Numeric Outliers (1.5 × IQR)")
    st.dataframe(report.outlier_summary, width="stretch", hide_index=True) if not report.outlier_summary.empty else st.info("Not enough numeric data.")

    # Human-in-the-loop approval for mutating the working dataset copy
    st.divider()
    st.subheader("Human-in-the-Loop Data Cleaning Approval")
    st.write("InsightX never modifies your dataset silently. Review the proposed changes and explicitly approve before applying them to the working session copy.")

    has_dups = report.duplicate_count > 0
    has_missing = ov["missing_cells"] > 0
    if not (has_dups or has_missing):
        st.success("Working dataset has no duplicates or missing values requiring cleanup.")
    else:
        drop_dups = st.checkbox(
            f"Remove {report.duplicate_count} exact duplicate row(s)",
            value=False,
            disabled=not has_dups,
        )
        fill_missing = st.checkbox(
            f"Impute {ov['missing_cells']} missing cell(s) (median for numeric, 'Unknown' for text)",
            value=False,
            disabled=not has_missing,
        )
        if drop_dups or fill_missing:
            confirm = st.checkbox("I have reviewed the impact above and approve modifying my working dataset.")
            if st.button("Apply Approved Cleaning", type="primary", disabled=not confirm):
                cleaned = df.copy()
                actions = []
                if drop_dups:
                    before = len(cleaned)
                    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
                    actions.append(f"Removed {before - len(cleaned)} duplicate row(s)")
                if fill_missing:
                    filled = 0
                    for col in cleaned.columns:
                        na_count = int(cleaned[col].isna().sum())
                        if na_count == 0:
                            continue
                        if pd.api.types.is_numeric_dtype(cleaned[col].dtype):
                            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                        else:
                            cleaned[col] = cleaned[col].fillna("Unknown")
                        filled += na_count
                    actions.append(f"Imputed {filled} missing cell(s)")
                st.session_state.dataset_df = cleaned
                st.session_state.quality_report = generate_data_quality_report(cleaned)
                st.session_state.cleaning_log.append(
                    {"timestamp": datetime.now().strftime("%H:%M:%S"), "actions": "; ".join(actions)}
                )
                st.success("Approved cleaning applied: " + "; ".join(actions))
                st.rerun()

    if st.session_state.cleaning_log:
        st.caption("Applied cleaning log (this session):")
        st.dataframe(pd.DataFrame(st.session_state.cleaning_log), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 6. Business Insights (+ Read-Only SQL Explorer tab)
# ---------------------------------------------------------------------------
def render_business_insights_page() -> None:
    st.title("Business Insights & SQL Explorer")
    df = st.session_state.dataset_df
    report = ensure_quality_report()
    if df is None or report is None:
        st.info("Load a dataset first from Home Dashboard or Upload Dataset.")
        return

    tab_kpi, tab_corr, tab_sql = st.tabs(["KPIs & Trends", "Correlations", "Read-Only SQL Explorer"])

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    date_cols = report.datetime_columns

    with tab_kpi:
        if not numeric_cols:
            st.info("No numeric columns available.")
        else:
            metric = st.selectbox("Primary KPI metric", numeric_cols, index=0)
            total_val = float(df[metric].sum())
            avg_val = float(df[metric].mean())
            med_val = float(df[metric].median())
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Total {metric}", f"{total_val:,.2f}")
            c2.metric(f"Average {metric}", f"{avg_val:,.2f}")
            c3.metric(f"Median {metric}", f"{med_val:,.2f}")

            if date_cols:
                period_df = compare_time_periods(df, date_cols[0], metric, freq="M", agg="sum")
                if not period_df.empty:
                    st.subheader(f"Monthly Trend: {metric}")
                    fig, exp = build_plotly_chart(df, "line", x_col=date_cols[0], y_col=metric)
                    st.plotly_chart(fig, width="stretch")
                    st.caption(exp)
                    st.dataframe(period_df, width="stretch", hide_index=True)

            cat_cols = [c for c in df.columns if c not in date_cols and not pd.api.types.is_numeric_dtype(df[c].dtype) and 2 <= df[c].nunique() <= 20]
            if cat_cols:
                dim = st.selectbox("Break down by category", cat_cols, index=0)
                grp = group_and_aggregate(df, dim, metric, agg="sum")
                fig_b, exp_b = build_plotly_chart(df, "bar", x_col=dim, y_col=metric)
                st.plotly_chart(fig_b, width="stretch")
                st.caption(exp_b)
                st.dataframe(grp, width="stretch", hide_index=True)

    with tab_corr:
        corr_df = compute_correlations(df)
        if corr_df.empty:
            st.info("Need at least 2 numeric columns for correlations.")
        else:
            st.dataframe(corr_df, width="stretch", hide_index=True)

    with tab_sql:
        st.write("Query table `data` safely using in-memory DuckDB or SQLite (read-only only).")
        col_eng, col_pre = st.columns([1, 2])
        engine = col_eng.selectbox("SQL Engine", ["duckdb", "sqlite"])
        preset = col_pre.selectbox(
            "Sample safe query",
            [
                "SELECT state, ROUND(SUM(revenue), 2) AS total_revenue, SUM(units_sold) AS units FROM data GROUP BY state ORDER BY total_revenue DESC",
                "SELECT substr(order_date, 1, 7) AS month, ROUND(SUM(revenue), 2) AS revenue FROM data WHERE state = 'Maharashtra' GROUP BY month ORDER BY month",
                "SELECT order_id, order_date, city, product, discount_pct, revenue FROM data WHERE discount_pct > 12 ORDER BY discount_pct DESC",
            ],
        )
        sql_query = st.text_area("SQL Query", value=preset, height=110)
        if st.button("Run Safe SQL Query", type="primary"):
            try:
                res = run_safe_sql(df, sql_query, engine=engine)
                st.success(f"Executed on {res.engine} · Returned {res.row_count} row(s).")
                st.dataframe(res.result_df, width="stretch", hide_index=True)
            except (SQLValidationError, RuntimeError) as exc:
                st.error(str(exc))


# ---------------------------------------------------------------------------
# 7. ML Predictions
# ---------------------------------------------------------------------------
def render_ml_page() -> None:
    st.title("ML Predictions (Scikit-learn)")
    df = st.session_state.dataset_df
    report = ensure_quality_report()
    if df is None or report is None:
        st.info("Load a dataset first from Home Dashboard or Upload Dataset.")
        return

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    date_cols = report.datetime_columns

    tab_anom, tab_fc, tab_drv = st.tabs(["Anomaly Detection", "Forecasting", "Driver Importance"])

    with tab_anom:
        feats = st.multiselect("Numeric features", options=numeric_cols, default=numeric_cols)
        contam = st.slider("Expected anomaly fraction (contamination)", 0.02, 0.25, 0.10, 0.01)
        if st.button("Run Isolation Forest", type="primary"):
            res = detect_anomalies_isolation_forest(df, feature_columns=feats, contamination=contam)
            if "error" in res:
                st.error(res["error"])
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Rows", res["total_rows"])
                c2.metric("Anomalies Flagged", res["anomaly_count"])
                c3.metric("Share", f"{res['anomaly_pct']}%")
                if len(feats) >= 2:
                    fig, exp = build_plotly_chart(
                        res["scored_df"],
                        "scatter",
                        x_col=feats[0],
                        y_col=feats[1],
                        color_col="is_anomaly",
                        title=f"Anomalies: {feats[0]} vs {feats[1]}",
                    )
                    st.plotly_chart(fig, width="stretch")
                    st.caption(exp)
                st.dataframe(res["anomalies_df"], width="stretch", hide_index=True)
                for lim in res["limitations"]:
                    st.caption(f"Limitation: {lim}")

    with tab_fc:
        if not date_cols or not numeric_cols:
            st.warning("Need a datetime column and a numeric column for forecasting.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            d_col = c1.selectbox("Date column", date_cols)
            t_col = c2.selectbox("Target metric", numeric_cols)
            freq = c3.selectbox("Frequency", ["W", "M"])
            horizon = int(c4.number_input("Horizon", 1, 12, 4))
            if st.button("Run Forecast", type="primary"):
                res = forecast_time_series(df, d_col, t_col, freq=freq, horizon=horizon)
                if "error" in res:
                    st.error(res["error"])
                else:
                    m = res["metrics"]
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("Model", res["model"])
                    mc2.metric("Trend", res["trend_direction"].title())
                    mc3.metric("Holdout MAE", str(m["MAE"]))
                    mc4.metric("Holdout RMSE", str(m["RMSE"]))
                    st.dataframe(res["forecast_df"], width="stretch", hide_index=True)
                    st.line_chart(res["history_df"].set_index("period_date")[["actual", "trend_fit"]], width="stretch")
                    for lim in res["limitations"]:
                        st.caption(f"Limitation: {lim}")

    with tab_drv:
        target = st.selectbox("Target column", numeric_cols, key="ml_drv_target")
        if st.button("Train Driver Model", type="primary"):
            res = analyze_driver_importance(df, target_column=target)
            if "error" in res:
                st.error(res["error"])
            else:
                m = res["metrics"]
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Train / Test Rows", f"{m['train_rows']} / {m['test_rows']}")
                mc2.metric("Test MAE", f"{m['MAE']:,.2f}")
                mc3.metric("Test R²", str(m["R2"]))
                fig, _ = build_plotly_chart(res["importance_df"], "bar", x_col="Feature", y_col="Importance %", title=f"Driver Importance for {target} (%)")
                st.plotly_chart(fig, width="stretch")
                st.dataframe(res["importance_df"], width="stretch", hide_index=True)
                for lim in res["limitations"]:
                    st.caption(f"Limitation: {lim}")


# ---------------------------------------------------------------------------
# 8. Visualizations Builder
# ---------------------------------------------------------------------------
def render_visualizations_page() -> None:
    st.title("Visualizations")
    df = st.session_state.dataset_df
    if df is None:
        st.info("Load a dataset first from Home Dashboard or Upload Dataset.")
        return

    all_cols = df.columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    c1, c2, c3, c4 = st.columns(4)
    chart_type = c1.selectbox("Chart Type", ["bar", "line", "pie", "histogram", "scatter"])
    x_col = c2.selectbox("X / Category Column", all_cols, index=0)
    y_col = c3.selectbox("Y / Numeric Column", num_cols if num_cols else all_cols, index=0)
    color_choice = c4.selectbox("Color Group (optional)", ["None", *all_cols], index=0)
    color_col = None if color_choice == "None" else color_choice

    try:
        fig, explanation = build_plotly_chart(
            df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col if chart_type != "histogram" else None,
            color_col=color_col,
        )
        st.plotly_chart(fig, width="stretch")
        st.info(explanation)
    except ValueError as exc:
        st.error(str(exc))


# ---------------------------------------------------------------------------
# 9. Download Reports (Human-in-the-Loop Approval + ReportLab PDF)
# ---------------------------------------------------------------------------
def render_reports_page() -> None:
    st.title("Download Reports (PDF)")
    history = st.session_state.analysis_history
    if not history:
        st.info("Run at least one question in Ask AI Analyst first, then return here to review and export a PDF report.")
        return

    labels = [f"[{idx + 1}] {rec['timestamp']} — {rec['question'][:70]}" for idx, rec in enumerate(history)]
    selected_idx = st.selectbox("Select an analysis to export", range(len(labels)), format_func=lambda i: labels[i], index=len(labels) - 1)
    record = history[selected_idx]

    val_report = record.get("details", {}).get("validation_report")
    _render_validation_banner(val_report)
    with st.expander("Preview Report Content", expanded=True):
        st.markdown(f"Question: {record['question']}")
        st.markdown(record["answer"])

    approved = st.checkbox("Human-in-the-Loop Approval: I have reviewed the findings and validation status above.")
    save_copy = st.checkbox("Also save a copy inside the local `reports/` folder", value=True)

    if approved:
        if st.button("Generate PDF Report", type="primary"):
            pdf_bytes, filename, saved_path = generate_report_from_record(record, save_to_disk=save_copy)
            st.success(f"PDF generated ({len(pdf_bytes):,} bytes)." + (f" Saved to `{saved_path.name}`." if saved_path else ""))
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=filename,
                mime="application/pdf",
                type="primary",
            )


# ---------------------------------------------------------------------------
# 10. Analysis History
# ---------------------------------------------------------------------------
def render_history_page() -> None:
    st.title("Analysis History")
    history = st.session_state.analysis_history
    if not history:
        st.info("No analyses recorded yet in this session. Visit Ask AI Analyst to run your first workflow!")
        return

    summary_rows = []
    for idx, rec in enumerate(history, start=1):
        val = (rec.get("details", {}).get("validation_report") or {})
        summary_rows.append(
            {
                "#": idx,
                "Timestamp": rec["timestamp"],
                "Dataset": rec["dataset_name"],
                "Question": rec["question"][:85],
                "Validation": str(val.get("status", "N/A")).upper(),
                "ML Used": str(bool((rec.get("details", {}).get("plan") or {}).get("needs_ml", False))),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    for idx, rec in enumerate(reversed(history), start=1):
        with st.expander(f"{rec['timestamp']} — {rec['question'][:80]}", expanded=False):
            _render_validation_banner(rec.get("details", {}).get("validation_report"))
            st.markdown(rec["answer"])
            if rec.get("details"):
                _render_agent_details(rec["details"])


def main() -> None:
    init_session_state()
    page = render_sidebar()

    routes = {
        "Home Dashboard": render_home_page,
        "Upload Dataset": render_upload_page,
        "Dataset Overview": render_overview_page,
        "Ask AI Analyst": render_ask_ai_page,
        "Data Quality Analysis": render_quality_page,
        "Business Insights": render_business_insights_page,
        "ML Predictions": render_ml_page,
        "Visualizations": render_visualizations_page,
        "Download Reports": render_reports_page,
        "Analysis History": render_history_page,
    }
    routes[page]()


if __name__ == "__main__":
    main()
