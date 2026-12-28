"""Phase 7: Visualization tools (Plotly interactive + Matplotlib static PNG).

Design principle:
Pure Python charting helpers with ZERO Streamlit imports. Plotly figures power
the interactive UI, while Matplotlib PNG bytes embed cleanly inside ReportLab PDFs
without requiring external browser binaries (like Kaleido/Chromium).
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd

from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Clean, modern corporate palette
PALETTE = ["#2563EB", "#0D9488", "#F59E0B", "#DC2626", "#7C3AED", "#0891B2", "#65A30D"]


def build_plotly_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str | None = None,
    y_col: str | None = None,
    color_col: str | None = None,
    title: str = "",
) -> tuple[Any, str]:
    """Create a Plotly figure and a plain-English explanation of what it shows."""
    import plotly.express as px

    if df.empty:
        raise ValueError("Cannot generate a chart from an empty dataset.")

    chart_type = chart_type.lower().strip()
    color_arg = color_col if color_col and color_col in df.columns else None

    if chart_type == "bar":
        if not x_col or not y_col:
            raise ValueError("Bar chart requires both X and Y columns.")
        plot_df = df.groupby(x_col, dropna=False)[y_col].sum().reset_index()
        plot_df = plot_df.sort_values(y_col, ascending=False).head(15)
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            color=x_col if not color_arg else None,
            title=title or f"Total {y_col} by {x_col}",
            color_discrete_sequence=PALETTE,
            text_auto=".2s",
        )
        fig.update_layout(showlegend=False, xaxis_title=x_col, yaxis_title=y_col)
        top_row = plot_df.iloc[0]
        explanation = (
            f"Bar chart comparing total `{y_col}` across `{x_col}` categories. "
            f"Highest value: {top_row[x_col]} ({top_row[y_col]:,.2f})."
        )

    elif chart_type == "line":
        if not x_col or not y_col:
            raise ValueError("Line chart requires both X and Y columns.")
        work = df.copy()
        work["_x"] = pd.to_datetime(work[x_col], errors="coerce")
        if work["_x"].notna().mean() >= 0.7:
            work["_period"] = work["_x"].dt.to_period("M").astype(str)
            group_cols = ["_period", color_arg] if color_arg else ["_period"]
            plot_df = work.groupby(group_cols, dropna=False)[y_col].sum().reset_index().sort_values("_period")
            fig = px.line(
                plot_df,
                x="_period",
                y=y_col,
                color=color_arg,
                markers=True,
                title=title or f"{y_col} Trend Over Time ({x_col})",
                color_discrete_sequence=PALETTE,
            )
            fig.update_layout(xaxis_title="Month", yaxis_title=y_col)
        else:
            plot_df = work.sort_values(x_col)
            fig = px.line(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_arg,
                markers=True,
                title=title or f"{y_col} by {x_col}",
                color_discrete_sequence=PALETTE,
            )
        explanation = f"Line chart showing how `{y_col}` changes across `{x_col}` to highlight upward/downward trends."

    elif chart_type == "pie":
        if not x_col or not y_col:
            raise ValueError("Pie chart requires category (X) and numeric value (Y) columns.")
        plot_df = df.groupby(x_col, dropna=False)[y_col].sum().reset_index()
        plot_df = plot_df[plot_df[y_col] >= 0].sort_values(y_col, ascending=False).head(8)
        fig = px.pie(
            plot_df,
            names=x_col,
            values=y_col,
            hole=0.38,
            title=title or f"Share of {y_col} by {x_col}",
            color_discrete_sequence=PALETTE,
        )
        total = plot_df[y_col].sum()
        top_row = plot_df.iloc[0] if not plot_df.empty else None
        share = (top_row[y_col] / total * 100) if (top_row is not None and total > 0) else 0
        explanation = (
            f"Donut chart showing each `{x_col}`'s proportional share of total `{y_col}`. "
            + (f"Largest segment: {top_row[x_col]} ({share:.1f}%)." if top_row is not None else "")
        )

    elif chart_type == "histogram":
        col = x_col or y_col
        if not col:
            raise ValueError("Histogram requires a numeric column.")
        fig = px.histogram(
            df,
            x=col,
            color=color_arg,
            nbins=15,
            title=title or f"Distribution of {col}",
            color_discrete_sequence=PALETTE,
        )
        series = df[col].dropna()
        explanation = (
            f"Histogram illustrating the distribution and spread of `{col}` "
            f"(median={series.median():,.2f}, mean={series.mean():,.2f})."
        )

    elif chart_type == "scatter":
        if not x_col or not y_col:
            raise ValueError("Scatter plot requires both X and Y numeric columns.")
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_arg,
            title=title or f"Relationship: {x_col} vs {y_col}",
            color_discrete_sequence=PALETTE,
            opacity=0.85,
        )
        corr = None
        if pd.api.types.is_numeric_dtype(df[x_col].dtype) and pd.api.types.is_numeric_dtype(df[y_col].dtype):
            corr = df[[x_col, y_col]].corr().iloc[0, 1]
        explanation = (
            f"Scatter plot comparing `{x_col}` against `{y_col}`."
            + (f" Pearson correlation `r = {corr:.3f}`." if corr is not None and not np.isnan(corr) else "")
        )
    else:
        raise ValueError(f"Unsupported chart type '{chart_type}'. Choose: bar, line, pie, histogram, scatter.")

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=20, t=50, b=40),
        title_font_size=16,
    )
    return fig, explanation


def render_bar_png(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str = "",
    color: str = "#2563EB",
) -> bytes:
    """Render a clean static bar chart as PNG bytes for ReportLab PDF embedding."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=150)
    short_labels = [str(lbl)[:16] for lbl in labels]
    bars = ax.bar(short_labels, values, color=color, edgecolor="none", width=0.6)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#1E293B")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color="#475569")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#334155",
        )

    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def render_line_png(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str = "",
    color: str = "#0D9488",
) -> bytes:
    """Render a clean static line chart as PNG bytes for ReportLab PDF embedding."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 3.1), dpi=150)
    ax.plot(labels, values, marker="o", linewidth=2.2, markersize=6, color=color)
    ax.fill_between(range(len(labels)), values, color=color, alpha=0.10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#1E293B")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color="#475569")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    for i, val in enumerate(values):
        ax.annotate(
            f"{val:,.0f}",
            xy=(i, val),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color="#1E293B",
        )

    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def auto_generate_pdf_charts(
    analysis_tables: dict[str, pd.DataFrame],
    ml_results: dict[str, Any] | None = None,
    metric_name: str = "Value",
) -> list[dict[str, Any]]:
    """Generate up to 2 crisp Matplotlib PNG charts directly from analysis evidence."""
    charts: list[dict[str, Any]] = []

    # 1. Monthly Trend line chart if present
    trend_df = analysis_tables.get("Monthly Trend")
    if isinstance(trend_df, pd.DataFrame) and len(trend_df) >= 2 and "period" in trend_df.columns:
        val_col = trend_df.columns[1]
        png = render_line_png(
            labels=trend_df["period"].astype(str).tolist(),
            values=trend_df[val_col].astype(float).tolist(),
            title=f"Monthly Trend: {val_col}",
            ylabel=val_col,
        )
        charts.append({"title": f"Monthly Trend ({val_col})", "png_bytes": png})

    # 2. First category breakdown or SQL result bar chart
    for key, tbl in analysis_tables.items():
        if len(charts) >= 2:
            break
        if key == "Monthly Trend" or key == "Numeric Driver Comparison":
            continue
        if isinstance(tbl, pd.DataFrame) and not tbl.empty and len(tbl.columns) >= 2:
            label_col = tbl.columns[0]
            num_cols = tbl.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                continue
            val_col = "abs_change" if "abs_change" in num_cols else num_cols[0]
            sub = tbl.head(8)
            color = "#DC2626" if val_col == "abs_change" and (sub[val_col] < 0).any() else "#2563EB"
            png = render_bar_png(
                labels=sub[label_col].astype(str).tolist(),
                values=sub[val_col].astype(float).tolist(),
                title=f"{key} ({val_col})",
                ylabel=val_col,
                color=color,
            )
            charts.append({"title": f"{key} ({val_col})", "png_bytes": png})

    # 3. ML Forecast or Feature Importance chart
    if ml_results and len(charts) < 3:
        if "importance_df" in ml_results:
            imp = ml_results["importance_df"].head(8)
            png = render_bar_png(
                labels=imp["Feature"].astype(str).tolist(),
                values=imp["Importance %"].astype(float).tolist(),
                title=f"Top ML Drivers for {ml_results.get('target_column', metric_name)} (%)",
                ylabel="Importance %",
                color="#7C3AED",
            )
            charts.append({"title": "ML Feature Importance (%)", "png_bytes": png})
        elif "forecast_df" in ml_results and "history_df" in ml_results:
            hdf = ml_results["history_df"]
            fdf = ml_results["forecast_df"]
            labels = [str(d)[:10] for d in hdf["period_date"].tolist()] + [str(d)[:10] for d in fdf["period_date"].tolist()]
            vals = hdf["actual"].astype(float).tolist() + fdf["predicted"].astype(float).tolist()
            png = render_line_png(
                labels=labels[-14:],
                values=vals[-14:],
                title=f"Historical + Forecast ({ml_results.get('target_column', metric_name)})",
                ylabel=ml_results.get("target_column", metric_name),
                color="#7C3AED",
            )
            charts.append({"title": "Historical + Forecast Trend", "png_bytes": png})

    return charts
