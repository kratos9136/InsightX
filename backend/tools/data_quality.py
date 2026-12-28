"""Phase 2: Data understanding and data-quality analysis tools.

Design principle:
Pure Python + Pandas + NumPy with ZERO Streamlit imports, so the same functions
can be called from the UI, LangGraph agents (Phase 5), FastAPI, and Pytest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd

from backend.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DataQualityReport:
    """Structured snapshot of a dataset's structure, stats, and quality checks."""

    overview: dict[str, Any]
    column_profile: pd.DataFrame
    missing_summary: pd.DataFrame
    duplicate_count: int
    duplicate_pct: float
    duplicate_samples: pd.DataFrame
    outlier_summary: pd.DataFrame
    numeric_stats: pd.DataFrame
    categorical_stats: pd.DataFrame
    datetime_columns: list[str]
    quality_score: float
    quality_grade: str
    warnings_list: list[str]


def _is_text_like_series(series: pd.Series) -> bool:
    """Return True for object or Pandas string columns across Pandas 2.x/3.x."""
    return bool(
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
    )


def detect_datetime_columns(df: pd.DataFrame, sample_size: int = 100) -> list[str]:
    """Identify columns that already hold datetimes or parse cleanly as dates."""
    detected: list[str] = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            detected.append(str(col))
            continue

        if not _is_text_like_series(series):
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        # Heuristic: avoid treating pure numbers as dates
        sample = non_null.astype(str).str.strip().head(sample_size)
        if sample.str.fullmatch(r"\d+(\.\d+)?").all():
            continue

        # Check column name hint or explicit date separators (-, /)
        name_hint = any(token in str(col).lower() for token in ("date", "time", "month", "year"))
        has_date_sep = sample.str.contains(r"[-/]", regex=True).mean() >= 0.7
        if not (name_hint or has_date_sep):
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce")

        if parsed.notna().mean() >= 0.8:
            detected.append(str(col))

    return detected


def _classify_column(series: pd.Series, is_datetime: bool, total_rows: int) -> str:
    """Assign a human-readable semantic role to a column."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean"
    if is_datetime:
        return "datetime"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "numeric"

    non_null = series.dropna()
    if non_null.empty:
        return "empty"

    unique_count = int(non_null.nunique())
    col_lower = str(series.name).lower()
    if unique_count >= max(10, int(0.9 * len(non_null))) and (
        col_lower.endswith("_id") or col_lower == "id" or "order_id" in col_lower
    ):
        return "identifier"

    avg_length = float(non_null.astype(str).str.len().mean())
    if avg_length > 40 and unique_count > max(10, int(0.5 * max(total_rows, 1))):
        return "text"
    return "categorical"


def profile_columns(df: pd.DataFrame, datetime_columns: list[str]) -> pd.DataFrame:
    """Create a column-by-column profile table for data understanding."""
    total_rows = len(df)
    dt_set = set(datetime_columns)
    records: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        unique_count = int(non_null.nunique())
        unique_pct = round((unique_count / len(non_null)) * 100, 2) if len(non_null) else 0.0
        sample_vals = ", ".join(str(v) for v in non_null.drop_duplicates().head(3).tolist())

        records.append(
            {
                "Column": str(col),
                "Data Type": str(series.dtype),
                "Semantic Role": _classify_column(series, str(col) in dt_set, total_rows),
                "Non-Null": int(len(non_null)),
                "Missing": missing_count,
                "Missing %": missing_pct,
                "Unique Values": unique_count,
                "Unique %": unique_pct,
                "Sample Values": sample_vals or "—",
            }
        )

    return pd.DataFrame(records)


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize only columns that have missing values, with severity labels."""
    total_rows = len(df)
    records: list[dict[str, Any]] = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count == 0:
            continue
        pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        if pct >= 20:
            severity = "High"
        elif pct >= 5:
            severity = "Medium"
        else:
            severity = "Low"
        records.append(
            {
                "Column": str(col),
                "Missing Count": missing_count,
                "Missing %": pct,
                "Severity": severity,
            }
        )

    if not records:
        return pd.DataFrame(columns=["Column", "Missing Count", "Missing %", "Severity"])

    return (
        pd.DataFrame(records)
        .sort_values(by="Missing Count", ascending=False)
        .reset_index(drop=True)
    )


def analyze_duplicates(df: pd.DataFrame, max_samples: int = 20) -> tuple[int, float, pd.DataFrame]:
    """Count exact duplicate rows and return sample matching rows for inspection."""
    total_rows = len(df)
    duplicate_mask_extra = df.duplicated(keep="first")
    duplicate_count = int(duplicate_mask_extra.sum())
    duplicate_pct = round((duplicate_count / total_rows) * 100, 2) if total_rows else 0.0

    if duplicate_count == 0:
        return 0, 0.0, pd.DataFrame(columns=df.columns)

    # keep=False shows BOTH the original and the duplicate copy so users can verify them
    duplicate_samples = df[df.duplicated(keep=False)].head(max_samples).copy()
    return duplicate_count, duplicate_pct, duplicate_samples


def detect_numeric_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Flag potential numeric outliers using the standard 1.5 * IQR rule."""
    records: list[dict[str, Any]] = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = int(((series < lower_bound) | (series > upper_bound)).sum())
        outlier_pct = round((outlier_count / len(series)) * 100, 2)

        records.append(
            {
                "Column": str(col),
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "Lower Bound": round(lower_bound, 2),
                "Upper Bound": round(upper_bound, 2),
                "Outlier Count": outlier_count,
                "Outlier %": outlier_pct,
            }
        )

    if not records:
        return pd.DataFrame(
            columns=[
                "Column",
                "Q1",
                "Q3",
                "Lower Bound",
                "Upper Bound",
                "Outlier Count",
                "Outlier %",
            ]
        )

    return (
        pd.DataFrame(records)
        .sort_values(by="Outlier Count", ascending=False)
        .reset_index(drop=True)
    )


def compute_descriptive_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return numeric and categorical descriptive statistics tables."""
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        num_stats = numeric_df.describe().T.round(2)
        num_stats.index.name = "Column"
        num_stats = num_stats.reset_index()
    else:
        num_stats = pd.DataFrame()

    cat_records: list[dict[str, Any]] = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col].dtype):
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        vc = series.value_counts()
        cat_records.append(
            {
                "Column": str(col),
                "Count": int(len(series)),
                "Unique": int(series.nunique()),
                "Top Value": str(vc.index[0]),
                "Top Frequency": int(vc.iloc[0]),
                "Top Share %": round((int(vc.iloc[0]) / len(series)) * 100, 2),
            }
        )
    cat_stats = pd.DataFrame(cat_records)
    return num_stats, cat_stats


def _score_to_grade(score: float) -> str:
    """Convert numeric quality score (0-100) into a simple letter label."""
    if score >= 90:
        return "A (Excellent)"
    if score >= 75:
        return "B (Good)"
    if score >= 60:
        return "C (Fair)"
    return "D (Needs Cleaning)"


def _compute_quality_score(
    df: pd.DataFrame,
    missing_summary: pd.DataFrame,
    duplicate_count: int,
    duplicate_pct: float,
    outlier_summary: pd.DataFrame,
) -> tuple[float, list[str]]:
    """Calculate a transparent 0-100 quality score and human-readable warnings."""
    score = 100.0
    warnings_list: list[str] = []

    total_cells = max(df.shape[0] * df.shape[1], 1)
    total_missing = int(df.isna().sum().sum())
    missing_cell_pct = (total_missing / total_cells) * 100

    if total_missing > 0:
        penalty = min(35.0, missing_cell_pct * 2.0 + len(missing_summary) * 1.5)
        score -= penalty
        cols_str = ", ".join(missing_summary["Column"].tolist()[:5])
        warnings_list.append(
            f"{total_missing} missing cell(s) detected ({missing_cell_pct:.2f}% of all cells) "
            f"in: {cols_str}."
        )

    if duplicate_count > 0:
        penalty = min(25.0, duplicate_pct * 2.0 + 3.0)
        score -= penalty
        warnings_list.append(
            f"{duplicate_count} exact duplicate row(s) detected ({duplicate_pct:.2f}% of rows). "
            "Duplicates can inflate sums like revenue and order counts."
        )

    constant_cols = [str(col) for col in df.columns if df[col].dropna().nunique() <= 1]
    if constant_cols:
        penalty = min(15.0, len(constant_cols) * 3.0)
        score -= penalty
        warnings_list.append(
            f"Constant or empty column(s) with <=1 unique value: {', '.join(constant_cols[:5])}."
        )

    if not outlier_summary.empty:
        total_outliers = int(outlier_summary["Outlier Count"].sum())
        if total_outliers > 0:
            penalty = min(15.0, total_outliers * 0.5)
            score -= penalty
            outlier_cols = ", ".join(
                outlier_summary.loc[outlier_summary["Outlier Count"] > 0, "Column"].tolist()[:5]
            )
            warnings_list.append(
                f"{total_outliers} potential numeric outlier(s) flagged via IQR rule in: "
                f"{outlier_cols}. Review before removing—high values may be valid big orders."
            )

    if not warnings_list:
        warnings_list.append("No major data quality issues detected in automated checks.")

    final_score = round(max(0.0, min(100.0, score)), 1)
    return final_score, warnings_list


def generate_data_quality_report(df: pd.DataFrame) -> DataQualityReport:
    """Run all Phase 2 data understanding and quality checks on a DataFrame."""
    datetime_columns = detect_datetime_columns(df)
    column_profile = profile_columns(df, datetime_columns)
    missing_summary = analyze_missing_values(df)
    duplicate_count, duplicate_pct, duplicate_samples = analyze_duplicates(df)
    outlier_summary = detect_numeric_outliers_iqr(df)
    numeric_stats, categorical_stats = compute_descriptive_stats(df)
    quality_score, warnings_list = _compute_quality_score(
        df=df,
        missing_summary=missing_summary,
        duplicate_count=duplicate_count,
        duplicate_pct=duplicate_pct,
        outlier_summary=outlier_summary,
    )

    total_cells = int(df.shape[0] * df.shape[1])
    total_missing = int(df.isna().sum().sum())
    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024, 2)

    overview: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_cells": total_cells,
        "missing_cells": total_missing,
        "missing_pct": round((total_missing / total_cells) * 100, 2) if total_cells else 0.0,
        "duplicate_rows": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "numeric_columns": int(len(df.select_dtypes(include=[np.number]).columns)),
        "categorical_columns": int(
            (column_profile["Semantic Role"] == "categorical").sum()
            if not column_profile.empty
            else 0
        ),
        "datetime_columns": len(datetime_columns),
        "memory_kb": memory_kb,
    }

    logger.info(
        "Generated data quality report: %d rows, %d cols, score=%.1f/100, %d duplicates, %d missing cells",
        overview["rows"],
        overview["columns"],
        quality_score,
        duplicate_count,
        total_missing,
    )

    return DataQualityReport(
        overview=overview,
        column_profile=column_profile,
        missing_summary=missing_summary,
        duplicate_count=duplicate_count,
        duplicate_pct=duplicate_pct,
        duplicate_samples=duplicate_samples,
        outlier_summary=outlier_summary,
        numeric_stats=numeric_stats,
        categorical_stats=categorical_stats,
        datetime_columns=datetime_columns,
        quality_score=quality_score,
        quality_grade=_score_to_grade(quality_score),
        warnings_list=warnings_list,
    )


def format_context_for_llm(
    report: DataQualityReport,
    dataset_name: str,
    df: pd.DataFrame | None = None,
    include_sample_rows: bool = True,
    max_sample_rows: int = 5,
) -> str:
    """Build a compact, grounded text summary for Phase 3 LLM questions.

    Keeping this summary compact saves API tokens and prevents exposing an
    entire private spreadsheet to the LLM provider.
    """
    ov = report.overview
    lines: list[str] = [
        f"DATASET NAME: {dataset_name}",
        f"SHAPE: {ov['rows']} rows x {ov['columns']} columns",
        f"DATA QUALITY SCORE: {report.quality_score}/100 ({report.quality_grade})",
        f"MISSING CELLS: {ov['missing_cells']} ({ov['missing_pct']}%)",
        f"EXACT DUPLICATE ROWS: {ov['duplicate_rows']} ({ov['duplicate_pct']}%)",
        f"DETECTED DATETIME COLUMNS: {', '.join(report.datetime_columns) or 'None'}",
        "",
        "COLUMNS & PROFILES:",
    ]

    for _, row in report.column_profile.iterrows():
        lines.append(
            f"- {row['Column']} ({row['Data Type']}, role={row['Semantic Role']}): "
            f"missing={row['Missing']} ({row['Missing %']}%), "
            f"unique={row['Unique Values']}, examples=[{row['Sample Values']}]"
        )

    if not report.numeric_stats.empty:
        lines.append("")
        lines.append("NUMERIC SUMMARY STATISTICS:")
        lines.append(report.numeric_stats.to_string(index=False))

    if not report.categorical_stats.empty:
        lines.append("")
        lines.append("CATEGORICAL SUMMARY:")
        lines.append(report.categorical_stats.to_string(index=False))

    if not report.outlier_summary.empty:
        active_outliers = report.outlier_summary[report.outlier_summary["Outlier Count"] > 0]
        if not active_outliers.empty:
            lines.append("")
            lines.append("POTENTIAL IQR OUTLIERS:")
            lines.append(active_outliers.to_string(index=False))

    lines.append("")
    lines.append("QUALITY WARNINGS:")
    for warning in report.warnings_list:
        lines.append(f"- {warning}")

    if include_sample_rows and df is not None and not df.empty:
        lines.append("")
        lines.append(f"SAMPLE ROWS (first {min(max_sample_rows, len(df))} rows only):")
        lines.append(df.head(max_sample_rows).to_csv(index=False).strip())

    return "\n".join(lines)
