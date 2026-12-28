"""Phase 4: Predefined, validated Pandas analysis tools.

Security principle:
We NEVER execute unrestricted LLM-generated Python (`exec`/`eval`). Instead,
our agents call these deterministic, type-checked analytical tools.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_AGGS = {"sum", "mean", "median", "count", "min", "max", "nunique"}


def _apply_filters(df: pd.DataFrame, filters: dict[str, Any] | None = None) -> pd.DataFrame:
    """Filter DataFrame rows safely using exact equality (case-insensitive for strings)."""
    if not filters:
        return df

    filtered = df.copy()
    for col, value in filters.items():
        if col not in filtered.columns:
            raise ValueError(f"Filter column '{col}' does not exist in dataset.")
        if isinstance(value, str):
            filtered = filtered[
                filtered[col].astype(str).str.strip().str.lower() == value.strip().lower()
            ]
        elif isinstance(value, list):
            lowered_vals = {str(v).strip().lower() for v in value}
            filtered = filtered[filtered[col].astype(str).str.strip().str.lower().isin(lowered_vals)]
        else:
            filtered = filtered[filtered[col] == value]
    return filtered


def summarize_numeric_kpi(
    df: pd.DataFrame,
    column: str,
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate core KPI summary metrics for a numeric column."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")
    if not pd.api.types.is_numeric_dtype(df[column].dtype):
        raise ValueError(f"Column '{column}' must be numeric.")

    subset = _apply_filters(df, filters)
    series = subset[column].dropna()
    if series.empty:
        return {"column": column, "filters": filters or {}, "row_count": 0, "message": "No matching rows."}

    return {
        "column": column,
        "filters": filters or {},
        "row_count": int(len(series)),
        "sum": round(float(series.sum()), 2),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
        "std": round(float(series.std(ddof=1)), 2) if len(series) > 1 else 0.0,
    }


def group_and_aggregate(
    df: pd.DataFrame,
    group_by: str | list[str],
    metric: str,
    agg: str = "sum",
    filters: dict[str, Any] | None = None,
    top_n: int = 15,
    sort_desc: bool = True,
) -> pd.DataFrame:
    """Group rows by one or more columns and aggregate a numeric metric."""
    group_cols = [group_by] if isinstance(group_by, str) else list(group_by)
    for col in group_cols:
        if col not in df.columns:
            raise ValueError(f"Group-by column '{col}' not found.")
    if metric not in df.columns:
        raise ValueError(f"Metric column '{metric}' not found.")
    if agg not in ALLOWED_AGGS:
        raise ValueError(f"Aggregation '{agg}' not allowed. Choose from {sorted(ALLOWED_AGGS)}.")

    subset = _apply_filters(df, filters)
    if subset.empty:
        return pd.DataFrame(columns=[*group_cols, f"{metric}_{agg}"])

    out_col = f"{metric}_{agg}"
    grouped = (
        subset.groupby(group_cols, dropna=False)[metric]
        .agg(agg)
        .reset_index(name=out_col)
    )
    if pd.api.types.is_numeric_dtype(grouped[out_col].dtype):
        grouped[out_col] = grouped[out_col].round(2)

    grouped = grouped.sort_values(by=out_col, ascending=not sort_desc).head(top_n).reset_index(drop=True)
    return grouped


def compare_time_periods(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    filters: dict[str, Any] | None = None,
    freq: str = "M",
    agg: str = "sum",
) -> pd.DataFrame:
    """Aggregate a metric across time periods and compute period-over-period change."""
    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found.")
    if metric not in df.columns:
        raise ValueError(f"Metric column '{metric}' not found.")
    if agg not in ALLOWED_AGGS:
        raise ValueError(f"Aggregation '{agg}' not allowed.")

    subset = _apply_filters(df, filters).copy()
    subset["_dt"] = pd.to_datetime(subset[date_column], errors="coerce")
    subset = subset.dropna(subset=["_dt"])
    if subset.empty:
        return pd.DataFrame(columns=["period", metric, "prev_value", "abs_change", "pct_change"])

    period_key = "ME" if freq == "M" else freq
    subset["_period"] = subset["_dt"].dt.to_period(freq).astype(str) if freq in ("M", "Q", "Y", "W") else subset["_dt"].dt.to_period(period_key).astype(str)

    result = (
        subset.groupby("_period")[metric]
        .agg(agg)
        .reset_index()
        .rename(columns={"_period": "period", metric: f"{metric}_{agg}"})
        .sort_values("period")
        .reset_index(drop=True)
    )
    val_col = f"{metric}_{agg}"
    result[val_col] = result[val_col].round(2)
    result["prev_value"] = result[val_col].shift(1).round(2)
    result["abs_change"] = (result[val_col] - result["prev_value"]).round(2)
    result["pct_change"] = np.where(
        (result["prev_value"].notna()) & (result["prev_value"] != 0),
        ((result["abs_change"] / result["prev_value"]) * 100).round(2),
        np.nan,
    )
    return result


def compare_latest_period_drivers(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    filters: dict[str, Any] | None = None,
    candidate_dimensions: list[str] | None = None,
) -> dict[str, Any]:
    """Compare the latest month vs the previous month across key business dimensions.

    Also computes a deduplicated check when duplicate rows exist, so our analysis
    never hides data-quality impact.
    """
    subset = _apply_filters(df, filters).copy()
    subset["_dt"] = pd.to_datetime(subset[date_column], errors="coerce")
    subset = subset.dropna(subset=["_dt"])

    if subset.empty:
        return {"error": "No valid dated rows matched the filters."}

    subset["_month"] = subset["_dt"].dt.to_period("M").astype(str)
    months = sorted(subset["_month"].unique().tolist())
    if len(months) < 2:
        return {"error": f"Need at least 2 months to compare period change; found: {months}."}

    prev_month, curr_month = months[-2], months[-1]
    prev_df = subset[subset["_month"] == prev_month]
    curr_df = subset[subset["_month"] == curr_month]

    prev_total = round(float(prev_df[metric].sum()), 2)
    curr_total = round(float(curr_df[metric].sum()), 2)
    abs_change = round(curr_total - prev_total, 2)
    pct_change = round((abs_change / prev_total) * 100, 2) if prev_total else 0.0

    # Check impact of exact duplicates inside the filtered slice
    raw_dup_count = int(subset.drop(columns=["_dt", "_month"]).duplicated(keep="first").sum())
    dedup_note = None
    if raw_dup_count > 0:
        dedup_subset = subset.drop_duplicates(subset=[c for c in df.columns], keep="first")
        d_prev = round(float(dedup_subset[dedup_subset["_month"] == prev_month][metric].sum()), 2)
        d_curr = round(float(dedup_subset[dedup_subset["_month"] == curr_month][metric].sum()), 2)
        d_pct = round(((d_curr - d_prev) / d_prev) * 100, 2) if d_prev else 0.0
        dedup_note = {
            "duplicate_rows_in_slice": raw_dup_count,
            "dedup_prev_total": d_prev,
            "dedup_curr_total": d_curr,
            "dedup_abs_change": round(d_curr - d_prev, 2),
            "dedup_pct_change": d_pct,
        }

    # Dimension breakdowns (e.g., city, category, product, sales_channel)
    if candidate_dimensions is None:
        candidate_dimensions = [
            c
            for c in df.columns
            if c not in {date_column, metric}
            and not pd.api.types.is_numeric_dtype(df[c].dtype)
            and 1 < df[c].nunique(dropna=True) <= 20
        ]

    breakdowns: dict[str, pd.DataFrame] = {}
    for dim in candidate_dimensions[:5]:
        if dim not in df.columns:
            continue
        p = prev_df.groupby(dim, dropna=False)[metric].sum().rename(prev_month)
        c = curr_df.groupby(dim, dropna=False)[metric].sum().rename(curr_month)
        comp = pd.concat([p, c], axis=1).fillna(0.0)
        comp["abs_change"] = (comp[curr_month] - comp[prev_month]).round(2)
        comp["pct_change"] = np.where(
            comp[prev_month] != 0,
            ((comp["abs_change"] / comp[prev_month]) * 100).round(2),
            np.nan,
        )
        comp = comp.round(2).sort_values("abs_change", ascending=True).reset_index()
        breakdowns[dim] = comp

    # Compare numeric driver averages (e.g., units_sold, discount_pct, profit)
    numeric_drivers: list[dict[str, Any]] = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col == metric:
            continue
        p_mean = float(prev_df[col].mean()) if prev_df[col].notna().any() else 0.0
        c_mean = float(curr_df[col].mean()) if curr_df[col].notna().any() else 0.0
        p_sum = float(prev_df[col].sum())
        c_sum = float(curr_df[col].sum())
        numeric_drivers.append(
            {
                "column": col,
                f"{prev_month}_mean": round(p_mean, 2),
                f"{curr_month}_mean": round(c_mean, 2),
                "mean_diff": round(c_mean - p_mean, 2),
                f"{prev_month}_sum": round(p_sum, 2),
                f"{curr_month}_sum": round(c_sum, 2),
            }
        )

    logger.info(
        "Driver comparison complete (%s -> %s, %s: %.2f -> %.2f, %.2f%%)",
        prev_month,
        curr_month,
        metric,
        prev_total,
        curr_total,
        pct_change,
    )
    return {
        "metric": metric,
        "filters": filters or {},
        "prev_month": prev_month,
        "curr_month": curr_month,
        "prev_row_count": int(len(prev_df)),
        "curr_row_count": int(len(curr_df)),
        "prev_total": prev_total,
        "curr_total": curr_total,
        "abs_change": abs_change,
        "pct_change": pct_change,
        "deduplicated_check": dedup_note,
        "numeric_drivers": pd.DataFrame(numeric_drivers),
        "dimension_breakdowns": breakdowns,
    }


def compute_correlations(df: pd.DataFrame, target_column: str | None = None) -> pd.DataFrame:
    """Compute Pearson correlation matrix among numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return pd.DataFrame()

    corr = numeric_df.corr().round(3)
    if target_column and target_column in corr.columns:
        out = (
            corr[[target_column]]
            .drop(index=target_column)
            .sort_values(by=target_column, key=lambda s: s.abs(), ascending=False)
            .reset_index()
            .rename(columns={"index": "feature", target_column: f"corr_with_{target_column}"})
        )
        return out
    return corr.reset_index().rename(columns={"index": "column"})
