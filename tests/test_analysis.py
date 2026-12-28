"""Unit tests for Phase 2 data quality, Phase 4 Pandas tools, and Phase 6 ML tools."""

from backend.tools.data_loader import load_sample_dataset
from backend.tools.data_quality import generate_data_quality_report
from backend.tools.ml_tools import (
    analyze_driver_importance,
    detect_anomalies_isolation_forest,
    forecast_time_series,
)
from backend.tools.pandas_tools import (
    compare_latest_period_drivers,
    compare_time_periods,
    group_and_aggregate,
    summarize_numeric_kpi,
)


def test_data_quality_detects_planted_issues():
    df = load_sample_dataset().df
    report = generate_data_quality_report(df)
    assert "order_date" in report.datetime_columns
    assert report.duplicate_count == 1
    assert report.overview["missing_cells"] == 2
    assert 0 <= report.quality_score <= 100
    assert set(report.missing_summary["Column"].tolist()) == {"sales_channel", "customer_segment"}


def test_pandas_kpi_and_group_by():
    df = load_sample_dataset().df
    kpi = summarize_numeric_kpi(df, "revenue", filters={"state": "Maharashtra"})
    assert kpi["row_count"] == 18
    assert kpi["sum"] > 0

    grouped = group_and_aggregate(df, "state", "revenue", agg="sum")
    assert grouped.iloc[0]["state"] == "Maharashtra"


def test_pandas_period_and_driver_comparison():
    df = load_sample_dataset().df
    period = compare_time_periods(df, "order_date", "revenue", filters={"state": "Maharashtra"})
    assert list(period["period"]) == ["2026-09", "2026-10", "2026-11"]

    drv = compare_latest_period_drivers(df, "order_date", "revenue", filters={"state": "Maharashtra"})
    assert drv["prev_month"] == "2026-10"
    assert drv["curr_month"] == "2026-11"
    assert drv["pct_change"] < 0
    assert drv["deduplicated_check"]["duplicate_rows_in_slice"] == 1
    assert drv["deduplicated_check"]["dedup_pct_change"] < drv["pct_change"]


def test_ml_isolation_forest_forecast_and_drivers():
    df = load_sample_dataset().df

    anom = detect_anomalies_isolation_forest(df, contamination=0.10)
    assert "error" not in anom
    assert anom["anomaly_count"] > 0
    assert "primary_reason" in anom["anomalies_df"].columns

    fc = forecast_time_series(df, "order_date", "revenue", freq="W", horizon=4)
    assert "error" not in fc
    assert len(fc["forecast_df"]) == 4
    assert fc["limitations"]

    rf = analyze_driver_importance(df, "revenue")
    assert "error" not in rf
    assert not rf["importance_df"].empty
    assert "revenue" not in rf["features_used"]
    assert "profit" not in rf["features_used"]
