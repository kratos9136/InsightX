"""Phase 6: Scikit-learn machine learning tools for InsightX.

Models implemented:
1. Anomaly Detection: IsolationForest (unsupervised) with z-score explanations.
2. Time-Series Forecasting: LinearRegression & Ridge with chronological holdout.
3. Driver / Feature Importance: RandomForestRegressor Pipeline.

Design principle:
Always evaluate models honestly and report sample-size & statistical limitations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.utils.logger import get_logger

logger = get_logger(__name__)


def detect_anomalies_isolation_forest(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    contamination: float | str = "auto",
    random_state: int = 42,
) -> dict[str, Any]:
    """Detect statistically unusual rows using Scikit-learn IsolationForest."""
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cols = [c for c in (feature_columns or numeric_cols) if c in numeric_cols]
    if len(cols) < 2:
        return {"error": "Need at least 2 numeric columns to run Isolation Forest anomaly detection."}
    if len(df) < 10:
        return {"error": f"Need at least 10 rows for anomaly detection; found {len(df)}."}

    work = df[cols].copy()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imp = imputer.fit_transform(work)
    X_scaled = scaler.fit_transform(X_imp)

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=150,
    )
    preds = model.fit_predict(X_scaled)        # -1 = anomaly, 1 = normal
    scores = model.decision_function(X_scaled) # lower = more anomalous

    # Explain top deviating feature per row using absolute standardized z-score
    top_reasons: list[str] = []
    for idx in range(len(df)):
        abs_z = np.abs(X_scaled[idx])
        top_pos = int(np.argmax(abs_z))
        signed_z = float(X_scaled[idx, top_pos])
        direction = "above" if signed_z >= 0 else "below"
        top_reasons.append(f"{cols[top_pos]} ({abs(signed_z):.1f}σ {direction} avg)")

    result_df = df.copy()
    result_df["anomaly_score"] = np.round(scores, 4)
    result_df["is_anomaly"] = preds == -1
    result_df["primary_reason"] = top_reasons

    anomalies_df = (
        result_df[result_df["is_anomaly"]]
        .sort_values("anomaly_score", ascending=True)
        .reset_index(drop=True)
    )
    anomaly_count = int(len(anomalies_df))
    anomaly_pct = round((anomaly_count / len(df)) * 100, 2)

    logger.info(
        "IsolationForest finished: %d anomalies out of %d rows (%.2f%%).",
        anomaly_count,
        len(df),
        anomaly_pct,
    )

    return {
        "model": "IsolationForest",
        "features_used": cols,
        "contamination": contamination,
        "total_rows": int(len(df)),
        "anomaly_count": anomaly_count,
        "anomaly_pct": anomaly_pct,
        "anomalies_df": anomalies_df,
        "scored_df": result_df,
        "limitations": [
            "Isolation Forest is unsupervised: it measures statistical rarity, not confirmed errors or fraud.",
            "On small datasets (<100 rows), valid promotional discounts or bulk orders may be flagged.",
            "Duplicate rows can skew the median/standard deviation slightly unless deduplicated first.",
        ],
    }


def forecast_time_series(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    freq: str = "W",
    horizon: int = 4,
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate a metric over time and forecast future periods with holdout evaluation."""
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if date_column not in df.columns or target_column not in df.columns:
        return {"error": f"Columns '{date_column}' and '{target_column}' must exist."}

    work = df.copy()
    if filters:
        for col, val in filters.items():
            if col in work.columns:
                work = work[work[col].astype(str).str.strip().str.lower() == str(val).strip().lower()]

    work["_dt"] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=["_dt", target_column])
    if work.empty:
        return {"error": "No valid dated rows available for forecasting."}

    rule = {"D": "D", "W": "W-MON", "M": "ME", "Q": "QE"}.get(freq, "W-MON")
    ts = (
        work.set_index("_dt")[target_column]
        .resample(rule)
        .sum()
        .reset_index()
        .rename(columns={"_dt": "period_date", target_column: "actual"})
    )
    ts["actual"] = ts["actual"].round(2)

    n_points = len(ts)
    if n_points < 4:
        return {
            "error": (
                f"Only {n_points} time period(s) available at frequency='{freq}'. "
                "Try weekly ('W') frequency or upload more historical data (minimum 4 periods)."
            )
        }

    X = np.arange(n_points, dtype=float).reshape(-1, 1)
    y = ts["actual"].to_numpy(dtype=float)

    # Chronological holdout evaluation when >= 6 periods exist
    metrics: dict[str, Any] = {}
    selected_name = "LinearRegression"
    if n_points >= 6:
        test_size = max(2, int(round(n_points * 0.25)))
        train_end = n_points - test_size
        X_train, X_test = X[:train_end], X[train_end:]
        y_train, y_test = y[:train_end], y[train_end:]

        candidates = {
            "LinearRegression": LinearRegression(),
            "Ridge(alpha=1.0)": Ridge(alpha=1.0),
        }
        best_mae = float("inf")
        best_model = None
        for name, candidate in candidates.items():
            candidate.fit(X_train, y_train)
            preds = candidate.predict(X_test)
            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            r2 = float(r2_score(y_test, preds)) if len(y_test) >= 2 and np.var(y_test) > 0 else None
            if mae < best_mae:
                best_mae = mae
                selected_name = name
                best_model = candidate
                metrics = {
                    "train_periods": int(train_end),
                    "test_periods": int(test_size),
                    "MAE": round(mae, 2),
                    "RMSE": round(rmse, 2),
                    "R2": round(r2, 3) if r2 is not None else "N/A",
                }
        assert best_model is not None
    else:
        metrics = {
            "train_periods": int(n_points),
            "test_periods": 0,
            "MAE": "N/A (too few periods for holdout)",
            "RMSE": "N/A",
            "R2": "N/A",
        }

    # Refit winning linear model on full history to project forward
    final_model = Ridge(alpha=1.0) if "Ridge" in selected_name else LinearRegression()
    final_model.fit(X, y)
    fitted = final_model.predict(X)
    residuals = y - fitted
    resid_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0

    future_X = np.arange(n_points, n_points + horizon, dtype=float).reshape(-1, 1)
    future_preds = np.maximum(0.0, final_model.predict(future_X))

    last_date = ts["period_date"].max()
    offset = {"D": pd.DateOffset(days=1), "W": pd.DateOffset(weeks=1), "M": pd.DateOffset(months=1), "Q": pd.DateOffset(months=3)}.get(freq, pd.DateOffset(weeks=1))
    future_dates = [last_date + offset * (i + 1) for i in range(horizon)]

    forecast_df = pd.DataFrame(
        {
            "period_date": future_dates,
            "predicted": np.round(future_preds, 2),
            "lower_approx": np.round(np.maximum(0.0, future_preds - 1.96 * resid_std), 2),
            "upper_approx": np.round(future_preds + 1.96 * resid_std, 2),
        }
    )

    history_df = ts.copy()
    history_df["trend_fit"] = np.round(fitted, 2)

    slope = float(final_model.coef_[0])
    direction = "upward" if slope > 0 else ("downward" if slope < 0 else "flat")

    limitations = [
        "Simple linear trend model does not capture seasonality, holidays, or sudden pricing/discount shifts.",
        "Prediction intervals assume normally distributed residuals with constant variance.",
    ]
    if n_points < 20:
        limitations.insert(
            0,
            f"Small sample warning: only {n_points} historical periods were available. Treat forecast as directional only.",
        )

    logger.info(
        "Forecast complete (%s, freq=%s, periods=%d, horizon=%d, slope=%.2f).",
        selected_name,
        freq,
        n_points,
        horizon,
        slope,
    )

    return {
        "model": selected_name,
        "date_column": date_column,
        "target_column": target_column,
        "freq": freq,
        "horizon": horizon,
        "filters": filters or {},
        "trend_direction": direction,
        "slope_per_period": round(slope, 2),
        "metrics": metrics,
        "history_df": history_df,
        "forecast_df": forecast_df,
        "limitations": limitations,
    }


def analyze_driver_importance(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Estimate which features most strongly predict a numeric target via RandomForest."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    if target_column not in df.columns or not pd.api.types.is_numeric_dtype(df[target_column].dtype):
        return {"error": f"Target column '{target_column}' must be a numeric column."}

    # Avoid leakage from obvious ID / target / date columns
    excluded = {target_column}
    if target_column in {"revenue", "profit"}:
        # Prevent trivial arithmetic leakage when exploring business drivers
        excluded.update({"revenue", "profit", "cost"})

    if feature_columns:
        features = [c for c in feature_columns if c in df.columns and c != target_column]
    else:
        features = [
            c
            for c in df.columns
            if c not in excluded
            and not c.lower().endswith("_id")
            and c.lower() != "id"
            and c.lower() != "order_date"
            and df[c].nunique(dropna=True) > 1
        ]

    if not features:
        return {"error": "No suitable feature columns found after excluding IDs and target leakage."}

    work = df.dropna(subset=[target_column]).copy()
    if len(work) < 15:
        return {"error": f"Need at least 15 rows to train RandomForest driver model; found {len(work)}."}

    X = work[features]
    y = work[target_column].astype(float)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in features if c not in num_cols]

    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    pipeline = Pipeline(
        [
            ("prep", preprocessor),
            ("model", RandomForestRegressor(n_estimators=150, random_state=random_state)),
        ]
    )

    test_size = 0.25 if len(work) >= 24 else 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds)) if len(y_test) >= 2 else 0.0

    # Roll one-hot encoded importances back up to original column names
    raw_names = pipeline.named_steps["prep"].get_feature_names_out()
    raw_importances = pipeline.named_steps["model"].feature_importances_
    grouped: dict[str, float] = {col: 0.0 for col in features}
    for feat_name, imp in zip(raw_names, raw_importances):
        clean = feat_name.split("__", 1)[-1]
        matched = None
        for col in features:
            if clean == col or clean.startswith(f"{col}_"):
                matched = col
                break
        if matched:
            grouped[matched] += float(imp)

    importance_df = (
        pd.DataFrame(
            [{"Feature": k, "Importance": round(v, 4), "Importance %": round(v * 100, 1)} for k, v in grouped.items()]
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    limitations = [
        "Feature importance reflects predictive association in this dataset, NOT proven causation.",
        "Excluded arithmetic-leakage columns (revenue/cost/profit peers) when analyzing sales/profit drivers.",
    ]
    if len(work) < 100:
        limitations.append(
            f"Small dataset warning ({len(work)} rows): test metrics (R²={r2:.3f}) can fluctuate with the train/test split."
        )

    return {
        "model": "RandomForestRegressor",
        "target_column": target_column,
        "features_used": features,
        "metrics": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "MAE": round(mae, 2),
            "R2": round(r2, 3),
        },
        "importance_df": importance_df,
        "limitations": limitations,
    }
