"""Model training, cross-validation evaluation, and prediction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COL = "final_score"
TARGET_LABEL = "Final Score"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    unit: str
    slider_min: float
    slider_max: float
    step: float
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="study_hours",
        label="Study Hours / Day",
        unit="hrs",
        slider_min=0.0,
        slider_max=10.0,
        step=0.1,
        description="Average focused study hours per day.",
    ),
    FeatureSpec(
        name="attendance_pct",
        label="Attendance",
        unit="%",
        slider_min=0.0,
        slider_max=100.0,
        step=1.0,
        description="Percentage of classes attended during the term.",
    ),
    FeatureSpec(
        name="previous_gpa",
        label="Previous GPA",
        unit="pts",
        slider_min=0.0,
        slider_max=10.0,
        step=0.1,
        description="Prior term GPA on a 0–10 scale.",
    ),
    FeatureSpec(
        name="sleep_hours",
        label="Sleep Hours",
        unit="hrs",
        slider_min=3.0,
        slider_max=12.0,
        step=0.1,
        description="Average hours of sleep per night.",
    ),
    FeatureSpec(
        name="assignments_pct",
        label="Assignments Completed",
        unit="%",
        slider_min=0.0,
        slider_max=100.0,
        step=1.0,
        description="Percentage of coursework assignments submitted.",
    ),
)

FEATURE_COLS: list[str] = [spec.name for spec in FEATURE_SPECS]
FEATURE_LABELS: dict[str, str] = {spec.name: spec.label for spec in FEATURE_SPECS}
REQUIRED_COLUMNS: list[str] = FEATURE_COLS + [TARGET_COL]

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student_performance.csv"
DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "models.joblib"

PRESETS: dict[str, dict[str, float]] = {
    "At Risk": {
        "study_hours": 1.2,
        "attendance_pct": 58.0,
        "previous_gpa": 5.5,
        "sleep_hours": 5.2,
        "assignments_pct": 45.0,
    },
    "Dataset Mean": {
        "study_hours": 3.9,
        "attendance_pct": 80.0,
        "previous_gpa": 7.6,
        "sleep_hours": 7.0,
        "assignments_pct": 80.0,
    },
    "High Achiever": {
        "study_hours": 6.0,
        "attendance_pct": 94.0,
        "previous_gpa": 9.1,
        "sleep_hours": 8.0,
        "assignments_pct": 97.0,
    },
}


def load_dataset(source: Path | str | Any = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the student performance dataset."""
    df = pd.read_csv(source)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    cleaned = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    if cleaned.isna().any().any():
        bad_cols = cleaned.columns[cleaned.isna().any()].tolist()
        raise ValueError(f"Non-numeric or missing values found in: {', '.join(bad_cols)}")
    return cleaned.reset_index(drop=True)


def build_models(
    ridge_alpha: float = 1.0,
    rf_estimators: int = 200,
    rf_max_depth: int = 5,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Create fresh, unfitted scikit-learn regression pipelines."""
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Ridge Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=ridge_alpha)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=rf_estimators,
                        max_depth=rf_max_depth,
                        min_samples_leaf=1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def evaluate_and_fit(
    df: pd.DataFrame,
    ridge_alpha: float = 1.0,
    rf_estimators: int = 200,
    rf_max_depth: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate all models with LOO-CV & 5-fold CV, then fit on full dataset."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].to_numpy(dtype=float)

    n_splits = min(5, max(2, len(df) // 3))
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    loo = LeaveOneOut()

    raw_models = build_models(
        ridge_alpha=ridge_alpha,
        rf_estimators=rf_estimators,
        rf_max_depth=rf_max_depth,
        random_state=random_state,
    )

    fitted_models: dict[str, Pipeline] = {}
    metrics_rows: list[dict[str, Any]] = []
    oof_predictions: dict[str, np.ndarray] = {}
    feature_importance: dict[str, pd.Series] = {}

    for name, pipeline in raw_models.items():
        loo_preds = cross_val_predict(pipeline, X, y, cv=loo)
        kf_preds = cross_val_predict(pipeline, X, y, cv=kfold)

        pipeline.fit(X, y)
        train_preds = pipeline.predict(X)

        loo_m = _compute_metrics(y, loo_preds)
        kf_m = _compute_metrics(y, kf_preds)
        tr_m = _compute_metrics(y, train_preds)

        fitted_models[name] = pipeline
        oof_predictions[name] = loo_preds

        metrics_rows.append(
            {
                "Model": name,
                "LOO-CV R²": loo_m["r2"],
                "LOO-CV RMSE": loo_m["rmse"],
                "LOO-CV MAE": loo_m["mae"],
                f"{n_splits}-Fold RMSE": kf_m["rmse"],
                f"{n_splits}-Fold R²": kf_m["r2"],
                "Train R²": tr_m["r2"],
                "Overfit Gap (R²)": tr_m["r2"] - loo_m["r2"],
            }
        )

        estimator = pipeline.named_steps["model"]
        if hasattr(estimator, "coef_"):
            feature_importance[name] = pd.Series(
                estimator.coef_,
                index=[FEATURE_LABELS[c] for c in FEATURE_COLS],
                name=name,
            )
        elif hasattr(estimator, "feature_importances_"):
            feature_importance[name] = pd.Series(
                estimator.feature_importances_,
                index=[FEATURE_LABELS[c] for c in FEATURE_COLS],
                name=name,
            )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("LOO-CV RMSE").reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["Model"])

    observed_ranges = {
        col: (float(df[col].min()), float(df[col].max())) for col in FEATURE_COLS
    }

    return {
        "models": fitted_models,
        "metrics": metrics_df,
        "best_model": best_model_name,
        "oof_predictions": oof_predictions,
        "feature_importance": feature_importance,
        "observed_ranges": observed_ranges,
        "n_splits": n_splits,
    }


def predict_all(
    models: dict[str, Pipeline],
    input_values: dict[str, float],
) -> dict[str, float]:
    """Generate raw predictions from each fitted model for a single student profile."""
    row_df = pd.DataFrame([{col: float(input_values[col]) for col in FEATURE_COLS}])
    return {name: float(model.predict(row_df)[0]) for name, model in models.items()}


def clip_score(score: float) -> float:
    return float(np.clip(score, 0.0, 100.0))


def classify_score(score: float) -> tuple[str, str]:
    """Return (performance band label, badge hex color)."""
    if score >= 85:
        return "Distinction", "#0f766e"
    if score >= 75:
        return "First Class", "#0284c7"
    if score >= 60:
        return "Merit / Pass", "#d97706"
    return "Needs Support", "#dc2626"


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
) -> dict[str, Any]:
    df = load_dataset(data_path)
    bundle = evaluate_and_fit(df)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path)
    return bundle
