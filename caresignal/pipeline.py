"""CareSignal model training, evaluation, and fairness auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET = "No-show"

REQUIRED_COLUMNS = [
    "PatientId",
    "AppointmentID",
    "Gender",
    "ScheduledDay",
    "AppointmentDay",
    "Age",
    "Neighbourhood",
    "Scholarship",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "SMS_received",
    "No-show",
]

MODEL_FEATURES = [
    "lead_days",
    "appointment_weekday",
    "scheduled_weekday",
    "appointment_month",
    "age",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "sms_received",
]


@dataclass
class EvaluationResult:
    """Container for evaluation outputs."""

    metrics: dict[str, dict[str, float]]
    predictions: pd.DataFrame
    models: dict[str, Any]
    feature_columns: list[str]
    train_rows: int
    test_rows: int


def validate_dataset(df: pd.DataFrame) -> list[str]:
    """Return a list of dataset validation errors."""
    errors: list[str] = []

    if df.empty:
        errors.append("The uploaded dataset is empty.")
        return errors

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        errors.append(
            "Missing required columns: " + ", ".join(missing)
        )

    if TARGET in df.columns:
        target_values = set(
            df[TARGET].dropna().astype(str).str.strip().str.lower()
        )

        if not target_values.issubset({"yes", "no"}):
            errors.append(
                "The No-show column must contain only Yes or No values."
            )

    return errors


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean source data and create non-demographic model features."""
    data = df.copy()

    data["ScheduledDay"] = pd.to_datetime(
        data["ScheduledDay"], errors="coerce", utc=True
    )

    data["AppointmentDay"] = pd.to_datetime(
        data["AppointmentDay"], errors="coerce", utc=True
    )

    data = data.dropna(
        subset=["ScheduledDay", "AppointmentDay", TARGET]
    )

    data[TARGET] = (
        data[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    data = data.dropna(subset=[TARGET])
    data[TARGET] = data[TARGET].astype(int)

    data["lead_days"] = (
        data["AppointmentDay"] - data["ScheduledDay"]
    ).dt.total_seconds() / 86400.0

    # Negative lead times are invalid appointment records.
    data = data[data["lead_days"] >= 0].copy()

    data["appointment_weekday"] = (
        data["AppointmentDay"].dt.dayofweek
    )

    data["scheduled_weekday"] = (
        data["ScheduledDay"].dt.dayofweek
    )

    data["appointment_month"] = (
        data["AppointmentDay"].dt.month
    )

    data["age"] = pd.to_numeric(data["Age"], errors="coerce")

    # Invalid age values are treated as missing.
    data.loc[
        (data["age"] < 0) | (data["age"] > 120), "age"
    ] = np.nan

    numeric_mapping = {
        "scholarship": "Scholarship",
        "hypertension": "Hipertension",
        "diabetes": "Diabetes",
        "alcoholism": "Alcoholism",
        "handicap": "Handcap",
        "sms_received": "SMS_received",
    }

    for new_column, source_column in numeric_mapping.items():
        data[new_column] = pd.to_numeric(
            data[source_column], errors="coerce"
        )

    return data


def chronological_split(
    data: pd.DataFrame,
    test_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data chronologically to reduce temporal leakage."""
    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.1 and 0.5.")

    ordered = data.sort_values("AppointmentDay").reset_index(drop=True)

    split_index = int(len(ordered) * (1.0 - test_fraction))

    if split_index <= 0 or split_index >= len(ordered):
        raise ValueError("Not enough rows for a chronological split.")

    train = ordered.iloc[:split_index].copy()
    test = ordered.iloc[split_index:].copy()

    return train, test


def _make_models() -> dict[str, Pipeline]:
    """Create candidate models."""
    logistic_regression = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    histogram_gradient_boosting = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.08,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": logistic_regression,
        "Histogram Gradient Boosting": histogram_gradient_boosting,
    }


def _calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate classification and calibration metrics."""
    predictions = (probabilities >= 0.5).astype(int)

    metrics: dict[str, float] = {
        "Average Precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "Balanced Accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "Precision at 0.5": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "Recall at 0.5": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "F1 at 0.5": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
        "Brier Score": float(
            brier_score_loss(y_true, probabilities)
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["ROC-AUC"] = float(
            roc_auc_score(y_true, probabilities)
        )
    else:
        metrics["ROC-AUC"] = float("nan")

    return metrics


def evaluate_models(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
) -> EvaluationResult:
    """Train candidate models and evaluate them on held-out data."""
    errors = validate_dataset(df)

    if errors:
        raise ValueError(" ".join(errors))

    data = _prepare_dataframe(df)

    if len(data) < 100:
        raise ValueError(
            "At least 100 valid records are required for evaluation."
        )

    train, test = chronological_split(
        data, test_fraction=test_fraction
    )

    if train[TARGET].nunique() < 2:
        raise ValueError(
            "Training data must contain both No-show classes."
        )

    if test[TARGET].nunique() < 2:
        raise ValueError(
            "Test data must contain both No-show classes."
        )

    X_train = train[MODEL_FEATURES]
    y_train = train[TARGET].to_numpy()

    X_test = test[MODEL_FEATURES]
    y_test = test[TARGET].to_numpy()

    models = _make_models()

    model_metrics: dict[str, dict[str, float]] = {}
    predictions = pd.DataFrame(
        {
            "actual_no_show": y_test,
            "appointment_day": test["AppointmentDay"].astype(str),
        }
    )

    # Historical-rate baseline: predict the no-show rate
    # observed in the training set for every test record.
    baseline_probability = float(np.mean(y_train))

    baseline_probabilities = np.full(
        len(y_test), baseline_probability
    )

    model_metrics["Historical Rate Baseline"] = (
        _calculate_metrics(y_test, baseline_probabilities)
    )

    predictions["baseline_probability"] = baseline_probabilities

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        model_metrics[model_name] = _calculate_metrics(
            y_test, probabilities
        )

        predictions[
            model_name.lower().replace(" ", "_")
        ] = probabilities

    return EvaluationResult(
        metrics=model_metrics,
        predictions=predictions,
        models=models,
        feature_columns=MODEL_FEATURES.copy(),
        train_rows=len(train),
        test_rows=len(test),
    )


def subgroup_audit(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    model_column: str,
) -> pd.DataFrame:
    """Post-hoc audit of model outcomes across demographic groups.

    Gender and age are used for auditing only. They are not
    included in the model's training feature list.
    """
    data = _prepare_dataframe(df)

    if len(data) != len(predictions):
        raise ValueError(
            "Dataset and prediction rows do not match. "
            "Audit requires the exact held-out records."
        )

    if model_column not in predictions.columns:
        raise ValueError(
            f"Prediction column '{model_column}' not found."
        )

    probabilities = predictions[model_column].to_numpy()
    actual = predictions["actual_no_show"].to_numpy()
    predicted = (probabilities >= 0.5).astype(int)

    audit_data = data.copy()
    audit_data["actual_no_show"] = actual
    audit_data["predicted_no_show"] = predicted

    audit_data["age_group"] = pd.cut(
        audit_data["age"],
        bins=[-1, 17, 29, 44, 59, 120],
        labels=[
            "0-17",
            "18-29",
            "30-44",
            "45-59",
            "60+",
        ],
    )

    results: list[dict[str, Any]] = []

    for group_column in ["Gender", "age_group"]:
        for group_value, group in audit_data.groupby(
            group_column, observed=True, dropna=False
        ):
            if len(group) < 20:
                continue

            group_actual = group["actual_no_show"].to_numpy()
            group_predicted = group[
                "predicted_no_show"
            ].to_numpy()

            results.append(
                {
                    "Group": group_column,
                    "Category": str(group_value),
                    "Records": int(len(group)),
                    "Observed No-show Rate": float(
                        np.mean(group_actual)
                    ),
                    "Predicted Positive Rate": float(
                        np.mean(group_predicted)
                    ),
                    "Recall": float(
                        recall_score(
                            group_actual,
                            group_predicted,
                            zero_division=0,
                        )
                    ),
                    "Precision": float(
                        precision_score(
                            group_actual,
                            group_predicted,
                            zero_division=0,
                        )
                    ),
                }
            )

    return pd.DataFrame(results)


def predict_single_appointment(
    model: Pipeline,
    lead_days: float,
    appointment_weekday: int,
    scheduled_weekday: int,
    appointment_month: int,
    age: float,
    scholarship: int,
    hypertension: int,
    diabetes: int,
    alcoholism: int,
    handicap: int,
    sms_received: int,
) -> float:
    """Return a model probability for one hypothetical appointment.

    This is an educational scenario output, not a clinical
    prediction or a decision about access to care.
    """
    row = pd.DataFrame(
        [
            {
                "lead_days": lead_days,
                "appointment_weekday": appointment_weekday,
                "scheduled_weekday": scheduled_weekday,
                "appointment_month": appointment_month,
                "age": age,
                "scholarship": scholarship,
                "hypertension": hypertension,
                "diabetes": diabetes,
                "alcoholism": alcoholism,
                "handicap": handicap,
                "sms_received": sms_received,
            }
        ],
        columns=MODEL_FEATURES,
    )

    probability = model.predict_proba(row)[0, 1]

    return float(probability)
