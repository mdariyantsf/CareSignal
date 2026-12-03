"""CareSignal: reproducible appointment-support research pipeline.

This module uses scheduling and operational features only.
It is an educational research prototype, not a clinical tool.
"""

from __future__ import annotations

import json
import math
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
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Exactly five model inputs. Demographic and diagnosis-related
# columns are deliberately excluded.
FEATURE_COLUMNS = [
    "lead_days",
    "appointment_weekday",
    "scheduled_weekday",
    "sms_received",
    "same_day_booking",
]

REQUIRED_COLUMNS = [
    "ScheduledDay",
    "AppointmentDay",
    "SMS_received",
    "No-show",
]

RANDOM_STATE = 42
TEST_FRACTION = 0.25


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare the original appointment CSV."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("The uploaded data must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The uploaded CSV is empty.")

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required dataset columns: "
            + ", ".join(missing)
        )

    data = df.copy()

    # Convert dates consistently.
    data["scheduled_date"] = pd.to_datetime(
        data["ScheduledDay"],
        errors="coerce",
        utc=True,
    )

    data["appointment_date"] = pd.to_datetime(
        data["AppointmentDay"],
        errors="coerce",
        utc=True,
    )

    # Convert the target into binary values:
    # Yes = 1 (no-show), No = 0 (attended).
    target = (
        data["No-show"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    data["no_show"] = target.map({
        "yes": 1,
        "no": 0,
    })

    # Remove rows with invalid dates or target values.
    data = data.dropna(
        subset=[
            "scheduled_date",
            "appointment_date",
            "no_show",
        ]
    ).copy()

    if data.empty:
        raise ValueError(
            "No usable records remain after date and target validation."
        )

    data["no_show"] = data["no_show"].astype(int)

    # Use calendar-day differences, not hours.
    scheduled_day = data["scheduled_date"].dt.normalize()
    appointment_day = data["appointment_date"].dt.normalize()

    data["lead_days"] = (
        appointment_day - scheduled_day
    ).dt.total_seconds() / 86400.0

    # Negative lead times are invalid for this dataset.
    data = data[data["lead_days"] >= 0].copy()

    if data.empty:
        raise ValueError(
            "No valid appointments remain after checking booking dates."
        )

    data["appointment_weekday"] = (
        data["appointment_date"].dt.dayofweek
    )

    data["scheduled_weekday"] = (
        data["scheduled_date"].dt.dayofweek
    )

    # Same-day booking indicator.
    data["same_day_booking"] = (
        data["lead_days"] == 0
    ).astype(int)

    # SMS is treated as a recorded operational feature.
    sms = pd.to_numeric(
        data["SMS_received"],
        errors="coerce",
    )

    data["sms_received"] = sms

    # Keep only expected binary SMS values.
    data.loc[
        ~data["sms_received"].isin([0, 1]),
        "sms_received",
    ] = np.nan

    # Optional demographic columns are retained for auditing only.
    # They are never included in FEATURE_COLUMNS.
    if "Age" not in data.columns:
        data["Age"] = np.nan
    else:
        data["Age"] = pd.to_numeric(
            data["Age"],
            errors="coerce",
        )

    if "Gender" not in data.columns:
        data["Gender"] = np.nan

    return data.reset_index(drop=True)


def make_prediction_row(
    lead_days: float,
    appointment_weekday: int,
    scheduled_weekday: int,
    sms_received: int,
) -> pd.DataFrame:
    """Create one valid scheduling-only prediction row."""

    if not 0 <= int(appointment_weekday) <= 6:
        raise ValueError(
            "Appointment weekday must be between 0 and 6."
        )

    if not 0 <= int(scheduled_weekday) <= 6:
        raise ValueError(
            "Booking weekday must be between 0 and 6."
        )

    if float(lead_days) < 0:
        raise ValueError("Lead days cannot be negative.")

    if int(sms_received) not in (0, 1):
        raise ValueError("SMS value must be 0 or 1.")

    lead = float(lead_days)

    row = pd.DataFrame(
        [
            {
                "lead_days": lead,
                "appointment_weekday": int(
                    appointment_weekday
                ),
                "scheduled_weekday": int(
                    scheduled_weekday
                ),
                "sms_received": int(sms_received),
                "same_day_booking": int(lead == 0),
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    return row


def _make_models() -> dict[str, Pipeline]:
    """Create the two candidate machine-learning models."""

    logistic = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    gradient_boosting = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.08,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": logistic,
        "Histogram Gradient Boosting": gradient_boosting,
    }


def _top_fraction_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    fraction: float = 0.20,
) -> tuple[float, float]:
    """Calculate recall and precision in the highest-scored group."""

    if len(y_true) == 0:
        return 0.0, 0.0

    count = max(
        1,
        int(math.ceil(len(y_true) * fraction)),
    )

    selected_indices = np.argsort(probabilities)[-count:]

    selected_actual = y_true[selected_indices]

    total_positive = int(np.sum(y_true))
    selected_positive = int(np.sum(selected_actual))

    recall = (
        selected_positive / total_positive
        if total_positive > 0
        else 0.0
    )

    precision = selected_positive / count

    return float(recall), float(precision)


def _calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate held-out classification and ranking metrics."""

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    top_recall, top_precision = _top_fraction_metrics(
        y_true,
        probabilities,
    )

    if len(np.unique(y_true)) == 2:
        roc_auc = float(
            roc_auc_score(y_true, probabilities)
        )
    else:
        roc_auc = float("nan")

    return {
        "Average Precision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "ROC-AUC": roc_auc,
        "Balanced Accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),
        "Brier Score": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),
        "Recall @ top 20%": top_recall,
        "Precision @ top 20%": top_precision,
        "Test no-show prevalence": float(
            np.mean(y_true)
        ),
    }


def _chronological_split(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the latest 25% of unique appointment dates."""

    unique_dates = np.sort(
        data["appointment_date"].dropna().unique()
    )

    if len(unique_dates) < 4:
        raise ValueError(
            "At least four distinct appointment dates are "
            "required for chronological evaluation."
        )

    split_position = int(
        len(unique_dates) * (1.0 - TEST_FRACTION)
    )

    split_position = max(
        1,
        min(split_position, len(unique_dates) - 1),
    )

    split_date = unique_dates[split_position]

    train = data[
        data["appointment_date"] < split_date
    ].copy()

    test = data[
        data["appointment_date"] >= split_date
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            "The chronological split produced an empty partition."
        )

    if train["no_show"].nunique() < 2:
        raise ValueError(
            "Training data must contain both attendance classes."
        )

    if test["no_show"].nunique() < 2:
        raise ValueError(
            "The held-out test data must contain both attendance classes."
        )

    return train, test


def build_and_evaluate(
    clean: pd.DataFrame,
) -> dict[str, Any]:
    """Train, compare, and evaluate models on a chronological holdout."""

    required_clean_columns = (
        FEATURE_COLUMNS
        + ["no_show", "appointment_date"]
    )

    missing = [
        column for column in required_clean_columns
        if column not in clean.columns
    ]

    if missing:
        raise ValueError(
            "The cleaned dataset is missing columns: "
            + ", ".join(missing)
        )

    data = clean.copy()

    data["appointment_date"] = pd.to_datetime(
        data["appointment_date"],
        errors="coerce",
        utc=True,
    )

    data = data.dropna(
        subset=[
            "appointment_date",
            "no_show",
        ]
    ).copy()

    if len(data) < 100:
        raise ValueError(
            "At least 100 valid appointment records are required."
        )

    data["no_show"] = data["no_show"].astype(int)

    if not set(data["no_show"].unique()).issubset({0, 1}):
        raise ValueError(
            "The no_show target must contain only 0 and 1."
        )

    train, test = _chronological_split(data)

    X_train = train[FEATURE_COLUMNS]
    y_train = train["no_show"].to_numpy()

    X_test = test[FEATURE_COLUMNS]
    y_test = test["no_show"].to_numpy()

    models = _make_models()

    metric_rows: list[dict[str, Any]] = []
    model_probabilities: dict[str, np.ndarray] = {}

    # Historical-rate baseline.
    baseline_rate = float(np.mean(y_train))

    baseline_probabilities = np.full(
        len(y_test),
        baseline_rate,
        dtype=float,
    )

    baseline_metrics = _calculate_metrics(
        y_test,
        baseline_probabilities,
    )

    metric_rows.append(
        {
            "Model": "Historical Rate Baseline",
            **baseline_metrics,
        }
    )

    # Fit and evaluate the two candidate models.
    for model_name, model in models.items():
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        model_probabilities[model_name] = probabilities

        metric_rows.append(
            {
                "Model": model_name,
                **_calculate_metrics(
                    y_test,
                    probabilities,
                ),
            }
        )

    metrics = pd.DataFrame(metric_rows)

    # Select the best candidate by Average Precision.
    # The baseline is a comparator, not a trained candidate.
    candidate_metrics = metrics[
        metrics["Model"].isin(models.keys())
    ]

    best_model_name = str(
        candidate_metrics.sort_values(
            "Average Precision",
            ascending=False,
        ).iloc[0]["Model"]
    )

    best_probabilities = model_probabilities[
        best_model_name
    ]

    # Retain the exact held-out records for subgroup auditing.
    test_frame = test.reset_index(drop=True).copy()

    test_start = str(
        test_frame["appointment_date"].min().date()
    )

    test_end = str(
        test_frame["appointment_date"].max().date()
    )

    # Make the report portable and JSON-compatible.
    report_metrics = []

    for row in metric_rows:
        safe_row = {}

        for key, value in row.items():
            if isinstance(value, (np.integer,)):
                value = int(value)
            elif isinstance(value, (np.floating, float)):
                value = (
                    float(value)
                    if np.isfinite(value)
                    else None
                )

            safe_row[key] = value

        report_metrics.append(safe_row)

    report = {
        "project": "CareSignal",
        "evaluation_type": "Chronological holdout",
        "test_fraction": TEST_FRACTION,
        "random_state": RANDOM_STATE,
        "feature_columns": FEATURE_COLUMNS,
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "test_start": test_start,
        "test_end": test_end,
        "best_model_by_average_precision": best_model_name,
        "metrics": report_metrics,
        "limitations": [
            "Retrospective evaluation only.",
            "Not clinically validated.",
            "Not validated for Bangladesh.",
            "Must not be used to deny or delay healthcare.",
            "Historical associations do not establish causation.",
        ],
    }

    return {
        "metrics": metrics,
        "models": models,
        "best_model_name": best_model_name,
        "test_frame": test_frame,
        "test_probabilities": best_probabilities,
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "test_start": test_start,
        "test_end": test_end,
        "report": json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
    }


def audit_groups(
    test_frame: pd.DataFrame,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Perform descriptive, post-hoc subgroup checks.

    Age and gender are used only for auditing.
    They are not model inputs and do not determine access to care.
    """

    if len(test_frame) != len(probabilities):
        raise ValueError(
            "The number of predictions must match the test records."
        )

    if "no_show" not in test_frame.columns:
        raise ValueError(
            "The test frame must contain the no_show target."
        )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predicted = (
        probabilities >= 0.5
    ).astype(int)

    audit_data = test_frame.copy()

    audit_data["predicted_no_show"] = predicted

    results: list[dict[str, Any]] = []

    # Gender audit, only when the source includes this column.
    if "Gender" in audit_data.columns:
        gender_groups = audit_data.groupby(
            "Gender",
            dropna=False,
        )

        for category, group in gender_groups:
            if len(group) < 20:
                continue

            actual = group["no_show"].to_numpy()
            prediction = group[
                "predicted_no_show"
            ].to_numpy()

            true_positive = int(
                np.sum((actual == 1) & (prediction == 1))
            )

            actual_positive = int(
                np.sum(actual == 1)
            )

            predicted_positive = int(
                np.sum(prediction == 1)
            )

            results.append(
                {
                    "Group": "Gender",
                    "Category": str(category),
                    "Records": int(len(group)),
                    "Observed No-show Rate": float(
                        np.mean(actual)
                    ),
                    "Predicted Positive Rate": float(
                        np.mean(prediction)
                    ),
                    "Recall": (
                        true_positive / actual_positive
                        if actual_positive > 0
                        else 0.0
                    ),
                    "Precision": (
                        true_positive / predicted_positive
                        if predicted_positive > 0
                        else 0.0
                    ),
                }
            )

    # Age-band audit, only when usable age values exist.
    if "Age" in audit_data.columns:
        age = pd.to_numeric(
            audit_data["Age"],
            errors="coerce",
        )

        age = age.where(
            (age >= 0) & (age <= 120)
        )

        audit_data["age_group"] = pd.cut(
            age,
            bins=[-1, 17, 29, 44, 59, 120],
            labels=[
                "0-17",
                "18-29",
                "30-44",
                "45-59",
                "60+",
            ],
        )

        age_groups = audit_data.dropna(
            subset=["age_group"]
        ).groupby(
            "age_group",
            observed=True,
        )

        for category, group in age_groups:
            if len(group) < 20:
                continue

            actual = group["no_show"].to_numpy()
            prediction = group[
                "predicted_no_show"
            ].to_numpy()

            true_positive = int(
                np.sum((actual == 1) & (prediction == 1))
            )

            actual_positive = int(
                np.sum(actual == 1)
            )

            predicted_positive = int(
                np.sum(prediction == 1)
            )

            results.append(
                {
                    "Group": "Age",
                    "Category": str(category),
                    "Records": int(len(group)),
                    "Observed No-show Rate": float(
                        np.mean(actual)
                    ),
                    "Predicted Positive Rate": float(
                        np.mean(prediction)
                    ),
                    "Recall": (
                        true_positive / actual_positive
                        if actual_positive > 0
                        else 0.0
                    ),
                    "Precision": (
                        true_positive / predicted_positive
                        if predicted_positive > 0
                        else 0.0
                    ),
                }
            )

    return pd.DataFrame(
        results,
        columns=[
            "Group",
            "Category",
            "Records",
            "Observed No-show Rate",
            "Predicted Positive Rate",
            "Recall",
            "Precision",
        ],
    )
