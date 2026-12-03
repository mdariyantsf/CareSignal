
"""CareSignal: reproducible appointment-support research pipeline.

This module uses five scheduling and operational features.
It is an educational research prototype, not a clinical tool.

Model selection uses a chronological validation period inside the
training data. The final chronological test period is kept separate
and is used only for final evaluation.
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
VALIDATION_FRACTION = 0.20
MINIMUM_RECORDS = 100
MINIMUM_AUDIT_GROUP_SIZE = 20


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

    # Normalize to calendar days so records from the same appointment
    # date cannot be separated by timestamp differences.
    data["scheduled_date"] = (
        data["scheduled_date"].dt.normalize()
    )
    data["appointment_date"] = (
        data["appointment_date"].dt.normalize()
    )

    data["lead_days"] = (
        data["appointment_date"] - data["scheduled_date"]
    ).dt.days.astype(float)

    data = data[data["lead_days"] >= 0].copy()

    if data.empty:
        raise ValueError(
            "No valid appointments remain after checking booking dates."
        )

    data["appointment_weekday"] = (
        data["appointment_date"].dt.dayofweek.astype(int)
    )

    data["scheduled_weekday"] = (
        data["scheduled_date"].dt.dayofweek.astype(int)
    )

    data["same_day_booking"] = (
        data["lead_days"] == 0
    ).astype(int)

    # Retained as a recorded operational feature because the current
    # app.py exposes this input. Its timing must be interpreted carefully:
    # this feature does not establish a pre-SMS prediction scenario.
    sms = pd.to_numeric(
        data["SMS_received"],
        errors="coerce",
    )

    data["sms_received"] = sms.where(
        sms.isin([0, 1]),
        np.nan,
    )

    # Demographic attributes are retained only for aggregate auditing.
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


def _finite_number(value: Any, field_name: str) -> float:
    """Convert a value to a finite float or raise a clear error."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be a numeric value.")

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{field_name} must be a numeric value."
        ) from exc

    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite.")

    return number


def _integer_in_range(
    value: Any,
    field_name: str,
    minimum: int,
    maximum: int,
) -> int:
    """Require a finite integer within an inclusive range."""

    number = _finite_number(value, field_name)

    if not number.is_integer():
        raise ValueError(
            f"{field_name} must be a whole number."
        )

    integer = int(number)

    if not minimum <= integer <= maximum:
        raise ValueError(
            f"{field_name} must be between {minimum} and {maximum}."
        )

    return integer


def make_prediction_row(
    lead_days: float,
    appointment_weekday: int,
    scheduled_weekday: int,
    sms_received: int,
) -> pd.DataFrame:
    """Create one validated row using exactly the app's five features."""

    lead = _finite_number(lead_days, "Lead days")

    if lead < 0:
        raise ValueError("Lead days cannot be negative.")

    appointment_day = _integer_in_range(
        appointment_weekday,
        "Appointment weekday",
        0,
        6,
    )

    booking_day = _integer_in_range(
        scheduled_weekday,
        "Booking weekday",
        0,
        6,
    )

    sms = _integer_in_range(
        sms_received,
        "SMS value",
        0,
        1,
    )

    return pd.DataFrame(
        [
            {
                "lead_days": lead,
                "appointment_weekday": appointment_day,
                "scheduled_weekday": booking_day,
                "sms_received": sms,
                "same_day_booking": int(lead == 0),
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def _make_models() -> dict[str, Pipeline]:
    """Create the candidate machine-learning models."""

    logistic = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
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
            ("imputer", SimpleImputer(strategy="median")),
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

    if not 0 < fraction <= 1:
        raise ValueError("The selected fraction must be in (0, 1].")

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

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    if len(y_true) != len(probabilities):
        raise ValueError(
            "Targets and probabilities must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Metrics cannot be calculated on empty data.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction probabilities must be finite.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(
            "Prediction probabilities must be between 0 and 1."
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


def _check_binary_target(
    data: pd.DataFrame,
    description: str,
) -> None:
    """Ensure the target is binary and contains both classes."""

    values = set(data["no_show"].dropna().unique())

    if not values.issubset({0, 1}):
        raise ValueError(
            f"{description} target must contain only 0 and 1."
        )

    if values != {0, 1}:
        raise ValueError(
            f"{description} data must contain both attendance classes."
        )


def _chronological_split(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the latest 25% of unique calendar appointment dates."""

    if "appointment_date" not in data.columns:
        raise ValueError(
            "The data must contain appointment_date."
        )

    dates = pd.to_datetime(
        data["appointment_date"],
        errors="coerce",
        utc=True,
    ).dt.normalize()

    if dates.isna().any():
        raise ValueError(
            "Appointment dates must be valid before chronological splitting."
        )

    unique_dates = np.sort(dates.unique())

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

    prepared = data.copy()
    prepared["appointment_date"] = dates

    train = prepared[
        prepared["appointment_date"] < split_date
    ].copy()

    test = prepared[
        prepared["appointment_date"] >= split_date
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            "The chronological split produced an empty partition."
        )

    _check_binary_target(train, "Training")
    _check_binary_target(test, "Held-out test")

    return train, test


def _validation_split(
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the latest 20% of training dates for model selection."""

    unique_dates = np.sort(
        train["appointment_date"].dropna().unique()
    )

    if len(unique_dates) < 5:
        raise ValueError(
            "At least five training appointment dates are "
            "required for a separate validation period."
        )

    split_position = int(
        len(unique_dates) * (1.0 - VALIDATION_FRACTION)
    )

    split_position = max(
        1,
        min(split_position, len(unique_dates) - 1),
    )

    split_date = unique_dates[split_position]

    fit_part = train[
        train["appointment_date"] < split_date
    ].copy()

    validation = train[
        train["appointment_date"] >= split_date
    ].copy()

    if fit_part.empty or validation.empty:
        raise ValueError(
            "The chronological validation split produced an empty partition."
        )

    _check_binary_target(fit_part, "Model-fitting")
    _check_binary_target(validation, "Validation")

    return fit_part, validation


def _json_safe(value: Any) -> Any:
    """Convert common NumPy/Pandas values into JSON-safe values."""

    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


def build_and_evaluate(
    clean: pd.DataFrame,
) -> dict[str, Any]:
    """Select models on validation data and evaluate on untouched test data."""

    if not isinstance(clean, pd.DataFrame):
        raise TypeError("The cleaned data must be a pandas DataFrame.")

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
    ).dt.normalize()

    data["no_show"] = pd.to_numeric(
        data["no_show"],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "appointment_date",
            "no_show",
        ]
    ).copy()

    if len(data) < MINIMUM_RECORDS:
        raise ValueError(
            f"At least {MINIMUM_RECORDS} valid appointment records are required."
        )

    if not data["no_show"].isin([0, 1]).all():
        raise ValueError(
            "The no_show target must contain only 0 and 1."
        )

    data["no_show"] = data["no_show"].astype(int)

    train, test = _chronological_split(data)
    fit_part, validation = _validation_split(train)

    X_fit = fit_part[FEATURE_COLUMNS]
    y_fit = fit_part["no_show"].to_numpy()

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation["no_show"].to_numpy()

    candidate_models = _make_models()
    validation_scores: dict[str, float] = {}

    # Model selection happens only on the validation period.
    for model_name, model in candidate_models.items():
        model.fit(X_fit, y_fit)

        validation_probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        validation_scores[model_name] = float(
            average_precision_score(
                y_validation,
                validation_probabilities,
            )
        )

    best_model_name = max(
        validation_scores,
        key=validation_scores.get,
    )

    # Refit candidate models on all pre-test data.
    # The final test period has not been used for model selection.
    X_train = train[FEATURE_COLUMNS]
    y_train = train["no_show"].to_numpy()

    X_test = test[FEATURE_COLUMNS]
    y_test = test["no_show"].to_numpy()

    final_models = _make_models()
    model_probabilities: dict[str, np.ndarray] = {}

    for model_name, model in final_models.items():
        model.fit(X_train, y_train)

        model_probabilities[model_name] = (
            model.predict_proba(X_test)[:, 1]
        )

    # Historical-rate baseline, estimated only from training data.
    baseline_rate = float(np.mean(y_train))

    baseline_probabilities = np.full(
        len(y_test),
        baseline_rate,
        dtype=float,
    )

    metric_rows: list[dict[str, Any]] = [
        {
            "Model": "Historical Rate Baseline",
            **_calculate_metrics(
                y_test,
                baseline_probabilities,
            ),
        }
    ]

    for model_name in final_models:
        metric_rows.append(
            {
                "Model": model_name,
                **_calculate_metrics(
                    y_test,
                    model_probabilities[model_name],
                ),
            }
        )

    metrics = pd.DataFrame(metric_rows)

    # Use the validation-selected model for the app's scenario explorer
    # and subgroup audit. Its test probabilities correspond to this model.
    best_probabilities = model_probabilities[best_model_name]

    test_frame = test.reset_index(drop=True).copy()

    train_end = str(
        train["appointment_date"].max().date()
    )
    test_start = str(
        test_frame["appointment_date"].min().date()
    )
    test_end = str(
        test_frame["appointment_date"].max().date()
    )

    validation_start = str(
        validation["appointment_date"].min().date()
    )
    validation_end = str(
        validation["appointment_date"].max().date()
    )

    report_metrics = [
        {
            key: _json_safe(value)
            for key, value in row.items()
        }
        for row in metric_rows
    ]

    report = {
        "project": "CareSignal",
        "evaluation_type": "Chronological train-validation-test evaluation",
        "test_fraction_of_unique_dates": TEST_FRACTION,
        "validation_fraction_of_training_dates": VALIDATION_FRACTION,
        "random_state": RANDOM_STATE,
        "feature_columns": FEATURE_COLUMNS,
        "model_selection_metric": "Validation Average Precision",
        "best_model_selected_on_validation": best_model_name,
        "validation_average_precision": validation_scores,
        "train_size": int(len(train)),
        "model_fit_size": int(len(fit_part)),
        "validation_size": int(len(validation)),
        "test_size": int(len(test)),
        "validation_start": validation_start,
        "validation_end": validation_end,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "metrics": report_metrics,
        "limitations": [
            "Retrospective evaluation only.",
            "Not clinically validated.",
            "Not validated for Bangladesh.",
            "Must not be used to deny, cancel, delay, or deprioritize healthcare.",
            "Historical associations do not establish causation.",
            "SMS timing in the source data must be established before interpreting this as a pre-SMS prediction.",
            "Validation selection and final test evaluation are chronological, but the source data may contain other forms of bias.",
        ],
    }

    return {
        # Keys consumed by the current app.py:
        "metrics": metrics,
        "models": final_models,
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

        # Additional reproducibility details:
        "train_end": train_end,
        "validation_size": int(len(validation)),
        "validation_start": validation_start,
        "validation_end": validation_end,
        "validation_scores": validation_scores,
        "model_fit_size": int(len(fit_part)),
    }


def audit_groups(
    test_frame: pd.DataFrame,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Perform descriptive, post-hoc subgroup checks.

    Age and gender are used only for auditing. They are not model
    inputs and must never determine access to healthcare.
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

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Audit probabilities must be finite."
        )

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(
            "Audit probabilities must be between 0 and 1."
        )

    actual_values = pd.to_numeric(
        test_frame["no_show"],
        errors="coerce",
    )

    if actual_values.isna().any() or not actual_values.isin([0, 1]).all():
        raise ValueError(
            "The test frame must contain a valid binary no_show target."
        )

    audit_data = test_frame.copy()
    audit_data["no_show"] = actual_values.astype(int)
    audit_data["predicted_no_show"] = (
        probabilities >= 0.5
    ).astype(int)

    results: list[dict[str, Any]] = []

    def add_group_result(
        group_name: str,
        category: Any,
        group: pd.DataFrame,
    ) -> None:
        if len(group) < MINIMUM_AUDIT_GROUP_SIZE:
            return

        actual = group["no_show"].to_numpy()
        prediction = group["predicted_no_show"].to_numpy()

        true_positive = int(
            np.sum((actual == 1) & (prediction == 1))
        )

        actual_positive = int(np.sum(actual == 1))
        predicted_positive = int(np.sum(prediction == 1))

        results.append(
            {
                "Group": group_name,
                "Category": str(category),
                "Records": int(len(group)),
                "Observed No-show Rate": float(np.mean(actual)),
                "Predicted Positive Rate": float(np.mean(prediction)),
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

    if "Gender" in audit_data.columns:
        for category, group in audit_data.groupby(
            "Gender",
            dropna=False,
        ):
            add_group_result("Gender", category, group)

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
            add_group_result("Age", category, group)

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
