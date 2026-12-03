
"""Tests for the CareSignal appointment-support research pipeline.

Synthetic records in this file are used only to test software behavior.
They are not real clinical data and must never be reported as project results.
"""

import json

import numpy as np
import pandas as pd
import pytest

from caresignal.pipeline import (
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    audit_groups,
    build_and_evaluate,
    clean_and_engineer,
    make_prediction_row,
)


def make_test_dataset(rows=240):
    """Create deterministic synthetic records for software tests only."""

    appointment_dates = pd.date_range(
        start="2023-01-01",
        periods=rows,
        freq="D",
        tz="UTC",
    )

    lead_days = np.arange(rows) % 8

    scheduled_dates = (
        appointment_dates
        - pd.to_timedelta(lead_days, unit="D")
    )

    return pd.DataFrame(
        {
            "PatientId": np.arange(rows) + 1000,
            "AppointmentID": np.arange(rows) + 5000,
            "Gender": np.where(
                np.arange(rows) % 2 == 0,
                "F",
                "M",
            ),
            "ScheduledDay": scheduled_dates,
            "AppointmentDay": appointment_dates,
            "Age": np.arange(rows) % 80,
            "Neighbourhood": ["TEST"] * rows,
            "Scholarship": np.arange(rows) % 2,
            "Hipertension": np.zeros(rows, dtype=int),
            "Diabetes": np.zeros(rows, dtype=int),
            "Alcoholism": np.zeros(rows, dtype=int),
            "Handcap": np.zeros(rows, dtype=int),
            "SMS_received": np.arange(rows) % 2,
            "No-show": np.where(
                np.arange(rows) % 3 == 0,
                "Yes",
                "No",
            ),
        }
    )


def test_required_columns_are_defined():
    """The pipeline should require the original source columns."""

    expected = {
        "ScheduledDay",
        "AppointmentDay",
        "SMS_received",
        "No-show",
    }

    assert set(REQUIRED_COLUMNS) == expected


def test_feature_columns_contain_exactly_five_inputs():
    """The app and pipeline must use the same five model inputs."""

    assert FEATURE_COLUMNS == [
        "lead_days",
        "appointment_weekday",
        "scheduled_weekday",
        "sms_received",
        "same_day_booking",
    ]


def test_feature_columns_exclude_demographic_and_diagnosis_fields():
    """Sensitive and identifying fields must not become model inputs."""

    excluded = {
        "Age",
        "Gender",
        "PatientId",
        "AppointmentID",
        "Diabetes",
        "Hipertension",
        "Alcoholism",
        "Handcap",
        "Scholarship",
        "Neighbourhood",
    }

    assert len(FEATURE_COLUMNS) == 5
    assert excluded.isdisjoint(FEATURE_COLUMNS)


def test_clean_and_engineer_creates_expected_features():
    """Valid source data should produce all expected engineered columns."""

    raw = make_test_dataset()
    clean = clean_and_engineer(raw)

    for column in FEATURE_COLUMNS:
        assert column in clean.columns

    assert "no_show" in clean.columns
    assert "appointment_date" in clean.columns

    assert set(clean["no_show"].unique()).issubset({0, 1})
    assert clean["lead_days"].min() >= 0
    assert len(clean) == len(raw)


def test_appointment_dates_are_normalized_to_calendar_days():
    """All records should use normalized UTC calendar dates."""

    raw = make_test_dataset()

    raw["AppointmentDay"] = (
        pd.to_datetime(raw["AppointmentDay"], utc=True)
        + pd.to_timedelta(np.arange(len(raw)) % 24, unit="h")
    )

    clean = clean_and_engineer(raw)

    assert (
        clean["appointment_date"]
        == clean["appointment_date"].dt.normalize()
    ).all()


def test_demographic_columns_are_retained_for_auditing_only():
    """Age and Gender may remain available for subgroup auditing."""

    clean = clean_and_engineer(make_test_dataset())

    assert "Age" in clean.columns
    assert "Gender" in clean.columns

    assert "Age" not in FEATURE_COLUMNS
    assert "Gender" not in FEATURE_COLUMNS


def test_missing_required_column_raises_error():
    """Missing source columns should be reported clearly."""

    raw = make_test_dataset()
    raw = raw.drop(columns=["AppointmentDay"])

    with pytest.raises(ValueError, match="AppointmentDay"):
        clean_and_engineer(raw)


def test_empty_dataset_raises_error():
    """An empty uploaded dataset should not be accepted."""

    with pytest.raises(ValueError, match="empty"):
        clean_and_engineer(pd.DataFrame())


def test_non_dataframe_input_raises_error():
    """The cleaning function should reject non-DataFrame inputs."""

    with pytest.raises(TypeError, match="pandas DataFrame"):
        clean_and_engineer([1, 2, 3])


def test_invalid_target_rows_are_removed():
    """Rows with unsupported target labels should be excluded."""

    raw = make_test_dataset()
    raw.loc[0, "No-show"] = "Unknown"

    clean = clean_and_engineer(raw)

    assert len(clean) == len(raw) - 1


def test_invalid_dates_are_removed():
    """Rows with unparseable appointment dates should be excluded."""

    raw = make_test_dataset()
    raw.loc[0, "AppointmentDay"] = "not-a-date"

    clean = clean_and_engineer(raw)

    assert len(clean) == len(raw) - 1


def test_negative_lead_time_rows_are_removed():
    """Appointments scheduled before their booking date are excluded."""

    raw = make_test_dataset()

    raw.loc[0, "ScheduledDay"] = (
        raw.loc[0, "AppointmentDay"]
        + pd.Timedelta(days=2)
    )

    clean = clean_and_engineer(raw)

    assert len(clean) == len(raw) - 1
    assert clean["lead_days"].min() >= 0


def test_invalid_sms_values_become_missing():
    """Only recorded binary SMS values should be retained."""

    raw = make_test_dataset()
    raw.loc[0, "SMS_received"] = 5
    raw.loc[1, "SMS_received"] = "unknown"

    clean = clean_and_engineer(raw)

    assert pd.isna(clean.loc[0, "sms_received"])
    assert pd.isna(clean.loc[1, "sms_received"])


def test_prediction_row_has_exact_model_features():
    """A prediction row should contain exactly the five model inputs."""

    row = make_prediction_row(
        lead_days=7,
        appointment_weekday=2,
        scheduled_weekday=0,
        sms_received=1,
    )

    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1

    assert row.loc[0, "lead_days"] == 7.0
    assert row.loc[0, "appointment_weekday"] == 2
    assert row.loc[0, "scheduled_weekday"] == 0
    assert row.loc[0, "sms_received"] == 1
    assert row.loc[0, "same_day_booking"] == 0


def test_same_day_prediction_row_sets_indicator():
    """A zero-day lead time should set same_day_booking to one."""

    row = make_prediction_row(
        lead_days=0,
        appointment_weekday=2,
        scheduled_weekday=2,
        sms_received=0,
    )

    assert row.loc[0, "same_day_booking"] == 1


@pytest.mark.parametrize(
    "arguments",
    [
        (-1, 2, 0, 1),
        (7, 8, 0, 1),
        (7, 2, 7, 1),
        (7, 2, 0, 2),
        (7, 2.5, 0, 1),
        (7, 2, 0.5, 1),
        (7, 2, 0, 1.5),
        (float("nan"), 2, 0, 1),
        (float("inf"), 2, 0, 1),
        (7, float("nan"), 0, 1),
        (7, 2, float("inf"), 1),
    ],
)
def test_invalid_prediction_inputs_raise_error(arguments):
    """Invalid, fractional, or non-finite inputs should be rejected."""

    with pytest.raises(ValueError):
        make_prediction_row(*arguments)


def test_build_and_evaluate_returns_app_compatible_structure():
    """The evaluation must return every key consumed by current app.py."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    expected_keys = {
        "metrics",
        "models",
        "best_model_name",
        "test_frame",
        "test_probabilities",
        "train_size",
        "test_size",
        "test_start",
        "test_end",
        "report",
    }

    assert expected_keys.issubset(results.keys())

    assert results["train_size"] > 0
    assert results["test_size"] > 0

    assert (
        results["train_size"] + results["test_size"]
        == len(clean)
    )

    assert len(results["test_probabilities"]) == results["test_size"]

    assert results["best_model_name"] in results["models"]

    assert len(results["metrics"]) == 3

    assert "Model" in results["metrics"].columns
    assert "Average Precision" in results["metrics"].columns
    assert "ROC-AUC" in results["metrics"].columns
    assert "Balanced Accuracy" in results["metrics"].columns
    assert "Brier Score" in results["metrics"].columns
    assert "Recall @ top 20%" in results["metrics"].columns
    assert "Precision @ top 20%" in results["metrics"].columns
    assert "Test no-show prevalence" in results["metrics"].columns


def test_model_selection_uses_validation_scores():
    """The selected model must be the one with the highest validation AP."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    scores = results["validation_scores"]

    assert set(scores) == set(results["models"].keys())

    expected_best = max(scores, key=scores.get)

    assert results["best_model_name"] == expected_best

    assert results["model_fit_size"] < results["train_size"]
    assert results["validation_size"] > 0


def test_held_out_period_is_later_than_training_period():
    """The final test period must follow all training dates."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    train_end = pd.Timestamp(
        results["train_end"],
        tz="UTC",
    )

    test_start = pd.Timestamp(
        results["test_start"],
        tz="UTC",
    )

    assert test_start > train_end
    assert (
        results["test_frame"]["appointment_date"].min()
        == test_start
    )


def test_no_calendar_date_is_split_between_train_and_test():
    """A calendar appointment date must belong to only one partition."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    test_dates = set(
        results["test_frame"]["appointment_date"].unique()
    )

    # The test period begins strictly after the final training date.
    # The reported boundary therefore verifies date-level separation.
    assert all(
        date > pd.Timestamp(results["train_end"], tz="UTC")
        for date in test_dates
    )


def test_validation_period_is_inside_training_period():
    """Validation dates must be earlier than the final test period."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    validation_end = pd.Timestamp(
        results["validation_end"],
        tz="UTC",
    )

    train_end = pd.Timestamp(
        results["train_end"],
        tz="UTC",
    )

    test_start = pd.Timestamp(
        results["test_start"],
        tz="UTC",
    )

    assert validation_end <= train_end
    assert train_end < test_start


def test_evaluation_report_is_valid_json():
    """The downloadable report should be valid JSON."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    report = json.loads(results["report"])

    assert report["project"] == "CareSignal"
    assert (
        report["evaluation_type"]
        == "Chronological train-validation-test evaluation"
    )
    assert report["test_size"] == results["test_size"]
    assert report["best_model_selected_on_validation"] == (
        results["best_model_name"]
    )
    assert report["model_selection_metric"] == (
        "Validation Average Precision"
    )
    assert "limitations" in report


def test_report_contains_no_nonstandard_nan_values():
    """The report should be strict JSON without NaN or Infinity tokens."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    report = results["report"]

    assert "NaN" not in report
    assert "Infinity" not in report

    parsed = json.loads(report)
    assert parsed["metrics"]


def test_audit_groups_returns_expected_columns():
    """Subgroup auditing should return its documented table structure."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    audit = audit_groups(
        results["test_frame"],
        results["test_probabilities"],
    )

    expected_columns = [
        "Group",
        "Category",
        "Records",
        "Observed No-show Rate",
        "Predicted Positive Rate",
        "Recall",
        "Precision",
    ]

    assert list(audit.columns) == expected_columns


def test_audit_groups_rejects_mismatched_predictions():
    """The audit must reject predictions with the wrong length."""

    clean = clean_and_engineer(make_test_dataset())
    results = build_and_evaluate(clean)

    with pytest.raises(
        ValueError,
        match="match the test records",
    ):
        audit_groups(
            results["test_frame"],
            np.array([0.5]),
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([-0.1]),
        np.array([1.1]),
    ],
)
def test_audit_groups_rejects_invalid_probabilities(probabilities):
    """Audit predictions must be finite probabilities in [0, 1]."""

    frame = pd.DataFrame(
        {
            "no_show": [0],
            "Age": [25],
            "Gender": ["F"],
        }
    )

    with pytest.raises(ValueError):
        audit_groups(frame, probabilities)


def test_audit_groups_rejects_invalid_target():
    """The audit must not accept a non-binary target."""

    frame = pd.DataFrame(
        {
            "no_show": [2],
            "Age": [25],
            "Gender": ["F"],
        }
    )

    with pytest.raises(ValueError, match="binary"):
        audit_groups(frame, np.array([0.5]))


def test_evaluation_rejects_too_few_records():
    """The evaluation should enforce its documented minimum size."""

    clean = clean_and_engineer(
        make_test_dataset(rows=80)
    )

    with pytest.raises(ValueError, match="At least 100"):
        build_and_evaluate(clean)
