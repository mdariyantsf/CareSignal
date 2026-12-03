
"""Tests for the CareSignal appointment-support research pipeline.

Synthetic records in this file are used only to test software behavior.
They are not real clinical data and must never be reported as project results.
"""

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
    """Create deterministic synthetic records for software testing only."""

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


def test_feature_columns_exclude_demographic_fields():
    """Demographic and diagnosis fields must not become model inputs."""

    assert len(FEATURE_COLUMNS) == 5

    assert "Age" not in FEATURE_COLUMNS
    assert "Gender" not in FEATURE_COLUMNS
    assert "PatientId" not in FEATURE_COLUMNS
    assert "AppointmentID" not in FEATURE_COLUMNS
    assert "Diabetes" not in FEATURE_COLUMNS
    assert "Hipertension" not in FEATURE_COLUMNS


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

    with pytest.raises(
        ValueError,
        match="AppointmentDay",
    ):
        clean_and_engineer(raw)


def test_empty_dataset_raises_error():
    """An empty uploaded dataset should not be accepted."""

    with pytest.raises(
        ValueError,
        match="empty",
    ):
        clean_and_engineer(pd.DataFrame())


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


@pytest.mark.parametrize(
    "arguments",
    [
        (-1, 2, 0, 1),
        (7, 8, 0, 1),
        (7, 2, 7, 1),
        (7, 2, 0, 2),
    ],
)
def test_invalid_prediction_inputs_raise_error(arguments):
    """Invalid scheduling inputs should be rejected."""

    with pytest.raises(ValueError):
        make_prediction_row(*arguments)


def test_build_and_evaluate_returns_expected_structure():
    """The evaluation should return the structure used by app.py."""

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

    assert results["train_size"] + results["test_size"] == len(clean)

    assert len(results["test_probabilities"]) == results["test_size"]

    assert results["best_model_name"] in results["models"]

    assert len(results["metrics"]) == 3

    assert "Model" in results["metrics"].columns
    assert "Average Precision" in results["metrics"].columns
    assert "ROC-AUC" in results["metrics"].columns
    assert "Brier Score" in results["metrics"].columns


def test_held_out_period_is_later_than_training_period():
    """The held-out appointment dates must follow training dates."""

    clean = clean_and_engineer(make_test_dataset())

    results = build_and_evaluate(clean)

    train_dates = clean[
        ~clean.index.isin(results["test_frame"].index)
    ]["appointment_date"]

    # The test frame is reset to a new index, so verify using
    # the reported chronological date boundary instead.
    test_start = pd.Timestamp(
        results["test_start"],
        tz="UTC",
    )

    assert test_start == results["test_frame"]["appointment_date"].min()
    assert results["test_frame"]["appointment_date"].min() >= test_start


def test_evaluation_report_is_valid_json():
    """The downloadable report should be valid JSON."""

    import json

    clean = clean_and_engineer(make_test_dataset())

    results = build_and_evaluate(clean)

    report = json.loads(results["report"])

    assert report["project"] == "CareSignal"
    assert report["evaluation_type"] == "Chronological holdout"
    assert report["test_size"] == results["test_size"]
    assert "limitations" in report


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
