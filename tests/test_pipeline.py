import numpy as np
import pandas as pd
import pytest

from caresignal.pipeline import (
    REQUIRED_COLUMNS,
    evaluate_models,
    validate_dataset,
)


def make_test_dataset(rows=240):
    """Create synthetic records for software testing only."""
    dates = pd.date_range(
        start="2023-01-01",
        periods=rows,
        freq="D",
        tz="UTC",
    )

    data = pd.DataFrame({
        "PatientId": np.arange(rows) + 1000,
        "AppointmentID": np.arange(rows) + 5000,
        "Gender": np.where(np.arange(rows) % 2 == 0, "F", "M"),
        "ScheduledDay": dates - pd.Timedelta(days=3),
        "AppointmentDay": dates,
        "Age": np.arange(rows) % 80,
        "Neighbourhood": ["TEST"] * rows,
        "Scholarship": np.arange(rows) % 2,
        "Hipertension": np.zeros(rows, dtype=int),
        "Diabetes": np.zeros(rows, dtype=int),
        "Alcoholism": np.zeros(rows, dtype=int),
        "Handcap": np.zeros(rows, dtype=int),
        "SMS_received": np.arange(rows) % 2,
        "No-show": np.where(
            np.arange(rows) % 3 == 0, "Yes", "No"
        ),
    })

    return data


def test_required_columns_are_present():
    data = make_test_dataset()

    assert validate_dataset(data) == []
    assert all(column in data.columns for column in REQUIRED_COLUMNS)


def test_missing_column_is_detected():
    data = make_test_dataset()
    data = data.drop(columns=["Age"])

    errors = validate_dataset(data)

    assert any("Age" in error for error in errors)


def test_invalid_target_values_are_detected():
    data = make_test_dataset()
    data.loc[0, "No-show"] = "Maybe"

    errors = validate_dataset(data)

    assert any("No-show" in error for error in errors)


def test_empty_dataset_is_rejected():
    data = make_test_dataset().iloc[0:0]

    errors = validate_dataset(data)

    assert len(errors) > 0


def test_model_evaluation_returns_expected_outputs():
    data = make_test_dataset()

    result = evaluate_models(data)

    assert result.train_rows > 0
    assert result.test_rows > 0

    assert "Historical Rate Baseline" in result.metrics
    assert "Logistic Regression" in result.metrics
    assert "Histogram Gradient Boosting" in result.metrics

    assert len(result.predictions) == result.test_rows

    assert "Average Precision" in result.metrics[
        "Logistic Regression"
    ]

    assert "Brier Score" in result.metrics[
        "Logistic Regression"
    ]


def test_prediction_probabilities_are_valid():
    data = make_test_dataset()

    result = evaluate_models(data)

    for column in [
        "logistic_regression",
        "histogram_gradient_boosting",
        "baseline_probability",
    ]:
        assert column in result.predictions.columns

        values = result.predictions[column].to_numpy()

        assert np.all(values >= 0)
        assert np.all(values <= 1)


def test_invalid_test_fraction_is_rejected():
    data = make_test_dataset()

    with pytest.raises(ValueError):
        evaluate_models(data, test_fraction=0.05)
