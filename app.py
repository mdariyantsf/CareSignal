
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st
import plotly.express as px

from caresignal.pipeline import (
    FEATURE_COLUMNS,
    audit_groups,
    build_and_evaluate,
    clean_and_engineer,
    make_prediction_row,
)


st.set_page_config(
    page_title="CareSignal | Appointment Support Research",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }
    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(115deg,#102b3f,#145b62);
        color: white;
    }
    .hero h1 {
        color: white;
        margin: 0;
        font-size: 2.25rem;
    }
    .hero p {
        color: #d8edf0;
        margin: .45rem 0 0 0;
        font-size: 1.02rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero">
      <h1>CareSignal</h1>
      <p>
        Evidence-led appointment support — explore historical
        non-attendance patterns without denying or delaying care.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")


# ---------------------------------------------------------------------
# Safety and research disclaimer
# ---------------------------------------------------------------------

st.warning(
    "**Research prototype — not a clinical tool.** "
    "CareSignal studies historical appointment non-attendance patterns. "
    "It must never be used to cancel, refuse, delay, or deprioritize "
    "anyone's healthcare. Any outreach must remain optional, supportive, "
    "and human-reviewed."
)


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

with st.sidebar:
    st.header("Project guide")

    st.markdown(
        """
        **Workflow**

        1. Download the public appointment dataset.
        2. Upload the original CSV.
        3. Run the chronological evaluation.
        4. Review model comparisons and subgroup checks.
        5. Explore a non-identifying scheduling scenario.

        **Model inputs**

        - Days between booking and visit
        - Appointment weekday
        - Booking weekday
        - Whether an SMS was recorded
        - Same-day booking indicator

        Age, gender, neighborhood, patient IDs, and
        diagnosis-related fields are not model inputs.
        """
    )

    st.caption(
        "Random seed: 42 · Chronological test holdout: "
        "final 25% of unique appointment dates"
    )


# ---------------------------------------------------------------------
# Dataset upload
# ---------------------------------------------------------------------

st.header("1 · Load the public dataset")

st.markdown(
    """
    Use the original **Medical Appointment No Shows** CSV.

    The dataset contains historical public-clinic appointment
    records from Vitória, Brazil (2016). Results from this dataset
    must not be presented as validated for Bangladesh or another
    healthcare system.
    """
)

st.link_button(
    "Open the original Kaggle dataset",
    "https://www.kaggle.com/datasets/joniarroba/noshowappointments",
)

uploaded = st.file_uploader(
    "Upload the original CSV file",
    type=["csv"],
)


# ---------------------------------------------------------------------
# Clear stale evaluation results when the uploaded file changes
# ---------------------------------------------------------------------

if uploaded is None:
    st.session_state.pop("caresignal_results", None)
    st.session_state.pop("caresignal_dataset_key", None)

    st.info(
        "Upload the original CSV to activate the real-data pipeline. "
        "No performance scores are fabricated when data is absent."
    )

    st.subheader("What the evaluation will report")

    col1, col2, col3 = st.columns(3)

    col1.metric("Evaluation", "Chronological")
    col2.metric("Comparisons", "3 approaches")
    col3.metric("Model inputs", "5 features")

    st.markdown(
        """
        - Average Precision and ROC-AUC
        - Recall and precision in the highest-scored 20%
        - Balanced accuracy and Brier score
        - Post-hoc subgroup checks when demographic columns are available
        """
    )

    st.stop()


# A content hash ensures that results from a previous CSV
# cannot accidentally appear under a different uploaded file.
uploaded_bytes = uploaded.getvalue()
dataset_key = hashlib.sha256(uploaded_bytes).hexdigest()

if st.session_state.get("caresignal_dataset_key") != dataset_key:
    st.session_state.pop("caresignal_results", None)
    st.session_state["caresignal_dataset_key"] = dataset_key


# ---------------------------------------------------------------------
# Data validation and feature engineering
# ---------------------------------------------------------------------

try:
    uploaded.seek(0)
    raw = pd.read_csv(uploaded)
    clean = clean_and_engineer(raw)

except Exception as exc:
    st.session_state.pop("caresignal_results", None)

    st.error(
        f"The uploaded file could not be processed: {exc}"
    )
    st.stop()


st.success(
    f"Loaded and validated {len(clean):,} usable appointment records."
)


with st.expander("Inspect data quality and model inputs"):

    st.write(
        "The model uses scheduling and operational features only. "
        "Identifiers and sensitive attributes are excluded from training."
    )

    st.dataframe(
        clean[
            FEATURE_COLUMNS
            + ["no_show", "appointment_date"]
        ].head(12),
        use_container_width=True,
    )

    st.caption(
        "Age and gender, when present, are retained only for aggregate "
        "post-hoc auditing. They are not used to train the models."
    )


# ---------------------------------------------------------------------
# SMS timing limitation
# ---------------------------------------------------------------------

st.info(
    "**Important feature-timing limitation:** SMS_received is included "
    "as a historical operational feature. The dataset does not, by itself, "
    "establish that SMS status was known at the intended prediction time. "
    "Therefore, this prototype must not be described as a validated "
    "pre-SMS prediction system."
)


# ---------------------------------------------------------------------
# Run evaluation
# ---------------------------------------------------------------------

if st.button(
    "Run full training and held-out evaluation",
    type="primary",
    use_container_width=True,
):

    with st.spinner(
        "Preparing chronological splits, training models, "
        "and evaluating the held-out period..."
    ):

        try:
            results = build_and_evaluate(clean)

            st.session_state["caresignal_results"] = results
            st.session_state["caresignal_dataset_key"] = dataset_key

        except Exception as exc:
            st.session_state.pop("caresignal_results", None)

            st.error(
                f"Evaluation could not be completed: {exc}"
            )
            st.stop()


# Only show results associated with the currently uploaded CSV.
results = None

if st.session_state.get("caresignal_dataset_key") == dataset_key:
    results = st.session_state.get("caresignal_results")


# ---------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------

if results is not None:

    st.divider()
    st.header("2 · Held-out evaluation")

    st.caption(
        f"Training records: {results['train_size']:,} · "
        f"Held-out records: {results['test_size']:,} · "
        f"Test period: {results['test_start']} to {results['test_end']}"
    )

    st.info(
        "The final 25% of unique appointment dates are held out "
        "from model fitting and model selection. Model selection "
        "uses a separate chronological validation period inside "
        "the training data. The final test period is used only "
        "for evaluation."
    )


    # -----------------------------------------------------------------
    # Model comparison
    # -----------------------------------------------------------------

    metrics = results["metrics"].copy()

    display_metrics = metrics.copy()

    numeric_columns = display_metrics.select_dtypes(
        include="number"
    ).columns

    display_metrics[numeric_columns] = (
        display_metrics[numeric_columns].round(3)
    )

    st.subheader("Model comparison")

    st.dataframe(
        display_metrics,
        use_container_width=True,
        hide_index=True,
    )


    # -----------------------------------------------------------------
    # Validation-selected model
    # -----------------------------------------------------------------

    chosen_name = results["best_model_name"]
    chosen = results["models"][chosen_name]

    chosen_metrics = metrics.loc[
        metrics["Model"] == chosen_name
    ].iloc[0]

    st.caption(
        "The selected model was chosen using Average Precision "
        "on the chronological validation period, not the final test set."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Selected model (validation AP)",
        chosen_name,
    )

    col2.metric(
        "Test Average Precision",
        f"{chosen_metrics['Average Precision']:.3f}",
    )

    col3.metric(
        "Test ROC-AUC",
        f"{chosen_metrics['ROC-AUC']:.3f}",
    )

    col4.metric(
        "Test Recall @ top 20%",
        f"{chosen_metrics['Recall @ top 20%']:.3f}",
    )


    # -----------------------------------------------------------------
    # Visualization
    # -----------------------------------------------------------------

    st.subheader("Held-out model performance")

    chart_data = metrics.melt(
        id_vars="Model",
        value_vars=[
            "Average Precision",
            "ROC-AUC",
            "Balanced Accuracy",
        ],
        var_name="Metric",
        value_name="Score",
    )

    fig = px.bar(
        chart_data,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Chronological held-out model comparison",
        labels={
            "Score": "Metric score",
            "Metric": "Evaluation metric",
        },
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    # -----------------------------------------------------------------
    # Top 20% analysis
    # -----------------------------------------------------------------

    st.subheader("3 · Understanding the top-20% analysis")

    st.write(
        "This retrospective analysis ranks held-out appointments "
        "by estimated non-attendance probability and measures how "
        "many actual no-shows appear in the highest-scored 20%. "
        "It is an evaluation measure, not a rule for selecting people "
        "who should receive or lose healthcare services."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Recall in top 20%",
        f"{chosen_metrics['Recall @ top 20%']:.1%}",
    )

    col2.metric(
        "Precision in top 20%",
        f"{chosen_metrics['Precision @ top 20%']:.1%}",
    )


    # -----------------------------------------------------------------
    # Post-hoc subgroup audit
    # -----------------------------------------------------------------

    st.subheader("4 · Error and equity review")

    audit = audit_groups(
        results["test_frame"],
        results["test_probabilities"],
    )

    if audit.empty:

        st.info(
            "No eligible age or gender groups were available "
            "for the post-hoc subgroup audit."
        )

    else:

        st.markdown(
            """
            Age and gender are used only after prediction to inspect
            aggregate error patterns. They are not model inputs and
            must never determine who receives healthcare.
            """
        )

        st.dataframe(
            audit.round(3),
            use_container_width=True,
            hide_index=True,
        )


    # -----------------------------------------------------------------
    # Exploratory scenario
    # -----------------------------------------------------------------

    st.subheader("5 · Support scenario explorer")

    st.write(
        "Explore how scheduling inputs affect the model estimate. "
        "Use hypothetical values only. Do not enter names, patient IDs, "
        "contact details, diagnoses, or private information about real people."
    )

    left, right = st.columns(2)

    with left:

        lead = st.slider(
            "Days between booking and appointment",
            min_value=0,
            max_value=60,
            value=7,
        )

        appt_day = st.selectbox(
            "Appointment weekday",
            options=list(range(7)),
            format_func=lambda value: [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ][value],
            index=2,
        )

    with right:

        booking_day = st.selectbox(
            "Booking weekday",
            options=list(range(7)),
            format_func=lambda value: [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ][value],
            index=0,
        )

        sms = st.selectbox(
            "SMS recorded for this appointment?",
            ["No", "Yes"],
        )


    if st.button(
        "Estimate scheduling pattern",
        use_container_width=True,
    ):

        try:

            row = make_prediction_row(
                lead,
                appt_day,
                booking_day,
                int(sms == "Yes"),
            )

            probability = float(
                chosen.predict_proba(row)[0, 1]
            )

            st.metric(
                "Model-estimated historical no-show probability",
                f"{probability:.1%}",
            )

            st.warning(
                "This is an exploratory estimate from a historical "
                "Brazilian dataset. It is not a diagnosis, a reliable "
                "prediction about a particular person, or a basis for "
                "deciding who receives reminders or healthcare."
            )

            st.caption(
                "Standard appointment information and reminders should "
                "remain available to everyone. This prototype does not "
                "recommend withholding support from any individual."
            )

        except Exception as exc:

            st.error(
                f"The scenario could not be evaluated: {exc}"
            )


    # -----------------------------------------------------------------
    # Reproducibility
    # -----------------------------------------------------------------

    st.subheader("6 · Reproducibility")

    st.write(
        "The repository includes data validation, feature engineering, "
        "chronological train-validation-test splitting, model settings, "
        "metric definitions, and automated tests. Reproduction depends "
        "on using the same source CSV and compatible software versions."
    )

    st.caption(
        f"Validation period: {results['validation_start']} "
        f"to {results['validation_end']} · "
        f"Model-fitting records: {results['model_fit_size']:,}"
    )

    st.download_button(
        "Download evaluation report (JSON)",
        data=results["report"],
        file_name="caresignal_evaluation.json",
        mime="application/json",
        key="download_caresignal_report",
    )


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------

st.divider()

st.caption(
    "CareSignal is an educational research prototype. "
    "Historical associations do not establish causation. "
    "It has not been prospectively tested, clinically validated, "
    "or validated in Bangladesh."
)
