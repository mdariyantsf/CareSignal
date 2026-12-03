from __future__ import annotations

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

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1320px;}
    .hero {padding: 1.35rem 1.5rem; border-radius: 18px; background: linear-gradient(115deg,#102b3f,#145b62); color: white;}
    .hero h1 {color:white; margin:0; font-size:2.25rem;}
    .hero p {color:#d8edf0; margin:.45rem 0 0 0; font-size:1.02rem;}
    .small-note {font-size:.85rem; color:#667085;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>CareSignal</h1>
      <p>Evidence-led appointment support — identify where an optional reminder may help, without denying or delaying care.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

st.warning(
    "**Research prototype — not a clinical tool.** CareSignal estimates historical appointment "
    "non-attendance patterns. It must never be used to cancel, refuse, delay, or deprioritize "
    "anyone's healthcare. Any outreach should be optional, supportive, and human-reviewed."
)

with st.sidebar:
    st.header("Project guide")
    st.markdown(
        """
        **Workflow**
        1. Download the public appointment dataset.
        2. Upload the original CSV below.
        3. Run the reproducible evaluation.
        4. Review baseline comparisons and subgroup checks.
        5. Try a non-identifying scheduling scenario.

        **Model inputs**
        - Days between booking and visit
        - Appointment weekday
        - Booking weekday
        - Whether an SMS was recorded
        - Same-day booking indicator

        Age, gender, neighborhood, patient IDs, and diagnosis-related fields are **not model inputs**.
        """
    )
    st.caption("Fixed random seed: 42 · Chronological holdout: final 25% of appointment dates")

st.header("1 · Load the public dataset")
st.markdown(
    """
    Use the original **Medical Appointment No Shows** CSV from Kaggle. The app does not
    invent clinical records or report synthetic performance. The dataset is from public
    clinics in Vitória, Brazil (2016), so results must not be presented as validated for
    Bangladesh or another health system.
    """
)
st.link_button(
    "Open the original Kaggle dataset",
    "https://www.kaggle.com/datasets/joniarroba/noshowappointments",
)
uploaded = st.file_uploader("Upload the original CSV file", type=["csv"])

if uploaded is None:
    st.info(
        "Upload the original CSV to activate the real-data pipeline. "
        "No model scores or performance numbers are fabricated when data is absent."
    )
    st.subheader("What the evaluation will report")
    c1, c2, c3 = st.columns(3)
    c1.metric("Validation", "Chronological")
    c2.metric("Comparisons", "3 approaches")
    c3.metric("Model inputs", "5 scheduling features")
    st.markdown(
        """
        - Average Precision (PR-AUC) and ROC-AUC
        - Recall and precision among the top 20% of appointments selected for optional support
        - Balanced accuracy and Brier score
        - Audit-only subgroup checks when age/gender columns are present
        """
    )
    st.stop()

try:
    raw = pd.read_csv(uploaded)
    clean = clean_and_engineer(raw)
except Exception as exc:
    st.error(f"The file could not be processed: {exc}")
    st.stop()

st.success(f"Loaded and validated {len(clean):,} usable appointment records.")
with st.expander("Inspect data quality and model inputs"):
    st.write("The model uses only scheduling/operational features. Identifiers and sensitive attributes are excluded from training.")
    st.dataframe(clean[FEATURE_COLUMNS + ["no_show", "appointment_date"]].head(12), use_container_width=True)
    st.caption(
        "Age and gender, if present, are retained only for aggregate subgroup auditing. "
        "They are never used to train the prediction model."
    )

if st.button("Run full training and held-out evaluation", type="primary", use_container_width=True):
    with st.spinner("Cleaning, splitting by appointment date, training models, and evaluating the held-out period..."):
        try:
            results = build_and_evaluate(clean)
            st.session_state["caresignal_results"] = results
            st.session_state["caresignal_clean"] = clean
        except Exception as exc:
            st.error(f"Evaluation could not be completed: {exc}")
            st.stop()

results = st.session_state.get("caresignal_results")
clean_cached = st.session_state.get("caresignal_clean")

if results is not None and clean_cached is not None:
    st.divider()
    st.header("2 · Held-out evaluation")
    st.caption(
        f"Training records: {results['train_size']:,} · "
        f"Held-out records: {results['test_size']:,} · "
        f"Test period: {results['test_start']} to {results['test_end']}"
    )
    st.info(
        "The final 25% of appointment dates are held out from training. "
        "The test set is not used to fit or select model parameters. "
        "These are retrospective results, not evidence of clinical effectiveness."
    )

    metrics = results["metrics"].copy()
    display_metrics = metrics.copy()
    numeric_cols = display_metrics.select_dtypes(include="number").columns
    display_metrics[numeric_cols] = display_metrics[numeric_cols].round(3)
    st.subheader("Model comparison")
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

    chosen_name = results["best_model_name"]
    chosen = results["models"][chosen_name]
    chosen_metrics = metrics.loc[metrics["Model"] == chosen_name].iloc[0]

    a, b, c, d = st.columns(4)
    a.metric("Best model by Average Precision", chosen_name)
    b.metric("Average Precision", f"{chosen_metrics['Average Precision']:.3f}")
    c.metric("ROC-AUC", f"{chosen_metrics['ROC-AUC']:.3f}")
    d.metric("Recall in top 20%", f"{chosen_metrics['Recall @ top 20%']:.3f}")

    fig = px.bar(
        metrics.melt(id_vars="Model", value_vars=["Average Precision", "ROC-AUC", "Balanced Accuracy"]),
        x="Model", y="value", color="variable", barmode="group",
        title="Held-out model comparison",
        labels={"value": "Score", "variable": "Metric"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("What does 'top 20%' mean?")
    st.write(
        "For a limited, optional outreach capacity, the model ranks the held-out appointments "
        "by estimated non-attendance probability. We measure how many actual no-shows appear "
        "within the highest-scored 20%. This is a retrospective ranking analysis—not a rule "
        "for denying appointments or withholding services."
    )
    st.metric("Actual no-shows captured in top-20% outreach group",
              f"{chosen_metrics['Recall @ top 20%']:.1%}")
    st.metric("No-show share within top-20% outreach group",
              f"{chosen_metrics['Precision @ top 20%']:.1%}")

    st.subheader("3 · Error and equity review")
    audit = audit_groups(results["test_frame"], results["test_probabilities"])
    if audit.empty:
        st.info("The source file did not include usable age/gender columns, so subgroup audit was unavailable.")
    else:
        st.markdown(
            "Age and gender are used **only after prediction** to inspect aggregate error patterns. "
            "They are not model inputs and are not used to decide who receives care."
        )
        st.dataframe(audit.round(3), use_container_width=True, hide_index=True)

    st.subheader("4 · Support scenario explorer")
    st.write(
        "Explore a scheduling-only scenario. Do not enter names, patient IDs, contact details, "
        "diagnoses, or any real person's private information."
    )
    left, right = st.columns(2)
    with left:
        lead = st.slider("Days between booking and appointment", 0, 60, 7)
        appt_day = st.selectbox(
            "Appointment weekday",
            options=list(range(7)),
            format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x],
            index=2,
        )
    with right:
        booking_day = st.selectbox(
            "Booking weekday",
            options=list(range(7)),
            format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x],
            index=0,
        )
        sms = st.selectbox("SMS recorded for this appointment?", ["No", "Yes"])
    if st.button("Estimate scheduling pattern", use_container_width=True):
        row = make_prediction_row(lead, appt_day, booking_day, int(sms == "Yes"))
        probability = float(chosen.predict_proba(row)[0, 1])
        st.metric("Model-estimated historical no-show probability", f"{probability:.1%}")
        st.caption(
            "This is a model estimate from a historical Brazilian dataset, not an individual diagnosis "
            "or a reliable prediction for a particular person. It must not determine access to care."
        )
        if probability >= chosen_metrics["Test no-show prevalence"]:
            st.success("Possible supportive action: offer an optional confirmation or reminder.")
        else:
            st.info("No additional action is suggested by this prototype. Standard reminders and access remain available to everyone.")

    st.subheader("5 · Reproducibility")
    st.write(
        "The repository includes the data-cleaning and feature-engineering code, fixed random seed, "
        "chronological split, model settings, metric definitions, and a test suite. "
        "Run the same pipeline on the same CSV and software versions to reproduce the evaluation."
    )
    report = results["report"]
    st.download_button(
        "Download evaluation report (JSON)",
        data=report,
        file_name="caresignal_evaluation.json",
        mime="application/json",
    )

st.divider()
st.caption(
    "CareSignal is an educational research prototype. Historical associations do not establish "
    "causation. It has not been prospectively tested, clinically validated, or validated in Bangladesh."
)
