# CareSignal
### Evidence-Led Appointment Support Research Prototype

CareSignal is an open-source research prototype designed to study historical medical appointment no-show patterns.

It compares machine-learning models with a historical-rate baseline, evaluates their performance on a chronological holdout set, and provides post-hoc subgroup audits.

CareSignal is designed to support research into optional appointment reminders and scheduling support. It must never be used to deny, delay, or deprioritize medical care.

---

## Problem

Missed medical appointments can create scheduling challenges for healthcare providers and patients.

However, prediction systems can introduce bias, overconfidence, and harmful decisions if used without proper evaluation.

CareSignal explores whether historical appointment data can provide useful evidence while emphasizing reproducibility, limitations, and responsible use.

## Key Features

- CSV dataset validation
- Chronological train/test split
- Logistic Regression model
- Histogram Gradient Boosting model
- Historical-rate baseline
- Evaluation metrics:
  - Average Precision
  - ROC-AUC
  - Balanced Accuracy
  - Precision
  - Recall
  - F1 Score
  - Brier Score
- Post-hoc subgroup audit
- Appointment scenario explorer
- Downloadable evaluation report
- Reproducible methodology

## Dataset

CareSignal is designed for use with the Medical Appointment No Shows dataset.

Dataset source:

https://www.kaggle.com/datasets/joniarroba/noshowappointments

Dataset creator: Joni Hoppen / Aquarela Analytics

The dataset contains historical appointment records from public clinics in Vitória, Brazil.

The dataset is not included in this repository. Users must obtain it from its original source and follow its applicable license and terms.

## Methodology

1. Validate required columns.
2. Clean dates and invalid records.
3. Create appointment-related features.
4. Exclude demographic attributes from model training.
5. Sort records chronologically.
6. Split data into training and testing sets.
7. Train two candidate models.
8. Compare them against a historical-rate baseline.
9. Evaluate performance on held-out records.
10. Audit model outcomes across demographic groups.

## Evaluation and Reproducibility

CareSignal does not publish fabricated performance numbers.

All metrics are calculated from the dataset uploaded by the user.

The evaluation process uses a chronological split to reduce temporal leakage.

The historical-rate baseline provides a simple comparison point.

The subgroup audit is descriptive and does not establish fairness or clinical safety.

Results can vary based on dataset quality, preprocessing, and the selected test period.

## Ethical Safeguards

CareSignal is:

- Not a medical device
- Not clinically validated
- Not intended for diagnosis
- Not intended for treatment decisions
- Not intended to deny or delay care
- Not validated for Bangladesh
- Not a substitute for healthcare professionals

Predictions must not be used to penalize patients.

The scenario explorer is for educational research only.

## Technology

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly

## Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
