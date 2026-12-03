
# CareSignal
### Evidence-Led Appointment Support Research Prototype

CareSignal is an educational machine-learning research prototype that studies historical medical appointment no-show patterns.

It compares two machine-learning models with a historical-rate baseline, evaluates their performance on a chronological holdout dataset, and provides descriptive post-hoc subgroup audits.

Its research goal is to explore whether historical scheduling patterns could inform optional, supportive appointment reminders.

**CareSignal must never be used to deny, delay, cancel, or deprioritize anyone's healthcare.**

---

## 1. The Problem

Missed medical appointments can create operational challenges for healthcare providers and patients.

However, predictive systems can introduce bias, overconfidence, and harmful decisions when they are used without proper evaluation.

CareSignal explores a research-oriented approach that emphasizes evidence, reproducibility, transparency, and responsible use.

## 2. Key Features

- Original CSV dataset upload.
- Dataset validation and preprocessing.
- Scheduling-related feature engineering.
- Chronological training and held-out evaluation.
- Logistic Regression.
- Histogram Gradient Boosting.
- Historical-rate baseline comparison.
- Average Precision and ROC-AUC.
- Balanced Accuracy and Brier Score.
- Recall and Precision in the highest-scored 20%.
- Post-hoc age and gender subgroup auditing.
- Interactive scheduling scenario explorer.
- Downloadable JSON evaluation report.
- Automated software tests.

## 3. Dataset

CareSignal is designed for the public Medical Appointment No Shows dataset.

**Original dataset:**

https://www.kaggle.com/datasets/joniarroba/noshowappointments

**Dataset creator:** Joni Hoppen / Aquarela Analytics

The dataset contains historical appointment records from public clinics in Vitória, Brazil.

The dataset is not included in this repository.

Users must obtain it from its original source and follow the applicable provider license and usage terms.

The dataset is historical and must not be treated as representative of Bangladesh or another healthcare system.

## 4. Model Inputs

CareSignal uses five scheduling and operational features:

| Feature | Description |
|---|---|
| `lead_days` | Days between booking and appointment |
| `appointment_weekday` | Appointment day of the week |
| `scheduled_weekday` | Booking day of the week |
| `sms_received` | Whether an SMS was recorded |
| `same_day_booking` | Whether booking and appointment occurred on the same calendar day |

Age, gender, patient identifiers, neighborhood, and diagnosis-related attributes are not model inputs.

Age and gender may be retained for aggregate post-hoc auditing.

The SMS feature represents historical operational information. Its availability must be considered carefully when interpreting predictions. The model does not establish that SMS messages cause changes in attendance.

## 5. Methodology

The research workflow consists of:

1. Upload the original appointment CSV.
2. Validate required source columns.
3. Parse and clean appointment dates.
4. Convert the no-show target into binary values.
5. Remove unusable records.
6. Engineer scheduling-related features.
7. Separate training and held-out appointment periods chronologically.
8. Train candidate machine-learning models.
9. Compare model performance with a historical-rate baseline.
10. Calculate evaluation metrics.
11. Perform descriptive subgroup auditing.
12. Generate a downloadable evaluation report.

The chronological approach is intended to reduce temporal leakage compared with a purely random split.

## 6. Evaluation

CareSignal calculates results from the actual dataset uploaded by the user.

It reports:

- Average Precision
- ROC-AUC
- Balanced Accuracy
- Brier Score
- Recall @ top 20%
- Precision @ top 20%
- Test no-show prevalence

The historical-rate baseline provides a simple comparison point.

### Understanding the top-20% analysis

The model ranks held-out appointments by estimated historical no-show probability.

The evaluation examines the proportion of actual no-shows captured within the highest-scored 20% of records.

This is an exploratory ranking analysis for a hypothetical optional-support scenario.

It is not a clinical recommendation or a rule for determining who receives healthcare.

### Reproducibility

CareSignal does not publish fabricated performance numbers.

All reported metrics are calculated from the uploaded dataset.

Results may vary depending on dataset quality, preprocessing, software versions, and the selected evaluation period.

The subgroup audit is descriptive. It does not establish fairness, clinical safety, or real-world effectiveness.

## 7. Ethical Safeguards

CareSignal is:

- An educational research prototype.
- Not a medical device.
- Not clinically validated.
- Not intended for diagnosis.
- Not intended for treatment decisions.
- Not intended to deny or delay care.
- Not validated for Bangladesh.
- Not a substitute for healthcare professionals.

Predictions must never be used to penalize patients or restrict healthcare access.

Any outreach inspired by this research must remain optional, supportive, and human-reviewed.

## 8. Technology

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Pytest

## 9. Run Locally

### Requirements

- Python 3.10 or a compatible supported Python version.
- Git.
- The original dataset CSV.

### Step 1: Clone the repository

```bash
git clone https://github.com/mdariyantsf/CareSignal.git
cd CareSignal
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Start the application

```bash
streamlit run app.py
```

### Step 4: Upload the dataset

1. Obtain the original Medical Appointment No Shows CSV.
2. Open the CareSignal application.
3. Upload the original CSV file.
4. Review the validated records.
5. Run the training and held-out evaluation.
6. Review the model comparison and subgroup audit.
7. Download the JSON evaluation report.

Do not upload names, contact details, patient identifiers, or private medical records from real individuals.

## 10. Run Software Tests

Install the dependencies first.

Then run:

```bash
pytest -q
```

The test suite uses synthetic records to verify software behavior.

These records are only for testing. They are not real clinical data and must not be used as research results.

## 11. Repository Structure

```text
CareSignal/
│
├── app.py
├── caresignal/
│   ├── __init__.py
│   └── pipeline.py
│
├── tests/
│   └── test_pipeline.py
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
├── requirements-lock-note.txt
├── README.md
├── PROJECT_DESCRIPTION.md
├── DATASET_ATTRIBUTION.md
├── LICENSE
└── .gitignore
```

## 12. Limitations and Future Work

The current prototype uses historical data from public clinics in Brazil.

It has not been prospectively tested, clinically validated, or validated in Bangladesh.

Historical associations do not establish causation.

Future work could include:

- Additional temporal validation.
- Calibration and uncertainty analysis.
- More detailed subgroup evaluation.
- Additional appropriately licensed datasets.
- Review with healthcare operations professionals.
- Usability and safety evaluation.

## 13. Creator

**Ariyan Tausif**

Bangladesh

## 14. AI Disclosure

ChatGPT (GPT-6) assisted with code drafting, debugging, documentation, and methodology review.

The creator is responsible for reviewing the implementation, research interpretation, and final submission.

## 15. License

This project is distributed under the MIT License.

See the `LICENSE` file for details.
