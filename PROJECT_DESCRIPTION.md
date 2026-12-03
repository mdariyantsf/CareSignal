
# CareSignal — Project Description

## 1. Overview

CareSignal is an evidence-led appointment-support research prototype that explores historical medical appointment no-show patterns using machine learning.

The project investigates whether scheduling-related information can help identify historical patterns associated with missed appointments and whether these findings could inform optional, supportive appointment reminders.

CareSignal compares Logistic Regression and Histogram Gradient Boosting against a historical-rate baseline. It uses chronological evaluation, multiple performance metrics, and descriptive post-hoc subgroup auditing.

The purpose is not to replace healthcare professionals or make decisions about patients. It is to demonstrate how machine-learning systems in healthcare-related settings can be evaluated transparently and responsibly.

## 2. The Problem

Missed medical appointments can create operational challenges for healthcare providers and patients.

They may contribute to scheduling inefficiencies and reduce the effective use of available appointment capacity.

However, predictive systems introduce additional risks. Incorrect predictions, biased historical data, and overconfidence in model outputs can lead to unfair treatment.

CareSignal explores a research-oriented approach to this problem while maintaining one essential principle:

**No patient should lose, delay, or receive lower-priority healthcare because of a model prediction.**

## 3. Our Approach

CareSignal uses the Medical Appointment No Shows dataset, which contains historical appointment records from public clinics in Vitória, Brazil.

The research pipeline includes:

- CSV validation and data cleaning.
- Appointment date processing.
- Scheduling-related feature engineering.
- Chronological training and held-out evaluation.
- Logistic Regression.
- Histogram Gradient Boosting.
- Historical-rate baseline comparison.
- Classification and ranking metrics.
- Post-hoc subgroup auditing.
- Interactive scheduling scenario exploration.
- Downloadable evaluation reports.

### Model Inputs

The model uses five scheduling and operational features:

1. Lead time between scheduling and appointment.
2. Appointment weekday.
3. Booking weekday.
4. Whether an SMS was recorded.
5. Same-day booking indicator.

Demographic and diagnosis-related attributes are excluded from model training.

Age and gender may be retained for aggregate post-hoc auditing when available in the original dataset.

The recorded SMS feature is treated as historical operational information. Its availability at a real-world prediction time must be considered carefully. The project does not claim that SMS messages cause changes in attendance.

## 4. Technical Depth

CareSignal implements a machine-learning workflow using Python, Pandas, NumPy, and Scikit-learn.

Two candidate models are evaluated:

- Logistic Regression
- Histogram Gradient Boosting

A historical-rate baseline provides a simple reference point.

The evaluation reports:

- Average Precision
- ROC-AUC
- Balanced Accuracy
- Brier Score
- Recall among the highest-scored 20% of appointments
- Precision among the highest-scored 20%
- Test no-show prevalence

These metrics examine different aspects of model performance, including ranking, classification, and probability calibration.

The top-20% analysis explores a hypothetical limited-capacity optional outreach scenario. It is not a recommendation to restrict access to appointments.

## 5. Evaluation

CareSignal calculates its evaluation results directly from the dataset uploaded by the user.

The evaluation uses chronological separation so that later appointment records are held out from earlier records.

The historical-rate baseline is calculated from the training data and compared with the candidate models on held-out records.

The evaluation should be interpreted using:

- Performance relative to the baseline.
- Differences between ranking and classification metrics.
- Probability calibration.
- Performance across available demographic subgroups.
- The size and time period of the held-out dataset.

No performance numbers are claimed in this description because results depend on the actual uploaded dataset and evaluation run.

A successful retrospective evaluation does not establish clinical effectiveness or prove that the system will work in another healthcare environment.

## 6. Rigor and Reproducibility

The project aims to make its methodology inspectable and reproducible.

The repository includes:

- Data validation and preprocessing code.
- Feature-engineering logic.
- Model definitions and settings.
- Chronological evaluation procedures.
- Metric calculations.
- Subgroup audit functions.
- Automated software tests.
- Dataset attribution and documentation.

The same dataset and compatible software environment should produce reproducible results, subject to implementation and dependency differences.

Synthetic records may be used inside software tests to check expected behavior. They are not real clinical records and must never be presented as actual research findings.

## 7. Clinical Relevance and Honesty

CareSignal addresses appointment attendance, an operational issue relevant to healthcare services.

Its potential research value is to explore whether historical scheduling patterns can provide useful information for optional appointment-support activities.

However, this prototype has important limitations:

- It is not a medical device.
- It is not clinically validated.
- It does not diagnose or recommend treatment.
- It has not been validated in Bangladesh.
- It uses historical data from public clinics in Brazil.
- Historical associations do not establish causation.
- Its subgroup audit does not prove fairness.
- Its predictions may be inaccurate for individual appointments.
- Its recorded SMS feature may not be available at every possible prediction time.

CareSignal must never be used to cancel, refuse, delay, or deprioritize healthcare.

Any real-world outreach inspired by this research must remain optional, supportive, and subject to appropriate human oversight.

## 8. Who Benefits and Who Could Be Harmed?

### Potential beneficiaries

- Researchers studying healthcare appointment attendance.
- Healthcare operations teams exploring optional reminder systems.
- Students learning about responsible machine learning in healthcare.
- Developers interested in reproducible evaluation and subgroup auditing.

### Potentially affected groups

Patients could be harmed if inaccurate predictions were treated as facts or used to penalize people.

Groups underrepresented in the historical dataset could experience less reliable predictions.

Healthcare providers could also make poor operational decisions if they overestimate the model's accuracy or generalizability.

For these reasons, CareSignal is strictly an educational research prototype and must not determine access to healthcare.

## 9. Limitations

The current project has several limitations:

1. The dataset represents a specific historical healthcare setting in Brazil.
2. The dataset may not represent other countries or healthcare systems.
3. Retrospective performance does not establish prospective effectiveness.
4. The available features may not explain the reasons behind missed appointments.
5. The SMS feature does not establish the causal effect of reminders.
6. Subgroup metrics can be unstable when group sizes are small.
7. The prototype has not undergone clinical validation or real-world deployment.

These limitations should be considered before interpreting any evaluation result.

## 10. What We Would Do With Another Month

With another month of development and research, we would:

- Investigate the timing and availability of operational features more carefully.
- Conduct additional temporal validation.
- Explore calibration and uncertainty analysis.
- Improve subgroup reporting and small-group safeguards.
- Compare results across additional appropriately licensed datasets.
- Consult healthcare operations professionals about practical relevance.
- Conduct a structured usability and safety review.
- Improve documentation and reproducibility.

These are future plans, not completed project capabilities.

## 11. Intended Impact

CareSignal aims to demonstrate that healthcare-related machine-learning research should prioritize evidence, transparency, reproducibility, and responsible use.

Rather than presenting predictions as certainty, the project emphasizes evaluation, limitations, and safeguards.

Its intended contribution is educational and research-oriented.

## 12. Creator

**Ariyan Tausif**

Bangladesh

## 13. AI Disclosure

ChatGPT (GPT-6) assisted with code drafting, debugging, documentation, and methodology review.

The creator is responsible for reviewing the code, project decisions, research interpretation, and final submission.
