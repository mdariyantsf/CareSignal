# CareSignal — Project Description

## Overview

CareSignal is an evidence-led appointment support research prototype that explores historical medical appointment no-show patterns using machine learning.

The project compares two machine-learning models against a historical-rate baseline and evaluates them on a chronological holdout dataset.

Its central goal is not simply to generate predictions, but to examine whether those predictions provide meaningful evidence, how reliable they are, and where responsible-use limitations must be considered.

## The Problem

Missed appointments can create operational challenges for healthcare providers.

However, using predictive systems without proper evaluation can create unfair treatment, overconfidence, and unintended harm.

CareSignal explores a safer research-oriented approach: studying historical patterns while preserving patient access to care.

## Our Approach

CareSignal provides:

- Dataset validation and preprocessing
- Chronological train/test splitting
- Logistic Regression
- Histogram Gradient Boosting
- Historical-rate baseline comparison
- Multiple performance metrics
- Post-hoc subgroup auditing
- Interactive appointment scenarios
- Exportable evaluation reports

Demographic variables are excluded from model training and are used only for post-hoc auditing.

## Technical Depth

The project implements a reproducible machine-learning pipeline.

It evaluates models using Average Precision, ROC-AUC, Balanced Accuracy, Precision, Recall, F1 Score, and Brier Score.

The chronological split helps reduce temporal leakage compared with a purely random split.

## Rigor and Reproducibility

CareSignal calculates results directly from the uploaded dataset.

No performance metrics are fabricated or hardcoded.

The project documents its dataset source, methodology, model limitations, and AI assistance.

## Clinical Relevance and Honesty

CareSignal is a research prototype, not a clinically validated medical system.

It is not intended to diagnose patients, recommend treatment, or deny or delay care.

The project has not been validated for healthcare settings in Bangladesh.

Its outputs should only be used for educational research and exploration.

## Intended Impact

CareSignal aims to encourage more responsible research into appointment support systems.

It demonstrates how technical evaluation, transparency, and ethical safeguards can be incorporated into a healthcare-related machine-learning project.

## Creator

Ariyan Tausif

## AI Disclosure

ChatGPT (GPT-6) assisted with code drafting, debugging, documentation, and methodology review.

The creator is responsible for reviewing the implementation and project decisions.
