# CardioCare — Heart Disease Risk Prediction & Screening App (`CodeAlpha_HeartDisease`)

An end-to-end machine learning pipeline and interactive Streamlit decision-support application for heart disease risk estimation, built for **CodeAlpha** (Task 4) using the multi-cohort **UCI Heart Disease** dataset (`heart_disease_uci.csv`).

---

## Table of Contents
1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Project Structure](#project-structure)
4. [Dataset & Data Engineering](#dataset--data-engineering)
5. [Modeling, Evaluation & Threshold Tuning](#modeling-evaluation--threshold-tuning)
6. [Interactive Streamlit Web App](#interactive-streamlit-web-app)
7. [Installation & Usage](#installation--usage)
8. [Disclaimer](#disclaimer)
9. [Credits & Acknowledgments](#credits--acknowledgments)

---

## Overview

Cardiovascular disease screening often relies on balancing **sensitivity (recall)**—catching as many at-risk patients as possible—against **precision**—avoiding unnecessary alarms. This project builds a reproducible, leak-free ML workflow from raw multi-cohort clinical data to a saved model bundle (`artifacts/heart_model_bundle.joblib`) and a multi-page Streamlit frontend (`app.py`) with a beating heart landing page, live risk simulator, feature impact breakdown, and threshold sensitivity tools.

---

## Key Features

* **Leak-Free Preprocessing Pipeline:** Handles invalid zero readings in clinical measurements and fits imputation, scaling, and categorical encoding strictly on the training split.
* **Multi-Model Benchmarking:** Trains and compares multiple classifiers (including Random Forest achieving ~0.93 ROC-AUC alongside baseline/comparative models) on held-out test data.
* **Youden's *J* Threshold Optimization:** Computes a data-driven probability cutoff rather than relying blindly on a fixed `0.50` threshold, and lets users explore threshold trade-offs interactively.
* **Persisted Model Bundle:** Exports trained models, preprocessing transformers, feature names, test predictions, and benchmark tables into `artifacts/heart_model_bundle.joblib` so the frontend stays synchronized with training outputs.
* **User-Friendly Multi-View UI:** Features an animated heartbeat top bar and landing page (`Overview`), an interactive `Risk Assessment` simulator with baseline/elevated-risk presets and top contributing factors, a `Model Performance` tab with confusion matrix and threshold curves, and a `Methodology` page.

---

## Project Structure

```text
CodeAlpha_HeartDisease/
├── .streamlit/
│   └── config.toml                 # Clean clinical theme configuration
├── artifacts/
│   └── heart_model_bundle.joblib   # Serialized models, preprocessor, metrics & test bundle
├── heart_disease_uci.csv           # Multi-cohort UCI heart disease dataset
├── step1_inspect.py                # Initial dataset & schema inspection script
├── step2_eda.py                    # Exploratory data analysis script
├── train_pipeline.py               # End-to-end cleaning, training, tuning & bundle export
├── app.py                          # Multi-view Streamlit web application
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
2. Install Dependencies
Bash
pip install numpy pandas scikit-learn joblib streamlit
3. Train & Generate Model Artifacts (Optional if Using Prebuilt Bundle)
Bash
python train_pipeline.py
4. Launch the Streamlit App
Bash
python -m streamlit run app.py
Disclaimer
This application is built strictly for educational and portfolio demonstration purposes. It is not a certified medical device and should not be used for clinical diagnosis, treatment decisions, or medical advice. Always consult a qualified healthcare professional regarding cardiovascular health concerns.

Credits & Acknowledgments
Author: Akshya Gharat

Internship Program: CodeAlpha — Data Science / Machine Learning Internship (Task 4: Heart Disease Prediction)

Dataset: UCI Machine Learning Repository — Heart Disease Dataset (heart_disease_uci.csv, multi-cohort Cleveland, Hungarian, Switzerland, and VA Long Beach records)

Core Libraries & Tools: Python, NumPy, pandas, scikit-learn, Joblib, and Streamlit\
