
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
```

---

## Dataset & Data Engineering

* **Source Dataset:** `heart_disease_uci.csv` (920 multi-cohort patient records across clinical attributes such as age, sex, chest pain type `cp`, resting blood pressure `trestbps`, serum cholesterol `chol`, fasting blood sugar `fbs`, resting ECG `restecg`, maximum heart rate `thalch`, exercise-induced angina `exang`, ST depression `oldpeak`, slope, number of major vessels `ca`, and thalassemia/blood flow status `thal`).

* **Invalid Zero & Missing Value Handling:** Converts clinically invalid zero entries (such as zero resting blood pressure or cholesterol) into missing values (`NaN`) before preprocessing so they do not distort scaling or central tendency estimates.

* **Train / Test Split:** Uses a stratified split so class balance is preserved across training and evaluation sets, fitting all imputers, scalers, and encoders exclusively on training data.

---

## Modeling, Evaluation & Threshold Tuning

* **Evaluated Metrics:** Accuracy, Precision, Recall (Sensitivity), F1-Score, ROC-AUC, and Brier Score.

* **Top Performing Model:** Random Forest leads test-set discrimination with a **ROC-AUC of ~0.93**.

* **Threshold Selection (Youden's *J*):** Maximizes the following statistic on probability estimates to find a balanced operating cutoff:

  \[
  J = \text{Sensitivity} + \text{Specificity} - 1
  \]

  The application also allows users to explore threshold trade-offs interactively.

---

## Interactive Streamlit Web App

### 1. Overview (Landing Page)

* Introduces the workspace with a pulsing heart animation.
* Provides quick-navigation buttons.
* Highlights the simulator, threshold tuning, and leak-free pipeline.

### 2. Risk Assessment

* Provides grouped **Vitals & Clinical Measurements** and **Symptoms & History** inputs.
* Includes one-click **Typical Baseline** and **Elevated-Risk Sample** presets.
* Displays predicted probability and classification threshold status.
* Shows top contributing feature drivers.

### 3. Model Performance

* Displays the model benchmark table.
* Shows classification evaluation metrics.
* Includes a confusion matrix and threshold sensitivity chart.
* Visualizes Recall, Precision, and F1-Score across different thresholds.

### 4. Methodology

* Explains data cleaning and preprocessing.
* Describes leak-free model training.
* Explains Youden's *J* threshold optimization.
* Describes artifact generation and synchronization.

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/AkshyaGharat/CodeAlpha_HeartDisease.git
cd CodeAlpha_HeartDisease
```

### 2. Install Dependencies

```bash
pip install numpy pandas scikit-learn joblib streamlit
```

### 3. Train & Generate Model Artifacts (Optional if Using Prebuilt Bundle)

```bash
python train_pipeline.py
```

### 4. Launch the Streamlit App

```bash
python -m streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

---

## Disclaimer

This application is built strictly for **educational and portfolio demonstration purposes**. It is not a certified medical device and should not be used for clinical diagnosis, treatment decisions, or medical advice. Always consult a qualified healthcare professional regarding cardiovascular health concerns.

---

## Credits & Acknowledgments

* **Author:** [Akshya Gharat](https://github.com/AkshyaGharat)
* **Internship Program:** **CodeAlpha** — Data Science / Machine Learning Internship (Task 4: Heart Disease Prediction).
* **Dataset:** [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
* **Core Libraries & Tools:** Python, NumPy, pandas, scikit-learn, Joblib, and Streamlit.

---
