# 🩺 CardioGuard AI: Early Cardiovascular Disease Risk Prediction & Clinical Decision Support

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-Champion%20Model-02569B?style=flat-square)](https://lightgbm.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-App%20Live-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

An end-to-end Machine Learning pipeline and clinical diagnostic web application for predicting cardiovascular disease (CVD) risk from non-invasive physiological patient vitals, based on 70,000 clinical records.

Developed as a Capstone Machine Learning Project at **Najot Ta'lim**.

---

## 🌟 Key Project Highlights

* **Real-World Impact:** Addresses global #1 cause of mortality (17.9M annual deaths globally, >60% of deaths in Uzbekistan).
* **Robust Data Cleaning Pipeline:** Engineered on realistic raw clinical data containing extreme blood pressure anomalies, outliers, duplicate records, and missing values.
* **Clinical Feature Engineering:** Computed **BMI**, **Mean Arterial Pressure (MAP)**, **Pulse Pressure**, and **AHA Blood Pressure Stages**.
* **6 ML Algorithm Benchmark:** Benchmarked Logistic Regression, Decision Trees, Random Forest, XGBoost, LightGBM, and Soft Voting Ensemble via **5-Fold Stratified Cross-Validation**.
* **Champion Model Performance:** **LightGBM (Optimized)** achieving **74.6% Accuracy**, **78.0% Recall (Sensitivity)**, and **82.9% ROC-AUC** on 20,497 holdout test patients.
* **Hospital-Grade Web Application:** Interactive Streamlit diagnostic calculator with real-time risk gauges, individual risk factor explanations, and batch CSV patient screening.

---

## 📁 Repository Structure

```
cardioguard_ml/
├── data/
│   ├── raw_cardio_dirty.csv          # Raw 70,120-patient dirty dataset
│   └── cleaned_cardio_featured.csv   # Cleaned 68,321-patient featured dataset
├── notebooks/
│   └── CardioGuard_Full_Project.ipynb # Complete publication-grade Jupyter Notebook
├── src/
│   ├── generate_dirty_data.py        # Raw dirty data generator
│   ├── eda_and_cleaning.py           # Cleaning, feature engineering & EDA visualizer
│   ├── train_and_evaluate.py         # 6-model benchmark, tuning & evaluation
│   └── generate_notebook.py          # Notebook generator
├── models/
│   ├── best_cardio_model.joblib      # Production LightGBM Champion model
│   ├── scaler.joblib                 # StandardScaler object
│   ├── feature_names.joblib          # Selected feature names
│   └── model_metadata.json           # Model metadata and benchmark metrics
├── presentation_assets/              # 10 High-Resolution charts for Canva slides
│   ├── 01_target_distribution.png
│   ├── 02_age_and_gender_risk.png
│   ├── 03_blood_pressure_outliers_before_after.png
│   ├── 04_bmi_vs_cholesterol_risk.png
│   ├── 05_lifestyle_factors_impact.png
│   ├── 06_correlation_heatmap.png
│   ├── 07_model_comparison_metrics.png
│   ├── 08_roc_curves.png
│   ├── 09_confusion_matrix.png
│   └── 10_feature_importance.png
├── app/
│   └── streamlit_app.py              # Interactive Streamlit Web Application
├── docs/
│   └── CANVA_PRESENTATION_DECK.md    # 12-slide Canva presentation guide & defense speech
├── start_app.bat                     # Windows 1-Click launcher
└── README.md
```

---

## 📊 Model Benchmark Results (5-Fold Stratified CV on 47,824 Train Samples)

| Model | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 74.93% | 75.93% | 78.55% | 77.22% | **83.16%** |
| **Decision Tree** | 73.68% | 75.55% | 75.89% | 75.72% | 81.25% |
| **Random Forest** | 74.88% | 75.82% | 78.63% | 77.20% | 82.73% |
| **XGBoost Classifier** | 74.71% | 75.95% | 77.92% | 76.92% | 82.94% |
| **LightGBM (Champion)** | **74.59%** | **75.75%** | **77.99%** | **76.85%** | **82.88%** |
| **Voting Ensemble (Soft)** | 74.74% | 75.86% | 78.19% | 77.00% | 82.93% |

---

## ⚡ Quick Start

### 1. Run the Interactive Web Application
```bash
streamlit run app/streamlit_app.py
```
Or double-click `start_app.bat`.

### 2. Run the Full Pipeline from Scratch
```bash
# Generate dirty data
python src/generate_dirty_data.py

# Clean, engineer features & generate EDA charts
python src/eda_and_cleaning.py

# Train models, tune hyperparameters & generate evaluation charts
python src/train_and_evaluate.py
```

---

## 👥 Authors & Team
* **Alisher Tuychiyev** — Machine Learning & Data Science Engineer ([GitHub](https://github.com/alisher-ds) / [LinkedIn](https://www.linkedin.com/in/alisher-tuychiyev-9aa570349))
