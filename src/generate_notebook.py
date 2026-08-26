import os
import json

def generate_full_notebook(notebook_path):
    os.makedirs(os.path.dirname(notebook_path), exist_ok=True)
    
    cells = []
    
    def add_md(content):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in content.strip().split("\n")]
        })
        
    def add_code(content):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in content.strip().split("\n")]
        })
        
    # Cell 1: Title & Overview
    add_md("""# 🩺 CardioGuard AI: Yurak-Qon Tomir Kasalliklari Erta Diagnostikasi Tizimi
### Najot Ta'lim — Machine Learning Capstone / Jamoaviy Loyiha

---

## 📌 1. Muammo va Dolzarbligi
* **Global Muammo:** Jahon Sog'liqni Saqlash Tashkiloti (JSST / WHO) ma'lumotlariga ko'ra, **yurak-qon tomir kasalliklari (CVD)** butun dunyo bo'yicha **1-raqamli o'lim sababchisi** hisoblanadi (har yili 17.9 million inson).
* **Mahalliy Qamrov:** O'zbekiston Respublikasi Statistika Agentligi va SSV ma'lumotlariga ko'ra, mamlakatimizdagi jami o'lim holatlarining **60% dan ortig'i** aynan qon aylanish tizimi kasalliklariga to'g'ri keladi.
* **Yechim:** Sun'iy intellekt va Machine Learning algoritmlari orqali xavf omillarini erta bosqichda aniqlash va asoratlarning oldini olish.

---

## 🎯 2. Loyiha Maqsadi
1. 70,000+ klinik bemorlar ma'lumotlaridan iborat shovqinli (*dirty*) datasetni tozalash va tahlil qilish.
2. Xususiyatlar muhandisligi (*Feature Engineering*) orqali tibbiy ko'rsatkichlarni (BMI, MAP, Puls bosimi, AHA BP bosqichi) yaratish.
3. 6 xil ML modellarini 5-qavatli Cross-Validation orqali o'qitish va taqqoslash.
4. Eng optimal g'olib modelni tanlash va uni interaktiv veb-ilova sifatida ishga tushirish.""")

    # Cell 2: Imports
    add_code("""import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline""")

    # Cell 3: Loading Data
    add_md("""## 📂 3. Boshlang'ich "Dirty" Datasetni Yuklash va Tekshirish""")
    add_code("""# 1. Yuklash
raw_data_path = '../data/raw_cardio_dirty.csv'
df_raw = pd.read_csv(raw_data_path)

print(f"Dataset o'lchami: {df_raw.shape[0]:,} qator, {df_raw.shape[1]} ta ustun")
print("\\nBo'sh qiymatlar (Missing Values):")
print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print(f"Dublikat qatorlar soni: {df_raw.duplicated().sum()}")
df_raw.head()""")

    # Cell 4: Data Cleaning Pipeline
    add_md("""## 🧹 4. Ma'lumotlarni Tozalash (Data Cleaning Pipeline)
Ushbu bosqichda:
1. Dublikat qatorlar olib tashlanadi.
2. Xolesterin va Glyukozadagi bo'sh qiymatlar modasi bilan to'ldiriladi.
3. Fiziologik jihatdan imkonsiz bo'lgan anomal qiymatlar (outlierlar) filtrlanadi:
   * Sistolik qon bosimi ($80 \\le ap\\_hi \\le 240$ mmHg)
   * Diastolik qon bosimi ($40 \\le ap\\_lo \\le 140$ mmHg) va $ap\\_hi > ap\\_lo$
   * Bo'y ($120 \\le height \\le 220$ sm) va Vazn ($35 \\le weight \\le 200$ kg)""")
   
    add_code("""# 1. Dublikatlarni o'chirish
df = df_raw.drop_duplicates().copy()

# 2. Missing qiymatlarni imputatsiya qilish
df['cholesterol'] = df['cholesterol'].fillna(df['cholesterol'].mode()[0]).astype(int)
df['gluc'] = df['gluc'].fillna(df['gluc'].mode()[0]).astype(int)

# 3. Fiziologik anomal qiymatlarni filtrlash
valid_mask = (
    (df['height'] >= 120) & (df['height'] <= 220) &
    (df['weight'] >= 35) & (df['weight'] <= 200) &
    (df['ap_hi'] >= 80) & (df['ap_hi'] <= 240) &
    (df['ap_lo'] >= 40) & (df['ap_lo'] <= 140) &
    (df['ap_hi'] > df['ap_lo'])
)

df_clean = df[valid_mask].copy()
removed_count = len(df) - len(df_clean)
print(f"Tozalangan dataset: {len(df_clean):,} qator ({removed_count:,} ta anomal qator olib tashlandi).")""")

    # Cell 5: Feature Engineering
    add_md("""## 🛠️ 5. Xususiyatlar Muhandisligi (Clinical Feature Engineering)
1. `age_years`: Yoshni kunlardan yillarga o'tkazish.
2. `bmi`: Tana Vazni Indeksi ($BMI = \\frac{weight}{(height/100)^2}$).
3. `map`: O'rtacha Arterial Bosim ($MAP = \\frac{2 \\times ap\\_lo + ap\\_hi}{3}$).
4. `pulse_pressure`: Puls bosimi ($ap\\_hi - ap\\_lo$).
5. `lifestyle_risk_score`: Salbiy omillar (chekish, spirtli ichimlik, kamharakatlik, yuqori xolesterin/qand) yig'indisi.""")
   
    add_code("""# Feature Engineering
df_clean['age_years'] = (df_clean['age'] / 365.25).round().astype(int)
df_clean['bmi'] = np.round(df_clean['weight'] / ((df_clean['height'] / 100) ** 2), 2)
df_clean['map'] = np.round((2 * df_clean['ap_lo'] + df_clean['ap_hi']) / 3, 1)
df_clean['pulse_pressure'] = df_clean['ap_hi'] - df_clean['ap_lo']

df_clean['lifestyle_risk_score'] = (
    df_clean['smoke'] + 
    df_clean['alco'] + 
    (1 - df_clean['active']) + 
    (df_clean['cholesterol'] > 1).astype(int) + 
    (df_clean['gluc'] > 1).astype(int)
)

print("Yangi qo'shilgan ustunlar:")
df_clean[['age_years', 'bmi', 'map', 'pulse_pressure', 'lifestyle_risk_score']].head()""")

    # Cell 6: EDA & Visualizations
    add_md("""## 📊 6. Eksplorativ Ma'lumotlar Tahlili (EDA & Visualizations)""")
    add_code("""# Target Klass Taqsimoti va Korrelyatsiya Matritsasi
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 1. Target Klass
counts = df_clean['cardio'].value_counts()
axes[0].bar(['Sog\'lom (0)', 'Yurak Kasalligi (1)'], counts.values, color=['#10b981', '#f43f5e'], width=0.5)
axes[0].set_title('Target Klass Taqsimoti (Balanslashgan)', fontweight='bold')
axes[0].set_ylabel('Bemorlar soni')

# 2. Correlation
num_cols = ['age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'map', 'pulse_pressure', 'bmi', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']
corr = df_clean[num_cols].corr()
sns.heatmap(corr, cmap='coolwarm', annot=False, ax=axes[1])
axes[1].set_title('Xususiyatlar Korrelyatsiya Matritsasi', fontweight='bold')

plt.tight_layout()
plt.show()""")

    # Cell 7: Train/Test Split & Scaling
    add_md("""## ⚙️ 7. Train / Test Split va Standartlashtirish""")
    add_code("""feature_cols = [
    'age_years', 'gender', 'height', 'weight',
    'ap_hi', 'ap_lo', 'map', 'pulse_pressure', 'bmi',
    'cholesterol', 'gluc', 'smoke', 'alco', 'active',
    'lifestyle_risk_score'
]

X = df_clean[feature_cols]
y = df_clean['cardio']

# 70% Train, 30% Test Stratified Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

print(f"O'qitish to'plami: {X_train.shape[0]:,} ta | Test to'plami: {X_test.shape[0]:,} ta")""")

    # Cell 8: Model Benchmark
    add_md("""## 🤖 8. Modellar Benchmarki (6 xil ML Algoritmi va 5-Fold CV)""")
    add_code("""models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=7, min_samples_split=20, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=11, min_samples_leaf=4, n_jobs=-1, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=120, learning_rate=0.06, max_depth=5, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss', random_state=42),
    'LightGBM': LGBMClassifier(n_estimators=120, learning_rate=0.06, num_leaves=31, subsample=0.8, colsample_bytree=0.8, verbose=-1, random_state=42),
    'Voting Ensemble (Soft)': VotingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42)),
            ('lgb', LGBMClassifier(n_estimators=100, num_leaves=25, learning_rate=0.08, verbose=-1, random_state=42))
        ],
        voting='soft'
    )
}

results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    X_tr = X_train_scaled if name == 'Logistic Regression' else X_train
    X_te = X_test_scaled if name == 'Logistic Regression' else X_test
    
    cv_scores = cross_validate(model, X_tr, y_train, cv=cv, scoring=['accuracy', 'f1', 'roc_auc'])
    model.fit(X_tr, y_train)
    
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    results.append({
        'Model': name,
        'CV_Accuracy': f"{cv_scores['test_accuracy'].mean()*100:.2f}%",
        'Test_Accuracy': f"{accuracy_score(y_test, y_pred)*100:.2f}%",
        'Test_Precision': f"{precision_score(y_test, y_pred)*100:.2f}%",
        'Test_Recall': f"{recall_score(y_test, y_pred)*100:.2f}%",
        'Test_F1': f"{f1_score(y_test, y_pred)*100:.2f}%",
        'Test_ROC_AUC': f"{roc_auc_score(y_test, y_prob)*100:.2f}%"
    })

pd.DataFrame(results)""")

    # Cell 9: Champion Model & Hyperparameter Tuning
    add_md("""## 🏆 9. G'olib Modelni Optimallashtirish va Baholash""")
    add_code("""# Champion LightGBM Model
best_lgbm = LGBMClassifier(
    n_estimators=150,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=5,
    subsample=0.9,
    colsample_bytree=0.85,
    verbose=-1,
    random_state=42
)

best_lgbm.fit(X_train, y_train)
y_pred_final = best_lgbm.predict(X_test)
y_prob_final = best_lgbm.predict_proba(X_test)[:, 1]

print("=== G'OLIB MODEL KLASSIFIKATSIYA HISOBOTI ===")
print(classification_report(y_test, y_pred_final, target_names=['Sog\'lom', 'Yurak Kasalligi']))
print(f"ROC-AUC Ko'rsatkichi: {roc_auc_score(y_test, y_prob_final)*100:.2f}%")""")

    # Cell 10: Confusion Matrix & Feature Importance Plots
    add_md("""## 📈 10. Chalkashlik Matritsasi va Xususiyatlar Muhimligi""")
    add_code("""fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_final)
sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', ax=axes[0],
            xticklabels=['Sog\'lom', 'Kasallik'], yticklabels=['Sog\'lom', 'Kasallik'])
axes[0].set_title('Chalkashlik Matritsasi (Confusion Matrix)', fontweight='bold')
axes[0].set_xlabel('Bashorat qilingan')
axes[0].set_ylabel('Haqiqiy')

# Feature Importance
feat_imp = pd.Series(best_lgbm.feature_importances_, index=feature_cols).sort_values(ascending=True)
feat_imp.plot(kind='barh', color='#10b981', ax=axes[1])
axes[1].set_title('Xususiyatlar Muhimlik Darajasi', fontweight='bold')
axes[1].set_xlabel('Split Gain')

plt.tight_layout()
plt.show()""")

    # Cell 11: Export Model
    add_md("""## 💾 11. Modelni Ishlab Chiqarishga Eksport Qilish (.joblib)""")
    add_code("""os.makedirs('../models', exist_ok=True)
joblib.dump(best_lgbm, '../models/best_cardio_model.joblib')
joblib.dump(scaler, '../models/scaler.joblib')
joblib.dump(feature_cols, '../models/feature_names.joblib')
print("Model muvaffaqiyatli saqlandi! CardioGuard AI veb ilovasiga ulashga tayyor.")""")

    # Write notebook JSON structure
    notebook_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.14.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(notebook_dict, f, indent=2)
        
    print(f"Generated clean Jupyter Notebook at: {notebook_path}")

if __name__ == '__main__':
    generate_full_notebook('C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/notebooks/CardioGuard_Full_Project.ipynb')
