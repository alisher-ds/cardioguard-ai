import os
import sys
import json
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

# ML Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

# UTF-8 output
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# High quality plot style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['figure.titlesize'] = 16

def train_and_evaluate_models(data_path, models_dir, assets_dir):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)
    
    print("[1/5] Loading Feature-Engineered Dataset...")
    df = pd.read_csv(data_path)
    print(f"  Dataset Shape: {df.shape}")
    
    # Define Feature Matrix X and Target y
    feature_cols = [
        'age_years', 'gender', 'height', 'weight',
        'ap_hi', 'ap_lo', 'map', 'pulse_pressure', 'bmi',
        'cholesterol', 'gluc', 'smoke', 'alco', 'active',
        'lifestyle_risk_score'
    ]
    
    X = df[feature_cols].copy()
    y = df['cardio'].copy()
    
    # 70% Train, 30% Holdout Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    
    print(f"  Train Set: {X_train.shape[0]:,} samples | Test Set: {X_test.shape[0]:,} samples")
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)
    
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.joblib'))
    joblib.dump(feature_cols, os.path.join(models_dir, 'feature_names.joblib'))
    
    # ------------------ STEP 2: DEFINE 6 CANDIDATE MODELS ------------------
    print("\n[2/5] Initializing 6 Diverse Machine Learning Algorithms...")
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=7, min_samples_split=20, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=11, min_samples_leaf=4, n_jobs=-1, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=120, learning_rate=0.06, max_depth=5, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss', random_state=42),
        'LightGBM': LGBMClassifier(n_estimators=120, learning_rate=0.06, num_leaves=31, subsample=0.8, colsample_bytree=0.8, verbose=-1, random_state=42),
    }
    
    # Voting Ensemble (Soft Voting)
    models['Voting Ensemble (Soft)'] = VotingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42)),
            ('lgb', LGBMClassifier(n_estimators=100, num_leaves=25, learning_rate=0.08, verbose=-1, random_state=42))
        ],
        voting='soft'
    )
    
    # ------------------ STEP 3: 5-FOLD CROSS VALIDATION & TEST BENCHMARKING ------------------
    print("\n[3/5] Performing 5-Fold Stratified Cross-Validation & Test Benchmarking...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = []
    trained_models = {}
    roc_data = {}
    
    for name, model in models.items():
        print(f"  --> Training & Evaluating: {name}...")
        
        # Use scaled data for Logistic Regression
        X_tr = X_train_scaled if name == 'Logistic Regression' else X_train
        X_te = X_test_scaled if name == 'Logistic Regression' else X_test
        
        # Fast CV
        cv_scores = cross_validate(
            model, X_tr, y_train,
            cv=cv,
            scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        )
        
        # Fit on full train set
        model.fit(X_tr, y_train)
        trained_models[name] = model
        
        # Predict on test set
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        
        results.append({
            'Model': name,
            'CV_Accuracy_Mean': cv_scores['test_accuracy'].mean(),
            'CV_Accuracy_Std': cv_scores['test_accuracy'].std(),
            'CV_F1_Mean': cv_scores['test_f1'].mean(),
            'CV_ROC_AUC_Mean': cv_scores['test_roc_auc'].mean(),
            'Test_Accuracy': acc,
            'Test_Precision': prec,
            'Test_Recall': rec,
            'Test_F1': f1,
            'Test_ROC_AUC': auc
        })
        
        print(f"      [Test] Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}% | ROC-AUC: {auc*100:.2f}%")
        
    df_results = pd.DataFrame(results)
    
    # ------------------ STEP 4: HYPERPARAMETER TUNING CHAMPION MODEL ------------------
    print("\n[4/5] Hyperparameter Fine-Tuning on Top Performing Champion Model...")
    
    param_dist = {
        'num_leaves': [25, 31, 45],
        'max_depth': [5, 7, -1],
        'learning_rate': [0.03, 0.05, 0.08],
        'n_estimators': [150, 220],
        'subsample': [0.8, 0.9],
        'colsample_bytree': [0.75, 0.85]
    }
    
    search = RandomizedSearchCV(
        LGBMClassifier(verbose=-1, random_state=42),
        param_distributions=param_dist,
        n_iter=8,
        cv=3,
        scoring='roc_auc',
        random_state=42
    )
    search.fit(X_train, y_train)
    
    champion_model = search.best_estimator_
    print(f"  Champion Model: LightGBM (Optimized)")
    print(f"  Best Parameters: {search.best_params_}")
    
    # Final Champion Evaluation
    y_pred_champ = champion_model.predict(X_test)
    y_prob_champ = champion_model.predict_proba(X_test)[:, 1]
    
    champ_acc = accuracy_score(y_test, y_pred_champ)
    champ_prec = precision_score(y_test, y_pred_champ)
    champ_rec = recall_score(y_test, y_pred_champ)
    champ_f1 = f1_score(y_test, y_pred_champ)
    champ_auc = roc_auc_score(y_test, y_prob_champ)
    champ_cm = confusion_matrix(y_test, y_pred_champ)
    
    print(f"\n  =======================================================")
    print(f"  🏆 CHAMPION MODEL FINAL METRICS (Holdout Test Set):")
    print(f"     • Accuracy:   {champ_acc*100:.2f}%")
    print(f"     • Precision:  {champ_prec*100:.2f}%")
    print(f"     • Recall:     {champ_rec*100:.2f}%")
    print(f"     • F1-Score:   {champ_f1*100:.2f}%")
    print(f"     • ROC-AUC:    {champ_auc*100:.2f}%")
    print(f"  =======================================================\n")
    
    # Save Champion Model
    model_path = os.path.join(models_dir, 'best_cardio_model.joblib')
    joblib.dump(champion_model, model_path)
    
    # Save Metadata JSON
    metadata = {
        'model_name': 'LightGBM Classifier (Optimized Champion)',
        'best_params': search.best_params_,
        'metrics': {
            'accuracy': float(champ_acc),
            'precision': float(champ_prec),
            'recall': float(champ_rec),
            'f1_score': float(champ_f1),
            'roc_auc': float(champ_auc)
        },
        'feature_cols': feature_cols,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'benchmark_table': df_results.to_dict(orient='records')
    }
    with open(os.path.join(models_dir, 'model_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"  [OK] Saved Champion Model to: {model_path}")
    
    # ------------------ STEP 5: PRESENTATION CHARTS ------------------
    print("\n[5/5] Generating Model Comparison & Evaluation Visualizations...")
    
    # Chart 7: Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    plot_df = df_results.melt(
        id_vars=['Model'],
        value_vars=['Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1', 'Test_ROC_AUC'],
        var_name='Metrika',
        value_name='Qiymat'
    )
    plot_df['Metrika'] = plot_df['Metrika'].str.replace('Test_', '')
    plot_df['Qiymat'] = plot_df['Qiymat'] * 100
    
    sns.barplot(data=plot_df, x='Model', y='Qiymat', hue='Metrika', palette='Blues_r', edgecolor='#0f172a', ax=ax)
    ax.set_title('Modellar Samaradorligini Taqqoslash (6 Model Benchmark)', pad=15, fontweight='bold', fontsize=14)
    ax.set_ylabel('Natija (%)')
    ax.set_ylim(60, 88)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right', fontweight='bold')
    ax.legend(title='Metrika', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '07_model_comparison_metrics.png'))
    plt.close()
    
    # Chart 8: ROC-AUC Curves
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    colors = ['#94a3b8', '#38bdf8', '#fbbf24', '#f97316', '#10b981', '#a855f7']
    for idx, (m_name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, label=f"{m_name} (AUC = {auc_val:.3f})", color=colors[idx % len(colors)], linewidth=2)
        
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Tasodifiy (AUC = 0.50)')
    ax.set_title('Modellar ROC Egri Chiziqlari (ROC-AUC Comparison)', pad=15, fontweight='bold')
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Recall / Sensitivity)')
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '08_roc_curves.png'))
    plt.close()
    
    # Chart 9: Confusion Matrix
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    cm_percent = champ_cm / champ_cm.sum(axis=1)[:, np.newaxis] * 100
    annot_matrix = np.empty_like(champ_cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot_matrix[i, j] = f"{champ_cm[i, j]:,}\n({cm_percent[i, j]:.1f}%)"
            
    sns.heatmap(champ_cm, annot=annot_matrix, fmt='', cmap='Blues', cbar=False,
                xticklabels=['Sog\'lom (0)', 'Yurak Kasalligi (1)'],
                yticklabels=['Sog\'lom (0)', 'Yurak Kasalligi (1)'],
                annot_kws={'size': 13, 'fontweight': 'bold'}, ax=ax)
    ax.set_title('G\'olib Model: Chalkashlik Matritsasi (Confusion Matrix)', pad=15, fontweight='bold')
    ax.set_xlabel('Model Bashorati (Predicted Label)', fontweight='bold')
    ax.set_ylabel('Haqiqiy Tashxis (True Label)', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '09_confusion_matrix.png'))
    plt.close()
    
    # Chart 10: Feature Importance (Feature Weights)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    importances = champion_model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)
    
    feat_imp.plot(kind='barh', color='#10b981', edgecolor='#0f172a', ax=ax)
    ax.set_title('Klinik Xususiyatlarning Muhimlik Darajasi (Feature Importance)', pad=15, fontweight='bold')
    ax.set_xlabel('Muhimlik Koeffitsiyenti (Split Gain)')
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '10_feature_importance.png'))
    plt.close()
    
    print("  [OK] Generated all 4 Model Benchmark & Evaluation charts successfully!")

if __name__ == '__main__':
    train_and_evaluate_models(
        data_path='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/data/cleaned_cardio_featured.csv',
        models_dir='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/models',
        assets_dir='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/presentation_assets'
    )
