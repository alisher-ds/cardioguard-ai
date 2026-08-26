import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

def run_cleaning_and_eda(raw_path, cleaned_path, assets_dir):
    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)
    
    print("[1/5] Loading Raw Dirty Dataset...")
    df_raw = pd.read_csv(raw_path)
    initial_rows = len(df_raw)
    
    print(f"  Raw Dataset Shape: {df_raw.shape}")
    print(f"  Missing values:\n{df_raw.isnull().sum()[df_raw.isnull().sum() > 0]}")
    print(f"  Duplicates: {df_raw.duplicated().sum()}")
    
    # Save a copy for Before/After plotting
    df_before = df_raw.copy()
    
    # ------------------ STEP 1: DUPLICATES & MISSING VALUES ------------------
    print("\n[2/5] Handling Duplicates & Missing Values...")
    df = df_raw.drop_duplicates().copy()
    dup_removed = initial_rows - len(df)
    print(f"  Removed {dup_removed} duplicate records.")
    
    # Impute missing values with clinical mode/median
    df['cholesterol'] = df['cholesterol'].fillna(df['cholesterol'].mode()[0]).astype(int)
    df['gluc'] = df['gluc'].fillna(df['gluc'].mode()[0]).astype(int)
    print("  Imputed missing values for Cholesterol and Glucose.")
    
    # ------------------ STEP 2: PHYSIOLOGICAL OUTLIER FILTERING ------------------
    print("\n[3/5] Cleaning Physiological & Measurement Outliers...")
    
    # Height & Weight Filters (Standard adult physiological ranges)
    valid_height = (df['height'] >= 120) & (df['height'] <= 220)
    valid_weight = (df['weight'] >= 35) & (df['weight'] <= 200)
    
    # Blood Pressure Filters (AHA clinical boundaries)
    # Systolic (ap_hi): 80 to 240 mmHg
    # Diastolic (ap_lo): 40 to 140 mmHg
    # Systolic must strictly exceed Diastolic
    valid_bp = (
        (df['ap_hi'] >= 80) & (df['ap_hi'] <= 240) &
        (df['ap_lo'] >= 40) & (df['ap_lo'] <= 140) &
        (df['ap_hi'] > df['ap_lo'])
    )
    
    clean_mask = valid_height & valid_weight & valid_bp
    df_clean = df[clean_mask].copy()
    outliers_removed = len(df) - len(df_clean)
    print(f"  Filtered {outliers_removed} anomalous records ({outliers_removed/len(df)*100:.2f}% of data).")
    print(f"  Cleaned Dataset Shape: {df_clean.shape}")
    
    # ------------------ STEP 3: FEATURE ENGINEERING ------------------
    print("\n[4/5] Engineering Clinical & Lifestyle Features...")
    
    # 1. Convert Age from Days to Years
    df_clean['age_years'] = (df_clean['age'] / 365.25).round().astype(int)
    
    # 2. Body Mass Index (BMI)
    df_clean['bmi'] = np.round(df_clean['weight'] / ((df_clean['height'] / 100) ** 2), 2)
    
    # BMI Category (WHO guidelines)
    df_clean['bmi_category'] = pd.cut(
        df_clean['bmi'],
        bins=[0, 18.5, 24.9, 29.9, 100],
        labels=['Underweight', 'Normal', 'Overweight', 'Obese']
    )
    
    # 3. Mean Arterial Pressure (MAP) = (2 * Diastolic + Systolic) / 3
    df_clean['map'] = np.round((2 * df_clean['ap_lo'] + df_clean['ap_hi']) / 3, 1)
    
    # 4. Pulse Pressure (ap_hi - ap_lo)
    df_clean['pulse_pressure'] = df_clean['ap_hi'] - df_clean['ap_lo']
    
    # 5. American Heart Association (AHA) BP Classification
    def classify_bp(row):
        hi = row['ap_hi']
        lo = row['ap_lo']
        if hi > 180 or lo > 120:
            return 'Hypertensive Crisis'
        elif hi >= 140 or lo >= 90:
            return 'Hypertension Stage 2'
        elif (130 <= hi <= 139) or (80 <= lo <= 89):
            return 'Hypertension Stage 1'
        elif (120 <= hi <= 129) and lo < 80:
            return 'Elevated'
        else:
            return 'Normal'
            
    df_clean['bp_stage'] = df_clean.apply(classify_bp, axis=1)
    
    # 6. Lifestyle Risk Index (Combined score from 0 to 5)
    df_clean['lifestyle_risk_score'] = (
        df_clean['smoke'] + 
        df_clean['alco'] + 
        (1 - df_clean['active']) + 
        (df_clean['cholesterol'] > 1).astype(int) + 
        (df_clean['gluc'] > 1).astype(int)
    )
    
    # 7. Age Group Bins
    df_clean['age_group'] = pd.cut(
        df_clean['age_years'],
        bins=[0, 39, 49, 59, 100],
        labels=['<40', '40-49', '50-59', '60+']
    )
    
    df_clean.to_csv(cleaned_path, index=False)
    print(f"  [OK] Saved Featured Clean Dataset to: {cleaned_path}")
    
    # ------------------ STEP 4: GENERATE PUBLICATION VISUALIZATIONS ------------------
    print("\n[5/5] Generating High-Resolution Presentation Visualizations...")
    palette = ['#10b981', '#ef4444'] # Green: Healthy, Red: Disease
    
    # Chart 1: Target Class Distribution
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    counts = df_clean['cardio'].value_counts()
    bars = ax.bar(['Sog\'lom (0)', 'Yurak Kasalligi (1)'], counts.values, color=['#10b981', '#f43f5e'], width=0.5, edgecolor='#0f172a', linewidth=1.2)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height - height*0.12, f'{height:,}\n({height/len(df_clean)*100:.1f}%)',
                ha='center', va='center', color='white', fontweight='bold', fontsize=12)
    ax.set_title('Maqsadli Klass Taqsimoti (Target Distribution)', pad=15, fontweight='bold')
    ax.set_ylabel('Bemorlar Soni (Patients)')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '01_target_distribution.png'))
    plt.close()
    
    # Chart 2: Age and Gender Risk
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    age_gender = df_clean.groupby(['age_group', 'gender'], observed=False)['cardio'].mean().unstack() * 100
    age_gender.columns = ['Ayollar (Female)', 'Erkaklar (Male)']
    age_gender.plot(kind='bar', ax=ax, color=['#ec4899', '#3b82f6'], edgecolor='#0f172a', width=0.6)
    ax.set_title('Yosh Guruhlari va Jins bo\'yicha Kasallik Ehtimoli (%)', pad=15, fontweight='bold')
    ax.set_xlabel('Yosh Guruhlari (Age Groups)')
    ax.set_ylabel('Kasallik Xavfi (%)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height() + 1.2),
                    ha='center', va='center', fontsize=10, fontweight='bold')
    ax.legend(title='Jins', frameon=True)
    ax.set_ylim(0, 85)
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '02_age_and_gender_risk.png'))
    plt.close()
    
    # Chart 3: Blood Pressure Outliers Before vs After
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    
    # Before (sample subset for visibility)
    bp_raw = df_before[['ap_hi', 'ap_lo']].clip(-200, 2000)
    sns.boxplot(data=bp_raw, ax=axes[0], palette=['#f97316', '#a855f7'])
    axes[0].set_title('Tozalashdan Oldin (Dirty: Extreme Outliers)', fontweight='bold', color='#dc2626')
    axes[0].set_xticklabels(['Sistolik (ap_hi)', 'Diastolik (ap_lo)'])
    axes[0].set_ylabel('Qon bosimi (mmHg)')
    axes[0].set_ylim(-300, 2200)
    
    # After
    sns.boxplot(data=df_clean[['ap_hi', 'ap_lo']], ax=axes[1], palette=['#10b981', '#06b6d4'])
    axes[1].set_title('Tozalangandan Keyin (Cleaned: Clinical Range)', fontweight='bold', color='#059669')
    axes[1].set_xticklabels(['Sistolik (ap_hi)', 'Diastolik (ap_lo)'])
    axes[1].set_ylabel('Qon bosimi (mmHg)')
    axes[1].set_ylim(30, 250)
    
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '03_blood_pressure_outliers_before_after.png'))
    plt.close()
    
    # Chart 4: BMI Category vs Disease Rate
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    bmi_risk = df_clean.groupby('bmi_category', observed=False)['cardio'].mean() * 100
    bars = ax.bar(bmi_risk.index, bmi_risk.values, color=['#3b82f6', '#10b981', '#f59e0b', '#ef4444'], width=0.55, edgecolor='#0f172a')
    ax.set_title('Tana Vazni Indeksi (BMI) bo\'yicha Yurak Kasalligi Xavfi (%)', pad=15, fontweight='bold')
    ax.set_ylabel('Kasallik Xavfi (%)')
    ax.set_xlabel('BMI Kategoriyasi (WHO Me\'yori)')
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1.5, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')
    ax.set_ylim(0, 75)
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '04_bmi_vs_cholesterol_risk.png'))
    plt.close()
    
    # Chart 5: Lifestyle Risk Score Impact
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    lifestyle_risk = df_clean.groupby('lifestyle_risk_score', observed=False)['cardio'].mean() * 100
    sns.barplot(x=lifestyle_risk.index, y=lifestyle_risk.values, ax=ax, palette='Reds_r', edgecolor='#0f172a')
    ax.set_title('Hayot Tarzi Xavf Indeksi va Kasallik Ehtimoli', pad=15, fontweight='bold')
    ax.set_xlabel('Salbiy Omillar Soni (Chekish, Spirtli ichimlik, Kamharakatlik, Yuqori Xolesterin/Glyukoza)')
    ax.set_ylabel('Yurak Kasalligi Xavfi (%)')
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height() + 1.2),
                    ha='center', va='center', fontsize=10, fontweight='bold')
    ax.set_ylim(0, 95)
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '05_lifestyle_factors_impact.png'))
    plt.close()
    
    # Chart 6: Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    num_cols = ['age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'map', 'pulse_pressure', 'bmi', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']
    corr = df_clean[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=0.6, vmin=-0.3, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .8}, annot=True, fmt='.2f', annot_kws={"size": 8}, ax=ax)
    ax.set_title('Xususiyatlar Korrelyatsiya Matritsasi (Correlation Heatmap)', pad=20, fontweight='bold', fontsize=15)
    plt.tight_layout()
    fig.savefig(os.path.join(assets_dir, '06_correlation_heatmap.png'))
    plt.close()
    
    print("  [OK] Generated all 6 publication EDA charts in presentation_assets/ successfully!")

if __name__ == '__main__':
    run_cleaning_and_eda(
        raw_path='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/data/raw_cardio_dirty.csv',
        cleaned_path='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/data/cleaned_cardio_featured.csv',
        assets_dir='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/presentation_assets'
    )
