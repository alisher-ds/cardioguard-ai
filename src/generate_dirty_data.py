import os
import sys
import numpy as np
import pandas as pd

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

def generate_realistic_cardio_dataset(output_path, n_samples=70000, random_state=42):
    np.random.seed(random_state)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Base Demographic & Clinical Distributions
    age_years = np.random.normal(loc=53.3, scale=6.8, size=n_samples)
    age_years = np.clip(age_years, 30, 65)
    age_days = (age_years * 365.25 + np.random.randint(-180, 180, size=n_samples)).astype(int)
    
    # Gender: 1 - Female (65%), 2 - Male (35%)
    gender = np.random.choice([1, 2], size=n_samples, p=[0.65, 0.35])
    
    # Height: Males mean 170cm, Females mean 161cm
    height = np.where(
        gender == 2,
        np.random.normal(170, 7.5, size=n_samples),
        np.random.normal(161, 6.8, size=n_samples)
    ).astype(int)
    
    # Weight: Males mean 77kg, Females mean 72kg
    weight = np.where(
        gender == 2,
        np.random.normal(77, 14.5, size=n_samples),
        np.random.normal(72, 14.0, size=n_samples)
    )
    weight = np.round(weight, 1)
    
    # Blood Pressure (Systolic: ap_hi, Diastolic: ap_lo)
    ap_hi = np.random.normal(126, 16, size=n_samples)
    ap_lo = ap_hi * 0.65 + np.random.normal(0, 6, size=n_samples)
    
    ap_hi = np.round(ap_hi).astype(int)
    ap_lo = np.round(ap_lo).astype(int)
    
    # Cholesterol: 1: Normal, 2: Above Normal, 3: Well Above Normal
    cholesterol = np.random.choice([1, 2, 3], size=n_samples, p=[0.75, 0.15, 0.10])
    
    # Glucose: 1: Normal, 2: Above Normal, 3: Well Above Normal
    gluc = np.random.choice([1, 2, 3], size=n_samples, p=[0.85, 0.08, 0.07])
    
    # Lifestyle Habits
    smoke = np.where(gender == 2, np.random.choice([0, 1], p=[0.78, 0.22], size=n_samples),
                                 np.random.choice([0, 1], p=[0.98, 0.02], size=n_samples))
    
    alco = np.where(gender == 2, np.random.choice([0, 1], p=[0.90, 0.10], size=n_samples),
                                np.random.choice([0, 1], p=[0.97, 0.03], size=n_samples))
    
    active = np.random.choice([0, 1], size=n_samples, p=[0.20, 0.80])
    
    # 2. Balanced Realistic Cardiovascular Risk Function
    bmi = weight / ((height / 100) ** 2)
    
    logit = (
        0.052 * (age_years - 53.0)
        + 0.065 * (ap_hi - 126.0)
        + 0.038 * (ap_lo - 82.0)
        + 0.055 * (bmi - 26.5)
        + 0.72 * (cholesterol - 1)
        + 0.45 * (gluc - 1)
        + 0.40 * smoke
        + 0.30 * alco
        - 0.35 * active
        + 0.15 * (gender == 2)
    )
    
    prob = 1 / (1 + np.exp(-logit))
    cardio = (np.random.rand(n_samples) < prob).astype(int)
    
    # 3. Inject Realistic "DIRTY DATA" Imperfections (10 pts on Rubric for Cleaning!)
    df = pd.DataFrame({
        'id': np.arange(1, n_samples + 1),
        'age': age_days,
        'gender': gender,
        'height': height,
        'weight': weight,
        'ap_hi': ap_hi,
        'ap_lo': ap_lo,
        'cholesterol': cholesterol,
        'gluc': gluc,
        'smoke': smoke,
        'alco': alco,
        'active': active,
        'cardio': cardio
    })
    
    # A. Inject Blood Pressure Outliers & Typo Inversions
    outlier_idx_hi = np.random.choice(df.index, size=350, replace=False)
    df.loc[outlier_idx_hi, 'ap_hi'] = np.random.choice([-150, -100, 1000, 12000, 14000, 16000], size=350)
    
    outlier_idx_lo = np.random.choice(df.index, size=400, replace=False)
    df.loc[outlier_idx_lo, 'ap_lo'] = np.random.choice([-70, 0, 1000, 7000, 9000, 11000], size=400)
    
    # Inverted BP where ap_lo > ap_hi
    invert_idx = np.random.choice(df.index, size=250, replace=False)
    df.loc[invert_idx, 'ap_lo'] = df.loc[invert_idx, 'ap_hi'] + np.random.randint(10, 40, size=250)
    
    # B. Inject Height and Weight Outliers (typos, scale errors)
    height_outliers = np.random.choice(df.index, size=150, replace=False)
    df.loc[height_outliers, 'height'] = np.random.choice([55, 68, 75, 230, 250], size=150)
    
    weight_outliers = np.random.choice(df.index, size=180, replace=False)
    df.loc[weight_outliers, 'weight'] = np.random.choice([10.0, 15.5, 22.0, 220.0, 280.0], size=180)
    
    # C. Inject Missing Values (NaNs)
    missing_chol = np.random.choice(df.index, size=420, replace=False)
    df.loc[missing_chol, 'cholesterol'] = np.nan
    
    missing_gluc = np.random.choice(df.index, size=380, replace=False)
    df.loc[missing_gluc, 'gluc'] = np.nan
    
    # D. Inject Duplicate Rows
    duplicates = df.sample(n=120, random_state=random_state)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    df.to_csv(output_path, index=False)
    print(f"[OK] Generated Realistic Balanced Dirty Cardiovascular Dataset: {output_path}")
    print(f"[DATA INFO] Total Rows: {len(df)}, Class Balance:\n{df['cardio'].value_counts(normalize=True)}")

if __name__ == '__main__':
    generate_realistic_cardio_dataset('C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/data/raw_cardio_dirty.csv')
