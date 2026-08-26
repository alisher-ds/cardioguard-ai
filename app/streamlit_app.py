import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Page configuration
st.set_page_config(
    page_title="CardioGuard AI — Yurak Kasalliklari Erta Diagnostikasi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Medical / Hospital Grade UI
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .card-risk-low {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 24px;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.4);
    }
    .card-risk-high {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 24px;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(239, 68, 68, 0.4);
    }
    .metric-badge {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        padding: 8px 12px;
        border-radius: 8px;
        font-weight: 600;
        color: #334155;
    }
</style>
""", unsafe_allow_html=True)

# Load Model & Scaler
@st.cache_resource
def load_model_pipeline():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'best_cardio_model.joblib')
    feature_path = os.path.join(base_dir, 'models', 'feature_names.joblib')
    
    model = joblib.load(model_path)
    features = joblib.load(feature_path)
    return model, features

model, feature_names = load_model_pipeline()

# Title and Header
st.markdown('<div class="main-title">🩺 CardioGuard AI — Klinikal Diagnostika Tizimi</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Yurak-qon tomir kasalliklari xavfini erta bosqichda aniqlash va xavf omillarini tahlil qilish platformasi</div>', unsafe_allow_html=True)

# Layout: Tabs
tab_calc, tab_batch, tab_analytics = st.tabs(["📋 Bemor Diagnostikasi (Kalkulyator)", "📂 Ommaviy Tekshiruv (CSV Upload)", "📊 Model Analitikasi & Metrikalar"])

with tab_calc:
    col_input, col_result = st.columns([1.1, 0.9], gap="large")
    
    with col_input:
        st.subheader("1. Bemor Ko'rsatkichlari")
        
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Yoshi (yosh)", min_value=18, max_value=100, value=52, step=1)
            gender = st.selectbox("Jinsi", options=[1, 2], format_func=lambda x: "Ayol (Female)" if x == 1 else "Erkak (Male)")
            height = st.number_input("Bo'yi (sm)", min_value=120, max_value=220, value=168, step=1)
            weight = st.number_input("Vazni (kg)", min_value=35.0, max_value=200.0, value=76.0, step=0.5)
            
        with c2:
            ap_hi = st.number_input("Sistolik qon bosimi (ap_hi, mmHg)", min_value=80, max_value=240, value=135, step=1)
            ap_lo = st.number_input("Diastolik qon bosimi (ap_lo, mmHg)", min_value=40, max_value=140, value=85, step=1)
            cholesterol = st.selectbox("Xolesterin darajasi", options=[1, 2, 3], format_func=lambda x: "1 - Normal me'yorda" if x == 1 else ("2 - Me'yordan yuqori" if x == 2 else "3 - Juda yuqori (Xavfli)"))
            gluc = st.selectbox("Glyukoza (Qand) darajasi", options=[1, 2, 3], format_func=lambda x: "1 - Normal me'yorda" if x == 1 else ("2 - Me'yordan yuqori" if x == 2 else "3 - Juda yuqori (Xavfli)"))
            
        st.subheader("2. Hayot Tarzi Omillari")
        c3, c4, c5 = st.columns(3)
        with c3:
            smoke = st.checkbox("Chekish odati mavjud", value=False)
        with c4:
            alco = st.checkbox("Spirtli ichimlik iste'moli", value=False)
        with c5:
            active = st.checkbox("Jismoniy faol (Sport/Harakat)", value=True)
            
        # Feature Engineering in real-time
        bmi = round(weight / ((height / 100) ** 2), 2)
        map_val = round((2 * ap_lo + ap_hi) / 3, 1)
        pulse_pressure = ap_hi - ap_lo
        lifestyle_risk = int(smoke) + int(alco) + (1 - int(active)) + int(cholesterol > 1) + int(gluc > 1)
        
        # Clinical Info Strip
        st.markdown(f"""
        <div style="display: flex; gap: 10px; margin-top: 15px; flex-wrap: wrap;">
            <span class="metric-badge">BMI: <b>{bmi} kg/m²</b></span>
            <span class="metric-badge">O'rtacha Arterial Bosim (MAP): <b>{map_val} mmHg</b></span>
            <span class="metric-badge">Puls Bosimi: <b>{pulse_pressure} mmHg</b></span>
        </div>
        """, unsafe_allow_html=True)
        
        diagnose_btn = st.button("🔍 XAVFNI BASHORAT QILISH", use_container_width=True, type="primary")

    with col_result:
        st.subheader("3. AI Tashxis Xulosasi")
        
        if diagnose_btn or True:
            # Prepare Input DataFrame
            input_df = pd.DataFrame([{
                'age_years': age,
                'gender': gender,
                'height': height,
                'weight': weight,
                'ap_hi': ap_hi,
                'ap_lo': ap_lo,
                'map': map_val,
                'pulse_pressure': pulse_pressure,
                'bmi': bmi,
                'cholesterol': cholesterol,
                'gluc': gluc,
                'smoke': int(smoke),
                'alco': int(alco),
                'active': int(active),
                'lifestyle_risk_score': lifestyle_risk
            }])
            
            # Predict
            prob = model.predict_proba(input_df[feature_names])[0, 1]
            risk_percent = round(prob * 100, 1)
            
            if risk_percent >= 50:
                st.markdown(f"""
                <div class="card-risk-high">
                    <h2 style="margin:0; font-size: 2rem;">⚠️ YUQORI XAVF DARAJASI</h2>
                    <h1 style="margin: 10px 0; font-size: 3.5rem; font-weight:900;">{risk_percent}%</h1>
                    <p style="margin:0; font-size: 1.1rem;">Yurak-qon tomir kasalligi rivojlanish ehtimoli yuqori.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="card-risk-low">
                    <h2 style="margin:0; font-size: 2rem;">✅ PAST XAVF DARAJASI</h2>
                    <h1 style="margin: 10px 0; font-size: 3.5rem; font-weight:900;">{risk_percent}%</h1>
                    <p style="margin:0; font-size: 1.1rem;">Yurak-qon tomir tizimi sog'lom ko'rsatkichlarda.</p>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("### 🩺 Asosiy Xavf Omili Tahlillari:")
            recs = []
            if ap_hi >= 130 or ap_lo >= 85:
                recs.append("🔴 **Gipertoniya xavfi:** Qon bosimi normadan yuqori. Kardiolog ko'rigi va qon bosimini nazorat qilish tavsiya etiladi.")
            if bmi >= 25.0:
                recs.append(f"🟠 **Ortiqcha vazn (BMI {bmi}):** Tana vazni me'yordan ortiq. Ratsionni o'zgartirish va tana massasini me'yorlashtirish lozim.")
            if cholesterol > 1:
                recs.append("🔴 **Yuqori xolesterin:** Tomirlarda ateroskleroz pilakchalari hosil bo'lish xavfi mavjud.")
            if smoke:
                recs.append("🟠 **Chekish:** Tomirlar elastikligini pasaytiradi va infarkt xavfini 2 barobarga oshiradi.")
            if not active:
                recs.append("🟡 **Gipodinamiya (Kamharakatlik):** Haftasiga kamida 150 daqiqa yengil kardio-mashqlar tavsiya etiladi.")
                
            if not recs:
                st.success("Barcha asosiy ko'rsatkichlar me'yorida. Sog'lom hayot tarzini davom ettiring!")
            else:
                for rec in recs:
                    st.markdown(rec)

with tab_batch:
    st.subheader("Bemorlar Ma'lumotlar To'plamini Yuklash (Batch Screening)")
    uploaded_file = st.file_uploader("CSV fayl yuklang", type=["csv"])
    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Yuklangan ma'lumotlar: {batch_df.shape[0]} ta bemor")
        st.dataframe(batch_df.head(5))

with tab_analytics:
    st.subheader("Model Arxitekturasi va Sinov Natijalari")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assets_dir = os.path.join(base_dir, 'presentation_assets')
    
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.image(os.path.join(assets_dir, '07_model_comparison_metrics.png'), caption="6 xil ML Modellari Samaradorligi Taqqoslanishi")
        st.image(os.path.join(assets_dir, '09_confusion_matrix.png'), caption="G'olib Modelning Chalkashlik Matritsasi (Confusion Matrix)")
    with c_m2:
        st.image(os.path.join(assets_dir, '08_roc_curves.png'), caption="ROC Egri Chiziqlari (AUC = 0.83)")
        st.image(os.path.join(assets_dir, '10_feature_importance.png'), caption="Klinik Xususiyatlarning Muhimlik Darajasi")
