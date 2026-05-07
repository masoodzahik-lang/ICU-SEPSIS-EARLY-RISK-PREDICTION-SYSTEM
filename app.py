import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# PAGE SETTINGS
# ===============================
st.set_page_config(
    page_title="ICU Sepsis Predictor",
    layout="wide",
    page_icon="🏥"
)

st.title("🏥 ICU Sepsis Early Risk Prediction System")
st.markdown("Predict probability of **Sepsis Risk** using ICU vital signs")

# ===============================
# LOAD MODEL
# ===============================
model = joblib.load("sepsis_model.pkl")

# ===============================
# SIDEBAR INPUTS
# ===============================
st.sidebar.header("Enter Patient Vitals")

HR = st.sidebar.slider("Heart Rate", 40, 180, 90)
Temp = st.sidebar.slider("Temperature (°C)", 34.0, 42.0, 37.0)
SBP = st.sidebar.slider("Systolic BP", 70, 200, 120)
MAP = st.sidebar.slider("Mean Arterial Pressure", 40, 150, 80)
Resp = st.sidebar.slider("Respiratory Rate", 5, 50, 18)
O2Sat = st.sidebar.slider("Oxygen Saturation", 50, 100, 98)
Age = st.sidebar.slider("Age", 1, 100, 45)
WBC = st.sidebar.slider("WBC Count", 1.0, 30.0, 8.0)
Platelets = st.sidebar.slider("Platelets", 10, 500, 250)

# Feature engineering (same as training)
HR_mean_6 = HR

# ===============================
# CREATE INPUT DATAFRAME
# ===============================
input_data = pd.DataFrame([[
    HR,
    Temp,
    SBP,
    MAP,
    Resp,
    O2Sat,
    Age,
    WBC,
    Platelets,
    HR_mean_6
]], columns=[
    'HR',
    'Temp',
    'SBP',
    'MAP',
    'Resp',
    'O2Sat',
    'Age',
    'WBC',
    'Platelets',
    'HR_mean_6'
])

# ===============================
# PREDICTION
# ===============================
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

# ===============================
# RESULT DISPLAY
# ===============================
st.subheader("Prediction Result")

if probability > 0.7:
    st.error(f"⚠ HIGH SEPSIS RISK ({probability:.2f})")
elif probability > 0.4:
    st.warning(f"⚡ MEDIUM SEPSIS RISK ({probability:.2f})")
else:
    st.success(f"✅ LOW SEPSIS RISK ({probability:.2f})")

# ===============================
# RISK PROBABILITY GRAPH
# ===============================
st.subheader("Risk Probability Visualization")

fig, ax = plt.subplots(figsize=(6,2))
sns.barplot(x=[probability], y=["Risk Score"])
plt.xlim(0,1)
st.pyplot(fig)

# ===============================
# FEATURE IMPORTANCE GRAPH
# ===============================
st.subheader("Feature Importance")

importances = model.feature_importances_
features = input_data.columns

feat_imp = pd.Series(importances, index=features)

fig2, ax2 = plt.subplots(figsize=(8,5))
feat_imp.sort_values().plot(kind='barh')
plt.title("Top Features Affecting Prediction")
st.pyplot(fig2)

# ===============================
# SHOW INPUT DATA
# ===============================
st.subheader("Patient Input Summary")

st.dataframe(input_data)