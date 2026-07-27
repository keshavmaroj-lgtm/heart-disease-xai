"""
app.py
------
Streamlit web app: enter patient details, get a heart disease risk
prediction from the hybrid model, plus a SHAP-based explanation of why.

Run:
    streamlit run app.py

(Run train.py first so model/*.joblib files exist.)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from data import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS
from explain_utils import get_explainer, explain_instance, top_contributors, explanation_sentence

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

st.set_page_config(page_title="Heart Disease Risk (Explainable AI)", layout="centered")


@st.cache_resource
def load_artifacts():
    hybrid = joblib.load(os.path.join(MODEL_DIR, "hybrid_model.joblib"))
    xgb = joblib.load(os.path.join(MODEL_DIR, "xgb_model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    explainer = get_explainer(xgb)
    return hybrid, xgb, scaler, explainer


def main():
    st.title("🫀 Explainable Heart Disease Risk Prediction")
    st.caption(
        "Hybrid Random Forest + XGBoost model with SHAP explanations. "
        "Educational demo only — not a substitute for medical advice."
    )

    if not os.path.exists(os.path.join(MODEL_DIR, "hybrid_model.joblib")):
        st.error("No trained model found. Run `python train.py` first, then reload this app.")
        st.stop()

    hybrid, xgb, scaler, explainer = load_artifacts()

    st.subheader("Patient information")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 20, 90, 54)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox(
            "Chest pain type",
            [0, 1, 2, 3],
            format_func=lambda x: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x],
        )
        trestbps = st.slider("Resting blood pressure (mm Hg)", 90, 200, 130)
        chol = st.slider("Serum cholesterol (mg/dl)", 100, 600, 240)
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl?", ["No", "Yes"])
        restecg = st.selectbox(
            "Resting ECG results", [0, 1, 2],
            format_func=lambda x: ["Normal", "ST-T abnormality", "Left ventricular hypertrophy"][x],
        )
    with col2:
        thalach = st.slider("Maximum heart rate achieved", 60, 220, 150)
        exang = st.selectbox("Exercise-induced angina?", ["No", "Yes"])
        oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
        slope = st.selectbox(
            "Slope of peak exercise ST segment", [0, 1, 2],
            format_func=lambda x: ["Downsloping", "Flat", "Upsloping"][x],
        )
        ca = st.selectbox("Number of major vessels colored (0-4)", [0, 1, 2, 3, 4])
        thal = st.selectbox(
            "Thalassemia", [0, 1, 2, 3],
            format_func=lambda x: ["Normal", "Fixed defect", "Reversible defect", "Other"][x],
        )

    raw_row = pd.Series({
        "age": age, "sex": 1 if sex == "Male" else 0, "cp": cp,
        "trestbps": trestbps, "chol": chol, "fbs": 1 if fbs == "Yes" else 0,
        "restecg": restecg, "thalach": thalach, "exang": 1 if exang == "Yes" else 0,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    })

    if st.button("Predict risk", type="primary"):
        X_row = pd.DataFrame([raw_row[FEATURE_COLUMNS]])
        X_row_scaled = pd.DataFrame(scaler.transform(X_row), columns=FEATURE_COLUMNS)

        proba = hybrid.predict_proba(X_row_scaled)[0, 1]
        pred = int(proba >= 0.5)

        st.subheader("Result")
        if pred == 1:
            st.error(f"⚠️ Higher risk of heart disease — predicted probability: {proba:.1%}")
        else:
            st.success(f"✅ Lower risk of heart disease — predicted probability: {proba:.1%}")

        st.subheader("Why the model predicted this (SHAP explanation)")
        shap_values, base_value = explain_instance(explainer, X_row_scaled)
        top_df = top_contributors(shap_values, raw_row, n=6)

        st.write(explanation_sentence(top_df))

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#d62728" if v > 0 else "#2ca02c" for v in top_df["shap_value"]]
        ax.barh(top_df["description"], top_df["shap_value"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP value (impact on predicted risk)")
        ax.invert_yaxis()
        st.pyplot(fig)

        with st.expander("See full contribution table"):
            st.dataframe(top_df.reset_index(drop=True))

        st.caption(
            "Red bars push the prediction toward higher risk; green bars push it "
            "toward lower risk. This is a decision-support tool, not a diagnosis."
        )


if __name__ == "__main__":
    main()
