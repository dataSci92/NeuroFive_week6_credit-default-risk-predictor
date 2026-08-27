import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Credit Default Risk Predictor", page_icon="💳", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("credit_default_model.pkl")

artifact = load_model()
model = artifact["model"]
scaler = artifact["scaler"]
uses_scaler = artifact["uses_scaler"]
feature_cols = artifact["feature_cols"]

st.title("💳 Credit Default Risk Predictor")
st.markdown(
    "Estimate the probability that a credit card client will **default on their payment next month**, "
    "based on the classic UCI *Default of Credit Card Clients* dataset (30,000 clients, Taiwan 2005). "
    "Model: Gradient Boosting Classifier (ROC-AUC ≈ 0.78)."
)

with st.sidebar:
    st.header("About")
    st.write(
        "This app was built as an end-to-end ML portfolio project: "
        "data cleaning → EDA → feature engineering → model comparison → deployment."
    )
    st.write("[View source on GitHub](#)")

st.subheader("Client profile")

col1, col2 = st.columns(2)
with col1:
    limit_bal = st.number_input("Credit limit (NT$)", min_value=10000, max_value=1000000, value=200000, step=10000)
    age = st.slider("Age", 21, 79, 35)
    sex = st.selectbox("Sex", ["Male", "Female"])
    education = st.selectbox("Education", ["Graduate school", "University", "High school", "Other"])
    marriage = st.selectbox("Marital status", ["Married", "Single", "Other"])

with col2:
    st.markdown("**Repayment status, last 6 months**")
    st.caption("-2 = no consumption, -1 = paid in full, 0 = revolving credit used on time, 1+ = months delinquent")
    pay_1 = st.slider("Most recent month (PAY_1)", -2, 8, 0)
    pay_2 = st.slider("2 months ago (PAY_2)", -2, 8, 0)
    pay_3 = st.slider("3 months ago (PAY_3)", -2, 8, 0)
    pay_4 = st.slider("4 months ago (PAY_4)", -2, 8, 0)
    pay_5 = st.slider("5 months ago (PAY_5)", -2, 8, 0)
    pay_6 = st.slider("6 months ago (PAY_6)", -2, 8, 0)

st.subheader("Bill & payment amounts (last 6 months)")
bcol1, bcol2 = st.columns(2)
with bcol1:
    bill_amt1 = st.number_input("Bill amount, most recent (NT$)", value=20000, step=1000)
    bill_amt2 = st.number_input("Bill amount, 2 months ago", value=20000, step=1000)
    bill_amt3 = st.number_input("Bill amount, 3 months ago", value=20000, step=1000)
    bill_amt4 = st.number_input("Bill amount, 4 months ago", value=20000, step=1000)
    bill_amt5 = st.number_input("Bill amount, 5 months ago", value=20000, step=1000)
    bill_amt6 = st.number_input("Bill amount, 6 months ago", value=20000, step=1000)
with bcol2:
    pay_amt1 = st.number_input("Amount paid, most recent (NT$)", value=2000, step=500)
    pay_amt2 = st.number_input("Amount paid, 2 months ago", value=2000, step=500)
    pay_amt3 = st.number_input("Amount paid, 3 months ago", value=2000, step=500)
    pay_amt4 = st.number_input("Amount paid, 4 months ago", value=2000, step=500)
    pay_amt5 = st.number_input("Amount paid, 5 months ago", value=2000, step=500)
    pay_amt6 = st.number_input("Amount paid, 6 months ago", value=2000, step=500)

# ---- Build feature row matching training pipeline exactly ----
sex_val = 1 if sex == "Male" else 2
edu_map = {"Graduate school": 1, "University": 2, "High school": 3, "Other": 4}
marriage_map = {"Married": 1, "Single": 2, "Other": 3}

pay_vals = [pay_1, pay_2, pay_3, pay_4, pay_5, pay_6]
bill_vals = [bill_amt1, bill_amt2, bill_amt3, bill_amt4, bill_amt5, bill_amt6]
paid_vals = [pay_amt1, pay_amt2, pay_amt3, pay_amt4, pay_amt5, pay_amt6]

months_late_count = sum(1 for p in pay_vals if p > 0)
max_delinquency = max(pay_vals)
avg_bill_amt = np.mean(bill_vals)
avg_pay_amt = np.mean(paid_vals)
utilization = np.clip((avg_bill_amt / limit_bal) if limit_bal else 0, -2, 2)
payment_ratio = np.clip((avg_pay_amt / avg_bill_amt) if avg_bill_amt != 0 else 0, -2, 5)
bill_trend = bill_amt1 - bill_amt6

row = {
    "LIMIT_BAL": limit_bal, "SEX": sex_val, "EDUCATION": edu_map[education], "MARRIAGE": marriage_map[marriage], "AGE": age,
    "PAY_1": pay_1, "PAY_2": pay_2, "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
    "BILL_AMT1": bill_amt1, "BILL_AMT2": bill_amt2, "BILL_AMT3": bill_amt3, "BILL_AMT4": bill_amt4, "BILL_AMT5": bill_amt5, "BILL_AMT6": bill_amt6,
    "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3, "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6,
    "months_late_count": months_late_count, "max_delinquency": max_delinquency,
    "avg_bill_amt": avg_bill_amt, "avg_pay_amt": avg_pay_amt,
    "utilization": utilization, "payment_ratio": payment_ratio, "bill_trend": bill_trend,
}

X = pd.DataFrame([row])[feature_cols]

if st.button("Predict default risk", type="primary"):
    X_input = scaler.transform(X) if uses_scaler else X
    proba = model.predict_proba(X_input)[0, 1]

    st.subheader("Result")
    st.metric("Probability of default next month", f"{proba*100:.1f}%")

    if proba >= 0.5:
        st.error("⚠️ High risk of default.")
    elif proba >= 0.25:
        st.warning("🟡 Moderate risk — worth a closer look.")
    else:
        st.success("✅ Low risk of default.")

    st.progress(min(int(proba * 100), 100))
    st.caption(
        "This estimate is for a portfolio/demo project using a 2005 Taiwanese dataset — "
        "not financial advice, not a production credit decision."
    )
