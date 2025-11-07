import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

# ------------------------------
# Paths Setup
# ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "Telco Customer Churn")

# Load model artifacts
model = joblib.load(os.path.join(MODEL_DIR, "logistic_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
model_columns = joblib.load(os.path.join(MODEL_DIR, "model_columns.pkl"))

# Load data for visualization
data_path = os.path.join(DATA_DIR, "train.csv")
data = pd.read_csv(data_path)

# ------------------------------
# Streamlit Interface
# ------------------------------
st.set_page_config(page_title="Customer Churn App", layout="wide", page_icon="📊")

st.title("📊 Customer Retention & Churn Prediction App")
st.write("Predict whether a customer will stay or leave based on their details.")

# ------------------------------
# Section 1: Data Insights
# ------------------------------
st.header("📈 Churn Data Insights")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Churn Distribution")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x='Churn', data=data, palette='Set2', ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Churn by Contract Type")
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    sns.countplot(x='Contract', hue='Churn', data=data, palette='coolwarm', ax=ax2)
    st.pyplot(fig2)

# ------------------------------
# Section 2: Prediction Form
# ------------------------------
st.header("🔮 Predict Customer Churn")

age = st.number_input("Age", min_value=18, max_value=100, value=35)
gender = st.selectbox("Gender", ["Male", "Female"])
monthly_charge = st.number_input("Monthly Charge ($)", min_value=10.0, max_value=200.0, value=70.0)
tenure = st.number_input("Tenure in Months", min_value=0, max_value=72, value=12)
internet_service = st.selectbox("Internet Service", ["Fiber Optic", "DSL", "No"])
contract = st.selectbox("Contract Type", ["Month-to-Month", "One year", "Two year"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

# Create DataFrame for input
new_customer = pd.DataFrame({
    'Age': [age],
    'Gender': [gender],
    'Monthly Charge': [monthly_charge],
    'Tenure in Months': [tenure],
    'Internet Service': [internet_service],
    'Contract': [contract],
    'Payment Method': [payment_method]
})

# Encode & align columns
X_new = pd.get_dummies(new_customer)
X_new = X_new.reindex(columns=model_columns, fill_value=0)

# Scale numeric values
X_new_scaled = scaler.transform(X_new)

# Predict churn
if st.button("Predict Churn"):
    prediction = model.predict(X_new_scaled)[0]
    probability = model.predict_proba(X_new_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer will **LEAVE** (Churn Probability: {probability:.2%})")
    else:
        st.success(f"✅ Customer will **STAY** (Churn Probability: {probability:.2%})")
