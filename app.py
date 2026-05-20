import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1.5rem;
    max-width: 95%;
}

/* Main Title */
.main-title {
    font-size: 40px;
    font-weight: 700;
    color: white;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 16px;
    color: #94a3b8;
    margin-bottom: 25px;
}

/* Section Headers */
.section-header {
    font-size: 26px;
    font-weight: 600;
    color: white;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* Metric Cards */
.metric-card {
    background: linear-gradient(135deg, #1e293b, #111827);
    padding: 18px;
    border-radius: 16px;
    text-align: center;
    border: 1px solid #334155;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.25);
}

.metric-value {
    font-size: 24px;
    font-weight: bold;
    color: #38bdf8;
}

.metric-label {
    color: #cbd5e1;
    font-size: 14px;
}

/* Prediction Box */
.prediction-box {
    background-color: #111827;
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #334155;
}

/* Buttons */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb, #38bdf8);
    color: white;
    border: none;
    border-radius: 12px;
    height: 3.1em;
    font-size: 16px;
    font-weight: bold;
}

/* Inputs */
div[data-baseweb="select"] > div {
    background-color: #1e293b !important;
}

input {
    background-color: #1e293b !important;
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "Telco Customer Churn")

# =========================================================
# LOAD MODEL FILES
# =========================================================
model = joblib.load(os.path.join(MODEL_DIR, "logistic_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
model_columns = joblib.load(os.path.join(MODEL_DIR, "model_columns.pkl"))

# =========================================================
# LOAD DATA
# =========================================================
train_data = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test_data = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

# =========================================================
# HERO SECTION
# =========================================================
st.markdown(
    '<div class="main-title">Customer Churn Prediction Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze customer behavior, evaluate ML performance, and predict churn using Machine Learning.</div>',
    unsafe_allow_html=True
)

# =========================================================
# MODEL EVALUATION
# =========================================================
X_test = test_data.drop('Churn', axis=1)
y_test = test_data['Churn']

X_test = pd.get_dummies(X_test, drop_first=True)
X_test = X_test.reindex(columns=model_columns, fill_value=0)

X_test_scaled = scaler.transform(X_test)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# =========================================================
# METRICS SECTION
# =========================================================
st.markdown(
    '<div class="section-header"> Model Performance</div>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{acc:.2%}</div>
        <div class="metric-label">Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{prec:.2%}</div>
        <div class="metric-label">Precision</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{rec:.2%}</div>
        <div class="metric-label">Recall</div>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{f1:.2%}</div>
        <div class="metric-label">F1 Score</div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# DATA INSIGHTS
# =========================================================
st.markdown(
    '<div class="section-header">📈 Data Insights</div>',
    unsafe_allow_html=True
)

chart1, chart2 = st.columns(2)

# ------------------ CHART 1 ------------------
with chart1:

    st.markdown("#### Churn Distribution")

    fig1, ax1 = plt.subplots(figsize=(3.5, 2.5))

    sns.countplot(
        x='Churn',
        data=train_data,
        palette='Set2',
        ax=ax1
    )

    ax1.set_facecolor('#111827')
    fig1.patch.set_facecolor('#111827')

    ax1.tick_params(colors='white')
    ax1.yaxis.label.set_color('white')
    ax1.xaxis.label.set_color('white')

    plt.tight_layout()

    st.pyplot(fig1, use_container_width=False)

# ------------------ CHART 2 ------------------
with chart2:

    st.markdown("#### Churn by Contract Type")

    fig2, ax2 = plt.subplots(figsize=(4.5, 2.8))

    sns.countplot(
        x='Contract',
        hue='Churn',
        data=train_data,
        palette='coolwarm',
        ax=ax2
    )

    ax2.set_facecolor('#111827')
    fig2.patch.set_facecolor('#111827')

    ax2.tick_params(colors='white')
    ax2.yaxis.label.set_color('white')
    ax2.xaxis.label.set_color('white')

    plt.xticks(rotation=10)

    plt.tight_layout()

    st.pyplot(fig2, use_container_width=False)

# =========================================================
# ADVANCED ANALYTICS
# =========================================================
st.markdown(
    '<div class="section-header">📊 Advanced Analytics</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2)

# ------------------ CONFUSION MATRIX ------------------
with left:

    st.markdown("#### Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig_cm, ax_cm = plt.subplots(figsize=(3.8, 3))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Stay', 'Leave'],
        yticklabels=['Stay', 'Leave'],
        cbar=False,
        ax=ax_cm
    )

    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")

    plt.tight_layout()

    st.pyplot(fig_cm, use_container_width=False)

# ------------------ ROC CURVE ------------------
with right:

    st.markdown("#### ROC Curve")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig_roc, ax_roc = plt.subplots(figsize=(4, 3))

    ax_roc.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f'AUC = {roc_auc:.3f}'
    )

    ax_roc.plot([0, 1], [0, 1], linestyle='--')

    ax_roc.legend(loc='lower right', fontsize=8)

    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")

    plt.tight_layout()

    st.pyplot(fig_roc, use_container_width=False)

# =========================================================
# CLASSIFICATION REPORT
# =========================================================
with st.expander("📋 Detailed Classification Report"):
    st.text(classification_report(y_test, y_pred))

# =========================================================
# PREDICTION SECTION
# =========================================================
st.markdown(
    '<div class="section-header">🔮 Predict Customer Churn</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="prediction-box">', unsafe_allow_html=True)

c1, c2 = st.columns(2)

# ------------------ INPUTS ------------------
with c1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    monthly_charge = st.number_input(
        "Monthly Charge ($)",
        min_value=10.0,
        max_value=200.0,
        value=70.0
    )

    tenure = st.number_input(
        "Tenure in Months",
        min_value=0,
        max_value=72,
        value=12
    )

with c2:

    internet_service = st.selectbox(
        "Internet Service",
        ["Fiber Optic", "DSL", "No"]
    )

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-Month", "One year", "Two year"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer",
            "Credit card"
        ]
    )

# =========================================================
# PREPARE INPUT DATA
# =========================================================
new_customer = pd.DataFrame({
    'Age': [age],
    'Gender': [gender],
    'Monthly Charge': [monthly_charge],
    'Tenure in Months': [tenure],
    'Internet Service': [internet_service],
    'Contract': [contract],
    'Payment Method': [payment_method]
})

X_new = pd.get_dummies(new_customer)

X_new = X_new.reindex(
    columns=model_columns,
    fill_value=0
)

X_new_scaled = scaler.transform(X_new)

# =========================================================
# PREDICTION BUTTON
# =========================================================
if st.button("🔍 Predict Churn"):

    prediction = model.predict(X_new_scaled)[0]

    probability = model.predict_proba(
        X_new_scaled
    )[0][1]

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction == 1:

        st.error(
            f"⚠️ Customer is LIKELY TO LEAVE\n\n"
            f"Churn Probability: {probability:.2%}"
        )

    else:

        st.success(
            f"✅ Customer is LIKELY TO STAY\n\n"
            f"Retention Probability: {(1 - probability):.2%}"
        )

st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown("<br><br>", unsafe_allow_html=True)

st.caption(
    "Built with ❤️ using Streamlit, Scikit-learn, Pandas, and Python"
)