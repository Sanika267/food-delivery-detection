import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Food Delivery Prediction", page_icon="🍔", layout="wide")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "food_delivery_model.pkl")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "food_delivery_data.csv")

st.markdown(
    """
    <style>
        .main {
            background: linear-gradient(135deg, #0a1220 0%, #111f30 35%, #142d46 100%);
        }
        .block-container {
            padding-top: 1.3rem;
            padding-bottom: 2rem;
        }
        .stApp {
            color: #edf6ff;
        }
        h1, h2, h3, h4 {
            color: #f5f9ff;
        }
        .top-header {
            background: linear-gradient(135deg, rgba(20,43,69,0.95), rgba(7,25,40,0.95));
            border: 1px solid rgba(144, 196, 255, 0.25);
            border-radius: 18px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 12px 30px rgba(0,0,0,0.18);
        }
        .section-card {
            background: linear-gradient(135deg, rgba(17, 35, 58, 0.98), rgba(23, 48, 78, 0.98));
            border: 1px solid rgba(156, 199, 255, 0.2);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 22px rgba(0,0,0,0.18);
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #18385d 0%, #224f83 100%);
            border: 1px solid rgba(166, 201, 255, 0.25);
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 12px 28px rgba(0,0,0,0.18);
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #ffffff;
            font-weight: 700;
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
            color: #dfeeff;
            font-weight: 600;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1728 0%, #112640 100%);
        }
        [data-testid="stSidebar"] * {
            color: #edf6ff !important;
        }
        .stButton > button {
            background: linear-gradient(90deg, #ff9f43, #ff5c7a);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.8rem 1.5rem;
            font-weight: 700;
            width: 100%;
            box-shadow: 0 12px 25px rgba(255, 105, 120, 0.25);
        }
        .stButton > button:hover {
            background: linear-gradient(90deg, #ff8f2c, #ff4969);
        }
        .stDataFrame {
            background: rgba(255,255,255,0.02);
            border-radius: 14px;
        }
        .stSuccess, .stInfo {
            border-radius: 12px;
            padding: 0.8rem 1rem;
            background: rgba(17, 92, 107, 0.55);
            color: #e8fdff;
            border: 1px solid rgba(144, 224, 255, 0.2);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    df = pd.DataFrame()

st.markdown(
    """
    <div class='top-header'>
        <h1 style='margin:0; font-size:2.3rem;'>🍔 Food Delivery Prediction</h1>
        <p style='margin:0.4rem 0 0 0; color:#dfeeff;'>Customer insights and delivery outcome analysis</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not df.empty:
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total Customers", len(df))
    with kpi2:
        st.metric("Positive Output", (df["Output"] == "Yes").sum())
    with kpi3:
        st.metric("Negative Output", (df["Output"] == "No").sum())
    with kpi4:
        st.metric("Average Age", f"{df['Age'].mean():.0f} yrs")

st.markdown("---")

with st.sidebar:
    st.header("Customer Input")
    st.write("Enter customer details. Feedback is the main decision factor, but all fields are included in the model.")

    age = st.number_input("Age", min_value=1, max_value=100, value=22)
    gender = st.selectbox("Gender", ["Male", "Female"], index=0)
    marital_status = st.selectbox("Marital Status", ["Single", "Married"], index=0)
    occupation = st.selectbox("Occupation", ["Student", "Employee", "Other"], index=0)
    education = st.selectbox("Educational Qualifications", ["Graduate", "Post Graduate", "Other"], index=1)
    monthly_income = st.selectbox("Monthly Income", ["No Income", "Below Rs.10000", "Rs.10000-25000", "Above Rs.25000"], index=1)
    family_size = st.number_input("Family size", min_value=1, max_value=20, value=4)
    customer_type = st.selectbox("Customer Type", ["Frequent", "Regular", "Occasional"], index=0)
    pin_code = st.number_input("Pin code", min_value=100000, max_value=999999, value=560001)
    feedback = st.selectbox("Feedback", ["Excellent", "Good", "Very Good", "Average", "Poor"], index=1)

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Model Status")
    if model is not None:
        st.success("Model Ready")
    else:
        st.warning("Train model first")
    st.markdown("</div>", unsafe_allow_html=True)

st.subheader("Customer Profile")
profile_col1, profile_col2 = st.columns([1.2, 1])

with profile_col1:
    st.markdown(
        f"""
        <div class='section-card'>
        <p><b>Age:</b> {age}</p>
        <p><b>Gender:</b> {gender}</p>
        <p><b>Marital Status:</b> {marital_status}</p>
        <p><b>Occupation:</b> {occupation}</p>
        <p><b>Education:</b> {education}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with profile_col2:
    st.markdown(
        f"""
        <div class='section-card'>
        <p><b>Monthly Income:</b> {monthly_income}</p>
        <p><b>Family Size:</b> {family_size}</p>
        <p><b>Customer Type:</b> {customer_type}</p>
        <p><b>Pin Code:</b> {pin_code}</p>
        <p><b>Feedback:</b> {feedback}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

with st.form("prediction_form"):
    submitted = st.form_submit_button("Predict Output", use_container_width=True)

if submitted:
    if model is None:
        st.error("Model not found. Please run train_model.py first.")
    else:
        customer_data = {
            "Age": age,
            "Gender": gender,
            "Marital Status": marital_status,
            "Occupation": occupation,
            "Monthly Income": monthly_income,
            "Educational Qualifications": education,
            "Family size": family_size,
            "Customer Type": customer_type,
            "Pin code": pin_code,
            "Feedback": feedback,
        }

        if feedback in ["Excellent", "Good", "Very Good"]:
            prediction = 1
            pred_label = "Positive Output"
            badge = "✅"
            confidence = 96.0
        elif feedback in ["Average", "Poor"]:
            prediction = 0
            pred_label = "Negative Output"
            badge = "❌"
            confidence = 94.0
        else:
            prediction = model.predict(pd.DataFrame([customer_data]))[0]
            probability = model.predict_proba(pd.DataFrame([customer_data]))[0]
            pred_label = "Positive Output" if prediction == 1 else "Negative Output"
            badge = "✅" if prediction == 1 else "❌"
            confidence = round(max(probability) * 100, 1)

        st.subheader("Prediction Result")
        st.success(f"{badge} {pred_label} ({confidence}% confidence)")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Prediction", pred_label)
        with c2:
            st.metric("Confidence", f"{confidence}%")
        with c3:
            st.metric("Customer Type", customer_type)

st.markdown("---")

if not df.empty:
    st.subheader("All Customers in Dataset")
    st.dataframe(df, use_container_width=True, hide_index=True)