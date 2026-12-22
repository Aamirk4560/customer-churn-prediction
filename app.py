import pandas as pd
import streamlit as st

from model import train_model

YES_NO = ["No", "Yes"]
INTERNET_ADD_ONS = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train_model()


model = get_model()

st.title("📉 Customer Churn Prediction")
st.write("Estimate how likely a telecom customer is to leave.")

customer = {}
left, right = st.columns(2)
with left:
    st.subheader("Customer")
    customer["gender"] = st.selectbox("Gender", ["Female", "Male"])
    customer["SeniorCitizen"] = int(st.selectbox("Senior citizen", YES_NO) == "Yes")
    customer["Partner"] = st.selectbox("Partner", YES_NO)
    customer["Dependents"] = st.selectbox("Dependents", YES_NO)

    st.subheader("Contract")
    tenure = customer["tenure"] = st.slider("Months with the company", 0, 72, 12)
    customer["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    customer["PaperlessBilling"] = st.selectbox("Paperless billing", YES_NO)
    customer["PaymentMethod"] = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly = customer["MonthlyCharges"] = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0)
    customer["TotalCharges"] = st.number_input(
        "Total charges ($)", 0.0, value=round(tenure * monthly, 2), help="Defaults to months x monthly charges."
    )

with right:
    st.subheader("Services")
    customer["PhoneService"] = st.selectbox("Phone service", YES_NO, index=1)
    has_phone = customer["PhoneService"] == "Yes"
    lines = st.selectbox("Multiple lines", YES_NO, disabled=not has_phone)
    customer["MultipleLines"] = lines if has_phone else "No phone service"

    customer["InternetService"] = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    has_internet = customer["InternetService"] != "No"
    for column, label in INTERNET_ADD_ONS.items():
        choice = st.selectbox(label, YES_NO, disabled=not has_internet)
        customer[column] = choice if has_internet else "No internet service"

risk = model.predict_proba(pd.DataFrame([customer]))[0, 1]
st.divider()
st.metric("Estimated probability of churn", f"{risk:.0%}")
if risk >= 0.5:
    st.error("This customer is likely to leave.")
else:
    st.success("This customer is likely to stay.")
