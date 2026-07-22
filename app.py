import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model & encoder
model = joblib.load("accident_severity_model.pkl")
encoder = joblib.load("severity_encoder.pkl")

st.set_page_config(
    page_title="Traffic Accident Risk Analysis System",
    layout="centered"
)

st.title("Traffic Accident Severity & Risk Prediction")
st.write(
    "An intelligent decision-support system for analyzing road accident risk "
    "based on traffic conditions in Rawalpindi, Pakistan."
)

st.divider()

# User Inputs
st.subheader("Accident Conditions")

hour = st.slider("Hour of Accident", 0, 23, 12)

day_type = st.selectbox("Day Type", ["Weekday", "Weekend"])
weekend_flag = 1 if day_type == "Weekend" else 0

rush = st.selectbox("Is it Rush Hour?", ["No", "Yes"])
rush_flag = 1 if rush == "Yes" else 0

st.subheader("Vehicles Involved")

bikes = st.number_input("Bikes", 0, 20, 0)
cars = st.number_input("Cars", 0, 20, 0)
buses = st.number_input("Buses", 0, 10, 0)
rickshaws = st.number_input("Rickshaws", 0, 20, 0)
trucks = st.number_input("Trucks", 0, 10, 0)
others = st.number_input("Other Vehicles", 0, 10, 0)

total_vehicles = bikes + cars + buses + rickshaws + trucks + others
st.info(f"**Total Vehicles Involved:** {total_vehicles}")

# Prediction
if st.button("Predict Severity & Risk"):

    input_df = pd.DataFrame({
        "hour": [hour],
        "weekend_flag": [weekend_flag],
        "rush_hour": [rush_flag],
        "total_vehicles": [total_vehicles]
    })

    probabilities = model.predict_proba(input_df)[0]

    # Dominant severity
    dominant_idx = np.argmax(probabilities)
    dominant_severity = encoder.classes_[dominant_idx]

    st.subheader("Prediction Results")

    prob_df = pd.DataFrame({
        "Severity": encoder.classes_,
        "Probability (%)": np.round(probabilities * 100, 2)
    })

    st.table(prob_df)

    # Risk Logic
    if dominant_severity == "Fatal":
        risk = "High Risk"
        st.error("HIGH RISK — Fatal accident likely")
    elif dominant_severity == "Serious":
        risk = "Medium Risk"
        st.warning("MEDIUM RISK — Serious injury likely")
    else:
        risk = "Low Risk"
        st.success("LOW RISK — Minor accident likely")

    st.markdown(f"### Overall Risk Level: **{risk}**")

st.divider()
st.caption("Data Science Semester Project | Accident Risk Analysis System")
