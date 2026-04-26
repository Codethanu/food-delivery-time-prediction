import streamlit as st
import numpy as np
import joblib

# Load model + encoders
model = joblib.load("model.pkl")
le_weather = joblib.load("le_weather.pkl")
le_traffic = joblib.load("le_traffic.pkl")
le_time = joblib.load("le_time.pkl")
le_vehicle = joblib.load("le_vehicle.pkl")

st.title("🚚 Food Delivery Time Predictor")

st.write("Enter details:")

# Inputs
distance = st.number_input("Distance (km)", min_value=0.5, value=5.0)

weather = st.selectbox("Weather", le_weather.classes_)
traffic = st.selectbox("Traffic Level", le_traffic.classes_)
time = st.selectbox("Time of Day", le_time.classes_)
vehicle = st.selectbox("Vehicle Type", le_vehicle.classes_)

# 🔴 ADD THESE TWO (missing ones)
prep_time = st.number_input("Preparation Time (minutes)", min_value=5, value=20)
experience = st.number_input("Courier Experience (years)", min_value=0, value=2)

if st.button("Predict Delivery Time"):

    # Encode categorical inputs
    weather_val = le_weather.transform([weather])[0]
    traffic_val = le_traffic.transform([traffic])[0]
    time_val = le_time.transform([time])[0]
    vehicle_val = le_vehicle.transform([vehicle])[0]

    # 👉 NOW 7 FEATURES (correct order)
    data = np.array([[distance, weather_val, traffic_val, time_val, vehicle_val, prep_time, experience]])

    pred = model.predict(data)

    st.success(f"⏱ Estimated Delivery Time: {pred[0]:.2f} minutes")