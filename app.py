import streamlit as st   # ✅ MISSING LINE
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))          # ✅ load scaler
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))  # ✅ load encoder

st.title("🌍 AI Based Pollution Monitoring System")
st.write("Enter Pollution Details Below:")

pm25 = st.number_input("PM2.5")
pm10 = st.number_input("PM10")
no2 = st.number_input("NO2")
so2 = st.number_input("SO2")
co = st.number_input("CO")
o3 = st.number_input("O3")
temperature = st.number_input("Temperature")
humidity = st.number_input("Humidity")
wind_speed = st.number_input("Wind Speed")
latitude = st.number_input("Latitude")
longitude = st.number_input("Longitude")
hour = st.number_input("Hour (0-23)", min_value=0, max_value=23)

if st.button("Predict"):
    features = np.array([[pm25, pm10, no2, so2, co, o3,
                          temperature, humidity,
                          wind_speed, latitude, longitude, hour]])

    # ✅ Scale input (VERY IMPORTANT)
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)

    # ✅ Convert numeric prediction back to label
    output = label_encoder.inverse_transform(prediction)

    st.success(f"Predicted Pollution Level: {output[0]}")