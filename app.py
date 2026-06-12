import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model

model = load_model(
    "models/weather_gru.keras"
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

st.title("🌦 Weather Prediction using GRU")

temps = []

for i in range(24):
    temp = st.number_input(
        f"Temperature {i+1}",
        value=20.0,
        key=i
    )

    temps.append(temp)

if st.button("Predict"):

    data = np.array(
        temps
    ).reshape(-1,1)

    data = scaler.transform(
        data
    )

    data = np.array(
        [data]
    )

    prediction = model.predict(
        data
    )

    result = scaler.inverse_transform(
        prediction
    )

    st.success(
        f"Predicted Temperature: {result[0][0]:.2f} °C"
    )