import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense

# Load dataset
df = pd.read_csv("data/weatherHistory.csv")

temperature = df[['Temperature (C)']]

# Scaling
scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    temperature
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

# Create sequences
window_size = 24

X = []
y = []

for i in range(window_size, len(scaled_data)):
    X.append(
        scaled_data[i-window_size:i]
    )
    y.append(
        scaled_data[i]
    )

X = np.array(X)
y = np.array(y)

print("X Shape:", X.shape)

# GRU Model
model = Sequential()

model.add(
    GRU(
        units=50,
        input_shape=(24,1)
    )
)

model.add(Dense(25))

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

model.fit(
    X,
    y,
    epochs=5,
    batch_size=32
)

model.save(
    "models/weather_gru.keras"
)

print("GRU Model Saved")