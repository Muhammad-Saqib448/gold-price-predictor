import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os
import joblib

def load_data():
    print("Downloading gold price data...")
    df = yf.download("GC=F", start="2010-01-01")[['Close']]
    df = df.dropna()
    df['Close'] = df['Close'].astype(float)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/gold_data.csv")

    return df

def prepare_lstm_data(df, time_steps=60):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df["Close"].values.reshape(-1, 1))

    X, y = [], []
    for i in range(time_steps, len(scaled_data)):
        X.append(scaled_data[i-time_steps:i, 0])
        y.append(scaled_data[i, 0])

    X = np.array(X)
    y = np.array(y)

    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    return X, y, scaler

def train_lstm():
    df = load_data()

    print("Preparing LSTM dataset...")
    X, y, scaler = prepare_lstm_data(df)

    print("Training LSTM model...")
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(Dropout(0.2))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mean_squared_error')

    early_stop = EarlyStopping(monitor='loss', patience=5)

    model.fit(X, y, epochs=20, batch_size=32, verbose=1, callbacks=[early_stop])

    # Save Model
    os.makedirs("models", exist_ok=True)
    model.save("models/lstm_model.h5")
    print("\n LSTM Model saved at: models/lstm_model.h5")

    # Save scaler
    joblib.dump(scaler, "models/lstm_scaler.pkl")
    print("Scaler saved as models/lstm_scaler.pkl")

if __name__ == "__main__":
    train_lstm()
