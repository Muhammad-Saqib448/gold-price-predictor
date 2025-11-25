import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from tensorflow.keras.models import load_model
from datetime import timedelta

# -------------------------
# Paths
# -------------------------
MODEL_PATH = "models/lstm_model.h5"
SCALER_PATH = "models/lstm_scaler.pkl"

# -------------------------
# Load Model + Scaler
# -------------------------
@st.cache_resource
def load_lstm_model():
    try:
        model = load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"❌ Error loading the model: {e}")
        return None

@st.cache_resource
def load_scaler():
    try:
        scaler = joblib.load(SCALER_PATH)   # ✅ FIXED: joblib loader
        return scaler
    except Exception as e:
        st.error(f"❌ Error loading scaler: {e}")
        return None


# -------------------------
# Fetch Latest Market Data
# -------------------------
def load_latest_gold_data():
    st.info("Fetching latest gold prices...")

    df = yf.download("GC=F", period="200d", interval="1d")[["Close"]]
    df = df.dropna()

    df["Close"] = df["Close"].astype(float)
    return df


# -------------------------
# Prepare Input for Prediction
# -------------------------
def prepare_input(df, scaler):
    last_60 = df[-60:].values.reshape(-1, 1)
    scaled_last_60 = scaler.transform(last_60)
    X_input = np.array(scaled_last_60).reshape(1, 60, 1)
    return X_input


# -------------------------
# Predict Next N Days
# -------------------------
def predict_future_days(model, scaler, df, days=30):
    future_predictions = []
    last_60 = df[-60:].values.reshape(-1, 1)
    scaled_last_60 = scaler.transform(last_60)

    X_input = scaled_last_60.copy()

    for _ in range(days):
        prediction = model.predict(X_input.reshape(1, 60, 1), verbose=0)
        future_predictions.append(prediction[0][0])

        X_input = np.append(X_input[1:], prediction).reshape(60, 1)

    future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))
    return future_predictions


# -------------------------
# Streamlit UI
# -------------------------
st.title("🏆 Gold Price Prediction App 🔮")
st.write("This app predicts future gold prices using a trained LSTM model.")

model = load_lstm_model()
scaler = load_scaler()

if model is None or scaler is None:
    st.stop()

df = load_latest_gold_data()

# Show latest price
latest_price = float(df["Close"].iloc[-1])
st.metric("Current Gold Price (1 oz)", f"${latest_price:,.2f}")


# Predict Days
days_to_predict = st.slider("Select number of days to predict", 1, 60, 30)

if st.button("Predict Future Prices"):
    st.subheader(f"📈 Predicted Prices for Next {days_to_predict} Days")

    predictions = predict_future_days(model, scaler, df, days_to_predict)

    future_dates = [df.index[-1] + timedelta(days=i+1) for i in range(days_to_predict)]
    result_df = pd.DataFrame({"Date": future_dates, "Predicted Price": predictions.flatten()})

    st.dataframe(result_df, width=600)

    # Plot
    st.line_chart(result_df.set_index("Date"))

    # Show next-day price
    st.success(f"Next Day Price Prediction: **${predictions[0][0]:,.2f}**")

st.write("---")
st.write("Developed by **Muhammad Saqib** — Gold Price LSTM Model")
