import streamlit as st
import joblib
import pandas as pd
from datetime import datetime

# load model & fitur
model = joblib.load("model_lr.pkl")
features = joblib.load("features.pkl")

st.title("📊 Prediksi Penjualan")

st.write("Masukkan data untuk prediksi:")

jumlah = st.number_input("Jumlah barang", min_value=0)
lag_1 = st.number_input("Penjualan kemarin (lag_1)", min_value=0)
lag_7 = st.number_input("Penjualan 7 hari lalu (lag_7)", min_value=0)

today = datetime.today()

if st.button("Prediksi"):
    data = pd.DataFrame([{
        'jumlah': jumlah,
        'month': today.month,
        'day': today.day,
        'weekday': today.weekday(),
        'is_weekend': int(today.weekday() >= 5),
        'lag_1': lag_1,
        'lag_7': lag_7,
        'rolling_mean_7': (lag_1 + lag_7) / 2
    }])
    
    prediction = model.predict(data[features])[0]
    
    st.success(f"💰 Prediksi penjualan: {prediction:.2f}")