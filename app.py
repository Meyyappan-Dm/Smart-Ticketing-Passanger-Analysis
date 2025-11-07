# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

@st.cache_resource
def load_model():
    return joblib.load('models/xgb_ridership.pkl')

@st.cache_data
def load_data():
    return pd.read_parquet('data/processed_ridership.parquet')

def make_features_for_prediction(df, station_id, dt):
    # dt is a pd.Timestamp for the slot start
    # get recent history for that station
    station_hist = df[df['station_id']==station_id].sort_values('datetime')
    # get last known slot before dt
    last_row = station_hist[station_hist['datetime'] < dt].iloc[-1]
    features = {}
    features['hour'] = dt.hour
    features['dayofweek'] = dt.dayofweek
    features['month'] = dt.month
    features['is_weekend'] = int(dt.dayofweek in [5,6])
    features['hour_sin'] = np.sin(2*np.pi*features['hour']/24)
    features['hour_cos'] = np.cos(2*np.pi*features['hour']/24)
    # lags:
    features['lag_1'] = last_row['passengers']
    # try to get lag_24: same hour yesterday
    prev_24 = station_hist[station_hist['datetime'] == (dt - pd.Timedelta(hours=24))]
    features['lag_24'] = prev_24['passengers'].iloc[0] if len(prev_24) else features['lag_1']
    features['lag_168'] = station_hist[station_hist['datetime'] == (dt - pd.Timedelta(hours=168))]['passengers'].iloc[0] if len(station_hist[station_hist['datetime'] == (dt - pd.Timedelta(hours=168))]) else features['lag_24']
    # rolling means fallback
    features['rmean_3'] = station_hist['passengers'].tail(3).mean()
    features['rmean_24'] = station_hist['passengers'].tail(24).mean() if len(station_hist)>=24 else features['rmean_3']
    # placeholders for weather/event: try to get from dataset
    weather_row = df[df['datetime']==dt].iloc[0] if dt in df['datetime'].values else None
    if weather_row is not None:
        features['temperature_c'] = weather_row.get('temperature_c', -1)
        features['precipitation_mm'] = weather_row.get('precipitation_mm', 0)
        features['event_count'] = weather_row.get('event_count', 0)
    else:
        features['temperature_c'] = -1
        features['precipitation_mm'] = 0
        features['event_count'] = 0
    # station target-encoding:
    features['station_te'] = station_hist['passengers'].mean()
    return pd.DataFrame([features])

def main():
    st.title("Metro Passenger Flow Predictor")
    df = load_data()
    model = load_model()

    stations = df['station_id'].unique().tolist()
    station = st.selectbox("Station", stations)
    date = st.date_input("Date", value=df['datetime'].max().date())
    hour = st.slider("Hour of day (start of slot)", 0, 23, 9)
    dt = pd.Timestamp(datetime.combine(date, datetime.min.time())) + pd.Timedelta(hours=hour)

    if st.button("Predict"):
        X_pred = make_features_for_prediction(df, station, dt)
        pred = model.predict(X_pred)[0]
        st.metric(label=f"Predicted passengers at {station} for {dt}", value=f"{int(round(pred))}")
        st.write("Input features:", X_pred.T)

if __name__ == '__main__':
    main()
