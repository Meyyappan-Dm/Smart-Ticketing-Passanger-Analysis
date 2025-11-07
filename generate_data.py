# generate_synthetic_data.py
"""
Generates synthetic metro ridership, weather, holiday, and event data
for testing the Metro Passenger Flow Prediction project.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)


stations = ["A", "B", "C", "D"]
start_date = datetime(2025, 10, 1)
end_date = datetime(2025, 10, 31)
hours_per_day = 24

data_dir = "data"
os.makedirs(data_dir, exist_ok=True)


datetimes = pd.date_range(start=start_date, end=end_date + timedelta(days=1), freq="H", inclusive="left")


def generate_ridership(station):
    base_flow = {
        "A": 250,
        "B": 200,
        "C": 180,
        "D": 150
    }[station]
    
    records = []
    for dt in datetimes:
        hour = dt.hour
        day = dt.weekday()

        # Base pattern: peaks at 8 AM and 6 PM
        peak_morning = np.exp(-0.5 * ((hour - 8)/2)**2)
        peak_evening = np.exp(-0.5 * ((hour - 18)/2)**2)
        weekday_factor = 1.2 if day < 5 else 0.8  # weekends less traffic
        
        passengers = base_flow * (0.3 + 2*(peak_morning + peak_evening)) * weekday_factor
        passengers += np.random.normal(0, 15)  # noise
        passengers = max(0, int(passengers))
        records.append((station, dt, passengers))
    return records

ridership_records = []
for s in stations:
    ridership_records.extend(generate_ridership(s))

ridership_df = pd.DataFrame(ridership_records, columns=["station_id", "datetime", "passengers"])
ridership_df.to_csv(f"{data_dir}/ridership.csv", index=False)
print("Generated ridership.csv")


weather_df = pd.DataFrame({
    "datetime": datetimes,
    "temperature_c": 25 + 5 * np.sin(2 * np.pi * (datetimes.dayofyear % 365) / 365) + np.random.normal(0, 1, len(datetimes)),
    "precipitation_mm": np.random.choice([0, 0, 0, 1, 2, 5], size=len(datetimes))
})
weather_df.to_csv(f"{data_dir}/weather.csv", index=False)
print(" Generated weather.csv")


holidays_df = pd.DataFrame({
    "date": ["2025-10-02", "2025-10-24", "2025-10-28"],
    "holiday_name": ["Gandhi Jayanti", "Ayudha Pooja", "Diwali"]
})
holidays_df.to_csv(f"{data_dir}/holidays.csv", index=False)
print(" Generated holidays.csv")


event_list = []
for _ in range(20):
    st = np.random.choice(stations)
    dt = np.random.choice(datetimes)
    event_name = np.random.choice(["Concert", "Sports", "Exhibition", "Marathon", "Conference"])
    event_list.append((st, dt, event_name))

events_df = pd.DataFrame(event_list, columns=["station_id", "datetime", "event_name"])
events_df.to_csv(f"{data_dir}/events.csv", index=False)
print(" Generated events.csv")

print("\n All synthetic data files created in /data folder.")
