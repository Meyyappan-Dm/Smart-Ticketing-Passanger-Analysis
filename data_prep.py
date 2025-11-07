# data_prep.py
import pandas as pd
import numpy as np

def load_data(ridership_path, weather_path=None, holidays_path=None, events_path=None):
    df = pd.read_csv(ridership_path, parse_dates=['datetime'])
    if weather_path:
        weather = pd.read_csv(weather_path, parse_dates=['datetime'])
        # Merge on nearest hour if needed:
        df = pd.merge_asof(df.sort_values('datetime'),
                           weather.sort_values('datetime'),
                           on='datetime', direction='nearest', tolerance=pd.Timedelta('30min'))
    if holidays_path:
        holidays = pd.read_csv(holidays_path, parse_dates=['date'])
        holidays['is_holiday'] = 1
        df = df.merge(holidays[['date','is_holiday']], left_on=df['datetime'].dt.date, right_on=holidays['date'].dt.date, how='left')
        df['is_holiday'] = df['is_holiday'].fillna(0).astype(int)
        df.drop(columns=['key_0','date'], errors='ignore', inplace=True)
    if events_path:
        events = pd.read_csv(events_path, parse_dates=['datetime'])
        # simplistic join: count events happening in that station+slot
        # if events have station_id:
        evt_cnt = events.groupby(['station_id','datetime']).size().reset_index(name='event_count')
        df = df.merge(evt_cnt, on=['station_id','datetime'], how='left')
        df['event_count'] = df['event_count'].fillna(0).astype(int)
    else:
        df['event_count'] = 0

    return df

def create_time_features(df):
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)
    # cyclical encodings
    df['hour_sin'] = np.sin(2 * np.pi * df['hour']/24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour']/24)
    return df

def create_lag_features(df, group_cols=['station_id'], target_col='passengers', lags=[1,24,168]):
    df = df.sort_values(group_cols + ['datetime']).copy()

    # Create lag features
    for lag in lags:
        df[f'lag_{lag}'] = df.groupby(group_cols)[target_col].shift(lag)

    # Rolling mean features (safer implementation)
    df['rmean_3'] = (
        df.groupby(group_cols)[target_col]
          .transform(lambda x: x.shift(1).rolling(window=3).mean())
    )
    df['rmean_24'] = (
        df.groupby(group_cols)[target_col]
          .transform(lambda x: x.shift(1).rolling(window=24).mean())
    )

    return df


def preprocess_pipeline(ridership_path, weather_path=None, holidays_path=None, events_path=None):
    df = load_data(ridership_path, weather_path, holidays_path, events_path)
    df = create_time_features(df)
    df = create_lag_features(df)
    # Drop rows with nulls in important lag features (initial warmup)
    df = df.dropna(subset=['lag_1','lag_24']).reset_index(drop=True)
    return df

if __name__ == '__main__':
    df = preprocess_pipeline('data/ridership.csv', weather_path='data/weather.csv', holidays_path='data/holidays.csv', events_path='data/events.csv')
    df.to_parquet('data/processed_ridership.parquet', index=False)
    print("Saved processed data to data/processed_ridership.parquet")
