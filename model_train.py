# model_train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import joblib

def load_processed(path='data/processed_ridership.parquet'):
    return pd.read_parquet(path)

def get_features_and_target(df):
    # choose features
    feature_cols = [
        'hour', 'dayofweek', 'month', 'is_weekend', 'is_holiday',
        'hour_sin', 'hour_cos',
        'lag_1', 'lag_24', 'lag_168',
        'rmean_3', 'rmean_24',
        'temperature_c', 'precipitation_mm', 'event_count'
    ]
    # include station_id as category -> target-encode
    # simple target-encoding:
    df['station_te'] = df.groupby('station_id')['passengers'].transform('mean')
    feature_cols.append('station_te')
    # fill missing features with simple imputer
    X = df[feature_cols].fillna(-1)
    y = df['passengers'].values
    return X, y

def time_series_cv_train(X, y):
    tscv = TimeSeriesSplit(n_splits=5)
    model = XGBRegressor(objective='reg:squarederror', n_jobs=6, random_state=42)
    # Simple randomized search (small)
    param_dist = {
        'n_estimators': [100, 300, 600],
        'max_depth': [4,6,8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0]
    }
    rsearch = RandomizedSearchCV(model, param_distributions=param_dist, 
                                 n_iter=12, cv=tscv, scoring='neg_root_mean_squared_error', verbose=2)
    rsearch.fit(X, y)
    return rsearch.best_estimator_, rsearch

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    mae = mean_absolute_error(y_test, preds)
    # mape avoiding zeros
    mape = np.mean(np.abs((y_test - preds) / np.maximum(y_test, 1))) * 100
    return {'rmse': rmse, 'mae': mae, 'mape': mape}

if __name__ == '__main__':
    df = load_processed()
    # holdout: last 14 days for test (example)
    df = df.sort_values('datetime')
    holdout_days = 14
    cutoff = df['datetime'].max() - pd.Timedelta(days=holdout_days)
    train_df = df[df['datetime'] <= cutoff]
    test_df = df[df['datetime'] > cutoff]
    X_train, y_train = get_features_and_target(train_df)
    X_test, y_test = get_features_and_target(test_df)

    model, rsearch = time_series_cv_train(X_train, y_train)
    print("Best params:", rsearch.best_params_)
    print("Evaluating on holdout...")
    metrics = evaluate_model(model, X_test, y_test)
    print(metrics)

    # Save model & metadata
    joblib.dump(model, 'models/xgb_ridership.pkl')
    print("Saved model to models/xgb_ridership.pkl")
