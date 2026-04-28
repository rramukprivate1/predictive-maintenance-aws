import json
import pandas as pd
import xgboost as xgb
import joblib

# Load model & scaler
model = xgb.XGBClassifier()
model.load_model("model.json")

scaler = joblib.load("scaler.pkl")

def lambda_handler(event, context):

    # Input data
    data = event['data']

    df = pd.DataFrame([data])

    # Same features as training
    df['temp_diff'] = df['process_temp'] - df['air_temp']
    df['torque_rolling_mean'] = df['torque']

    X = scaler.transform(df)

    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]

    return {
        "prediction": int(pred),
        "probability": float(prob)
    }