from fastapi import FastAPI
import joblib
import pandas as pd
import redis
import json
import numpy as np

app = FastAPI(title="Ad Click Fraud Detection API")

# -----------------------
# REDIS
# -----------------------
r = redis.Redis(host='127.0.0.1', port=6379, decode_responses=True)

# -----------------------
# LOAD MODEL
# -----------------------
model = joblib.load("model/xgb_model.pkl")
encoders = joblib.load("model/encoders.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

THRESHOLD = 0.32


# -----------------------
# PREPROCESS (BASIC ONLY)
# -----------------------
def preprocess_input(data: dict):
    df = pd.DataFrame([data])

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.weekday

    df["interaction_score"] = df["mouse_movement"] * df["scroll_depth"]
    df["engagement_ratio"] = df["click_duration"] / (df["time_since_last_click"] + 1)
    df["activity_intensity"] = df["session_length"] / (df["time_since_last_click"] + 1)

    df["rapid_click_flag"] = (df["time_since_last_click"] < 1).astype(int)

    df["low_engagement"] = (
        (df["scroll_depth"] < 10) &
        (df["mouse_movement"] < 50)
    ).astype(int)

    # encoding
    for col, encoder in encoders.items():
        df[col] = encoder.transform(df[col])

    df = df.drop(columns=["timestamp", "ip_address"], errors='ignore')

    return df


# -----------------------
# API ENDPOINT
# -----------------------
@app.post("/predict")
def predict(data: dict):

    session_id = str(data["session_id"])
    session_key = f"session:{session_id}"

    # -----------------------
    # LOAD SESSION DATA
    # -----------------------
    existing = r.get(session_key)
    session_data = json.loads(existing) if existing else []

    # -----------------------
    # STORE CLICK DATA
    # -----------------------
    session_data.append({
        "click_duration": float(data["click_duration"]),
        "time_since_last_click": float(data["time_since_last_click"]),
        "mouse_movement": float(data["mouse_movement"]),
        "scroll_depth": float(data["scroll_depth"]),
        "conversion": int(data["conversion"]),
        "ad_id": data["ad_id"]
    })

    r.set(session_key, json.dumps(session_data))

    # -----------------------
    # BASE PREPROCESS
    # -----------------------
    df = preprocess_input(data)

    # -----------------------
    # SESSION FEATURES
    # -----------------------
    durations = [c["click_duration"] for c in session_data]
    gaps = [c["time_since_last_click"] for c in session_data]
    scrolls = [c["scroll_depth"] for c in session_data]
    mouse = [c["mouse_movement"] for c in session_data]
    conversions = [c["conversion"] for c in session_data]
    ads = [c["ad_id"] for c in session_data]

    df["click_duration_mean"] = np.mean(durations)
    df["click_duration_std"] = np.std(durations)

    df["time_since_last_click_mean"] = np.mean(gaps)
    df["time_variance"] = np.std(gaps)

    df["scroll_depth_mean"] = np.mean(scrolls)
    df["mouse_movement_mean"] = np.mean(mouse)

    df["conversion_sum"] = sum(conversions)

    df["unique_ads"] = len(set(ads))
    df["ad_click_count"] = len(session_data)
    df["click_position_change"] = len(set(ads))

    # -----------------------
    # ALIGN FEATURES
    # -----------------------
    df = df.reindex(columns=feature_columns, fill_value=0)

    # -----------------------
    # MODEL PREDICTION
    # -----------------------
    prob = float(model.predict_proba(df)[0][1])
    pred = int(prob > THRESHOLD)

    # -----------------------
    # SESSION ANALYTICS (SEPARATE)
    # -----------------------
    probs = []

    for c in session_data:
        temp_data = data.copy()

        temp_data["click_duration"] = c["click_duration"]
        temp_data["time_since_last_click"] = c["time_since_last_click"]
        temp_data["mouse_movement"] = c["mouse_movement"]
        temp_data["scroll_depth"] = c["scroll_depth"]
        temp_data["conversion"] = c["conversion"]
        temp_data["ad_id"] = c["ad_id"]

        temp_df = preprocess_input(temp_data)
        temp_df = temp_df.reindex(columns=feature_columns, fill_value=0)

        p = float(model.predict_proba(temp_df)[0][1])
        probs.append(p)

    # session metrics
    session_avg_prob = sum(probs) / len(probs)
    session_size = len(session_data)

    # -----------------------
    # FINAL SESSION DECISION (BALANCED)
    # -----------------------
    if session_size < 3:
        session_pred = 0

    elif session_size >= 3:
        
        # repeated behavior detection
        if np.std(durations) < 0.2 and np.std(mouse) < 10:
            session_pred = 1   # repeated → fraud
        
        # clear human behavior
        elif (
            data["VPN_usage"] == 0 and
            data["proxy_usage"] == 0 and
            data["keystrokes_detected"] > 5 and
            data["time_since_last_click"] > 2
        ):
            session_pred = 0
        
        else:
            session_pred = int(session_avg_prob > 0.28)
    
    return {
        "click_prob": prob,
        "click_pred": pred,

        "session_avg_prob": session_avg_prob, 
        "session_size": session_size,
        "session_pred": session_pred
    }