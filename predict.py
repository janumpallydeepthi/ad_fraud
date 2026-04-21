import joblib
import pandas as pd

# -----------------------
# LOAD ARTIFACTS
# -----------------------
model = joblib.load("model/xgb_model.pkl")
encoders = joblib.load("model/encoders.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")


# -----------------------
# PREPROCESS FUNCTION
# -----------------------
def preprocess_input(data: dict):
    df = pd.DataFrame([data])

    # time features
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.weekday

    # basic features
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

    # drop unused
    df = df.drop(columns=["timestamp", "ip_address"], errors='ignore')

    # align features
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df


# -----------------------
# PREDICT FUNCTION
# -----------------------
def predict_click(data: dict):
    df = preprocess_input(data)

    prob = model.predict_proba(df)[0][1]

    threshold = 0.32
    pred = int(prob > threshold)

    return {
        "fraud_probability": float(prob),
        "is_fraud": pred
    }


# -----------------------
# TEST SAMPLE
# -----------------------
if __name__ == "__main__":
    sample = {
        "ip_address": "123.45.67.89",
        "timestamp": "2026-04-21T12:00:00",
        "device_type": "mobile",
        "browser": "chrome",
        "operating_system": "android",
        "campaign_id": "camp_1",
        "ad_id": "ad_3",
        "publisher_id": "pub_2",
        "ad_position": "top",
        "device_ip_reputation": 0.5,
        "click_duration": 1.2,
        "scroll_depth": 30,
        "mouse_movement": 200,
        "keystrokes_detected": 5,
        "time_since_last_click": 2.0,
        "VPN_usage": 0,
        "proxy_usage": 0,
        "session_id": 1,
        "click_index": 1,
        "session_length": 5,
        "country": "IN",
        "network_type": "wifi",
        "conversion": 0,
        "burst_pattern": 0,
        "consistent_timing": 1
    }

    result = predict_click(sample)
    print(result)