import joblib
import pandas as pd
import numpy as np

# -----------------------
# LOAD ARTIFACTS
# -----------------------
model = joblib.load("model/xgb_model.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

# -----------------------
# PREPROCESS FUNCTION
# -----------------------
def preprocess_input(data: dict):
    df = pd.DataFrame([data])

    # -----------------------
    # TIME FEATURES
    # -----------------------
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.weekday

    # -----------------------
    # BEHAVIOR FEATURES
    # -----------------------
    df["interaction_score"] = (
        (df["mouse_movement"] / 500) * (df["scroll_depth"] / 100)
    )

    df["engagement_ratio"] = df["click_duration"] / (df["time_since_last_click"] + 1)

    df["activity_intensity"] = df["session_length"] / (df["time_since_last_click"] + 1)

    df["rapid_click_flag"] = (df["time_since_last_click"] < 1).astype(int)

    df["low_engagement"] = (
        (df["scroll_depth"] < 10) &
        (df["mouse_movement"] < 50)
    ).astype(int)

    # -----------------------
    # ADVANCED FEATURES
    # -----------------------
    df["speed_intensity"] = df["mouse_movement"] / (df["time_since_last_click"] + 1)

    df["engagement_per_scroll"] = df["click_duration"] / (df["scroll_depth"] + 1)

    df["normalized_activity"] = (
        df["mouse_movement"] * df["scroll_depth"]
    ) / (df["time_since_last_click"] + 1)

    # ❌ REMOVED human_pattern_score (important)

    # -----------------------
    # DROP UNUSED FEATURES
    # -----------------------
    df = df.drop(columns=[
        "timestamp", "ip_address",
        "click_index", "ad_click_count",
        "conversion", "conversion_sum",
        "burst_pattern", "consistent_timing"
    ], errors="ignore")

    # -----------------------
    # ONE HOT ENCODING
    # -----------------------
    df = pd.get_dummies(df)

    # -----------------------
    # ALIGN FEATURES
    # -----------------------
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df

# -----------------------
# PREDICT FUNCTION
# -----------------------
def predict_click(data: dict):
    df = preprocess_input(data)

    prob = model.predict_proba(df)[0][1]

    # 🔥 NO HARD THRESHOLD (clean logic)
    pred = int(prob > 0.5)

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
        "session_length": 5,
        "country": "IN",
        "network_type": "wifi"
    }

    print(predict_click(sample))
