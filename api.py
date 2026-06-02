from fastapi import FastAPI
import joblib
import pandas as pd
import redis
import json
import numpy as np

app = FastAPI(title="Ad Click Fraud Detection API")

r = redis.Redis(host='127.0.0.1', port=6379, decode_responses=True)

# -----------------------
# LOAD MODELS
# -----------------------
click_model = joblib.load("model/xgb_model.pkl")
click_features = joblib.load("model/feature_columns.pkl")

session_model = joblib.load("model/session_model.pkl")
session_features = joblib.load("model/session_features.pkl")

# -----------------------
# 💰 CPC MODEL (INR)
# -----------------------
def get_cpc(data):
    base_cpc = 15.0  # ₹ base

    if data["country"] == "US":
        base_cpc += 20
    elif data["country"] in ["UK", "CA"]:
        base_cpc += 15

    if data["device_type"] == "desktop":
        base_cpc += 4
    elif data["device_type"] == "tablet":
        base_cpc += 2

    if data["ad_position"] == "top":
        base_cpc += 6
    elif data["ad_position"] == "middle":
        base_cpc += 3

    if data["network_type"] == "datacenter":
        base_cpc += 2
    if data["browser"] in ["chrome", "safari"]:
        base_cpc += 2

    return round(base_cpc, 2)

# -----------------------
# PREPROCESS (FIXED: log1p + missing features + human_signal removed)
# -----------------------
def preprocess_click(data):
    df = pd.DataFrame([data])

    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.weekday

    df["interaction_score"] = (
        (df["mouse_movement"] / 500) * (df["scroll_depth"] / 100)
    )

    df["engagement_ratio"] = df["click_duration"] / (df["time_since_last_click"] + 1)
    
    # FIX: log1p(session_length) matches training notebook CELL6
    df["activity_intensity"] = np.log1p(df["session_length"]) / (df["time_since_last_click"] + 1)

    # FIX: added features that training notebook includes in CELL6
    df["speed_intensity"] = df["mouse_movement"] / (df["time_since_last_click"] + 1)
    df["engagement_per_scroll"] = df["click_duration"] / (df["scroll_depth"] + 1)
    df["normalized_activity"] = (
        df["mouse_movement"] * df["scroll_depth"]
    ) / (df["time_since_last_click"] + 1)
    df["click_position_change"] = 1

    df["rapid_click_flag"] = (df["time_since_last_click"] < 1).astype(int)

    df["low_engagement"] = (
        (df["scroll_depth"] < 10) &
        (df["mouse_movement"] < 50)
    ).astype(int)

    # REMOVED: human_signal — not in training (commented out in CELL6)

    df = df.drop(columns=["timestamp", "ip_address"], errors="ignore")

    df = pd.get_dummies(df)
    df = df.reindex(columns=click_features, fill_value=0)

    return df

# -----------------------
# SESSION FEATURES (unchanged — your original)
# -----------------------
def build_session_features(session_data, click_probs):

    durations = [c["click_duration"] for c in session_data]
    gaps = [c["time_since_last_click"] for c in session_data]
    scrolls = [c["scroll_depth"] for c in session_data]
    mouse = [c["mouse_movement"] for c in session_data]
    ads = [c["ad_id"] for c in session_data]

    last = session_data[-1]

    features = {
        "click_duration_mean": np.mean(durations),
        "click_duration_std": np.std(durations),
        "time_since_last_click_mean": np.mean(gaps),
        "time_since_last_click_std": np.std(gaps),
        "mouse_movement_mean": np.mean(mouse),
        "mouse_movement_std": np.std(mouse),
        "scroll_depth_mean": np.mean(scrolls),
        "scroll_depth_std": np.std(scrolls),
        "unique_ads": len(set(ads)),

        "click_prob_mean": np.mean(click_probs),
        "click_prob_std": np.std(click_probs),

        "last_click_duration": last["click_duration"],
        "last_time_gap": last["time_since_last_click"],
        "last_mouse": last["mouse_movement"],
        "last_scroll": last["scroll_depth"]
    }

    df = pd.DataFrame([features])
    df = df.reindex(columns=session_features, fill_value=0)

    return df

# -----------------------
# API (your original logic preserved)
# -----------------------
# -----------------------
# API (your original logic preserved)
# -----------------------
@app.post("/predict")
def predict(data: dict):

    session_key = f"session:{data['session_id']}"
    user_key = f"user:{data['ip_address']}_{data['device_type']}_{data['browser']}"

    # FIX: ensure lists from Redis
    raw_session = r.get(session_key)
    session_data = json.loads(raw_session) if raw_session else []
    if not isinstance(session_data, list):
        session_data = []

    # CLICK
    click_df = preprocess_click(data)
    raw_click_prob = float(click_model.predict_proba(click_df)[0][1])

    # Store raw probability for session calculation, clamped version for display
    raw_click_prob = min(max(raw_click_prob, 0.0001), 0.9999)
    click_prob = raw_click_prob

    new_click = {
        "click_duration": data["click_duration"],
        "time_since_last_click": data["time_since_last_click"],
        "mouse_movement": data["mouse_movement"],
        "scroll_depth": data["scroll_depth"],
        "ad_id": data["ad_id"],
        "click_prob": raw_click_prob
    }

    session_data.append(new_click)

    r.set(session_key, json.dumps(session_data), ex=86400)

    # Use raw probabilities for session calculation (before clamping for display)
    click_probs_raw = [c["click_prob"] for c in session_data]

    # ---- REPLACED: session risk from click history (no broken session model) ----
    n = len(click_probs_raw)
    if n == 1:
        raw_session_prob = raw_click_prob
    elif n == 2:
        raw_session_prob = 0.7 * click_probs_raw[-1] + 0.3 * click_probs_raw[0]
    elif n == 3:
        raw_session_prob = 0.5 * click_probs_raw[-1] + 0.3 * click_probs_raw[-2] + 0.2 * click_probs_raw[-3]
    else:
        recent_avg = np.mean(click_probs_raw[-3:])
        older_avg = np.mean(click_probs_raw[:-3])
        raw_session_prob = 0.7 * recent_avg + 0.3 * older_avg
    
    # ---- Repetition penalty: identical low-risk clicks raise suspicion ----
    if n >= 3:
        scrolls = [c["scroll_depth"] for c in session_data[-4:]]
        mice = [c["mouse_movement"] for c in session_data[-4:]]
        gaps = [c["time_since_last_click"] for c in session_data[-4:]]
        if np.std(scrolls) == 0 and np.std(mice) == 0 and np.std(gaps) == 0:
            raw_session_prob = raw_session_prob + 0.20 * (n - 3)
    
    session_prob = min(max(raw_session_prob, 0.01), 0.99)

    # -----------------------
    # FINAL SCORE (your original alpha formula)
    # -----------------------
    session_size = len(session_data)
    alpha = min(0.7, 0.3 + 0.05 * session_size)

    base_score = (1 - alpha) * click_prob + alpha * session_prob

    if click_prob > 0.9 and session_size <= 2:
        final_score = max(base_score, 0.8 * click_prob + 0.2)
    else:
        final_score = base_score

    final_pred = int(final_score > 0.55)

    # -----------------------
    # 💰 COST (your original)
    # -----------------------
    CPC = get_cpc(data)

    fraud_loss = click_prob * CPC
    prevented_loss = final_score * CPC
    total_wasted = sum(click_probs_raw) * CPC

    # -----------------------
    # EXPLANATION (your original)
    # -----------------------
    explanation = []

    if click_prob > 0.8:
        explanation.append("High-risk click pattern detected")
    if data["time_since_last_click"] < 0.5:
        explanation.append("Rapid click intervals detected")
    if data["scroll_depth"] < 15:
        explanation.append("Low scroll engagement")
    if data["mouse_movement"] < 80:
        explanation.append("Limited mouse interaction")
    if data["keystrokes_detected"] == 0:
        explanation.append("No keyboard interaction detected")
    if data["VPN_usage"] == 1 or data["proxy_usage"] == 1:
        explanation.append("Anonymized network usage")

    if click_prob < 0.3 and session_prob < 0.3:
        explanation.append("Strong human-like interaction pattern")

    if click_prob > 0.9:
        fraud_type = "Bot Attack"
    elif session_prob > 0.7:
        fraud_type = "Session Fraud"
    elif click_prob > 0.6:
        fraud_type = "Suspicious Behavior"
    else:
        fraud_type = "Legitimate"

    return {
        "click_prob": click_prob,
        "session_prob": session_prob,
        "final_score": final_score,
        "final_pred": final_pred,
        "cpc": CPC,
        "fraud_loss_estimate": fraud_loss,
        "prevented_loss": prevented_loss,
        "session_wasted_budget": total_wasted,
        "explanation": explanation,
        "fraud_type": fraud_type
    }