import pandas as pd
import joblib
import numpy as np

# -----------------------
# LOAD DATA
# -----------------------
df = pd.read_csv("final_realistic_clicks_v2.csv")
df = df.sort_values(by=["session_id", "timestamp"])

# -----------------------
# LOAD CLICK MODEL
# -----------------------
model = joblib.load("model/xgb_model.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

# -----------------------
# PREPROCESS
# -----------------------
def preprocess(df):
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')

    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.weekday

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

    df = pd.get_dummies(df)
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df

# -----------------------
# CLICK PROBABILITY
# -----------------------
X = preprocess(df.copy())
df["click_prob"] = model.predict_proba(X)[:, 1]

# -----------------------
# BUILD SESSION DATASET
# -----------------------
rows = []

for session_id, group in df.groupby("session_id"):

    group = group.sort_values("timestamp")

    durations = group["click_duration"].values
    gaps = group["time_since_last_click"].values
    mouse = group["mouse_movement"].values
    scroll = group["scroll_depth"].values
    probs = group["click_prob"].values

    recent = group.tail(3)
    first = group.iloc[0]
    last = group.iloc[-1]

    # -----------------------
    # 🔥 TREND FEATURES (NEW)
    # -----------------------
    trend_click_prob = probs[-1] - probs[0]
    trend_scroll = scroll[-1] - scroll[0]
    trend_mouse = mouse[-1] - mouse[0]

    # -----------------------
    # 🔥 RECOVERY STRENGTH
    # -----------------------
    recovery_score = (
        (recent["scroll_depth"].mean() + recent["mouse_movement"].mean()) -
        (scroll.mean() + mouse.mean())
    )

    # -----------------------
    # 🔥 CONSISTENCY SIGNAL
    # -----------------------
    behavior_consistency = np.std(probs)

    row = {
        # -----------------------
        # GLOBAL
        # -----------------------
        "click_duration_mean": np.mean(durations),
        "click_duration_std": np.std(durations),

        "time_since_last_click_mean": np.mean(gaps),
        "time_since_last_click_std": np.std(gaps),

        "mouse_movement_mean": np.mean(mouse),
        "mouse_movement_std": np.std(mouse),

        "scroll_depth_mean": np.mean(scroll),
        "scroll_depth_std": np.std(scroll),

        "unique_ads": group["ad_id"].nunique(),

        # -----------------------
        # CLICK SIGNAL
        # -----------------------
        "click_prob_mean": np.mean(probs),
        "click_prob_std": np.std(probs),
        "click_prob_max": np.max(probs),

        # -----------------------
        # 🔥 RECENT
        # -----------------------
        "recent_click_prob_mean": np.mean(probs[-3:]),
        "recent_scroll_mean": recent["scroll_depth"].mean(),
        "recent_mouse_mean": recent["mouse_movement"].mean(),

        # -----------------------
        # 🔥 LAST CLICK
        # -----------------------
        "last_click_prob": probs[-1],
        "last_scroll": last["scroll_depth"],
        "last_mouse": last["mouse_movement"],

        # -----------------------
        # 🔥 TREND (NEW)
        # -----------------------
        "trend_click_prob": trend_click_prob,
        "trend_scroll": trend_scroll,
        "trend_mouse": trend_mouse,

        # -----------------------
        # 🔥 RECOVERY (IMPROVED)
        # -----------------------
        "recovery_score": recovery_score,

        # -----------------------
        # 🔥 STABILITY
        # -----------------------
        "behavior_consistency": behavior_consistency,

        # -----------------------
        # LABEL
        # -----------------------
        "session_label": int(group["is_fraudulent"].mean() > 0.5)
    }

    rows.append(row)

session_df = pd.DataFrame(rows).fillna(0)

# -----------------------
# SAVE
# -----------------------
session_df.to_csv("session_dataset.csv", index=False)

print("✅ Session dataset created (enhanced temporal features)")
