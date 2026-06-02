import csv
import numpy as np
import random
from datetime import datetime, timedelta

# ----------------------------
# CONFIG
# ----------------------------
NUM_SESSIONS = 12000
HUMAN_RATIO = 0.9

ADS = [f"ad_{i}" for i in range(1, 21)]
CAMPAIGNS = [f"camp_{i}" for i in range(1, 6)]
PUBLISHERS = [f"pub_{i}" for i in range(1, 10)]

COUNTRIES = ["IN", "US", "UK", "CA", "DE"]
NETWORK_TYPES = ["wifi", "mobile", "datacenter"]

# Global IP pool
GLOBAL_IP_POOL = [
    f"{random.randint(10,200)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,255)}"
    for _ in range(5000)
]

# ----------------------------
# BASE CLICK GENERATOR
# ----------------------------
def generate_base_click(ip):
    return {
        "ip_address": ip,
        "device_type": random.choice(["mobile", "desktop", "tablet"]),
        "browser": random.choice(["chrome", "firefox", "safari", "edge"]),
        "operating_system": random.choice(["windows", "macos", "linux", "android", "ios"]),
        "ad_position": random.choice(["top", "side", "bottom"]),
        "device_ip_reputation": round(random.uniform(0, 1), 2),
        "VPN_usage": random.choice([0, 1]),
        "proxy_usage": random.choice([0, 1])
    }

# ----------------------------
# SESSION GENERATOR
# ----------------------------
def generate_session(session_id):

    is_bot = np.random.rand() > HUMAN_RATIO

    # ---------------- MIXED SESSION ----------------
    mixed_session = False
    if is_bot and np.random.rand() < 0.3:
        mixed_session = True

    session = []

    session_length = np.random.randint(3, 15) if not is_bot else np.random.randint(8, 30)
    current_time = datetime.utcnow()

    interaction_level = np.random.uniform(0.7, 1.3)

    ip = random.choice(GLOBAL_IP_POOL)

    campaign = random.choice(CAMPAIGNS)
    ad = random.choice(ADS)
    publisher = random.choice(PUBLISHERS)

    # Fraud patterns
    burst_mode = is_bot and np.random.rand() < 0.3
    stealth_mode = is_bot and np.random.rand() < 0.4

    for i in range(session_length):

        # ---------------- DYNAMIC BEHAVIOR SHIFT ----------------
        if i > 0 and np.random.rand() < 0.15:
            interaction_level *= np.random.uniform(0.7, 1.3)

        # IP rotation (bot behavior)
        if is_bot and np.random.rand() < 0.1:
            ip = random.choice(GLOBAL_IP_POOL)

        click = generate_base_click(ip)

        # occasional ad variation
        if np.random.rand() < 0.2:
            ad = random.choice(ADS)

        click["campaign_id"] = campaign
        click["ad_id"] = ad
        click["publisher_id"] = publisher

        # ---------------- MIXED BEHAVIOR ----------------
        if mixed_session:
            is_current_bot = np.random.rand() > 0.5
        else:
            is_current_bot = is_bot

        # ---------------- HUMAN ----------------
        if not is_current_bot:

            duration = np.random.lognormal(1.2, 0.6) * interaction_level
            mouse = np.random.normal(250, 120)
            scroll = np.random.beta(2, 5) * 100
            keystrokes = 0 if np.random.rand() < 0.5 else np.random.poisson(20)
            gap = np.random.lognormal(1.0, 0.8)

            label = 0

        # ---------------- BOT ----------------
        elif is_current_bot:

            if stealth_mode:
                duration = np.random.lognormal(1.1, 0.6)
                mouse = np.random.normal(220, 140)
                scroll = np.random.beta(2.5, 4) * 100
                keystrokes = np.random.poisson(8)
                gap = np.random.lognormal(0.8, 0.9)

            else:
                duration = np.random.exponential(0.3)
                mouse = np.random.normal(150, 150)
                scroll = np.random.beta(1.5, 8) * 100
                keystrokes = 0
                gap = np.random.exponential(0.5)

            label = 1

        # burst attack
        if burst_mode:
            gap *= 0.2

        # ---------------- NOISE ADDITION ----------------
        mouse += np.random.normal(0, 50)
        scroll += np.random.normal(0, 10)
        duration += np.random.normal(0, 0.3)

        # simulate missing tracking
        if np.random.rand() < 0.05:
            mouse = 0
        if np.random.rand() < 0.05:
            scroll = 0

        # irregular spikes
        if np.random.rand() < 0.1:
            gap *= np.random.uniform(2, 5)

        gap = max(0.01, gap)

        # ---------------- FINAL VALUES ----------------
        click["click_duration"] = round(max(0.01, duration), 2)
        click["mouse_movement"] = int(max(0, mouse))
        click["scroll_depth"] = int(min(100, max(0, scroll)))
        click["keystrokes_detected"] = int(max(0, keystrokes))

        click["time_since_last_click"] = round(gap, 2)
        click["click_frequency"] = round((1 / (gap + 1e-5)) * np.random.uniform(0.8,1.2), 2)

        # timestamp
        current_time += timedelta(seconds=gap)
        click["timestamp"] = current_time.isoformat()

        # ---------------- SESSION FEATURES ----------------
        click["session_id"] = session_id
        click["click_index"] = i
        click["session_length"] = session_length

        click["country"] = random.choice(COUNTRIES)
        click["network_type"] = random.choice(NETWORK_TYPES)

        # ---------------- PATTERNS ----------------
        click["burst_pattern"] = 1 if gap < 0.5 else 0
        click["consistent_timing"] = int(0.5 < gap < 1.5)

        # conversions
        click["conversion"] = 1 if (not is_current_bot and np.random.rand() < 0.1) else 0

        # ---------------- INTELLIGENT LABEL NOISE ----------------
        if (
            0.5 < gap < 2 and
            100 < mouse < 300 and
            10 < scroll < 60 and
            np.random.rand() < 0.05
        ):
            label = 1 - label

        click["is_fraudulent"] = label

        session.append(click)

    return session

# ----------------------------
# WRITE CSV
# ----------------------------
fieldnames = [
    "ip_address", "timestamp", "device_type", "browser", "operating_system",
    "campaign_id", "ad_id", "publisher_id",
    "ad_position", "device_ip_reputation",
    "click_duration", "scroll_depth", "mouse_movement",
    "keystrokes_detected", "time_since_last_click",
    "click_frequency", "VPN_usage", "proxy_usage",
    "session_id", "click_index", "session_length",
    "country", "network_type", "conversion",
    "burst_pattern", "consistent_timing",
    "is_fraudulent"
]

with open("final_realistic_clicks_v2.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for session_id in range(NUM_SESSIONS):
        session = generate_session(session_id)
        for click in session:
            writer.writerow(click)

print("✅ Dataset generated: final_realistic_clicks_v2.csv")
