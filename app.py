import streamlit as st
import requests
from datetime import datetime

st.title("🚨 Ad Click Fraud Detection Dashboard")

# -----------------------
# INPUT SECTION
# -----------------------
st.sidebar.header("Simulate Click")

session_id = st.sidebar.number_input("Session ID", value=1)

click_duration = st.sidebar.slider("Click Duration", 0.1, 10.0, 1.0)
scroll_depth = st.sidebar.slider("Scroll Depth", 0, 100, 30)
mouse_movement = st.sidebar.slider("Mouse Movement", 0, 500, 200)
time_gap = st.sidebar.slider("Time Since Last Click", 0.1, 10.0, 2.0)
keystrokes = st.sidebar.slider("Keystrokes", 0, 30, 5)

vpn = st.sidebar.selectbox("VPN Usage", [0, 1])
proxy = st.sidebar.selectbox("Proxy Usage", [0, 1])

device = st.sidebar.selectbox("Device", ["mobile", "desktop", "tablet"])
browser = st.sidebar.selectbox("Browser", ["chrome", "firefox", "safari", "edge"])
os = st.sidebar.selectbox("OS", ["android", "windows", "ios", "linux", "macos"])

country = st.sidebar.selectbox("Country", ["IN", "US", "UK", "CA", "DE"])
network = st.sidebar.selectbox("Network", ["wifi", "mobile", "datacenter"])

# -----------------------
# BUILD INPUT JSON
# -----------------------
data = {
    "ip_address": "123.45.67.89",
    "timestamp": datetime.now().isoformat(),
    "device_type": device,
    "browser": browser,
    "operating_system": os,
    "campaign_id": "camp_1",
    "ad_id": "ad_3",
    "publisher_id": "pub_2",
    "ad_position": "top",
    "device_ip_reputation": 0.5,
    "click_duration": click_duration,
    "scroll_depth": scroll_depth,
    "mouse_movement": mouse_movement,
    "keystrokes_detected": keystrokes,
    "time_since_last_click": time_gap,
    "VPN_usage": vpn,
    "proxy_usage": proxy,
    "session_id": session_id,
    "click_index": 1,
    "session_length": 5,
    "country": country,
    "network_type": network,
    "conversion": 0,
    "burst_pattern": int(time_gap < 0.5),
    "consistent_timing": int(0.5 < time_gap < 1.5)
}

# -----------------------
# CALL API
# -----------------------
if st.button("🚀 Send Click"):

    response = requests.post("http://127.0.0.1:8000/predict", json=data)

    if response.status_code == 200:
        result = response.json()

        st.subheader("📊 Prediction Result")

        st.subheader("🟢 Current Click")

        st.metric("Click Probability", f"{result['click_prob']:.2f}")
        st.metric("Click Prediction", "Fraud 🚨" if result["click_pred"] == 1 else "Human ✅")


        st.subheader("🔵 Session Analysis")

        st.metric("Session Avg Risk", f"{result['session_avg_prob']:.2f}")
        st.metric("Session Size", result["session_size"])

        if result["session_pred"] == 1:
            st.error("🚨 SESSION FRAUD DETECTED")
        else:
            st.success("✅ SESSION SAFE")

        if result["session_pred"] == 1:
            st.error("🚨 FRAUD DETECTED")
        else:
            st.success("✅ HUMAN TRAFFIC")

    else:
        st.error("API Error")