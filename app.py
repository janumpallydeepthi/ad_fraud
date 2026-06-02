import streamlit as st
import requests
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Ad Fraud Detection", layout="wide")

# -----------------------
# SESSION STATE
# -----------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "click_probs" not in st.session_state:
    st.session_state.click_probs = []
if "logs" not in st.session_state:
    st.session_state.logs = []
if "click_table" not in st.session_state:
    st.session_state.click_table = []
if "click_count" not in st.session_state:
    st.session_state.click_count = 0

# -----------------------
# LOAD SAVED LOGS (ADD HERE)
# -----------------------
try:
    saved_logs = pd.read_csv("logs.csv")
    st.session_state.logs = saved_logs.to_dict("records")
except:
    pass

# -----------------------
# NAVIGATION (MULTI PAGE)
# -----------------------
page = st.sidebar.radio("Navigation", [
    "Live Detection",
    "Session Analytics",
    "Fraud Logs",
    "Forensic View"
])

# -----------------------
# SIDEBAR INPUTS (GLOBAL)
# -----------------------
st.sidebar.header("Simulation Panel")

session_id = st.sidebar.number_input("Session ID", value=1)
ip_address = st.sidebar.text_input("IP Address", "111.111.111.111")

click_duration = st.sidebar.slider("Click Duration", 0.1, 10.0, 1.0)
scroll_depth = st.sidebar.slider("Scroll Depth", 0, 100, 30)
mouse_movement = st.sidebar.slider("Mouse Movement", 0, 500, 200)
time_gap = st.sidebar.slider("Time Since Last Click", 0.1, 10.0, 2.0)
keystrokes = st.sidebar.slider("Keystrokes", 0, 30, 5)

vpn = st.sidebar.selectbox("VPN Usage", [0, 1])
proxy = st.sidebar.selectbox("Proxy Usage", [0, 1])

device = st.sidebar.selectbox("Device", ["mobile", "desktop", "tablet"])
browser = st.sidebar.selectbox("Browser", ["chrome", "firefox", "edge", "safari"])
os_type = st.sidebar.selectbox("OS", ["android", "windows", "linux", "ios", "macos"])

country = st.sidebar.selectbox("Country", ["IN", "US", "UK", "DE", "CA"])
network = st.sidebar.selectbox("Network", ["wifi", "mobile", "datacenter"])

ad_id = st.sidebar.selectbox("Ad ID", ["ad_1", "ad_2", "ad_3"])
ad_position = st.sidebar.selectbox("Ad Position", ["top", "middle", "bottom", "side"])

if st.sidebar.button("Reset Session"):
    st.session_state.history.clear()
    st.session_state.click_probs.clear()
    st.session_state.logs.clear()
    st.session_state.click_table.clear()
    st.session_state.click_count = 0

session_length = len(st.session_state.history) + 1

data = {
    "ip_address": ip_address,
    "timestamp": datetime.now().isoformat(),
    "device_type": device,
    "browser": browser,
    "operating_system": os_type,
    "ad_id": ad_id,
    "ad_position": ad_position,
    "click_duration": click_duration,
    "scroll_depth": scroll_depth,
    "mouse_movement": mouse_movement,
    "keystrokes_detected": keystrokes,
    "time_since_last_click": time_gap,
    "VPN_usage": vpn,
    "proxy_usage": proxy,
    "session_id": session_id,
    "session_length": session_length,
    "country": country,
    "network_type": network
}

# =====================================================
# PAGE 1 → LIVE DETECTION
# =====================================================
if page == "Live Detection":

    st.title("Live Fraud Detection")

    if st.button("Send Click"):

        res = requests.post("http://127.0.0.1:8000/predict", json=data)

        if res.status_code == 200:
            result = res.json()

            click = result["click_prob"]
            session = result["session_prob"]
            final = result["final_score"]

            # store logs
            st.session_state.history.append(final)
            st.session_state.click_probs.append(click)

            fraud_type = "Legitimate"
            if final > 0.75:
                fraud_type = "Bot Attack"
            elif final > 0.45:
                fraud_type = "Suspicious"

            st.session_state.logs.append({
                "time": datetime.now(),
                "ip": ip_address,
                "session": session_id,
                "click": click,
                "session_prob": session,
                "final": final,
                "fraud_type": fraud_type
            })

            # -----------------------
            # SAVE TO CSV (PERSISTENT LOG)
            # -----------------------
            log_df = pd.DataFrame([{
                "time": datetime.now(),
                "ip": ip_address,
                "session": session_id,
                "click": click,
                "session_prob": session,
                "final": final,
                "fraud_type": fraud_type
            }])

            try:
                existing = pd.read_csv("logs.csv")
                log_df = pd.concat([existing, log_df], ignore_index=True)
            except:
                pass

            log_df.to_csv("logs.csv", index=False)

            st.session_state.click_count += 1

            st.session_state.click_table.append({
                "session_id": session_id,
                "Click No": st.session_state.click_count,
                "Click Risk": round(click, 4),
                "Session Risk": round(session, 4),
                "Final Risk": round(final, 4)
            })

            # -----------------------
            # DECISION
            # -----------------------
            if final > 0.75:
                st.error("HIGH RISK FRAUD DETECTED")
            elif final > 0.45:
                st.warning("SUSPICIOUS ACTIVITY")
            else:
                st.success("LEGITIMATE USER")

            # -----------------------
            # CONFIDENCE BAR
            # -----------------------
            confidence = abs(final - 0.5) * 2
            st.progress(confidence)
            st.write(f"Confidence Score: {confidence:.4f}")

            # -----------------------
            # METRICS
            # -----------------------
            st.markdown("### Risk Breakdown")

            col1, col2, col3 = st.columns(3)

            card_style = """
                <div style="
                    padding:20px;
                    border-radius:12px;
                    background: linear-gradient(135deg, #1f2a44, #0f172a);
                    border: 1px solid rgba(255,255,255,0.1);
                    text-align:center;
                ">
                    <div style="font-size:16px; color:#9ca3af;">{title}</div>
                    <div style="font-size:32px; font-weight:bold; color:#ffffff;">{value}</div>
                </div>
            """

            with col1:
                st.markdown(card_style.format(title="Click Risk", value=f"{click:.4f}"), unsafe_allow_html=True)

            with col2:
                st.markdown(card_style.format(title="Session Risk", value=f"{session:.4f}"), unsafe_allow_html=True)

            with col3:
                st.markdown(card_style.format(title="Final Risk", value=f"{final:.4f}"), unsafe_allow_html=True)

            # -----------------------
            # SESSION CLICK TABLE (NEW)
            # -----------------------
            st.subheader("Session Click Progress")

            df_table = pd.DataFrame(st.session_state.click_table)

            # ✅ FILTER ONLY CURRENT SESSION
            df_table = df_table[df_table["session_id"] == session_id]

            # remove session_id column (not needed in UI)
            df_table = df_table.drop(columns=["session_id"])

            # latest first
            df_table = df_table.iloc[::-1]

            st.dataframe(df_table, width="stretch")

            # -----------------------
            # EXPLANATION
            # -----------------------
            st.subheader("Why this decision?")

            reasons = []

            if click > 0.8:
                reasons.append("High-risk click pattern")
            if time_gap < 0.5:
                reasons.append("Rapid clicking behavior")
            if scroll_depth < 10:
                reasons.append("Low engagement")
            if mouse_movement < 50:
                reasons.append("Low mouse activity")
            if vpn == 1 or proxy == 1:
                reasons.append("Anonymized network")

            for r in reasons:
                st.write("•", r)

            # -----------------------
            # FINANCIAL IMPACT
            # -----------------------
            st.subheader("Financial Impact")

            loss = result.get("fraud_loss_estimate", 0)

            if final > 0.75:
                st.error(f"High Loss Risk: ₹{loss:.2f}")
            elif final > 0.45:
                st.warning(f"Moderate Risk: ₹{loss:.2f}")
            else:
                st.success("No financial threat")

# =====================================================
# PAGE 2 → SESSION ANALYTICS
# =====================================================
elif page == "Session Analytics":

    st.title("Session Analytics")

    if st.session_state.history:

        df = pd.DataFrame({
            "Index": list(range(len(st.session_state.history))),
            "Final Risk": st.session_state.history,
            "Click Risk": st.session_state.click_probs
        })

        st.plotly_chart(px.line(df, x="Index", y=["Final Risk", "Click Risk"]))

        # anomaly
        anomalies = [i for i, x in enumerate(st.session_state.history) if x > 0.75]
        if anomalies:
            st.warning(f"Anomalies at clicks: {anomalies}")

        # replay
        st.subheader("Session Replay")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Index"], y=df["Final Risk"], mode='lines+markers'))
        st.plotly_chart(fig)

        # distribution
        labels = ["High", "Medium", "Low"]
        values = [
            sum(x > 0.75 for x in st.session_state.history),
            sum(0.45 < x <= 0.75 for x in st.session_state.history),
            sum(x <= 0.45 for x in st.session_state.history)
        ]

        st.plotly_chart(px.pie(values=values, names=labels))

# =====================================================
# PAGE 3 → FRAUD LOGS
# =====================================================
elif page == "Fraud Logs":

    st.title("Fraud Logs")

    if st.session_state.logs:

        df = pd.DataFrame(st.session_state.logs)
        

        # -----------------------
        # SESSION FILTER (FIXED)
        # -----------------------
        if not df.empty:
            session_list = sorted(df["session"].unique())

            selected_session = st.selectbox(
                "Filter by Session",
                ["All"] + session_list
            )

            if selected_session != "All":
                df = df[df["session"] == selected_session]
        

        def highlight(row):
            if row["final"] > 0.75:
                return ["background-color: rgba(255,0,0,0.3)"] * len(row)
            elif row["final"] > 0.45:
                return ["background-color: rgba(255,165,0,0.3)"] * len(row)
            else:
                return ["background-color: rgba(0,255,0,0.2)"] * len(row)

        st.dataframe(df.style.apply(highlight, axis=1), width="stretch")

# =====================================================
# PAGE 4 → FORENSIC VIEW
# =====================================================
elif page == "Forensic View":

    st.title("Forensic Analysis")

    if st.session_state.logs:

        df = pd.DataFrame(st.session_state.logs)

        ip_df = df.groupby("ip")["final"].mean().reset_index()
        ip_df = ip_df.sort_values("final", ascending=False)

        st.subheader("IP Risk Ranking")
        st.dataframe(ip_df)

        st.subheader("Top Suspicious IP")

        if not ip_df.empty:
            top_ip = ip_df.iloc[0]
            st.write(f"IP: {top_ip['ip']}")
            st.write(f"Avg Risk: {top_ip['final']:.4f}")
