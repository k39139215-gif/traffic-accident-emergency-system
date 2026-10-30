"""
Smart Highway Traffic Incident & Automated Emergency Dispatch System
Streamlit Dashboard for Real-Time CCTV Monitoring, AI Triage, and Dispatch
"""

import os
import time
import json
import cv2
import pandas as pd
import numpy as np
import streamlit as st

from core.detector import TrafficIncidentDetector
from core.triage import EmergencyTriageEngine
from core.dispatcher import EmergencyDispatcher

# Set page configuration
st.set_page_config(
    page_title="AI Traffic Accident & Emergency Dispatch",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-title {
        font-size: 28px;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 15px;
        color: #64748B;
        margin-bottom: 20px;
    }
    .status-card-normal {
        padding: 15px;
        background-color: #ECFDF5;
        border-left: 5px solid #10B981;
        border-radius: 8px;
        margin-bottom: 15px;
    }
    .status-card-alert {
        padding: 15px;
        background-color: #FEF2F2;
        border-left: 5px solid #EF4444;
        border-radius: 8px;
        margin-bottom: 15px;
    }
    .metric-badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Load engine singletons
@st.cache_resource
def get_engines():
    db_path = "data/emergency_stations.json"
    detector = TrafficIncidentDetector(model_weights="yolov8n.pt", conf_threshold=0.30)
    triage = EmergencyTriageEngine(db_path)
    dispatcher = EmergencyDispatcher()
    return detector, triage, dispatcher

detector, triage, dispatcher = get_engines()

# Header
st.markdown('<div class="main-title">🚨 Automated Highway Incident Detection & Emergency Dispatch System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Computer Vision (YOLOv8) + Unsupervised Anomaly Detection + Intelligent Multi-Agency Triage</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header("🕹️ Control & Video Simulation")

cctv_cameras = triage.db.get("cctv_cameras", [])
cctv_options = {c["camera_id"]: f"{c['camera_id']} - {c['location_name']}" for c in cctv_cameras}
selected_cctv_id = st.sidebar.selectbox("Active CCTV Camera Feed", list(cctv_options.keys()), format_func=lambda k: cctv_options[k])

# Video Source Selection
source_type = st.sidebar.radio(
    "Select Video Source",
    ["📁 Pre-loaded Test Scenarios", "📤 Upload Custom Video"],
    index=0
)

video_file_path = None
selected_scenario = ""

if source_type == "📁 Pre-loaded Test Scenarios":
    scenario_options = {
        "Normal Highway Traffic (0 False Alarms)": "videos/normal_traffic/traffic_sample.mp4",
        "Dashcam Frontal Crash (crash_sample_1)": "videos/collisions/crash_sample_1.mp4",
        "Car Impact Collision (collision_car)": "videos/collisions/collision_car.mp4",
        "CCTV Highway Crash (cctv_highway_crash)": "videos/collisions/cctv_highway_crash.mp4",
        "Multi-Crash Compilation (truck_overturn)": "videos/rollovers/truck_overturn.mp4"
    }
    selected_scenario = st.sidebar.selectbox("Test Scenario Video", list(scenario_options.keys()))
    video_file_path = scenario_options[selected_scenario]
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload Video (.mp4, .avi, .mov, .mkv)",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Upload any dashcam or CCTV traffic video clip to test detection."
    )
    if uploaded_file is not None:
        # Save uploaded video to disk for OpenCV processing
        os.makedirs("videos/uploads", exist_ok=True)
        save_path = os.path.join("videos/uploads", uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        video_file_path = save_path
        st.sidebar.success(f"Loaded: `{uploaded_file.name}` ({round(uploaded_file.size / (1024*1024), 2)} MB)")
    else:
        st.sidebar.info("👆 Upload an accident or traffic video from your computer.")

# Simulation Overrides
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Scenario Modifiers")
simulate_bus = st.sidebar.checkbox("Involve Bus (Simulate Mass Casualty MCI)", value=False)
simulate_fire = st.sidebar.checkbox("Simulate Post-Crash Fire / Smoke", value=False)
simulate_rollover = st.sidebar.checkbox("Force Incident Type as Rollover", value=False)
max_frames_to_run = st.sidebar.slider("Max Frames to Process", min_value=30, max_value=400, value=150, step=10)

run_button = st.sidebar.button("▶ Run Surveillance Feed", type="primary", use_container_width=True)

# Selected camera info
cctv_details = triage.get_cctv_details(selected_cctv_id)
st.sidebar.info(
    f"📍 **Location:** {cctv_details['location_name']}\n\n"
    f"🧭 **Carriageway:** {cctv_details['carriageway']}\n\n"
    f"🌐 **GPS:** `{cctv_details['latitude']}, {cctv_details['longitude']}`"
)

# Main UI layout
col_video, col_alerts = st.columns([7, 5])

video_placeholder = col_video.empty()
telemetry_placeholder = col_video.empty()

status_card_placeholder = col_alerts.empty()
countdown_placeholder = col_alerts.empty()
orders_placeholder = col_alerts.empty()
dispatch_details_placeholder = col_alerts.empty()

if run_button:
    if not video_file_path or not os.path.exists(video_file_path):
        st.error("⚠️ Please select a valid scenario or upload a video clip first.")
    else:
        cap = cv2.VideoCapture(video_file_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        detected_incidents = []
        all_detected_vehicles = set()
        active_banner_counter = 0
        current_banner_text = ""
        max_anomaly_score = 0.0

        # Reset detector state
        detector.reset_state()

        # Progress bar
        progress_bar = col_video.progress(0.0)

        while cap.isOpened() and frame_idx < max_frames_to_run:
            ret, frame = cap.read()
            if not ret:
                break

            analysis = detector.analyze_frame(frame, frame_idx, fps=fps)

            for v in analysis["detected_vehicles"]:
                all_detected_vehicles.add(v)

            if simulate_bus:
                all_detected_vehicles.add("bus")

            if simulate_rollover:
                analysis["new_incident_triggered"] = True
                analysis["incident_type"] = "ROLLOVER"
                analysis["incident_reason"] = "Forced Rollover Simulation"

            max_anomaly_score = max(max_anomaly_score, analysis["anomaly_score"])

            # Check if a new incident occurred
            if analysis["new_incident_triggered"]:
                inc_record = {
                    "id": len(detected_incidents) + 1,
                    "frame": frame_idx,
                    "timestamp": analysis["timestamp"],
                    "type": analysis["incident_type"],
                    "reason": analysis["incident_reason"],
                    "vehicles": list(all_detected_vehicles)
                }
                detected_incidents.append(inc_record)
                current_banner_text = f"CRASH #{inc_record['id']} [{analysis['incident_type']}] @ {analysis['timestamp']}"
                active_banner_counter = 35 # Show banner for 35 frames

            # Active banner decrement
            display_banner = ""
            if active_banner_counter > 0:
                display_banner = current_banner_text
                active_banner_counter -= 1

            annotated_frame = detector.annotate_frame(frame, analysis, active_incident_banner=display_banner)

            # Convert BGR to RGB for Streamlit
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            # Telemetry below video
            v_list = ", ".join(analysis["detected_vehicles"]) if analysis["detected_vehicles"] else "None"
            status_indicator = f"🚨 **CRASHES DETECTED: {len(detected_incidents)}**" if detected_incidents else "🟢 **NORMAL TRAFFIC FLOW**"
            telemetry_placeholder.markdown(
                f"{status_indicator} | "
                f"**Frame:** `{frame_idx}` ({frame_idx/fps:.1f}s) | "
                f"**Vehicles:** `{v_list}` | "
                f"**Anomaly Z-Score:** `{analysis['anomaly_score']}`"
            )

            progress_bar.progress(float(frame_idx + 1) / max_frames_to_run)
            frame_idx += 1
            time.sleep(0.02)

        cap.release()
        progress_bar.empty()

        # Render Incident Evaluation & Triage
        has_incident = len(detected_incidents) > 0
        vehicles_list = list(all_detected_vehicles) if all_detected_vehicles else ["car"]
        primary_incident_type = detected_incidents[0]["type"] if has_incident else "NORMAL"

        triage_result = triage.evaluate_incident(
            camera_id=selected_cctv_id,
            incident_detected=has_incident,
            incident_type=primary_incident_type,
            vehicles_involved=vehicles_list,
            fire_detected=simulate_fire,
            severity_score=max_anomaly_score
        )

        # Render Right Column Cards
        if not has_incident:
            status_card_placeholder.markdown("""
            <div class="status-card-normal">
                <h3 style="color: #065F46; margin:0;">✅ All Clear: Normal Traffic Flow</h3>
                <p style="color: #047857; margin:5px 0 0 0;">
                    0 accidents detected. Vehicles moving within normal traffic velocity flow. Continuous surveillance active.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            status_card_placeholder.markdown(f"""
            <div class="status-card-alert">
                <h3 style="color: #991B1B; margin:0;">🚨 {len(detected_incidents)} Critical Incident(s) Detected!</h3>
                <p style="color: #B91C1C; margin:5px 0 0 0;">
                    <b>Primary Severity:</b> {triage_result['severity_level']} | 
                    <b>Type:</b> {primary_incident_type} | 
                    <b>Vehicles:</b> {', '.join(vehicles_list)}
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Display Incident Event Log Table
            with orders_placeholder.container():
                st.subheader(f"📋 Detected Incident Timeline ({len(detected_incidents)} Events)")
                incident_rows = []
                for inc in detected_incidents:
                    incident_rows.append({
                        "Event #": f"#{inc['id']}",
                        "Timestamp": inc['timestamp'],
                        "Frame": inc['frame'],
                        "Incident Type": inc['type'],
                        "Detection Evidence": inc['reason']
                    })
                st.dataframe(pd.DataFrame(incident_rows), use_container_width=True, hide_index=True)

                st.markdown("---")
                st.subheader("🚑 Targeted Multi-Agency Dispatch Orders")
                for idx, order in enumerate(triage_result["dispatch_orders"], 1):
                    color = "red" if "P0" in order["priority"] else "orange"
                    st.markdown(f"""
- **{idx}. {order['service']}** ({order['units_requested']} units)
  - 🏥 **Destination:** `{order['target_name']}`
  - ⏱️ **ETA:** `{order['eta']}` | **Priority:** `:{color}[{order['priority']}]`
  - 📝 *{order['instructions']}*
""")

            # Automated Dispatch Payloads (Voice + SMS + Maps)
            dispatch_record = dispatcher.dispatch(triage_result)
            with dispatch_details_placeholder.container():
                st.markdown("---")
                st.subheader("📞 Automated Emergency Dispatch Payloads")
                tab_call, tab_sms = st.tabs(["🎙️ Automated Voice Call (Twilio TTS)", "💬 SMS / Telegram Dispatch Payload"])

                with tab_call:
                    st.info(f"**Synthesized Voice Speech to Emergency Operator:**\n\n_{dispatch_record['voice_script']}_")
                    st.caption("🔊 Dialed automatically to Police & Trauma ER desks.")

                with tab_sms:
                    st.code(dispatch_record["sms_text"], language="markdown")
                    st.markdown(f"👉 **[Open Live GPS Navigation Pin on Google Maps]({dispatch_record['maps_link']})**")

# Bottom Section: Unsupervised Distance Matrix & Geographic Stations Map
st.markdown("---")
st.subheader("🗺️ Regional Emergency Facilities & Pairwise Distance Matrix")
st.caption("Calculated using Haversine / Euclidean Distance formula from active CCTV coordinates.")

fac = triage.compute_nearest_facilities(cctv_details["latitude"], cctv_details["longitude"])

m1, m2, m3, m4 = st.columns(4)
with m1:
    h = fac["hospital"]
    st.metric("🏥 Nearest Hospital", f"{h['distance_km']} km", f"ETA: {int(h['distance_km']/50*60)} mins")
    st.write(f"**{h['name']}**\n\nFree ICU Beds: {h['icu_beds_free']}")

with m2:
    p = fac["police"]
    st.metric("🚓 Nearest Police Post", f"{p['distance_km']} km", f"ETA: {int(p['distance_km']/50*60)} mins")
    st.write(f"**{p['name']}**\n\nPCR Units: {p['pcr_units_available']}")

with m3:
    f_stat = fac["fire_station"]
    st.metric("🚒 Nearest Fire Station", f"{f_stat['distance_km']} km", f"ETA: {int(f_stat['distance_km']/50*60)} mins")
    st.write(f"**{f_stat['name']}**\n\nHydraulic Cutters: {'YES' if f_stat['hydraulic_cutters_available'] else 'NO'}")

with m4:
    cr = fac["towing_crane"]
    st.metric("🏗️ Nearest Crane Depot", f"{cr['distance_km']} km", f"ETA: {int(cr['distance_km']/50*60)} mins")
    st.write(f"**{cr['name']}**\n\nHeavy Cranes: {'YES' if cr['heavy_hydraulic_crane'] else 'NO'}")

# Map Visualization
map_data = [
    {"name": f"CCTV ({cctv_details['camera_id']})", "latitude": cctv_details["latitude"], "longitude": cctv_details["longitude"], "color": "#FF0000"},
    {"name": f"Hospital: {h['name']}", "latitude": h["latitude"], "longitude": h["longitude"], "color": "#0000FF"},
    {"name": f"Police: {p['name']}", "latitude": p["latitude"], "longitude": p["longitude"], "color": "#00FF00"},
    {"name": f"Fire: {f_stat['name']}", "latitude": f_stat["latitude"], "longitude": f_stat["longitude"], "color": "#FFA500"},
    {"name": f"Crane: {cr['name']}", "latitude": cr["latitude"], "longitude": cr["longitude"], "color": "#800080"}
]
map_df = pd.DataFrame(map_data)
st.map(map_df, latitude="latitude", longitude="longitude", size=25, zoom=11)
