# 🚨 AI Traffic Incident Detection & Emergency Dispatch System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)](https://ultralytics.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary_All_Rights_Reserved-red.svg)](LICENSE)

An Intelligent Transportation System (ITS) built with **Computer Vision (YOLOv8)**, **Unsupervised Learning Anomaly Detection**, and an **Automated Multi-Agency Emergency Triage Matrix** to eliminate human response latency ("Golden Hour") and prevent resource wastage.

---

## 📐 System Architecture

```mermaid
flowchart TD
    A["Live Highway CCTV / Video Stream"] --> B["YOLOv8 Multi-Class Vehicle Detection"]
    B --> C["Motion Vector & Impact Deceleration Tracker"]
    B --> D["Vehicle Rollover Detection (w/h > 2.2)"]
    C & D --> E["Traffic Anomaly Scoring Engine (Z-Score Deviation)"]
    E --> F["Haversine Distance Matrix (Regional Emergency Services)"]
    F --> G["Context-Aware Triage Matrix"]
    G --> H["Automated Dispatch (Ambulance MCI + Police Corridor + Fire Foam Tenders + Hydraulic Crane)"]
```

---

## 🌟 Key Features

1. **Computer Vision & Multi-Scale Tracking:**
   - Real-time vehicle detection (`car`, `bus`, `truck`, `motorcycle`) using YOLOv8.
   - Dynamic motion vector tracking, sudden impact deceleration detection, and inter-vehicle intrusion scoring.
   - Vehicle Rollover / Overturn Detection via bounding box aspect-ratio inversion ($w/h > 2.2$).

2. **Unsupervised Learning Syllabus Integration:**
   - **Distance Measures (Unit I):** Pairwise Euclidean & Haversine Distance Matrix between active CCTV GPS coordinates and regional emergency services (Hospitals, Police, Fire, Cranes).
   - **Anomaly Detection (Unit I & II):** Statistical Z-Score / Reconstruction deviation tracking of traffic velocity flow to detect collisions without relying on pre-labeled crash classes.
   - **Cluster Optimization:** Selection of nearest emergency units based on travel distance and real-time bed/vehicle availability.

3. **Intelligent Triage & Resource Waste Prevention:**
   - **Bus Crash ──► Mass Casualty Protocol (MCI):** Automatically requests 4+ ambulances, triggers hospital ER trauma influx pre-alerts, dispatches fire rescue teams equipped with hydraulic cutters (*"Jaws of Life"*), and activates police green corridors.
   - **Truck Rollover (No Fire) ──► Targeted Dispatch:** Dispatches Highway Traffic Police and a Heavy Hydraulic Tow Crane. Intentionally **omits** the Fire Brigade to conserve public emergency resources.
   - **Fire / Explosion Hazard:** Prioritizes Fire Brigade foam tenders alongside trauma units.
   - **Normal Traffic:** 100% false-alarm rejection with a multi-frame verification buffer.

4. **Automated Multi-Channel Dispatch:**
   - Generates automated **Voice Call Speech Transcripts** for Twilio Text-to-Speech (TTS) dialing.
   - Formats instant SMS / Telegram alerts with exact Highway KM markers, carriageway lanes, and clickable **Google Maps navigation pins**.

---

## 📁 Project Structure

```text
traffic-accident-emergency-system/
├── app.py                     # Interactive Streamlit Web Dashboard
├── core/
│   ├── detector.py            # YOLOv8 Vision, Motion Vectors, & Anomaly Engine
│   ├── triage.py              # Triage Matrix & Distance Matrix Matching
│   └── dispatcher.py          # Voice TTS, SMS payloads, & GPS Navigation Pin
├── data/
│   ├── emergency_stations.json# Regional database of Hospitals, Police, Fire, Cranes, CCTVs
│   └── dispatch_logs.json     # Audit trail of automated dispatches
└── tests/
    └── test_triage.py         # Automated unit test suite
```

---

## 🚀 How to Run

1. Open your terminal in this directory:
   ```bash
   cd "traffic-accident-emergency-system"
   ```

2. Run automated unit tests:
   ```bash
   python -m unittest discover tests
   ```

3. Launch the Streamlit Live Dashboard:
   ```bash
   streamlit run app.py
   ```
   *Your browser will automatically open at `http://localhost:8501`.*

---

## ⚖️ Intellectual Property & License

**Copyright (c) 2026 Kartik. All Rights Reserved.**

This repository and its source code are published for **viewing, evaluation, and portfolio demonstration purposes only**. No permission is granted to reproduce, distribute, modify, deploy, or commercially exploit this software. See the [LICENSE](LICENSE) file for complete legal terms.
