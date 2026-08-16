# Accident Severity & Triage Scoring Architecture

## Overview
The Traffic Accident Emergency Dispatch System utilizes a deterministic multi-factor triage matrix to calculate accident severity scores from real-time bounding box dynamics.

### 1. Velocity Deceleration Delta (VDD)
Measures the rate of kinetic energy dissipation between subsequent frames:
 \Delta v = |v_{t} - v_{t-1}| 
A sudden drop exceeding 35 km/h within 120ms is classified as high-impact kinetic arrest.

### 2. Overlap & Intersection over Union (IoU)
Vehicular bounding boxes are evaluated for geometric penetration:
- **IoU > 0.45**: Severe collision threshold
- **Orientation vector deviation > 60 deg**: Roll-over or spin anomaly

### 3. Emergency Dispatch Priority Tiers
- **Tier 1 (Critical - Score > 85)**: Immediate paramedic and trauma unit dispatch. Auto-alerts nearest intersection traffic lights to clear transit corridor.
- **Tier 2 (Moderate - Score 50-84)**: Highway patrol and towing dispatch. Dynamic overhead VMS boards warn approaching traffic 500m prior.
- **Tier 3 (Minor - Score < 50)**: Standard police record logging; roadside assist request.
