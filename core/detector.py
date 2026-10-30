"""
Computer Vision Detection & Multi-Incident Anomaly Engine
Features:
- Multi-Incident Tracking (Logs every single crash in continuous/compilation videos)
- Dashcam Ego Frontal Crash Detection (Lead vehicle looming & impact)
- Inter-Vehicle Physical Collision Interaction
- Overturn & Rollover Dynamics
- Unsupervised Kinetic Shockwave Anomaly (Z-score + Absolute Motion Energy)
- Non-Maximum Suppression (NMS) & Dashcam Hood Rejection Filter
"""

import cv2
import numpy as np
from typing import Dict, List, Any
from ultralytics import YOLO

class TrafficIncidentDetector:
    def __init__(self, model_weights: str = "yolov8n.pt", conf_threshold: float = 0.20):
        self.conf_threshold = conf_threshold
        self.model = YOLO(model_weights)

        # State tracking
        self.prev_gray = None
        self.motion_history = []
        self.lead_vehicle_history = []
        self.cooldown = 0
        self.COOLDOWN_PERIOD = 28 # Minimum frames between logging distinct crash events

    def reset_state(self):
        self.prev_gray = None
        self.motion_history.clear()
        self.lead_vehicle_history.clear()
        self.cooldown = 0

    def analyze_frame(self, frame: np.ndarray, frame_idx: int, fps: float = 30.0) -> Dict[str, Any]:
        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Unsupervised Kinetic Motion Energy Tracking
        motion_energy = 0.0
        motion_z = 0.0
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray, self.prev_gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            motion_energy = float(np.sum(thresh) / 255.0)
            self.motion_history.append(motion_energy)
            if len(self.motion_history) > 40:
                self.motion_history.pop(0)

            if len(self.motion_history) >= 12:
                mean_m = float(np.mean(self.motion_history[:-1]))
                std_m = float(np.std(self.motion_history[:-1])) + 1e-5
                motion_z = float((motion_energy - mean_m) / std_m)

        self.prev_gray = gray

        # 2. YOLO Vehicle Detections
        results = self.model(frame, conf=self.conf_threshold, iou=0.45, verbose=False)[0]
        boxes_info = []

        if results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy()

            for b, cf, cls_id in zip(boxes, confs, clss):
                cls_id = int(cls_id)
                if cls_id in [2, 3, 5, 7]: # car, motorcycle, bus, truck
                    v_type = self.model.names[cls_id]
                    bw = b[2] - b[0]
                    bh = b[3] - b[1]

                    # Filter out recording vehicle's own dashcam hood
                    if bw > 0.65 * w and b[3] > 0.82 * h:
                        continue
                    if bw * bh < 400:
                        continue

                    cx = (b[0] + b[2]) / 2.0
                    cy = (b[1] + b[3]) / 2.0
                    ar = bw / (bh + 1e-5)

                    boxes_info.append({
                        "box": [float(x) for x in b],
                        "type": v_type,
                        "c": (cx, cy),
                        "w": bw,
                        "h": bh,
                        "ar": ar,
                        "area": bw * bh,
                        "conf": float(cf)
                    })

        # Track lead vehicle for dashcam frontal collision
        lead_car = None
        max_lead_area = 0
        for b in boxes_info:
            if b["c"][1] > 0.35 * h and b["area"] > max_lead_area:
                max_lead_area = b["area"]
                lead_car = b
        self.lead_vehicle_history.append(lead_car)
        if len(self.lead_vehicle_history) > 10:
            self.lead_vehicle_history.pop(0)

        # 3. Incident Trigger Detection
        new_incident_triggered = False
        incident_type = "NORMAL"
        incident_reason = ""

        if self.cooldown > 0:
            self.cooldown -= 1
        else:
            # Rule 1: Dashcam Frontal Collision (Looming & High Energy)
            if len(self.lead_vehicle_history) >= 4 and lead_car is not None:
                past_lead = self.lead_vehicle_history[0]
                if past_lead is not None:
                    area_ratio = lead_car["area"] / (past_lead["area"] + 1e-5)
                    if (area_ratio > 1.7 or lead_car["box"][3] > 0.60 * h) and (motion_energy > 45000 and motion_z > 1.5):
                        new_incident_triggered = True
                        incident_type = "FRONTAL_COLLISION"
                        incident_reason = f"Frontal Impact with Lead {lead_car['type'].upper()} (Area: {area_ratio:.1f}x)"

            # Rule 2: Inter-Vehicle Impact Contact (Touching/Collision)
            if not new_incident_triggered:
                num_v = len(boxes_info)
                for i in range(num_v):
                    for j in range(i + 1, num_v):
                        b1 = boxes_info[i]
                        b2 = boxes_info[j]
                        ix1 = max(b1["box"][0], b2["box"][0])
                        iy1 = max(b1["box"][1], b2["box"][1])
                        ix2 = min(b1["box"][2], b2["box"][2])
                        iy2 = min(b1["box"][3], b2["box"][3])
                        inter_w = max(0, ix2 - ix1)
                        inter_h = max(0, iy2 - iy1)
                        inter_area = inter_w * inter_h

                        if inter_w > 8 and inter_h > 15:
                            union_area = (b1["w"]*b1["h"]) + (b2["w"]*b2["h"]) - inter_area
                            iou = inter_area / union_area if union_area > 0 else 0
                            if iou < 0.50:
                                if inter_area > 250 or motion_z > 1.5 or (b1["w"] > 60 and b2["w"] > 60):
                                    new_incident_triggered = True
                                    incident_type = "COLLISION"
                                    incident_reason = f"Vehicle Impact Contact ({b1['type'].upper()} & {b2['type'].upper()})"
                                    break
                    if new_incident_triggered:
                        break

            # Rule 3: Vehicle Rollover / Overturn
            if not new_incident_triggered:
                for b in boxes_info:
                    if b["type"] in ["truck", "bus"] and b["ar"] > 1.95 and b["w"] > 75:
                        new_incident_triggered = True
                        incident_type = "ROLLOVER"
                        incident_reason = f"Overturned {b['type'].upper()} (Aspect Ratio: {b['ar']:.2f})"
                        break

            # Rule 4: Catastrophic High-Energy Kinetic Shockwave
            if not new_incident_triggered:
                if motion_energy > 180000 or (motion_energy > 50000 and motion_z > 3.0 and len(boxes_info) >= 1):
                    new_incident_triggered = True
                    incident_type = "SEVERE_IMPACT"
                    incident_reason = f"High-Energy Kinetic Shockwave (Energy: {int(motion_energy)})"

            if new_incident_triggered:
                self.cooldown = self.COOLDOWN_PERIOD

        return {
            "frame_idx": frame_idx,
            "timestamp": f"{frame_idx / fps:.1f}s",
            "detected_vehicles": list(set(b["type"] for b in boxes_info)),
            "boxes": boxes_info,
            "motion_energy": int(motion_energy),
            "anomaly_score": round(max(0.0, motion_z / 4.0), 2),
            "new_incident_triggered": new_incident_triggered,
            "incident_type": incident_type,
            "incident_reason": incident_reason
        }

    def annotate_frame(self, frame: np.ndarray, analysis: Dict[str, Any], active_incident_banner: str = "") -> np.ndarray:
        annotated = frame.copy()
        is_alert = bool(active_incident_banner)

        # 1. Top HUD Banner
        hud_color = (0, 0, 195) if is_alert else (25, 25, 25)
        cv2.rectangle(annotated, (0, 0), (frame.shape[1], 55), hud_color, -1)

        status_text = f"STATUS: [ {active_incident_banner} ]" if is_alert else "STATUS: [ NORMAL TRAFFIC FLOW ]"
        status_color = (0, 255, 255) if is_alert else (0, 255, 0)
        cv2.putText(annotated, status_text, (20, 36), cv2.FONT_HERSHEY_DUPLEX, 0.75, status_color, 2)

        # Telemetry metrics
        v_count = len(analysis["boxes"])
        metrics_text = f"Vehicles: {v_count} | Anomaly (Z): {analysis['anomaly_score']} | Energy: {analysis['motion_energy']}"
        cv2.putText(annotated, metrics_text, (max(frame.shape[1] - 530, 20), 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        # 2. Vehicle Bounding Boxes
        for b in analysis["boxes"]:
            x1, y1, x2, y2 = [int(v) for v in b["box"]]
            v_type = b["type"]

            box_color = (0, 0, 255) if is_alert else (0, 200, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

            label = f"{v_type.upper()} {int(b['conf']*100)}%"
            cv2.rectangle(annotated, (x1, y1 - 22), (x1 + len(label) * 11, y1), box_color, -1)
            cv2.putText(annotated, label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        # 3. Critical Alert Bottom Watermark if incident active
        if is_alert:
            alert_bar = f"*** EMERGENCY: {active_incident_banner} ***"
            cv2.rectangle(annotated, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (0, 0, 220), -1)
            cv2.putText(annotated, alert_bar, (max(frame.shape[1]//2 - 260, 10), frame.shape[0] - 18),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)

        return annotated
