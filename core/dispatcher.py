"""
Automated Emergency Dispatcher & Multi-Channel Alert Gateway
Generates:
- Automated Voice Call Transcript (for Twilio / Phone synthesis)
- SMS & WhatsApp / Telegram Dispatch Payloads
- Exact Google Maps GPS Navigation link
- Real-time Dispatch Logs
"""

import json
import time
from datetime import datetime
from typing import Dict, Any

class EmergencyDispatcher:
    def __init__(self, log_path: str = "data/dispatch_logs.json"):
        self.log_path = log_path

    def generate_google_maps_url(self, lat: float, lon: float) -> str:
        return f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"

    def build_voice_call_script(self, incident: Dict[str, Any]) -> str:
        """
        Synthesizes the spoken message that is read aloud by automated phone calling (Twilio TTS).
        """
        cctv = incident["cctv_info"]
        loc_name = cctv.get("location_name", "Highway Stretch")
        carriageway = cctv.get("carriageway", "Main Road")
        severity = incident.get("severity_level", "ALERT")
        incident_type = incident.get("incident_type", "INCIDENT")
        vehicles = ", ".join(incident.get("vehicles_involved", ["vehicle"]))

        orders = incident.get("dispatch_orders", [])
        services_summary = []
        for o in orders:
            services_summary.append(f"{o['units_requested']} unit of {o['service'].replace('_', ' ')} from {o['target_name']}")
        services_text = "; ".join(services_summary) if services_summary else "Units dispatched."

        script = (
            f"Attention Emergency Dispatch. Automated Incident Alert from CCTV Monitoring System. "
            f"Severity: {severity.replace('_', ' ')}. "
            f"An incident of type {incident_type} involving {vehicles} has occurred at {loc_name}, {carriageway}. "
            f"Target GPS coordinates are latitude {cctv['latitude']} and longitude {cctv['longitude']}. "
            f"Active dispatch orders: {services_text}. "
            f"Please verify and confirm unit arrival on scene."
        )
        return script

    def format_sms_telegram_alert(self, incident: Dict[str, Any]) -> str:
        """
        Builds the text notification sent directly to Police control room,
        Hospital ER desk, and Highway patrol smartphones.
        """
        cctv = incident["cctv_info"]
        maps_link = self.generate_google_maps_url(cctv["latitude"], cctv["longitude"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        orders_text = ""
        for idx, o in enumerate(incident.get("dispatch_orders", []), 1):
            orders_text += f"\n  {idx}. [{o['priority']}] {o['service']} ({o['units_requested']} units) -> {o['target_name']} (ETA: {o['eta']})"

        msg = (
            f"🚨 [HIGHWAY EMERGENCY SYSTEM ALERT] 🚨\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Time: {timestamp}\n"
            f"Status: {incident['headline']}\n"
            f"Camera ID: {cctv['camera_id']}\n"
            f"Location: {cctv['location_name']}\n"
            f"Carriageway: {cctv['carriageway']}\n"
            f"Vehicles: {', '.join(incident.get('vehicles_involved', []))}\n"
            f"Fire Detected: {'YES ⚠️' if incident.get('fire_detected') else 'NO'}\n"
            f"-----------------------------------------\n"
            f"DISPATCHED SERVICES:{orders_text}\n"
            f"-----------------------------------------\n"
            f"📍 Live GPS Navigation Link:\n{maps_link}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )
        return msg

    def dispatch(self, incident: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes dispatch, builds both voice and text payloads, and saves to dispatch history log.
        """
        voice_script = self.build_voice_call_script(incident)
        sms_text = self.format_sms_telegram_alert(incident)
        maps_link = self.generate_google_maps_url(incident["cctv_info"]["latitude"], incident["cctv_info"]["longitude"])

        dispatch_record = {
            "dispatch_id": f"DISP-{int(time.time())}",
            "timestamp": datetime.now().isoformat(),
            "incident_headline": incident["headline"],
            "severity_level": incident["severity_level"],
            "camera_id": incident["cctv_info"]["camera_id"],
            "maps_link": maps_link,
            "voice_script": voice_script,
            "sms_text": sms_text,
            "orders": incident.get("dispatch_orders", [])
        }

        # Append to log file
        try:
            with open(self.log_path, "r") as f:
                logs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            logs = []

        logs.append(dispatch_record)
        with open(self.log_path, "w") as f:
            json.dump(logs, f, indent=2)

        return dispatch_record
