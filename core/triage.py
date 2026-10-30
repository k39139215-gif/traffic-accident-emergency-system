"""
Intelligent Emergency Triage & Station Matching Engine
Integrates:
- Unsupervised Learning Distance Measures (Euclidean / Haversine)
- Context-Aware Severity Triage Matrix (Prevents resource waste)
- Mass Casualty Protocol (MCI) for Bus Accidents
"""

import json
import math
from typing import Dict, List, Any, Optional

def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Computes real-world spherical distance between two GPS coordinates in kilometers.
    Derived from mathematical distance principles (Unit I - Distance Measures).
    """
    R = 6371.0  # Earth's radius in kilometers
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(R * c, 2)


class EmergencyTriageEngine:
    def __init__(self, stations_db_path: str):
        with open(stations_db_path, "r") as f:
            self.db = json.load(f)

    def get_cctv_details(self, camera_id: str) -> Optional[Dict[str, Any]]:
        for cam in self.db.get("cctv_cameras", []):
            if cam["camera_id"] == camera_id:
                return cam
        return self.db.get("cctv_cameras", [None])[0]

    def compute_nearest_facilities(self, cctv_lat: float, cctv_lon: float) -> Dict[str, Any]:
        """
        Calculates pairwise distance matrix from the incident coordinate
        to all available emergency centers in the database.
        """
        nearest_hospital = None
        min_hosp_dist = float("inf")
        for hosp in self.db.get("hospitals", []):
            dist = haversine_distance_km(cctv_lat, cctv_lon, hosp["latitude"], hosp["longitude"])
            if dist < min_hosp_dist:
                min_hosp_dist = dist
                nearest_hospital = {**hosp, "distance_km": dist}

        nearest_police = None
        min_pol_dist = float("inf")
        for pol in self.db.get("police_stations", []):
            dist = haversine_distance_km(cctv_lat, cctv_lon, pol["latitude"], pol["longitude"])
            if dist < min_pol_dist:
                min_pol_dist = dist
                nearest_police = {**pol, "distance_km": dist}

        nearest_fire = None
        min_fire_dist = float("inf")
        for fire in self.db.get("fire_stations", []):
            dist = haversine_distance_km(cctv_lat, cctv_lon, fire["latitude"], fire["longitude"])
            if dist < min_fire_dist:
                min_fire_dist = dist
                nearest_fire = {**fire, "distance_km": dist}

        nearest_crane = None
        min_crane_dist = float("inf")
        for crane in self.db.get("towing_crane_depots", []):
            dist = haversine_distance_km(cctv_lat, cctv_lon, crane["latitude"], crane["longitude"])
            if dist < min_crane_dist:
                min_crane_dist = dist
                nearest_crane = {**crane, "distance_km": dist}

        return {
            "hospital": nearest_hospital,
            "police": nearest_police,
            "fire_station": nearest_fire,
            "towing_crane": nearest_crane
        }

    def evaluate_incident(self,
                          camera_id: str,
                          incident_detected: bool,
                          incident_type: str,
                          vehicles_involved: List[str],
                          fire_detected: bool = False,
                          severity_score: float = 0.0) -> Dict[str, Any]:
        """
        Context-aware Triage Matrix:
        Determines exactly WHO to dispatch based on vehicle types, fire status, and crash mechanics.
        Prevents resource wastage while prioritizing human life.
        """
        cam = self.get_cctv_details(camera_id)
        if not cam:
            raise ValueError(f"CCTV camera {camera_id} not registered.")

        facilities = self.compute_nearest_facilities(cam["latitude"], cam["longitude"])

        if not incident_detected or incident_type == "NORMAL":
            return {
                "status": "NORMAL",
                "severity_level": "LEVEL_0_NO_INCIDENT",
                "headline": "Traffic Flow Normal - No Hazard Detected",
                "dispatch_orders": [],
                "cctv_info": cam,
                "facilities": facilities
            }

        is_bus = any("bus" in v.lower() for v in vehicles_involved)
        is_truck = any("truck" in v.lower() for v in vehicles_involved)
        dispatch_orders = []

        # Estimated Time of Arrival (ETA) calculation assuming average emergency vehicle speed of 50 km/h
        def calc_eta(dist_km: float) -> str:
            mins = max(2, int((dist_km / 50.0) * 60))
            return f"{mins} mins"

        # CASE 1: BUS ACCIDENT -> Mass Casualty Incident (MCI) Protocol
        if is_bus:
            severity = "LEVEL_1_MASS_CASUALTY_INCIDENT"
            headline = "CRITICAL: Mass Casualty Bus Incident Detected"
            hosp = facilities["hospital"]
            pol = facilities["police"]
            fire = facilities["fire_station"]
            crane = facilities["towing_crane"]

            dispatch_orders.append({
                "service": "AMBULANCE_FLEET",
                "target_name": hosp["name"],
                "units_requested": 4,
                "priority": "P0_CRITICAL",
                "eta": calc_eta(hosp["distance_km"]),
                "instructions": "Mass Casualty Protocol active. Mobilize 4 BLS/ALS units. Alert ER Trauma Ward."
            })
            dispatch_orders.append({
                "service": "FIRE_RESCUE_CUTTER",
                "target_name": fire["name"],
                "units_requested": 2,
                "priority": "P0_CRITICAL",
                "eta": calc_eta(fire["distance_km"]),
                "instructions": "Bus structural entrapment suspected. Bring heavy hydraulic jaws of life and spreaders."
            })
            dispatch_orders.append({
                "service": "HIGHWAY_POLICE",
                "target_name": pol["name"],
                "units_requested": 2,
                "priority": "P1_URGENT",
                "eta": calc_eta(pol["distance_km"]),
                "instructions": "Establish Green Corridor for inbound ambulances. Divert expressway traffic."
            })
            dispatch_orders.append({
                "service": "HEAVY_CRANE",
                "target_name": crane["name"],
                "units_requested": 1,
                "priority": "P2_CLEARANCE",
                "eta": calc_eta(crane["distance_km"]),
                "instructions": "Heavy bus recovery crane dispatched for lane clearance."
            })

        # CASE 2: FIRE / EXPLOSION DETECTED
        elif fire_detected:
            severity = "LEVEL_1_FIRE_HAZARD"
            headline = "HIGH ALERT: Active Fire / Smoke Detected Post-Collision"
            fire = facilities["fire_station"]
            hosp = facilities["hospital"]
            pol = facilities["police"]

            dispatch_orders.append({
                "service": "FIRE_BRIGADE",
                "target_name": fire["name"],
                "units_requested": 2,
                "priority": "P0_CRITICAL",
                "eta": calc_eta(fire["distance_km"]),
                "instructions": "Active vehicular fire. Foam tenders and fire suppression units required."
            })
            dispatch_orders.append({
                "service": "AMBULANCE",
                "target_name": hosp["name"],
                "units_requested": 1,
                "priority": "P1_URGENT",
                "eta": calc_eta(hosp["distance_km"]),
                "instructions": "Burn and trauma treatment unit dispatched."
            })
            dispatch_orders.append({
                "service": "POLICE_PATROL",
                "target_name": pol["name"],
                "units_requested": 1,
                "priority": "P1_URGENT",
                "eta": calc_eta(pol["distance_km"]),
                "instructions": "Cordon off 200-meter safety radius against fuel explosion risk."
            })

        # CASE 3: VEHICLE / TRUCK ROLLOVER (No fire) -> Triage Optimization!
        elif incident_type == "ROLLOVER" or (is_truck and incident_type != "COLLISION"):
            severity = "LEVEL_2_ROLLOVER_OBSTRUCTION"
            headline = "ROAD BLOCKAGE: Overturned Vehicle / Truck Rollover"
            pol = facilities["police"]
            crane = facilities["towing_crane"]
            hosp = facilities["hospital"]

            dispatch_orders.append({
                "service": "HIGHWAY_PATROL",
                "target_name": pol["name"],
                "units_requested": 1,
                "priority": "P1_URGENT",
                "eta": calc_eta(pol["distance_km"]),
                "instructions": "Overturned vehicle blocking carriageway. Deploy warning flares and manage traffic flow."
            })
            dispatch_orders.append({
                "service": "HEAVY_TOW_CRANE",
                "target_name": crane["name"],
                "units_requested": 1,
                "priority": "P1_URGENT",
                "eta": calc_eta(crane["distance_km"]),
                "instructions": "Hydraulic crane dispatched to right vehicle and clear expressway."
            })
            dispatch_orders.append({
                "service": "AMBULANCE_STANDBY",
                "target_name": hosp["name"],
                "units_requested": 1,
                "priority": "P2_STANDBY",
                "eta": calc_eta(hosp["distance_km"]),
                "instructions": "Pre-alerted on standby. Ready to mobilize upon patrol arrival if driver trapped."
            })
            # NOTE: Fire brigade is intentionally omitted to prevent resource waste!

        # CASE 4: STANDARD VEHICLE COLLISION
        else:
            severity = "LEVEL_2_SEVERE_COLLISION"
            headline = "EMERGENCY: Multi-Vehicle Impact Collision"
            hosp = facilities["hospital"]
            pol = facilities["police"]

            dispatch_orders.append({
                "service": "TRAUMA_AMBULANCE",
                "target_name": hosp["name"],
                "units_requested": 1,
                "priority": "P0_CRITICAL",
                "eta": calc_eta(hosp["distance_km"]),
                "instructions": "Impact collision detected. Immediate trauma assistance dispatched."
            })
            dispatch_orders.append({
                "service": "POLICE_PATROL",
                "target_name": pol["name"],
                "units_requested": 1,
                "priority": "P1_URGENT",
                "eta": calc_eta(pol["distance_km"]),
                "instructions": "PCR van dispatched for site inspection and incident recording."
            })

        return {
            "status": "INCIDENT_CONFIRMED",
            "severity_level": severity,
            "headline": headline,
            "incident_type": incident_type,
            "vehicles_involved": vehicles_involved,
            "fire_detected": fire_detected,
            "severity_score": severity_score,
            "cctv_info": cam,
            "facilities": facilities,
            "dispatch_orders": dispatch_orders
        }
