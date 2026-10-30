"""
Unit Tests for Emergency Triage & Intelligent Dispatch Logic
Verifies:
- Distance calculation accuracy (Unit I syllabus)
- Resource waste prevention (Truck rollover doesn't dispatch fire brigade)
- Bus Mass Casualty (MCI) scaling
- Normal traffic false-alarm rejection
"""

import unittest
import os
from core.triage import EmergencyTriageEngine, haversine_distance_km

class TestEmergencyTriage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db_path = os.path.join(os.path.dirname(__file__), "..", "data", "emergency_stations.json")
        cls.triage = EmergencyTriageEngine(db_path)
        cls.cctv_id = "CAM-NH48-042"

    def test_haversine_distance(self):
        # Distance between two nearby coordinates should be reasonable (~1 to 3 km)
        d = haversine_distance_km(28.3852, 76.9921, 28.3980, 77.0050)
        self.assertGreater(d, 1.0)
        self.assertLess(d, 3.5)

    def test_normal_traffic_no_dispatch(self):
        result = self.triage.evaluate_incident(
            camera_id=self.cctv_id,
            incident_detected=False,
            incident_type="NORMAL",
            vehicles_involved=["car", "car"]
        )
        self.assertEqual(result["status"], "NORMAL")
        self.assertEqual(len(result["dispatch_orders"]), 0)

    def test_bus_mass_casualty_protocol(self):
        result = self.triage.evaluate_incident(
            camera_id=self.cctv_id,
            incident_detected=True,
            incident_type="COLLISION",
            vehicles_involved=["bus", "car"]
        )
        self.assertEqual(result["severity_level"], "LEVEL_1_MASS_CASUALTY_INCIDENT")
        services = [o["service"] for o in result["dispatch_orders"]]
        self.assertIn("AMBULANCE_FLEET", services)
        self.assertIn("FIRE_RESCUE_CUTTER", services)
        self.assertIn("HIGHWAY_POLICE", services)

        # Verify multi-ambulance request
        amb_order = next(o for o in result["dispatch_orders"] if o["service"] == "AMBULANCE_FLEET")
        self.assertGreaterEqual(amb_order["units_requested"], 3)

    def test_truck_rollover_resource_saving(self):
        """Verify Fire Brigade is NOT dispatched for a non-fire truck rollover"""
        result = self.triage.evaluate_incident(
            camera_id=self.cctv_id,
            incident_detected=True,
            incident_type="ROLLOVER",
            vehicles_involved=["truck"],
            fire_detected=False
        )
        self.assertEqual(result["severity_level"], "LEVEL_2_ROLLOVER_OBSTRUCTION")
        services = [o["service"] for o in result["dispatch_orders"]]
        self.assertIn("HIGHWAY_PATROL", services)
        self.assertIn("HEAVY_TOW_CRANE", services)
        # CRITICAL ASSERTION: Fire brigade should NOT be dispatched
        self.assertNotIn("FIRE_BRIGADE", services)
        self.assertNotIn("FIRE_RESCUE_CUTTER", services)

    def test_car_collision_dispatch(self):
        result = self.triage.evaluate_incident(
            camera_id=self.cctv_id,
            incident_detected=True,
            incident_type="COLLISION",
            vehicles_involved=["car", "car"],
            fire_detected=False
        )
        self.assertEqual(result["severity_level"], "LEVEL_2_SEVERE_COLLISION")
        services = [o["service"] for o in result["dispatch_orders"]]
        self.assertIn("TRAUMA_AMBULANCE", services)
        self.assertIn("POLICE_PATROL", services)
        self.assertNotIn("FIRE_BRIGADE", services)

    def test_fire_hazard_dispatch(self):
        result = self.triage.evaluate_incident(
            camera_id=self.cctv_id,
            incident_detected=True,
            incident_type="COLLISION",
            vehicles_involved=["car"],
            fire_detected=True
        )
        self.assertEqual(result["severity_level"], "LEVEL_1_FIRE_HAZARD")
        services = [o["service"] for o in result["dispatch_orders"]]
        self.assertIn("FIRE_BRIGADE", services)


if __name__ == "__main__":
    unittest.main()
