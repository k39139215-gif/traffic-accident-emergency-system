import unittest

class TestTriageClassification(unittest.TestCase):
    def calculate_severity(self, delta_v_kmh, iou, rollover=False):
        score = 0
        if delta_v_kmh >= 40:
            score += 50
        elif delta_v_kmh >= 20:
            score += 30
        else:
            score += 10
            
        if iou >= 0.4:
            score += 35
        elif iou >= 0.2:
            score += 20
            
        if rollover:
            score += 25
            
        return min(score, 100)

    def test_critical_high_impact_collision(self):
        score = self.calculate_severity(delta_v_kmh=52, iou=0.48, rollover=True)
        self.assertGreaterEqual(score, 85)

    def test_minor_bumper_tap(self):
        score = self.calculate_severity(delta_v_kmh=12, iou=0.15, rollover=False)
        self.assertLess(score, 50)

    def test_moderate_sideswipe(self):
        score = self.calculate_severity(delta_v_kmh=28, iou=0.32, rollover=False)
        self.assertTrue(50 <= score < 85)

if __name__ == '__main__':
    unittest.main()
