import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_logic import (  # noqa: E402
    Detection,
    HysteresisAlert,
    VideoTrafficState,
    evaluate_single_frame,
)


class TrafficLogicTests(unittest.TestCase):
    def test_pcu_and_congestion_levels(self):
        d_clear = evaluate_single_frame([
            Detection(2, "Car", 0.9, (0, 0, 10, 10)),
            Detection(3, "Motorcycle", 0.8, (10, 10, 20, 20)),
        ])
        self.assertEqual(d_clear.total_vehicles, 2)
        self.assertAlmostEqual(d_clear.pcu_load, 1.5)
        self.assertEqual(d_clear.traffic_status, "THONG THOANG")
        self.assertFalse(d_clear.congestion_alert)

        d_congested = evaluate_single_frame([
            Detection(1, "Bus", 0.9, (0, 0, 10, 10)),
            Detection(4, "Truck", 0.9, (0, 0, 10, 10)),
            Detection(2, "Car", 0.9, (0, 0, 10, 10)),
            Detection(2, "Car", 0.9, (0, 0, 10, 10)),
            Detection(2, "Car", 0.9, (0, 0, 10, 10)),
        ])
        self.assertAlmostEqual(d_congested.pcu_load, 8.0)
        self.assertEqual(d_congested.traffic_status, "UN TAC")
        self.assertTrue(d_congested.congestion_alert)

    def test_hysteresis_blocks_single_frame_flicker(self):
        h = HysteresisAlert(n_on=3, m_off=4)
        # Single-frame spike should NOT trigger alert
        self.assertFalse(h.update(True))
        self.assertFalse(h.update(False))
        # 3 consecutive Trues SHOULD trigger alert
        self.assertFalse(h.update(True))
        self.assertFalse(h.update(True))
        self.assertTrue(h.update(True))
        # Brief 2-frame dropout should NOT turn alert off
        self.assertTrue(h.update(False))
        self.assertTrue(h.update(False))
        self.assertTrue(h.update(True))
        # 4 consecutive Falses SHOULD turn alert off
        for _ in range(3):
            self.assertTrue(h.update(False))
        self.assertFalse(h.update(False))

    def test_video_state_tracks_unique_ids_and_ambulance_alert(self):
        state = VideoTrafficState()
        amb_det = [Detection(0, "Ambulance", 0.85, (0, 0, 50, 50), track_id=7)]
        r1 = state.step(amb_det)
        self.assertFalse(r1.ambulance_alert)  # needs n_on=2 consecutive frames
        r2 = state.step(amb_det)
        self.assertTrue(r2.ambulance_alert)
        self.assertEqual(state.unique_ids_by_class["Ambulance"], {7})


if __name__ == "__main__":
    unittest.main()
