"""Headless smoke tests for Desk Rocket Lander.

Run from the project root:
    python -m unittest discover -s tests -v

The tests set SDL to the dummy video driver, so no window opens.
"""

import csv
import os
import sys
import tempfile
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pygame  # noqa: E402

import analyze_log  # noqa: E402
import main  # noqa: E402


def setUpModule():
    pygame.init()
    pygame.display.set_mode((main.WIDTH, main.HEIGHT))


def tearDownModule():
    pygame.quit()


class PIDTests(unittest.TestCase):
    def test_proportional_output_and_clamp(self):
        pid = main.PID(kp=2.0, ki=0.0, kd=0.0, min_out=-1.0, max_out=1.0)
        self.assertAlmostEqual(pid.update(0.25, 1.0 / 60.0), 0.5, places=6)
        self.assertEqual(pid.update(5.0, 1.0 / 60.0), 1.0)
        self.assertEqual(pid.update(-5.0, 1.0 / 60.0), -1.0)

    def test_integral_is_clamped_and_reset(self):
        pid = main.PID(kp=0.0, ki=1.0, kd=0.0, min_out=-1e9, max_out=1e9)
        for _ in range(10000):
            pid.update(1.0, 1.0)
        self.assertAlmostEqual(pid.integral, 100.0, places=6)
        pid.reset()
        self.assertEqual(pid.integral, 0.0)
        self.assertIsNone(pid.prev_error)


class KalmanTests(unittest.TestCase):
    def test_position_converges_to_constant_measurement(self):
        kf = main.AxisKalman1D(0.0, 0.0, process_noise=14.0, meas_noise=6.0)
        for _ in range(300):
            kf.predict(0.0, main.DT)
            kf.update(100.0)
        self.assertAlmostEqual(kf.pos, 100.0, delta=1.0)
        self.assertLess(abs(kf.vel), 2.0)

    def test_velocity_is_clamped(self):
        kf = main.AxisKalman1D(0.0, 0.0)
        for _ in range(500):
            kf.predict(5000.0, main.DT)
        self.assertLessEqual(abs(kf.vel), 350.0)


class RocketResetTests(unittest.TestCase):
    def test_fixed_start_state(self):
        rocket = main.reset_rocket(randomize=False)
        self.assertEqual(rocket["x"], main.WIDTH // 2 - 120)
        self.assertEqual(rocket["y"], 165.0)
        self.assertEqual(rocket["vx"], 0.0)
        self.assertEqual(rocket["vy"], 0.0)
        self.assertEqual(rocket["angle"], 0.0)
        self.assertEqual(rocket["status"], "FLYING")
        self.assertEqual(rocket["go_arounds"], 0)
        self.assertEqual(len(rocket["trail"]), 1)


class VisionTests(unittest.TestCase):
    def test_cv_tracker_locks_pad_and_rocket(self):
        screen = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        stars = main.make_starfield()
        rocket = main.reset_rocket(randomize=False)
        rocket["x"], rocket["y"] = 300.0, 260.0
        rocket["angle"] = 0.0

        main.draw_background(screen, stars, 0.0, False)
        main.draw_pad(screen)
        main.draw_lander(screen, rocket, 0.0)

        pad_x, rocket_pos, _ = main.detect_pad_and_rocket_cv(screen)
        self.assertIsNotNone(pad_x, "pad was not detected")
        self.assertIsNotNone(rocket_pos, "rocket was not detected")
        self.assertAlmostEqual(pad_x, main.PAD_X, delta=3.0)
        self.assertAlmostEqual(rocket_pos[0], 300.0, delta=6.0)
        self.assertAlmostEqual(rocket_pos[1], 260.0, delta=6.0)

    def test_hud_does_not_break_tracking(self):
        screen = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        stars = main.make_starfield()
        rocket = main.reset_rocket(randomize=False)
        rocket["x"], rocket["y"] = 360.0, 300.0
        rocket["angle"] = 0.1

        main.hd_scene(screen, stars, rocket, 0.6, False, 0.0, False)
        font = pygame.font.SysFont("monospace", 14)
        font_small = pygame.font.SysFont("monospace", 12)
        main.hd_hud(screen, font, font_small, ["a", "b", "c", "d", "e"], [main.WHITE] * 5)
        main.hd_telemetry(screen, font_small, rocket, 0.6, False)

        pad_x, rocket_pos, _ = main.detect_pad_and_rocket_cv(screen)
        self.assertIsNotNone(pad_x)
        self.assertIsNotNone(rocket_pos)
        self.assertAlmostEqual(pad_x, main.PAD_X, delta=4.0)
        self.assertAlmostEqual(rocket_pos[0], 360.0, delta=8.0)
        self.assertAlmostEqual(rocket_pos[1], 300.0, delta=8.0)


class FlightLogTests(unittest.TestCase):
    def _row(self, **overrides):
        row = {
            "flight": 1,
            "status": "LANDED",
            "go_arounds": 0,
            "autopilot": 1,
            "vision_guidance": 1,
            "estimator": 1,
            "wind_enabled": 1,
            "sensor_noise": 0,
            "final_dx_from_pad": -2.5,
            "final_vx": 1.0,
            "final_vy": 19.5,
            "final_angle_deg": 3.4,
            "max_abs_wind_ax": 65.6,
        }
        row.update(overrides)
        return row

    def test_log_writes_header_then_rows(self):
        old_path = main.LOG_PATH
        with tempfile.TemporaryDirectory() as tmp:
            main.LOG_PATH = os.path.join(tmp, "flight_log.csv")
            try:
                main.append_flight_log(self._row())
                main.append_flight_log(self._row(flight=2, status="CRASHED", go_arounds=2))
                with open(main.LOG_PATH, newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["go_arounds"], "0")
                self.assertEqual(rows[1]["status"], "CRASHED")
                self.assertEqual(rows[1]["go_arounds"], "2")
            finally:
                main.LOG_PATH = old_path

    def test_analyzer_summary(self):
        rows = [self._row(), self._row(flight=2, status="CRASHED", final_dx_from_pad=-10.0)]
        stats = analyze_log.summarize_rows(rows)
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["landed"], 1)
        self.assertEqual(stats["crashed"], 1)
        self.assertAlmostEqual(stats["win_rate"], 50.0)
        self.assertAlmostEqual(stats["avg_dx"], 6.25)
        self.assertIsNone(analyze_log.summarize_rows([]))


if __name__ == "__main__":
    unittest.main()
