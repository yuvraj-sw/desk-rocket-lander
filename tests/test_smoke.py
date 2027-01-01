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

import numpy as np  # noqa: E402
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
        self.assertEqual(rocket["y"], 215.0)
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

        # The display art is richer than the CV art, so allow a wider box here.
        # The exact lock check is test_cv_tracker_locks_pad_and_rocket above.
        pad_x, rocket_pos, _ = main.detect_pad_and_rocket_cv(screen)
        self.assertIsNotNone(pad_x)
        self.assertIsNotNone(rocket_pos)
        self.assertAlmostEqual(pad_x, main.PAD_X, delta=4.0)
        self.assertAlmostEqual(rocket_pos[0], 360.0, delta=16.0)
        self.assertAlmostEqual(rocket_pos[1], 300.0, delta=50.0)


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


class CameraModeTests(unittest.TestCase):
    def _desk_frame(self):
        # 640x480 desk-like frame (BGR) with a green marker and a white card.
        frame = np.full((480, 640, 3), 96, dtype=np.uint8)
        frame[400:414, 290:350] = (124, 214, 62)   # green marker (BGR)
        return frame

    def test_fit_frame_letterbox_4_3(self):
        canvas = main.fit_frame_to_screen(self._desk_frame())
        self.assertEqual(canvas.shape, (main.HEIGHT, main.WIDTH, 3))
        self.assertEqual(int(canvas[10, 10, 0]), 96)
        self.assertEqual(int(canvas[580, 780, 0]), 96)

    def test_fit_frame_letterbox_wide(self):
        wide = np.zeros((360, 1280, 3), dtype=np.uint8)
        wide[:, :] = (10, 20, 30)
        canvas = main.fit_frame_to_screen(wide)
        self.assertEqual(canvas.shape, (main.HEIGHT, main.WIDTH, 3))
        # 1280x360 -> 800x225 centered: rows 0..187 and 413..599 are black bars
        self.assertEqual(int(canvas[10, 400, 0]), 0)
        self.assertEqual(int(canvas[300, 400, 0]), 10)
        self.assertEqual(int(canvas[590, 400, 0]), 0)

    def test_marker_locked_from_camera_frame(self):
        canvas = main.fit_frame_to_screen(self._desk_frame())
        marker_x = main.detect_marker_x(canvas)
        self.assertIsNotNone(marker_x)
        # Marker center is at 320 of 640 -> maps to 400 on the 800 px canvas.
        self.assertAlmostEqual(marker_x, 400.0, delta=3.0)

    def test_marker_none_without_green(self):
        frame = np.full((480, 640, 3), 96, dtype=np.uint8)
        self.assertIsNone(main.detect_marker_x(main.fit_frame_to_screen(frame)))

    def test_camera_pipeline_locks_marker_and_rocket(self):
        canvas = main.fit_frame_to_screen(self._desk_frame())
        surf = main.bgr_to_surface(canvas)
        rocket = main.reset_rocket(randomize=False)
        rocket["x"], rocket["y"] = 300.0, 260.0
        rocket["angle"] = 0.0
        main.draw_lander(surf, rocket, 0.0)
        pad_x, rocket_pos, _ = main.detect_pad_and_rocket_cv(surf)
        self.assertIsNotNone(pad_x)
        self.assertIsNotNone(rocket_pos)
        self.assertAlmostEqual(pad_x, 400.0, delta=4.0)
        self.assertAlmostEqual(rocket_pos[0], 300.0, delta=6.0)
        self.assertAlmostEqual(rocket_pos[1], 260.0, delta=6.0)

    def test_camera_feed_without_device_returns_none(self):
        feed = main.CameraFeed.__new__(main.CameraFeed)
        feed.cap = None
        self.assertFalse(feed.is_open())
        self.assertIsNone(feed.read())
        feed.close()
        self.assertFalse(feed.is_open())


def test_no_camera_feed_parse():
    assert main._parse_camera_source("0") == 0
    assert main._parse_camera_source("demo.mp4") == "demo.mp4"


class TrajectoryTests(unittest.TestCase):
    def test_deviation_zero_on_path(self):
        path = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]
        pts = [(10.0, 0.0), (50.0, 0.0), (100.0, 50.0)]
        mean, worst, n = main.polyline_deviation(pts, path)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(mean, 0.0, places=6)
        self.assertAlmostEqual(worst, 0.0, places=6)

    def test_deviation_measures_distance(self):
        path = [(0.0, 0.0), (100.0, 0.0)]
        pts = [(50.0, 10.0), (50.0, -10.0)]
        mean, worst, n = main.polyline_deviation(pts, path)
        self.assertAlmostEqual(mean, 10.0, places=6)
        self.assertAlmostEqual(worst, 10.0, places=6)

    def test_deviation_empty_inputs(self):
        self.assertEqual(main.polyline_deviation([], [(0, 0), (1, 1)]), (0.0, 0.0, 0))
        self.assertEqual(main.polyline_deviation([(1, 1)], [(0, 0)]), (0.0, 0.0, 0))

    def test_trail_pixels_detected(self):
        surf = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        surf.fill((20, 22, 30))
        pygame.draw.line(surf, (28, 58, 92), (100, 200), (300, 400), 4)
        pygame.draw.line(surf, main.TRAIL_COLOR, (100, 200), (300, 400), 2)
        pts = main.detect_trail_points(surf)
        self.assertGreater(len(pts), 10)
        for px, py in pts:
            # Every detected point is close to the drawn blue line.
            d = main._point_segment_dist(px, py, 100, 200, 300, 400)
            self.assertLess(d, 6.0)

    def test_trail_none_on_dark_frame(self):
        surf = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        surf.fill((20, 22, 30))
        self.assertEqual(main.detect_trail_points(surf), [])


class RenderTests(unittest.TestCase):
    def test_rocket_sprite_built_once(self):
        sprite = main._build_rocket_sprite()
        self.assertEqual(sprite.get_flags() & pygame.SRCALPHA, pygame.SRCALPHA)
        self.assertGreater(sprite.get_width(), 100)

    def test_smoke_spawns_and_fades(self):
        main._SMOKE.clear()
        rocket = main.reset_rocket(randomize=False)
        rocket["x"], rocket["y"] = main.PAD_X, main.GROUND_Y - main.ROCKET_HALF_HEIGHT - 40.0
        for _ in range(10):
            main.update_smoke(rocket, 0.8)
        self.assertGreater(len(main._SMOKE), 0)
        surf = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        surf.fill((0, 0, 0))
        main.draw_smoke(surf)
        self.assertNotEqual(surf.get_at((int(rocket["x"]), main.GROUND_Y - 20))[:3], (0, 0, 0))
        for _ in range(150):
            main.update_smoke(rocket, 0.0)
        self.assertEqual(len(main._SMOKE), 0)

    def test_real_rocket_and_route_render(self):
        surf = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        surf.fill((10, 12, 20))
        rocket = main.reset_rocket(randomize=False)
        rocket["x"], rocket["y"] = 300.0, 260.0
        main.draw_route(surf, [(320, 200), (380, 420)], (300, 260), (main.PAD_X, main.GROUND_Y - 25))
        main.draw_target_crosshair(surf, main.PAD_X, main.PAD_TOP_Y)
        main.draw_rocket_real(surf, rocket, 0.7, False, 1000)
        self.assertNotEqual(surf.get_at((300, 260))[:3], (10, 12, 20))
        self.assertNotEqual(surf.get_at((320, 200))[:3], (10, 12, 20))

    def test_camera_scene_and_counter_badge_render(self):
        canvas = main.fit_frame_to_screen(np.full((480, 640, 3), 96, dtype=np.uint8))
        cam = main.bgr_to_surface(canvas)
        surf = pygame.Surface((main.WIDTH, main.HEIGHT)).convert()
        rocket = main.reset_rocket(randomize=False)
        rocket["x"], rocket["y"] = 300.0, 260.0
        main.draw_camera_scene(surf, cam, rocket, 0.4, True, 2000, [(340, 300)], 400.0, (300, 260))
        main.draw_counter_badge(surf, pygame.font.SysFont("monospace", 12), 60, 56)
        self.assertEqual(surf.get_at((5, 5))[:3], (96, 96, 96))
        self.assertNotEqual(surf.get_at((30, 430))[:3], (96, 96, 96))


if __name__ == "__main__":
    unittest.main()
