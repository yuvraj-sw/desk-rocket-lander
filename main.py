import csv
import math
import os
import random
import cv2
import numpy as np
import pygame

# --- 1. Window & Simulation Settings ---
WIDTH, HEIGHT = 800, 600
FPS = 60
DT = 1.0 / FPS
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flight_log.csv")

# Physics constants (pixels per second squared)
GRAVITY = 220.0
MAIN_THRUST = 500.0
TURN_SPEED = 2.6  # radians per second

# Rocket & landing pad geometry
ROCKET_HALF_HEIGHT = 65.0
ROCKET_HEIGHT = ROCKET_HALF_HEIGHT * 2.0
GROUND_Y = HEIGHT - 60
PAD_TOP_Y = GROUND_Y - 7
PAD_WIDTH = 140
PAD_X = WIDTH // 2
PAD_MIN_Y = 360  # highest placeable deck: leaves room for the rocket to start above it
GO_AROUND_GAP = 30.0

# Colors
BG_TOP = (12, 16, 26)
BG_BOTTOM = (20, 27, 42)
GRID_COLOR = (28, 36, 54)
WHITE = (242, 245, 250)
SILVER = (175, 186, 204)
ACCENT_BLUE = (75, 165, 255)
GROUND_COLOR = (52, 60, 76)
GROUND_TOP = (86, 98, 120)
PAD_COLOR = (65, 215, 125)
PAD_DARK = (32, 125, 72)
FLAME_OUTER = (255, 130, 30)
FLAME_INNER = (255, 235, 120)
TRAIL_COLOR = (90, 175, 245)
RED = (245, 95, 95)
CYAN = (90, 215, 245)
AMBER = (250, 185, 60)
MAGENTA = (225, 125, 255)
LIME = (155, 235, 110)

# Pseudo-3D palette (rendering only)
HULL_LIT = (250, 252, 254)
HULL_MID = (232, 237, 244)
HULL_SHADE = (203, 212, 226)
HULL_EDGE = (150, 163, 184)
NOZZLE_DARK = (58, 66, 82)
NOZZLE_LIGHT = (108, 120, 140)
GLASS = (36, 60, 92)
GLASS_HL = (130, 195, 255)
PANEL_BG = (9, 14, 24)
PANEL_EDGE = (52, 72, 104)
PAD_FACE = (62, 214, 124)
PAD_BEVEL = (122, 248, 168)
PAD_RIM = (40, 140, 82)
PAD_STRIPE = (26, 96, 58)
PAD_LIGHT = (150, 252, 186)

class PID:
    def __init__(self, kp, ki, kd, min_out=-1.0, max_out=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_out = min_out
        self.max_out = max_out
        self.integral = 0.0
        self.prev_error = None

    def reset(self):
        self.integral = 0.0
        self.prev_error = None

    def update(self, error, dt):
        p = self.kp * error

        self.integral += error * dt
        self.integral = max(-100.0, min(100.0, self.integral))
        i = self.ki * self.integral

        if self.prev_error is None:
            d = 0.0
        else:
            d = self.kd * (error - self.prev_error) / dt
        self.prev_error = error

        output = p + i + d
        return max(self.min_out, min(self.max_out, output))


class AxisKalman1D:
    """Lightweight 1D constant-acceleration Kalman filter for [pos, vel]."""

    def __init__(self, pos_init, vel_init=0.0, process_noise=14.0, meas_noise=6.0):
        self.x = np.array([[float(pos_init)], [float(vel_init)]], dtype=float)
        self.P = np.diag([25.0, 25.0]).astype(float)
        self.q = float(process_noise)
        self.r = float(meas_noise)

    def reset(self, pos_init, vel_init=0.0):
        self.x = np.array([[float(pos_init)], [float(vel_init)]], dtype=float)
        self.P = np.diag([25.0, 25.0]).astype(float)

    def predict(self, accel, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
        B = np.array([[0.5 * dt * dt], [dt]], dtype=float)
        self.x = F @ self.x + B * float(accel)
        self.x[1, 0] = max(-350.0, min(350.0, self.x[1, 0]))

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = self.q * np.array([[0.25 * dt4, 0.5 * dt3], [0.5 * dt3, dt2]], dtype=float)
        self.P = F @ self.P @ F.T + Q

    def update(self, meas_pos, meas_noise_override=None):
        r_val = self.r if meas_noise_override is None else float(meas_noise_override)
        H = np.array([[1.0, 0.0]], dtype=float)
        y = float(meas_pos) - float((H @ self.x)[0, 0])
        S = float((H @ self.P @ H.T)[0, 0]) + r_val
        K = (self.P @ H.T) / S
        self.x = self.x + K * y
        self.x[1, 0] = max(-350.0, min(350.0, self.x[1, 0]))
        I = np.eye(2, dtype=float)
        self.P = (I - K @ H) @ self.P

    @property
    def pos(self):
        return float(self.x[0, 0])

    @property
    def vel(self):
        return float(self.x[1, 0])


def append_flight_log(row_dict):
    file_exists = os.path.exists(LOG_PATH)
    fieldnames = [
        "flight",
        "status",
        "go_arounds",
        "autopilot",
        "vision_guidance",
        "estimator",
        "wind_enabled",
        "sensor_noise",
        "final_dx_from_pad",
        "final_vx",
        "final_vy",
        "final_angle_deg",
        "max_abs_wind_ax",
    ]
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def make_starfield(count=45, seed=42):
    rng = random.Random(seed)
    stars = []
    for _ in range(count):
        sx = rng.randint(15, WIDTH - 15)
        sy = rng.randint(145, GROUND_Y - 30)
        radius = rng.choice([1, 1, 2])
        brightness = rng.randint(110, 215)
        stars.append((sx, sy, radius, brightness))
    return stars


# --- 2. Cached visual helpers (no simulation state) ---
PAD_CACHE_TOP = GROUND_Y - 60
_BG_CACHE = {"key": None, "surf": None}
_PAD_CACHE = None
_SHADOW_CACHE = None
_EMBERS = []
_VIS_RNG = random.Random(1337)


def _lerp_color(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _build_background(stars):
    surf = pygame.Surface((WIDTH, HEIGHT)).convert()

    # Deep-space gradient with a lifted horizon haze
    for y in range(0, GROUND_Y, 2):
        t = y / max(1, GROUND_Y)
        t2 = t * t
        col = _lerp_color(BG_TOP, BG_BOTTOM, t2)
        haze = max(0.0, (t - 0.70) / 0.30)
        col = (
            min(255, int(col[0] + 18 * haze)),
            min(255, int(col[1] + 34 * haze)),
            min(255, int(col[2] + 54 * haze)),
        )
        pygame.draw.rect(surf, col, (0, y, WIDTH, 2))

    # Soft nebula bands (drawn once on a small alpha overlay)
    nebula = pygame.Surface((WIDTH, GROUND_Y), pygame.SRCALPHA)
    for cx, cy, rw, rh, col in (
        (150, 120, 260, 110, (30, 62, 110, 22)),
        (620, 200, 300, 130, (58, 40, 100, 18)),
        (400, 90, 380, 80, (26, 70, 96, 16)),
    ):
        pygame.draw.ellipse(nebula, col, (cx - rw // 2, cy - rh // 2, rw, rh))
    surf.blit(nebula, (0, 0))

    # Depth-layered perspective grid
    horizon_y = 150
    vp_x = WIDTH // 2
    for i in range(1, 15):
        k = i / 14.0
        y = horizon_y + int((GROUND_Y - horizon_y) * (k ** 1.9))
        fade = 0.30 + 0.70 * k
        col = (int(10 + 20 * fade), int(16 + 30 * fade), int(28 + 46 * fade))
        pygame.draw.line(surf, col, (0, y), (WIDTH, y), 1)
    for i in range(-12, 13):
        bx = vp_x + i * 78
        fade = max(0.15, 1.0 - abs(i) / 15.0)
        col = (int(10 + 20 * fade), int(16 + 30 * fade), int(28 + 46 * fade))
        pygame.draw.line(surf, col, (vp_x, horizon_y), (bx, GROUND_Y), 1)

    # Horizon accent line
    pygame.draw.line(surf, (44, 84, 122), (0, horizon_y), (WIDTH, horizon_y), 1)

    # Stars in three depth layers (all small, dim enough for the CV mask)
    for sx, sy, radius, brightness in stars:
        if radius <= 1:
            c = (max(40, brightness - 30), max(46, brightness - 20), min(255, brightness + 20))
            pygame.draw.circle(surf, c, (sx, sy), 1)
        elif brightness < 170:
            c = (brightness - 20, brightness - 8, brightness + 14)
            pygame.draw.circle(surf, c, (sx, sy), 1)
        else:
            c = (brightness, min(255, brightness + 8), min(255, brightness + 22))
            pygame.draw.circle(surf, c, (sx, sy), 2)
            glint = (max(60, brightness - 80), max(70, brightness - 70), min(255, brightness))
            pygame.draw.line(surf, glint, (sx - 4, sy), (sx + 4, sy), 1)
            pygame.draw.line(surf, glint, (sx, sy - 4), (sx, sy + 4), 1)

    return surf


def _build_pad_surface():
    surf_h = HEIGHT - PAD_CACHE_TOP
    surf = pygame.Surface((WIDTH, surf_h), pygame.SRCALPHA)
    oy = PAD_CACHE_TOP

    def ly(world_y):
        return int(world_y - oy)

    # Ground slab with depth gradient
    g_top = ly(GROUND_Y)
    for row in range(0, HEIGHT - GROUND_Y, 4):
        t = row / max(1, HEIGHT - GROUND_Y)
        col = _lerp_color(GROUND_COLOR, (22, 27, 38), t)
        pygame.draw.rect(surf, col, (0, g_top + row, WIDTH, 4))

    # Ground strata (depth cues)
    for row_y, col in ((g_top + 10, (44, 52, 68)), (g_top + 22, (40, 47, 62)), (g_top + 38, (36, 43, 56))):
        pygame.draw.line(surf, col, (0, row_y), (WIDTH, row_y), 1)

    # Horizon edge bevel
    pygame.draw.line(surf, (104, 122, 152), (0, g_top), (WIDTH, g_top), 2)
    pygame.draw.line(surf, (30, 58, 86), (0, g_top + 2), (WIDTH, g_top + 2), 1)

    pad_left = PAD_X - PAD_WIDTH // 2
    pad_right = PAD_X + PAD_WIDTH // 2
    top_y = ly(PAD_TOP_Y) - 6      # back edge of the pad deck
    front_y = top_y + 9            # front edge of the pad deck
    face_bottom = front_y + 10     # bottom of the extruded front face
    inset = 10

    # Ground shadow under the pad
    shadow = pygame.Surface((300, 40), pygame.SRCALPHA)
    for i in range(8, 0, -1):
        w = int(300 * i / 8)
        h = int(40 * i / 8)
        alpha = 12 + (8 - i) * 12
        pygame.draw.ellipse(shadow, (4, 8, 14, alpha), ((300 - w) // 2, (40 - h) // 2, w, h))
    surf.blit(shadow, (PAD_X - 150, face_bottom - 20))

    # Extrusion side bevels
    pygame.draw.polygon(
        surf,
        PAD_RIM,
        [(pad_left - 3, front_y - 1), (pad_left, front_y), (pad_left + 8, face_bottom), (pad_left - 2, face_bottom - 2)],
    )
    pygame.draw.polygon(
        surf,
        PAD_STRIPE,
        [(pad_right + 3, front_y - 1), (pad_right, front_y), (pad_right - 8, face_bottom), (pad_right + 2, face_bottom - 2)],
    )

    # Front face
    pygame.draw.polygon(
        surf,
        PAD_DARK,
        [(pad_left, front_y), (pad_right, front_y), (pad_right - 8, face_bottom), (pad_left + 8, face_bottom)],
    )

    # Hazard stripes on front face
    for sx in range(pad_left + 14, pad_right - 10, 22):
        pygame.draw.line(
            surf,
            PAD_STRIPE,
            (sx, front_y + 1),
            (sx - 4, face_bottom - 1),
            4,
        )
    pygame.draw.line(surf, PAD_RIM, (pad_left + 1, front_y), (pad_right - 1, front_y), 2)
    pygame.draw.line(surf, (20, 84, 50), (pad_left + 9, face_bottom - 1), (pad_right - 9, face_bottom - 1), 2)

    # Deck top with perspective taper
    deck = [(pad_left + inset, top_y), (pad_right - inset, top_y), (pad_right, front_y), (pad_left, front_y)]
    pygame.draw.polygon(surf, PAD_FACE, deck)
    pygame.draw.line(surf, PAD_BEVEL, (pad_left + inset, top_y), (pad_right - inset, top_y), 2)
    pygame.draw.line(surf, PAD_RIM, (pad_left, front_y), (pad_right, front_y), 2)

    # Inner deck border
    inner = [
        (pad_left + inset + 8, top_y + 3),
        (pad_right - inset - 8, top_y + 3),
        (pad_right - 9, front_y - 3),
        (pad_left + 9, front_y - 3),
    ]
    pygame.draw.polygon(surf, PAD_RIM, inner, 1)

    # Center line and chevron markings
    pygame.draw.line(surf, CYAN, (PAD_X, top_y + 2), (PAD_X, front_y - 2), 2)
    for cy_off, half in ((top_y + 5, 16), (top_y + 8, 10)):
        pygame.draw.line(surf, (150, 240, 250), (PAD_X - half, cy_off), (PAD_X, cy_off + 2), 1)
        pygame.draw.line(surf, (150, 240, 250), (PAD_X + half, cy_off), (PAD_X, cy_off + 2), 1)

    # Deck edge lights
    for lx in (pad_left + 16, pad_right - 16):
        pygame.draw.circle(surf, PAD_LIGHT, (lx, front_y - 3), 2)
    for lx in (pad_left + 22, pad_right - 22):
        pygame.draw.circle(surf, PAD_LIGHT, (lx, top_y + 2), 1)

    return surf


def _get_shadow():
    global _SHADOW_CACHE
    if _SHADOW_CACHE is None:
        s = pygame.Surface((160, 28), pygame.SRCALPHA)
        for i in range(6, 0, -1):
            w = int(160 * i / 6)
            h = int(28 * i / 6)
            alpha = 10 + (6 - i) * 14
            pygame.draw.ellipse(s, (4, 8, 14, alpha), ((160 - w) // 2, (28 - h) // 2, w, h))
        _SHADOW_CACHE = s
    return _SHADOW_CACHE


def draw_background(screen, stars, wind_ax, wind_enabled):
    key = id(stars)
    if _BG_CACHE["key"] != key:
        _BG_CACHE["key"] = key
        _BG_CACHE["surf"] = _build_background(stars)
    screen.blit(_BG_CACHE["surf"], (0, 0))

    if wind_enabled and abs(wind_ax) > 1.0:
        direction = 1 if wind_ax > 0 else -1
        ticks = pygame.time.get_ticks() * 0.001
        strength = max(0.35, min(1.0, abs(wind_ax) / 155.0))
        span = int(110 + 90 * strength)
        for row_idx, wy in enumerate([190, 260, 330, 400, 470]):
            depth = 0.45 + 0.55 * (row_idx / 4.0)
            base_x = ((ticks * direction * (150 + 90 * strength) + row_idx * 197) % (WIDTH + 260)) - 130
            col = (int(40 + 22 * depth), int(60 + 30 * depth), int(92 + 44 * depth))
            pygame.draw.line(screen, col, (base_x, wy), (base_x + direction * int(span * depth), wy), 1)


def draw_pad(screen):
    global _PAD_CACHE
    if _PAD_CACHE is None:
        _PAD_CACHE = _build_pad_surface()
    screen.blit(_PAD_CACHE, (0, PAD_CACHE_TOP))


def draw_lander(screen, rocket, thrust_cmd, go_around_active=False):
    """Tracker-only view of the rocket: a solid white PSLV silhouette."""
    cx, cy, a = rocket["x"], rocket["y"], rocket["angle"]
    cos_a, sin_a = math.cos(a), math.sin(a)

    def rot(px, py):
        return (cx + px * cos_a - py * sin_a, cy + px * sin_a + py * cos_a)

    right = [(0, -65), (7, -55), (10, -44), (10, -28), (8, -23), (8, 18), (15, 26), (15, 58), (7, 65)]
    outline = right + [(-x, y) for x, y in reversed(right[1:])]
    pygame.draw.polygon(screen, WHITE, [rot(*p) for p in outline])


def detect_pad_and_rocket_cv(rgb_surface, near=None):
    rgb_arr = pygame.surfarray.array3d(rgb_surface)
    rgb_img = np.transpose(rgb_arr, (1, 0, 2))
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    lower_green = np.array([45, 75, 75])
    upper_green = np.array([88, 255, 255])
    green_mask = cv2.inRange(hsv_img, lower_green, upper_green)
    green_contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    pad_center_x = None
    if green_contours:
        largest_pad = max(green_contours, key=cv2.contourArea)
        if cv2.contourArea(largest_pad) > 100:
            x, y, w, h = cv2.boundingRect(largest_pad)
            pad_center_x = x + w / 2.0
            cv2.rectangle(bgr_img, (x, y), (x + w, y + h), (0, 255, 120), 2)
            cv2.circle(bgr_img, (int(pad_center_x), int(y + h / 2.0)), 4, (0, 255, 255), -1)

    lower_white = np.array([0, 0, 210])
    upper_white = np.array([180, 50, 255])
    white_mask = cv2.inRange(hsv_img, lower_white, upper_white)
    white_mask[0:145, 0:WIDTH] = 0

    if near is not None:  # camera scenes are cluttered: only search around the estimate
        nx, ny = int(near[0]), int(near[1])
        keep = np.zeros_like(white_mask)
        keep[max(0, ny - 90):max(0, ny + 90), max(0, nx - 60):max(0, nx + 60)] = 255
        white_mask = cv2.bitwise_and(white_mask, keep)

    white_contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rocket_pos = None
    if white_contours:
        candidates = [c for c in white_contours if 50 < cv2.contourArea(c) < 6000 and (near is None or 1800 < cv2.contourArea(c) < 3800)]
        if candidates:
            rocket_cnt = max(candidates, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(rocket_cnt)
            rocket_pos = (x + w / 2.0, y + h / 2.0)
            cv2.rectangle(bgr_img, (x, y), (x + w, y + h), (255, 130, 255), 2)
            cv2.circle(bgr_img, (int(rocket_pos[0]), int(rocket_pos[1])), 4, (255, 255, 0), -1)

    if pad_center_x is not None and rocket_pos is not None:
        cv2.line(
            bgr_img,
            (int(rocket_pos[0]), int(rocket_pos[1])),
            (int(pad_center_x), PAD_TOP_Y),
            (255, 255, 0),
            1,
        )

    return pad_center_x, rocket_pos, bgr_img


# --- 2b. Display renderer (screen only; the CV tracker never sees these pixels) ---
_HD = {}
HD_HORIZON = 392
HD_CYAN = (86, 214, 240)
HD_LINE = (44, 82, 122)
HD_DIM = (128, 156, 190)


def _hd_glow(radius, color):
    surf = pygame.Surface((radius * 2, radius * 2)).convert()
    for i in range(radius, 0, -2):
        k = (1.0 - i / radius) ** 1.6
        pygame.draw.circle(surf, tuple(int(c * k) for c in color), (radius, radius), i)
    return surf


def _hd_panel(w, h, cut=10):
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    shape = [(cut, 0), (w - 1, 0), (w - 1, h - cut - 1), (w - cut - 1, h - 1), (0, h - 1), (0, cut)]
    pygame.draw.polygon(surf, (8, 15, 28, 222), shape)
    pygame.draw.polygon(surf, (*HD_LINE, 230), shape, 1)
    pygame.draw.line(surf, HD_CYAN, (cut, 0), (cut + 54, 0), 2)
    pygame.draw.line(surf, HD_CYAN, (0, cut), (cut, 0), 2)
    pygame.draw.line(surf, HD_CYAN, (w - cut - 1, h - 1), (w - 1, h - cut - 1), 2)
    return surf


def _hd_build_background(stars):
    surf = pygame.Surface((WIDTH, HEIGHT)).convert()
    for y in range(0, GROUND_Y, 2):
        col = _lerp_color((5, 8, 18), (22, 40, 70), (y / GROUND_Y) ** 1.7)
        surf.fill(col, (0, y, WIDTH, 2))

    # Far star layer, then the original stars as the near layer
    rng = random.Random(7)
    for _ in range(170):
        v = rng.randint(55, 125)
        surf.set_at((rng.randrange(WIDTH), rng.randrange(HD_HORIZON)), (v, v + 8, v + 30))
    for sx, sy, radius, b in stars:
        if sy < HD_HORIZON:
            pygame.draw.circle(surf, (b - 10, b, min(255, b + 30)), (sx, sy), radius)

    # Two ridge layers give distance, then the perspective floor
    for seed, height, col in ((3, 46, (23, 37, 62)), (11, 26, (15, 25, 44))):
        r = random.Random(seed)
        pts = [(x, HD_HORIZON - r.randint(4, height)) for x in range(0, WIDTH + 50, 50)]
        pygame.draw.polygon(surf, col, [(0, HD_HORIZON)] + pts + [(WIDTH, HD_HORIZON)])
        pygame.draw.aalines(surf, _lerp_color(col, (90, 140, 200), 0.3), False, pts)

    for y in range(HD_HORIZON, GROUND_Y, 2):
        t = (y - HD_HORIZON) / (GROUND_Y - HD_HORIZON)
        surf.fill(_lerp_color((14, 26, 46), (9, 14, 25), t), (0, y, WIDTH, 2))
    for i in range(1, 10):
        k = (i / 9.0) ** 2
        y = HD_HORIZON + int((GROUND_Y - HD_HORIZON) * k)
        pygame.draw.line(surf, _lerp_color((22, 42, 68), (40, 78, 118), k), (0, y), (WIDTH, y))
    for i in range(-14, 15):
        pygame.draw.aaline(surf, (30, 58, 92), (PAD_X + i * 24, HD_HORIZON), (PAD_X + i * 150, GROUND_Y))
    pygame.draw.line(surf, (70, 130, 180), (0, HD_HORIZON), (WIDTH, HD_HORIZON))

    # Foreground ground slab
    for y in range(GROUND_Y, HEIGHT, 3):
        t = (y - GROUND_Y) / (HEIGHT - GROUND_Y)
        surf.fill(_lerp_color((48, 58, 78), (13, 17, 27), t), (0, y, WIDTH, 3))
    pygame.draw.line(surf, (112, 136, 170), (0, GROUND_Y), (WIDTH, GROUND_Y), 2)
    for x in range(20, WIDTH, 40):
        pygame.draw.line(surf, (70, 86, 112), (x, GROUND_Y + 4), (x, GROUND_Y + 9))

    return surf


def hd_scene(screen, stars, rocket, thrust_cmd, go_around_active, wind_ax, wind_enabled, waypoints=None, pad_target_x=None, route_start=None, plat=None):
    if "bg" not in _HD:
        _HD["bg"] = _hd_build_background(stars)
        _HD["warm"] = [_hd_glow(r, (150, 72, 20)) for r in (18, 26, 36)]
        _HD["cyan"] = _hd_glow(9, (30, 140, 160))
        _HD["amber"] = _hd_glow(9, (170, 110, 20))
    screen.blit(_HD["bg"], (0, 0))
    plat = plat or Platform()
    ms = pygame.time.get_ticks()

    target_x = float(PAD_X if pad_target_x is None else pad_target_x)
    for tr in _PAST_TRAILS:
        if len(tr) >= 2:
            pygame.draw.lines(screen, (40, 78, 132), False, tr, 1)
    if waypoints:
        draw_route(screen, waypoints, route_start, (target_x, (plat.y if plat else PAD_TOP_Y) - ROCKET_HALF_HEIGHT))

    if wind_enabled and abs(wind_ax) > 1.0:
        direction = 1 if wind_ax > 0 else -1
        strength = max(0.35, min(1.0, abs(wind_ax) / 155.0))
        for i in range(9):
            depth = 0.4 + 0.6 * ((i * 4) % 9) / 8.0
            x = (ms * 0.001 * direction * 260 * depth + i * 197) % (WIDTH + 200) - 100
            y = 170 + i * 37
            col = _lerp_color((18, 34, 60), (116, 160, 204), depth * strength)
            pygame.draw.aaline(screen, col, (x, y), (x - direction * 90 * depth, y))

    trail = rocket["trail"]
    for i in range(1, len(trail)):
        k = i / len(trail)
        col = _lerp_color((16, 30, 54), (110, 200, 255), k * k)
        pygame.draw.line(screen, col, trail[i - 1], trail[i], 1 + int(2 * k))

    draw_platform(screen, plat, go_around_active)
    draw_smoke(screen)
    draw_rocket_real(screen, rocket, thrust_cmd, go_around_active, ms, plat.y)


def hd_reticle(screen, x, y):
    pygame.draw.circle(screen, LIME, (x, y), 7, 1)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        pygame.draw.line(screen, LIME, (x + dx * 5, y + dy * 5), (x + dx * 11, y + dy * 11))


def hd_hud(screen, font, font_small, hud, colors):
    if "top" not in _HD:
        _HD["top"] = _hd_panel(WIDTH - 24, 132)
        _HD["side"] = _hd_panel(184, 108)
        _HD["tape"] = _hd_panel(44, 244, 8)
    screen.blit(_HD["top"], (12, 10))
    pygame.draw.rect(screen, colors[0], (15, 19, 3, 16))
    pygame.draw.line(screen, HD_LINE, (22, 34), (WIDTH - 22, 34))
    pygame.draw.line(screen, HD_LINE, (22, 100), (WIDTH - 22, 100))
    for i, (line, color) in enumerate(zip(hud, colors)):
        screen.blit(font.render(line, True, color), (22, 15 + i * 22 + (3 if i == 4 else 0)))


def _hd_bar(screen, x, y, frac, color, centered):
    w, h = 108, 9
    pygame.draw.rect(screen, (20, 32, 52), (x, y, w, h))
    if centered:
        n = int(w // 2 * abs(frac))
        fill = (x + w // 2 if frac >= 0 else x + w // 2 - n, y, n, h)
    else:
        fill = (x, y, int(w * frac), h)
    if fill[2] > 0:
        screen.fill(color, fill)
        screen.fill(_lerp_color(color, (255, 255, 255), 0.45), (fill[0], y, fill[2], 2))
    for i in range(1, 8):
        pygame.draw.line(screen, (8, 15, 28), (x + i * w // 8, y), (x + i * w // 8, y + h - 1))
    pygame.draw.rect(screen, HD_LINE, (x - 1, y - 1, w + 2, h + 2), 1)


def hd_telemetry(screen, font_small, rocket, thrust_cmd, go_around_active):
    px, py = WIDTH - 196, 156
    screen.blit(_HD["side"], (px, py))
    screen.blit(font_small.render("TELEMETRY", True, HD_CYAN), (px + 14, py + 8))
    for i, name in enumerate(("THRUST", "V/S", "H/S")):
        screen.blit(font_small.render(name, True, HD_DIM), (px + 14, py + 30 + i * 22))
    thrust = max(0.0, min(1.0, thrust_cmd))
    _hd_bar(screen, px + 62, py + 32, thrust, AMBER if thrust > 0.85 else ACCENT_BLUE, False)
    vy = max(-1.0, min(1.0, rocket["vy"] / 140.0))
    _hd_bar(screen, px + 62, py + 54, vy, RED if vy >= 0 else LIME, True)
    _hd_bar(screen, px + 62, py + 76, max(-1.0, min(1.0, rocket["vx"] / 120.0)), HD_CYAN, True)
    status = rocket["status"]
    col = PAD_COLOR if status == "LANDED" else RED if status == "CRASHED" else AMBER if go_around_active else HD_CYAN
    screen.fill(col, (px + 14, py + 96, 156, 3))

    # Altitude tape
    screen.blit(_HD["tape"], (12, 156))
    screen.blit(font_small.render("ALT", True, HD_CYAN), (23, 162))
    top, bottom = 184, 378
    for i in range(9):
        y = top + i * (bottom - top) / 8
        pygame.draw.line(screen, HD_DIM, (22, y), (32 if i % 2 == 0 else 27, y))
    alt = max(0.0, GROUND_Y - ROCKET_HALF_HEIGHT - rocket["y"])
    y = bottom - min(1.0, alt / 400.0) * (bottom - top)
    pygame.draw.polygon(screen, col, [(34, y), (45, y - 5), (45, y + 5)])
    screen.blit(font_small.render(f"{alt:3.0f}", True, WHITE), (23, 382))


# --- 3. Camera overlay, realistic rocket, smoke, waypoints, and trajectory check ---
CAMERA_SOURCE_RAW = os.environ.get("ROCKET_CAMERA", "0")
_PAST_TRAILS = []
_SMOKE = []
_SMOKE_PUFFS = None
_GLOW_CACHE = {}
_COUNTER_CACHE = None
ROUTE_COLOR = (235, 82, 82)


def _parse_camera_source(raw):
    raw = str(raw).strip()
    if raw.isdigit():
        return int(raw)
    return raw


class CameraFeed:
    """Thin wrapper around cv2.VideoCapture. Returns None when there is no feed."""

    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None

    def is_open(self):
        return self.cap is not None

    def read(self):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return frame

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def fit_frame_to_screen(frame_bgr):
    """Letterbox a camera frame (BGR) into the 800x600 screen without stretching."""
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    scale = min(WIDTH / float(w), HEIGHT / float(h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    ox, oy = (WIDTH - nw) // 2, (HEIGHT - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def bgr_to_surface(canvas_bgr):
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), (WIDTH, HEIGHT), "RGB").copy()


MARKER_HSV_LO = (40, 60, 60)
MARKER_HSV_HI = (92, 255, 255)
MARKER_MIN_AREA = 60


def detect_marker_x(canvas_bgr):
    """Find the green desk marker in a camera frame. Returns its center x or None."""
    hsv = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(MARKER_HSV_LO), np.array(MARKER_HSV_HI))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MARKER_MIN_AREA:
        return None
    x, y, w, h = cv2.boundingRect(largest)
    return float(x + w / 2.0)


def detect_trail_points(surface, max_points=300):
    """Detect blue trail pixels in a rendered/camera frame. Returns up to max_points."""
    arr = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([98, 90, 120]), np.array([115, 255, 255]))
    ys, xs = np.nonzero(mask)
    n = len(xs)
    if n == 0:
        return []
    step = max(1, n // max_points)
    return [(float(xs[i]), float(ys[i])) for i in range(0, n, step)]


def _point_segment_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def polyline_deviation(points, path):
    """Mean and max distance (px) from points to a polyline. Returns (mean, max, n)."""
    if not points or len(path) < 2:
        return (0.0, 0.0, 0)
    total = 0.0
    worst = 0.0
    for px, py in points:
        best = 1e9
        for i in range(1, len(path)):
            d = _point_segment_dist(px, py, path[i - 1][0], path[i - 1][1], path[i][0], path[i][1])
            if d < best:
                best = d
        total += best
        if best > worst:
            worst = best
    return (total / len(points), worst, len(points))


def draw_route(screen, waypoints, start, target, color=ROUTE_COLOR):
    """Draw the planned route: start arrow, numbered waypoint gates, then target."""
    pts = []
    if start is not None:
        pts.append((float(start[0]), float(start[1])))
    pts.extend((float(w[0]), float(w[1])) for w in waypoints)
    if target is not None:
        pts.append((float(target[0]), float(target[1])))
    if len(pts) < 2:
        return
    for i in range(1, len(pts)):
        pygame.draw.line(screen, color, pts[i - 1], pts[i], 1)
    for gx, gy in waypoints:
        ix, iy = int(gx), int(gy)
        pygame.draw.circle(screen, color, (ix, iy), 8, 1)
        pygame.draw.line(screen, color, (ix - 11, iy), (ix + 11, iy), 1)
        pygame.draw.line(screen, color, (ix, iy - 11), (ix, iy + 11), 1)


def draw_target_crosshair(screen, x, y, color=HD_CYAN):
    ix, iy = int(x), int(y)
    pygame.draw.circle(screen, color, (ix, iy), 14, 1)
    pygame.draw.circle(screen, color, (ix, iy), 4, 1)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        pygame.draw.line(screen, color, (ix + dx * 8, iy + dy * 8), (ix + dx * 22, iy + dy * 22), 1)


def _get_glow(radius):
    key = int(radius)
    if key not in _GLOW_CACHE:
        s = pygame.Surface((key * 2, key * 2)).convert()
        for i in range(key, 0, -2):
            k = (1.0 - i / float(key)) ** 1.6
            pygame.draw.circle(s, (int(150 * k), int(72 * k), int(20 * k)), (key, key), i)
        _GLOW_CACHE[key] = s
    return _GLOW_CACHE[key]


def _build_smoke_puffs():
    puffs = []
    for rad in (10, 20, 32, 46, 62):
        row = []
        for alpha_scale in (1.0, 0.72, 0.48, 0.26):
            s = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
            for i in range(rad, 0, -2):
                k = (1.0 - i / float(rad)) ** 1.4
                a = int(255 * alpha_scale * 0.40 * k)
                pygame.draw.circle(s, (228, 232, 238, a), (rad, rad), i)
            row.append(s)
        puffs.append(row)
    return puffs


def update_smoke(rocket, thrust_cmd, ground_y=GROUND_Y):
    """Advance the visual-only smoke particles and spawn new puffs near the ground."""
    for p in _SMOKE:
        p[0] += p[2] * DT
        p[1] += p[3] * DT
        p[2] *= (1.0 - 1.6 * DT)
        p[3] = p[3] * (1.0 - 1.0 * DT) - 6.0 * DT
        p[4] -= DT
    if _SMOKE:
        _SMOKE[:] = [p for p in _SMOKE if p[4] > 0.0]

    alt = max(0.0, ground_y - ROCKET_HALF_HEIGHT - rocket["y"])
    if thrust_cmd > 0.05 and not QUALITY["low"] and rocket["status"] == "FLYING" and alt < 240.0:
        near = 1.0 - alt / 240.0
        count = 1 + int(thrust_cmd * 2.5 * near) + (1 if near > 0.6 else 0)
        for _ in range(count):
            side = -1.0 if _VIS_RNG.random() < 0.5 else 1.0
            life = _VIS_RNG.uniform(0.55, 1.35) * (0.7 + 0.5 * near)
            _SMOKE.append([
                rocket["x"] + _VIS_RNG.uniform(-14.0, 14.0),
                ground_y - _VIS_RNG.uniform(2.0, 10.0),
                side * _VIS_RNG.uniform(30.0, 130.0) * (0.4 + near) + rocket["vx"] * 0.15,
                -_VIS_RNG.uniform(4.0, 26.0) * (0.5 + near),
                life,
                life,
                _VIS_RNG.choice([1, 1, 2, 2, 3]),
            ])
        if len(_SMOKE) > 120:
            del _SMOKE[: len(_SMOKE) - 120]


def draw_smoke(screen):
    global _SMOKE_PUFFS
    if not _SMOKE:
        return
    if _SMOKE_PUFFS is None:
        _SMOKE_PUFFS = _build_smoke_puffs()
    for p in _SMOKE:
        frac = max(0.0, min(1.0, p[4] / p[5]))
        age = 1.0 - frac
        idx = min(len(_SMOKE_PUFFS) - 1, p[6] + int(age * 2.2))
        alpha_idx = min(3, int(age * 4.0))
        puff = _SMOKE_PUFFS[idx][alpha_idx]
        screen.blit(puff, (int(p[0] - puff.get_width() / 2), int(p[1] - puff.get_height() / 2)))


def _build_rocket_sprite():
    """Front view of the 3D PSLV."""
    return _render_pslv(0.0, QUALITY["low"])


def draw_rocket_real(screen, rocket, thrust_cmd, go_around_active, ms, pad_y=PAD_TOP_Y, light=255):
    """Detailed display-only rocket: cached 3D frame, layered plume, glow, embers."""
    cx, cy = rocket["x"], rocket["y"]
    a = rocket["angle"]
    cos_a, sin_a = math.cos(a), math.sin(a)

    def rot(px, py):
        return (cx + px * cos_a - py * sin_a, cy + px * sin_a + py * cos_a)

    # Altitude-scaled ground shadow
    alt = max(0.0, pad_y - ROCKET_HALF_HEIGHT - cy)
    sc = max(0.24, min(1.0, 1.0 - alt / 470.0))
    sw, sh = max(2, int(150 * sc)), max(2, int(24 * sc))
    screen.blit(pygame.transform.scale(_get_shadow(), (sw, sh)), (int(cx - sw / 2), int(pad_y - sh / 2 + 2)))

    if thrust_cmd > 0.05:
        flick = 1.0 + 0.09 * math.sin(ms * 0.047) + 0.05 * math.sin(ms * 0.113)
        length = (24 + 46 * thrust_cmd) * flick
        gx, gy = rot(0, 68)
        glow = _get_glow(int(16 + 14 * thrust_cmd))
        screen.blit(glow, (int(gx - glow.get_width() / 2), int(gy - glow.get_height() / 2)), special_flags=pygame.BLEND_RGB_ADD)
        for half, frac, col in ((9, 1.0, (232, 82, 24)), (7, 0.78, (255, 140, 36)), (5, 0.54, (255, 206, 80)), (3, 0.30, (255, 246, 200))):
            tip = 60 + length * frac
            pygame.draw.polygon(screen, col, [
                rot(-half * 0.8, 60), rot(half * 0.8, 60),
                rot(half, 60 + length * frac * 0.25), rot(0, tip), rot(-half, 60 + length * frac * 0.25),
            ])
        if thrust_cmd > 0.5:
            for frac in (0.36, 0.60):
                y = 60 + length * frac
                pygame.draw.polygon(screen, (255, 250, 220), [rot(0, y - 3), rot(3, y), rot(0, y + 3), rot(-3, y)])

    for p in _EMBERS:
        p[0] += p[2] * DT
        p[1] += p[3] * DT
        p[4] -= DT
    _EMBERS[:] = [p for p in _EMBERS if p[4] > 0.0]
    if thrust_cmd > 0.05 and not QUALITY["low"]:
        ex, ey = rot(_VIS_RNG.uniform(-5.0, 5.0), 64.0)
        speed = _VIS_RNG.uniform(90.0, 240.0)
        spread = _VIS_RNG.uniform(-55.0, 55.0)
        _EMBERS.append([ex, ey, -sin_a * speed + cos_a * spread, cos_a * speed + sin_a * spread,
                        _VIS_RNG.uniform(0.18, 0.42), _VIS_RNG.uniform(1.0, 2.4)])

    for p in _EMBERS:
        k = max(0.0, min(1.0, p[4] / 0.42))
        col = (255, int(110 + 120 * k), int(36 + 80 * k))
        rad = max(1, int(round(p[5] * 0.6)))
        pygame.draw.circle(screen, col, (int(p[0]), int(p[1])), rad)

    roll = cx * 0.012  # turns slowly as it drifts, which shows off the 3D body
    img = rocket_sprite(roll, a, light)
    screen.blit(img, img.get_rect(center=(int(round(cx)), int(round(cy)))))

    if go_around_active:
        pygame.draw.line(screen, AMBER, rot(-8, 17), rot(8, 17), 3)


def draw_camera_scene(screen, cam_surface, rocket, thrust_cmd, go_around_active, ms, waypoints, pad_target_x, route_start, plat=None):
    plat = plat or Platform(pad_target_x)
    screen.blit(cam_surface, (0, 0))
    for tr in _PAST_TRAILS:
        if len(tr) >= 2:
            pygame.draw.lines(screen, (52, 104, 196), False, tr, 1)
    target_pt = (pad_target_x, plat.y - ROCKET_HALF_HEIGHT)
    draw_route(screen, waypoints, route_start, target_pt)

    trail = rocket["trail"]
    for i in range(1, len(trail)):
        k = i / float(len(trail))
        col = _lerp_color((36, 86, 156), (150, 215, 255), k)
        pygame.draw.line(screen, col, trail[i - 1], trail[i], 1 + int(2 * k))

    draw_platform(screen, plat, go_around_active)
    draw_smoke(screen)
    draw_rocket_real(screen, rocket, thrust_cmd, go_around_active, ms, plat.y, plat.light)


def draw_counter_badge(screen, font_small, flights, landed):
    global _COUNTER_CACHE
    if _COUNTER_CACHE is None:
        _COUNTER_CACHE = _hd_panel(150, 56, 8)
    screen.blit(_COUNTER_CACHE, (12, 410))
    screen.blit(font_small.render(f"{flights:2d} TEST FLIGHTS", True, WHITE), (24, 420))
    screen.blit(font_small.render(f"{landed:2d} LANDED", True, LIME), (24, 438))


# --- 4. 3D PSLV model (software renderer: no OpenGL, frames are cached) ---
PSLV_WHITE, PSLV_RUST, PSLV_DARK, PSLV_METAL = (236, 236, 230), (176, 82, 46), (62, 58, 60), (150, 156, 168)
# (y_top, r_top, y_bottom, r_bottom, color); y points down, rocket is centred on 0
CORE_PROFILE = (
    (-65, 0.3, -61, 3.6, PSLV_WHITE), (-61, 3.6, -55, 6.8, PSLV_WHITE), (-55, 6.8, -47, 9.2, PSLV_WHITE),
    (-47, 9.2, -43, 9.8, PSLV_WHITE), (-43, 9.8, -28, 9.8, PSLV_WHITE), (-28, 9.8, -23, 7.8, PSLV_RUST),
    (-23, 7.8, -17, 7.8, PSLV_WHITE), (-17, 7.8, -13, 7.8, PSLV_RUST), (-13, 7.8, 13, 7.8, PSLV_WHITE),
    (13, 7.8, 15, 8.4, PSLV_DARK), (15, 8.4, 20, 8.4, PSLV_RUST), (20, 8.4, 33, 8.4, PSLV_WHITE),
    (33, 8.4, 36, 8.4, PSLV_RUST), (36, 8.4, 50, 8.4, PSLV_WHITE), (50, 8.4, 55, 8.8, PSLV_DARK),
    (55, 3.5, 61, 6.0, PSLV_METAL),
)
BOOSTER_PROFILE = (
    (16, 0.3, 24, 3.6, PSLV_RUST), (24, 3.6, 38, 3.6, PSLV_WHITE), (38, 3.6, 40, 3.6, PSLV_RUST),
    (40, 3.6, 54, 3.6, PSLV_WHITE), (54, 2.0, 59, 3.3, PSLV_DARK),
)
BOOSTER_RADIUS = 11.6
ROLL_FRAMES = 18          # 6 boosters and 4 legs repeat every 180 degrees
_PITCH = math.radians(9.0)
_LIGHT = (-0.55, -0.45, 0.70)
_SPRITES, _ROTATED = {}, {}
QUALITY = {"low": os.environ.get("ROCKET_LOW") == "1"}


def _project(x, y, z):
    c, sn = math.cos(_PITCH), math.sin(_PITCH)
    return (x, y * c + z * sn, z * c - y * sn)


def _shade(color, nx, ny, nz):
    d = max(0.0, nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2])
    k, spec = 0.42 + 0.66 * d, 70.0 * d ** 12
    return tuple(int(min(255, ch * k + spec)) for ch in color)


def _lathe(faces, profile, ox, oz, sides):
    """Append the lit faces of a surface of revolution around the axis (ox, oz)."""
    for y0, r0, y1, r1, color in profile:
        slope = (r1 - r0) / float(y1 - y0)
        norm = math.hypot(1.0, slope)
        for i in range(sides):
            a0, a1 = 2 * math.pi * i / sides, 2 * math.pi * (i + 1) / sides
            am = (a0 + a1) / 2
            nx, ny, nz = math.cos(am) / norm, -slope / norm, math.sin(am) / norm
            if _project(nx, ny, nz)[2] <= -0.05:
                continue  # back face
            pts = [_project(ox + r * math.cos(a), y, oz + r * math.sin(a))
                   for r, y, a in ((r0, y0, a0), (r0, y0, a1), (r1, y1, a1), (r1, y1, a0))]
            faces.append((sum(p[2] for p in pts) / 4.0, _shade(color, nx, ny, nz), [(p[0], p[1]) for p in pts], 0))


def _render_pslv(roll, low):
    ss = 2 if low else 3
    w, h = 64, 144  # logical size, centred on the rocket centre
    surf = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)
    faces = []

    def P(p):
        return (int(round((p[0] + w / 2) * ss)), int(round((p[1] + h / 2) * ss)))

    _lathe(faces, CORE_PROFILE, 0.0, 0.0, 12 if low else 24)
    for i in range(6):
        a = roll + i * math.pi / 3 + math.pi / 6
        _lathe(faces, BOOSTER_PROFILE, BOOSTER_RADIUS * math.cos(a), BOOSTER_RADIUS * math.sin(a), 8 if low else 14)
    for i in range(4):
        a = roll + i * math.pi / 2 + math.pi / 4
        ca, sa = math.cos(a), math.sin(a)
        foot = _project(27 * ca, 64, 27 * sa)
        for hip_y, color, width in ((34, (112, 122, 142), 2.6), (52, (84, 92, 110), 1.6)):
            hip = _project(11 * ca, hip_y, 11 * sa)
            faces.append(((hip[2] + foot[2]) / 2, color, [(hip[0], hip[1]), (foot[0], foot[1])], width))
        faces.append((foot[2] + 0.1, (205, 210, 220),
                      [(foot[0] - 4, foot[1]), (foot[0] + 4, foot[1])], 2.4))

    for _, color, pts, width in sorted(faces, key=lambda f: f[0]):
        if width:
            pygame.draw.line(surf, color, P(pts[0]), P(pts[1]), max(1, int(width * ss)))
        else:
            pygame.draw.polygon(surf, color, [P(p) for p in pts])

    # Markings on the second stage and fairing (they slide around with the roll)
    facing = math.cos(roll)
    if facing > 0.25:
        mx = math.sin(roll) * 6.0
        font = pygame.font.SysFont("arial", 7 * ss, bold=True)
        for i, letter in enumerate("PSLV"):
            glyph = font.render(letter, True, (28, 46, 104))
            gw = max(1, int(glyph.get_width() * facing))
            glyph = pygame.transform.smoothscale(glyph, (gw, glyph.get_height()))
            surf.blit(glyph, glyph.get_rect(center=P((mx, -9.5 + i * 6.0))))
        fw = 9.0 * facing
        for i, color in enumerate(((255, 153, 51), (250, 250, 250), (19, 136, 8))):
            x0, y0 = P((mx - fw / 2, -39 + i * 2.0))
            pygame.draw.rect(surf, color, (x0, y0, int(fw * ss), 2 * ss))
    return pygame.transform.smoothscale(surf, (w * 2, h * 2))


def rocket_sprite(roll=0.0, angle=0.0, light=255):
    """Cached frame for this roll, tilt (radians) and scene light level."""
    low = QUALITY["low"]
    step = 0 if low else int(round(roll / math.pi * ROLL_FRAMES)) % ROLL_FRAMES
    deg = int(round(math.degrees(angle) / (3 if low else 1))) * (3 if low else 1)
    key = (low, step, deg, light)
    if key not in _ROTATED:
        if (low, step) not in _SPRITES:
            _SPRITES[(low, step)] = _render_pslv(step * math.pi / ROLL_FRAMES, low)
        img = pygame.transform.rotozoom(_SPRITES[(low, step)], -deg, 0.5)
        if light < 255:
            img.fill((light, light, light), special_flags=pygame.BLEND_RGB_MULT)
        if len(_ROTATED) > 240:
            _ROTATED.clear()
        _ROTATED[key] = img
    return _ROTATED[key]


# --- 5. Placeable 3D platform, blended into the camera scene ---
class Platform:
    """A landing deck in screen space. (x, y) is the touchdown point at its centre."""

    def __init__(self, x=PAD_X, y=PAD_TOP_Y, width=PAD_WIDTH, roll=0.0, tint=(110, 120, 135), light=255):
        self.x, self.y, self.width = float(x), float(y), float(width)
        self.roll, self.tint, self.light = roll, tint, light

    def surface_y(self, x):
        return self.y + math.tan(self.roll) * (x - self.x)

    def move(self, dx, dy):
        self.x = max(40.0, min(WIDTH - 40.0, self.x + dx))
        self.y = max(float(PAD_MIN_Y), min(float(GROUND_Y + 20), self.y + dy))


def analyze_surface(canvas_bgr, x, y):
    """Read the camera around (x, y): nearby real edge, its slope, local colour and light.

    This is a 2D estimate from one camera, not depth sensing.
    Returns (y, roll, rgb_tint, light).
    """
    x, y = int(x), int(y)
    x0, x1 = max(0, x - 110), min(WIDTH, x + 110)
    y0, y1 = max(0, y - 45), min(HEIGHT, y + 45)
    roi = canvas_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return (float(y), 0.0, (110, 120, 135), 255)
    b, g, r = (float(v) for v in roi.reshape(-1, 3).mean(axis=0))
    light = int(max(150, min(255, 120 + (r + g + b) / 3.0)))
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 35, minLineLength=50, maxLineGap=8)
    best, best_score = (float(y), 0.0), 0.0
    for lx0, ly0, lx1, ly1 in ([] if lines is None else lines.reshape(-1, 4)):
        if lx1 == lx0:
            continue
        slope = (ly1 - ly0) / float(lx1 - lx0)
        if abs(math.atan(slope)) > math.radians(15):
            continue
        at_x = y0 + ly0 + slope * (x - x0 - lx0)
        score = math.hypot(lx1 - lx0, ly1 - ly0) - 3.0 * abs(at_x - y)
        if abs(at_x - y) <= 22 and score > best_score:
            roll = max(-math.radians(8), min(math.radians(8), math.atan(slope)))
            best, best_score = (float(at_x), roll), score
    return (best[0], best[1], (int(r), int(g), int(b)), light)


class AnchorTracker:
    """Keeps the platform stuck to the real scene if the camera moves (sparse optical flow)."""

    def __init__(self):
        self.prev, self.pts = None, None

    def reset(self):
        self.prev, self.pts = None, None

    def update(self, canvas_bgr, x, y):
        gray = cv2.cvtColor(cv2.resize(canvas_bgr, (WIDTH // 2, HEIGHT // 2)), cv2.COLOR_BGR2GRAY)
        dx = dy = 0.0
        if self.prev is not None and self.pts is not None:
            new, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, winSize=(21, 21), maxLevel=2)
            good = ok.reshape(-1) == 1
            if good.sum() >= 6:
                move = (new - self.pts).reshape(-1, 2)[good]
                mx, my = np.median(move, axis=0)
                if math.hypot(mx, my) > 0.25:  # ignore sensor jitter
                    dx, dy = float(mx) * 2.0, float(my) * 2.0
                self.pts = new[good]
            else:
                self.pts = None
        if self.pts is None or len(self.pts) < 12:
            mask = np.zeros_like(gray)
            cx, cy = int((x + dx) / 2), int((y + dy) / 2)
            mask[max(0, cy - 90):max(0, cy + 90), max(0, cx - 130):max(0, cx + 130)] = 255
            self.pts = cv2.goodFeaturesToTrack(gray, 40, 0.02, 7, mask=mask)
        self.prev = gray
        return dx, dy


_DECK = {"key": None, "surf": None}


def draw_platform(screen, plat, go_around=False, ghost=False):
    """3D octagonal deck with thickness, legs, shadow and scene-matched colour."""
    w = int(plat.width)
    key = (w, round(plat.roll, 3), tuple(c // 12 for c in plat.tint), plat.light // 10, go_around, ghost)
    if _DECK["key"] != key:
        ss, sw, sh = 2, w + 80, 90
        surf = pygame.Surface((sw * ss, sh * ss), pygame.SRCALPHA)
        ox, oy = sw / 2.0, 30.0
        half, depth, tilt = w / 2.0, w * 0.34, math.sin(math.radians(24))
        slope = math.tan(plat.roll)

        def P(x, y, z):
            return (int((ox + x) * ss), int((oy + y + z * tilt + x * slope) * ss))

        def lit(color, k=1.0):
            return tuple(int(min(255, (c * 0.78 + t * 0.22) * k * plat.light / 255.0)) for c, t in zip(color, plat.tint))

        ring = [(math.cos(math.pi / 8 + i * math.pi / 4) / math.cos(math.pi / 8),
                 math.sin(math.pi / 8 + i * math.pi / 4) / math.cos(math.pi / 8)) for i in range(8)]
        top = [(cx * half, cz * depth) for cx, cz in ring]
        for i in range(6, 0, -1):  # soft contact shadow on the real surface
            rw, rh = (w + 8 + i * 9) * ss, (depth * tilt * 2 + i * 4) * ss
            pygame.draw.ellipse(surf, (0, 0, 0, 22), (ox * ss - rw / 2, (oy + 18) * ss - rh / 2, rw, rh))
        for sx, sz in ((-0.8, -0.5), (0.8, -0.5), (-0.8, 0.6), (0.8, 0.6)):
            pygame.draw.line(surf, lit((70, 76, 88)), P(sx * half, 8, sz * depth), P(sx * half, 20, sz * depth), 4 * ss)
        for i in range(8):  # side walls facing the viewer
            (ax, az), (bx, bz) = top[i], top[(i + 1) % 8]
            if az + bz >= -1e-6:
                k = 0.75 - 0.25 * (ax + bx) / w
                pygame.draw.polygon(surf, lit((96, 104, 118), k), [P(ax, 0, az), P(bx, 0, bz), P(bx, 9, bz), P(ax, 9, az)])
        pygame.draw.polygon(surf, lit((124, 132, 144)), [P(x, 0, z) for x, z in top])
        pygame.draw.polygon(surf, lit((52, 205, 112)), [P(x * 0.84, 0, z * 0.84) for x, z in top])
        ring_col = lit((250, 190, 60) if go_around else (238, 244, 240))
        for scale in (0.56, 0.22):
            pygame.draw.lines(surf, ring_col, True, [P(x * scale, 0, z * scale) for x, z in top], 2 * ss)
        pygame.draw.line(surf, ring_col, P(-half * 0.34, 0, 0), P(half * 0.34, 0, 0), ss)
        pygame.draw.line(surf, ring_col, P(0, 0, -depth * 0.34), P(0, 0, depth * 0.34), ss)
        for x, z in top:
            pygame.draw.circle(surf, lit((150, 240, 255), 1.15), P(x * 0.94, -1, z * 0.94), 2 * ss)
        img = pygame.transform.smoothscale(surf, (sw, sh))
        if ghost:
            img.set_alpha(140)
        _DECK["key"], _DECK["surf"] = key, img
    screen.blit(_DECK["surf"], (int(plat.x - (w + 80) / 2), int(plat.y - 30)))


def reset_rocket(randomize=True):
    if randomize:
        x = random.uniform(140.0, WIDTH - 140.0)
        y = random.uniform(212.0, 240.0)
        vx = random.uniform(-85.0, 85.0)
        vy = random.uniform(-15.0, 55.0)
        angle = random.uniform(-0.20, 0.20)
    else:
        x = WIDTH // 2 - 120
        y = 215.0
        vx = 0.0
        vy = 0.0
        angle = 0.0

    return {
        "x": x,
        "y": y,
        "vx": vx,
        "vy": vy,
        "angle": angle,
        "status": "FLYING",
        "counted": False,
        "logged": False,
        "go_arounds": 0,
        "trail": [(x, y)],
    }


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Desk Rocket Lander - Stage 5 (Kalman + Smart Go-Around)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 14)
    font_small = pygame.font.SysFont("monospace", 12)
    stars = make_starfield()

    # Off-screen camera feed for OpenCV: same pixels the tracker has always seen
    sensor = pygame.Surface((WIDTH, HEIGHT)).convert()

    x_pid = PID(kp=0.0045, ki=0.0002, kd=0.0040, min_out=-0.28, max_out=0.28)
    y_pid = PID(kp=0.0075, ki=0.00025, kd=0.0015, min_out=-0.44, max_out=0.56)

    def reset_controllers():
        x_pid.reset()
        y_pid.reset()

    randomize_drops = True
    wind_enabled = True
    sensor_noise = False
    vision_guidance = True
    estimator_enabled = True
    go_around_enabled = True
    show_cv_window = not QUALITY["low"]

    placed = None          # user-fixed Platform, if any
    placing = False        # crosshair placement mode
    place_width = float(PAD_WIDTH)
    anchor = AnchorTracker()
    canvas_bgr = None
    slow_frames = 0
    plat = Platform()

    rocket = reset_rocket(randomize=randomize_drops)
    reset_controllers()

    # Camera overlay + waypoint route state (visual and guidance target only)
    camera_mode = False
    camera = None
    cam_surface = None
    last_marker_x = None
    marker_locked = False
    pad_target_x = float(PAD_X)
    waypoints = []
    gate_idx = 0
    route_start = (rocket["x"], rocket["y"])
    trail_dev = (0.0, 0.0, 0)
    frame_count = 0

    kf_x = AxisKalman1D(rocket["x"], rocket["vx"], process_noise=14.0, meas_noise=6.0)
    kf_y = AxisKalman1D(rocket["y"], rocket["vy"], process_noise=14.0, meas_noise=6.0)

    def reset_filters():
        kf_x.reset(rocket["x"], rocket["vx"])
        kf_y.reset(rocket["y"], rocket["vy"])

    autopilot = True
    go_around_active = False
    go_around_cooldown = 0.0
    flights = 1
    landed_count = 0
    crashed_count = 0

    wind_accel_x = 0.0
    gust_timer = 0.0
    max_abs_wind = 0.0
    last_log_msg = "Log: ready (flight_log.csv)"

    smooth_x = float(rocket["x"])
    smooth_y = float(rocket["y"])
    smooth_vy = float(rocket["vy"])
    prev_raw_y = float(rocket["y"])
    vision_detected = False
    alpha_pos = 0.30
    alpha_vel = 0.20
    prev_thrust_cmd = 0.0

    def reset_vision_filter():
        nonlocal smooth_x, smooth_y, smooth_vy, prev_raw_y
        smooth_x = float(rocket["x"])
        smooth_y = float(rocket["y"])
        smooth_vy = float(rocket["vy"])
        prev_raw_y = float(rocket["y"])

    running = True

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.MOUSEWHEEL and placing:
                place_width = max(90.0, min(220.0, place_width + 10.0 * event.y))
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    placing = not placing
                elif event.key == pygame.K_u:
                    placed, placing = None, False
                    anchor.reset()
                elif event.key == pygame.K_q:
                    QUALITY["low"] = not QUALITY["low"]
                    _ROTATED.clear()
                    _SMOKE.clear()
                elif event.key == pygame.K_r:
                    rocket = reset_rocket(randomize=randomize_drops)
                    reset_controllers()
                    reset_vision_filter()
                    reset_filters()
                    gate_idx = 0
                    route_start = (rocket["x"], rocket["y"])
                    go_around_active = False
                    go_around_cooldown = 0.0
                    wind_accel_x = 0.0
                    gust_timer = 0.0
                    max_abs_wind = 0.0
                    prev_thrust_cmd = 0.0
                    flights += 1
                elif event.key == pygame.K_t:
                    autopilot = not autopilot
                    go_around_active = False
                    reset_controllers()
                elif event.key == pygame.K_n:
                    wind_enabled = not wind_enabled
                    if not wind_enabled:
                        wind_accel_x = 0.0
                        gust_timer = 0.0
                elif event.key == pygame.K_g:
                    wind_accel_x = random.choice([-155.0, 155.0])
                    gust_timer = 0.85
                elif event.key == pygame.K_s:
                    sensor_noise = not sensor_noise
                    reset_controllers()
                elif event.key == pygame.K_m:
                    randomize_drops = not randomize_drops
                elif event.key == pygame.K_v:
                    vision_guidance = not vision_guidance
                    reset_controllers()
                elif event.key == pygame.K_e:
                    estimator_enabled = not estimator_enabled
                    reset_controllers()
                elif event.key == pygame.K_o:
                    go_around_enabled = not go_around_enabled
                    if not go_around_enabled:
                        go_around_active = False
                elif event.key == pygame.K_c:
                    show_cv_window = not show_cv_window
                    if not show_cv_window:
                        cv2.destroyAllWindows()
                elif event.key == pygame.K_k:
                    if not camera_mode:
                        if camera is None:
                            camera = CameraFeed(_parse_camera_source(CAMERA_SOURCE_RAW))
                        if camera is not None and camera.is_open():
                            camera_mode = True
                            last_log_msg = "Camera ON | LMB: add waypoint, RMB: undo, X: clear"
                        else:
                            camera = None
                            last_log_msg = "Camera not found - sim view"
                    else:
                        camera_mode = False
                        placed, canvas_bgr = None, None
                        anchor.reset()
                        last_log_msg = "Camera OFF"
                        if camera is not None:
                            camera.close()
                            camera = None
                        cam_surface = None
                elif event.key == pygame.K_x:
                    waypoints.clear()
                    gate_idx = 0
            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if placing:
                    if event.button == 1:
                        px = max(40, min(WIDTH - 40, mx))
                        py = max(PAD_MIN_Y, min(GROUND_Y + 20, my))
                        roll, tint, light = 0.0, (110, 120, 135), 255
                        if camera_mode and canvas_bgr is not None:
                            py, roll, tint, light = analyze_surface(canvas_bgr, px, py)
                        placed = Platform(px, max(PAD_MIN_Y, py), place_width, roll, tint, light)
                        anchor.reset()
                        placing = False
                        go_around_active = False
                        reset_controllers()
                    elif event.button == 3:
                        placing = False
                    continue
                if event.button == 1 and 0 <= mx <= WIDTH and 0 <= my <= HEIGHT:
                    waypoints.append((int(mx), int(my)))
                elif event.button == 3 and waypoints:
                    waypoints.pop()
                    gate_idx = min(gate_idx, len(waypoints))

        keys = pygame.key.get_pressed()
        thrust_cmd = 0.0

        frame_count += 1
        if camera_mode and camera is not None:
            frame_bgr = camera.read()
            if frame_bgr is not None:
                canvas_bgr = fit_frame_to_screen(frame_bgr)
                cam_surface = bgr_to_surface(canvas_bgr)
                if placed is not None and (not QUALITY["low"] or frame_count % 3 == 0):
                    placed.move(*anchor.update(canvas_bgr, placed.x, placed.y))
                marker_x = detect_marker_x(canvas_bgr)
                marker_locked = marker_x is not None
                if marker_locked:
                    last_marker_x = marker_x

        if camera_mode:
            if last_marker_x is not None:
                pad_target_x = float(last_marker_x)
            elif waypoints:
                pad_target_x = float(waypoints[-1][0])
            else:
                pad_target_x = WIDTH / 2.0
        else:
            pad_target_x = float(PAD_X)
        if placed is not None:
            plat = placed
            pad_target_x = plat.x
        else:
            plat = Platform(pad_target_x)

        if go_around_cooldown > 0.0:
            go_around_cooldown = max(0.0, go_around_cooldown - DT)

        if rocket["status"] == "FLYING" and wind_enabled:
            if gust_timer > 0.0:
                gust_timer = max(0.0, gust_timer - DT)
                if gust_timer == 0.0:
                    wind_accel_x = 0.0
            elif random.random() < 0.008:
                wind_accel_x = random.uniform(-95.0, 95.0)
                gust_timer = 0.6
            max_abs_wind = max(max_abs_wind, abs(wind_accel_x))

        active_wind = wind_accel_x if wind_enabled else 0.0

        pred_ax = math.sin(rocket["angle"]) * (MAIN_THRUST * prev_thrust_cmd) + active_wind
        pred_ay = GRAVITY - math.cos(rocket["angle"]) * (MAIN_THRUST * prev_thrust_cmd)

        if rocket["status"] == "FLYING":
            kf_x.predict(pred_ax, DT)
            kf_y.predict(pred_ay, DT)

            cam_fallback = camera_mode and not vision_detected
            if (vision_guidance and not vision_detected and rocket["y"] < 150.0) or cam_fallback:
                meas_x = rocket["x"]
                meas_y = rocket["y"]
                meas_r = 25.0
            elif vision_guidance:
                meas_x = smooth_x + (random.gauss(0.0, 2.0) if sensor_noise else 0.0)
                meas_y = smooth_y + (random.gauss(0.0, 2.0) if sensor_noise else 0.0)
                meas_r = 16.0 if sensor_noise else 6.0
            else:
                meas_x = rocket["x"] + (random.gauss(0.0, 3.5) if sensor_noise else 0.0)
                meas_y = rocket["y"] + (random.gauss(0.0, 3.5) if sensor_noise else 0.0)
                meas_r = 20.0 if sensor_noise else 4.0

            kf_x.update(meas_x, meas_noise_override=meas_r)
            kf_y.update(meas_y, meas_noise_override=meas_r)

            if estimator_enabled:
                est_x = kf_x.pos
                est_y = kf_y.pos
                est_vy = kf_y.vel
            elif vision_guidance:
                est_x = smooth_x + (random.gauss(0.0, 1.5) if sensor_noise else 0.0)
                est_y = smooth_y + (random.gauss(0.0, 1.5) if sensor_noise else 0.0)
                est_vy = smooth_vy + (random.gauss(0.0, 3.0) if sensor_noise else 0.0)
            else:
                est_x = rocket["x"] + (random.gauss(0.0, 3.0) if sensor_noise else 0.0)
                est_y = rocket["y"] + (random.gauss(0.0, 3.0) if sensor_noise else 0.0)
                est_vy = rocket["vy"] + (random.gauss(0.0, 6.0) if sensor_noise else 0.0)

            target_y = plat.y - ROCKET_HALF_HEIGHT
            altitude = target_y - est_y
            aim_x = pad_target_x
            if gate_idx < len(waypoints):
                gx, gy = waypoints[gate_idx]
                aim_x = float(gx)
                if rocket["y"] > gy - 12.0 or (abs(rocket["x"] - gx) < 16.0 and abs(rocket["y"] - gy) < 22.0):
                    gate_idx += 1
                    if gate_idx < len(waypoints):
                        aim_x = float(waypoints[gate_idx][0])
                    else:
                        aim_x = pad_target_x
            dx_to_pad = aim_x - est_x

            # Gap between platform top and rocket bottom
            rocket_bottom_y = est_y + ROCKET_HALF_HEIGHT
            pad_gap = plat.y - rocket_bottom_y

            if autopilot:
                if go_around_enabled and not go_around_active and go_around_cooldown <= 0.0:
                    t_touch = max(0.05, pad_gap / max(30.0, est_vy))
                    proj_x = est_x + rocket["vx"] * t_touch + 0.5 * active_wind * (t_touch ** 2)
                    proj_dx = abs(aim_x - proj_x)
                    safe_pad_buffer = (plat.width * 0.5) - 14.0

                    moving_toward_pad = (dx_to_pad * rocket["vx"]) > 0.0
                    gust_helps_pad = (dx_to_pad * active_wind) > 0.0 and abs(active_wind) > 1.0
                    favorable_line = (moving_toward_pad or gust_helps_pad) and abs(rocket["vx"]) < 105.0

                    will_land_safely = (
                        proj_dx <= safe_pad_buffer
                        and abs(rocket["vx"]) < 58.0
                        and abs(rocket["angle"]) < 0.24
                    )

                    low_gap_unsafe = (
                        pad_gap < GO_AROUND_GAP
                        and not will_land_safely
                        and not favorable_line
                    )

                    if low_gap_unsafe and rocket["go_arounds"] < 3:
                        go_around_active = True
                        go_around_cooldown = 1.0
                        rocket["go_arounds"] += 1
                        reset_controllers()

                if go_around_active:
                    x_error = dx_to_pad
                    desired_angle = max(-0.26, min(0.26, x_pid.update(x_error, DT)))
                    angle_diff = desired_angle - rocket["angle"]
                    max_step = TURN_SPEED * DT
                    if abs(angle_diff) <= max_step:
                        rocket["angle"] = desired_angle
                    else:
                        rocket["angle"] += max_step if angle_diff > 0 else -max_step

                    desired_climb_vy = -65.0
                    vy_error = est_vy - desired_climb_vy
                    hover_thrust = GRAVITY / MAIN_THRUST
                    thrust_cmd = max(0.75, min(1.0, hover_thrust + y_pid.update(vy_error, DT)))

                    if altitude > min(165.0, max(40.0, plat.y - 280.0)) and abs(dx_to_pad) < 95.0 and abs(rocket["vx"]) < 75.0:
                        go_around_active = False
                        reset_controllers()
                else:
                    raw_x_err = dx_to_pad
                    x_error = 0.0 if abs(raw_x_err) < 4.0 else raw_x_err
                    desired_angle = x_pid.update(x_error, DT)

                    max_tilt_near_ground = min(0.28, max(0.06, max(0.0, altitude) / 450.0))
                    desired_angle = max(-max_tilt_near_ground, min(max_tilt_near_ground, desired_angle))

                    angle_diff = desired_angle - rocket["angle"]
                    max_step = TURN_SPEED * DT
                    if abs(angle_diff) <= max_step:
                        rocket["angle"] = desired_angle
                    else:
                        rocket["angle"] += max_step if angle_diff > 0 else -max_step

                    if altitude > 480.0:
                        desired_vy = 85.0
                    else:
                        desired_vy = max(20.0, min(110.0, max(0.0, altitude) * 0.25))
                    vy_error = est_vy - desired_vy

                    hover_thrust = GRAVITY / MAIN_THRUST
                    thrust_cmd = hover_thrust + y_pid.update(vy_error, DT)
                    thrust_cmd = max(0.0, min(1.0, thrust_cmd))
            else:
                if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                    rocket["angle"] -= TURN_SPEED * DT
                if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                    rocket["angle"] += TURN_SPEED * DT
                if keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]:
                    thrust_cmd = 1.0

            prev_thrust_cmd = thrust_cmd
            actual_thrust = MAIN_THRUST * thrust_cmd

            ax = math.sin(rocket["angle"]) * actual_thrust + active_wind
            ay = GRAVITY - math.cos(rocket["angle"]) * actual_thrust

            rocket["vx"] += ax * DT
            rocket["vy"] += ay * DT
            prev_bottom = rocket["y"] + ROCKET_HALF_HEIGHT
            rocket["x"] += rocket["vx"] * DT
            rocket["y"] += rocket["vy"] * DT

            rocket["trail"].append((rocket["x"], rocket["y"]))
            if len(rocket["trail"]) > 90:
                rocket["trail"].pop(0)

            if rocket["x"] < 24:
                rocket["x"] = 24
                rocket["vx"] = abs(rocket["vx"]) * 0.3
            elif rocket["x"] > WIDTH - 24:
                rocket["x"] = WIDTH - 24
                rocket["vx"] = -abs(rocket["vx"]) * 0.3

            over_deck = abs(rocket["x"] - plat.x) <= plat.width / 2
            deck_y = plat.surface_y(rocket["x"])
            hit_deck = over_deck and prev_bottom <= deck_y + 4 and rocket["y"] + ROCKET_HALF_HEIGHT >= deck_y
            floor_y = max(GROUND_Y, plat.y + 20)
            if hit_deck or rocket["y"] + ROCKET_HALF_HEIGHT >= floor_y:
                rocket["y"] = (deck_y if hit_deck else floor_y) - ROCKET_HALF_HEIGHT
                go_around_active = False
                on_pad = hit_deck
                upright = abs(rocket["angle"]) < 0.25
                slow_enough = abs(rocket["vy"]) < 120 and abs(rocket["vx"]) < 60

                if on_pad and upright and slow_enough:
                    rocket["status"] = "LANDED"
                    if not rocket["counted"]:
                        landed_count += 1
                        rocket["counted"] = True
                else:
                    rocket["status"] = "CRASHED"
                    if not rocket["counted"]:
                        crashed_count += 1
                        rocket["counted"] = True

                if not rocket["logged"]:
                    append_flight_log(
                        {
                            "flight": flights,
                            "status": rocket["status"],
                            "go_arounds": rocket["go_arounds"],
                            "autopilot": int(autopilot),
                            "vision_guidance": int(vision_guidance),
                            "estimator": int(estimator_enabled),
                            "wind_enabled": int(wind_enabled),
                            "sensor_noise": int(sensor_noise),
                            "final_dx_from_pad": round(rocket["x"] - pad_target_x, 2),
                            "final_vx": round(rocket["vx"], 2),
                            "final_vy": round(rocket["vy"], 2),
                            "final_angle_deg": round(math.degrees(rocket["angle"]), 2),
                            "max_abs_wind_ax": round(max_abs_wind, 2),
                        }
                    )
                    rocket["logged"] = True
                    last_log_msg = f"Logged #{flights}: {rocket['status']} (GA:{rocket['go_arounds']})"
                    _PAST_TRAILS.append(list(rocket["trail"]))
                    if len(_PAST_TRAILS) > 60:
                        del _PAST_TRAILS[0]

        # --- CV sensor render (drives vision guidance; keep its pixels stable) ---
        cam_active = camera_mode and cam_surface is not None
        if cam_active:
            sensor.blit(cam_surface, (0, 0))
        else:
            draw_background(sensor, stars, wind_accel_x, wind_enabled)

        if len(rocket["trail"]) >= 2:
            pygame.draw.lines(sensor, (28, 58, 92), False, rocket["trail"], 4)
            pygame.draw.lines(sensor, TRAIL_COLOR, False, rocket["trail"], 2)

        if not cam_active:
            if placed is None:
                draw_pad(sensor)
        draw_lander(sensor, rocket, thrust_cmd, go_around_active=go_around_active)

        if estimator_enabled and rocket["status"] == "FLYING":
            pygame.draw.circle(sensor, LIME, (int(kf_x.pos), max(10, int(kf_y.pos))), 5, 1)
            pygame.draw.circle(sensor, LIME, (int(kf_x.pos), max(10, int(kf_y.pos))), 1)

        pad_center_x, rocket_pos, cv_debug = detect_pad_and_rocket_cv(sensor, (kf_x.pos, kf_y.pos) if cam_active else None)
        if placed is not None:
            pad_center_x = plat.x  # the fixed deck is virtual, so its position is known
        vision_detected = (pad_center_x is not None) and (rocket_pos is not None)
        if vision_detected and rocket["status"] == "FLYING":
            raw_x = rocket_pos[0]
            raw_y = rocket_pos[1]
            raw_vy = max(-350.0, min(350.0, (raw_y - prev_raw_y) / DT))
            prev_raw_y = raw_y

            smooth_x = alpha_pos * raw_x + (1.0 - alpha_pos) * smooth_x
            smooth_y = alpha_pos * raw_y + (1.0 - alpha_pos) * smooth_y
            smooth_vy = alpha_vel * raw_vy + (1.0 - alpha_vel) * smooth_vy

        # --- Trajectory detection (blue trail pixels vs the planned route) ---
        if cam_active and waypoints and frame_count % 4 == 0:
            path_pts = []
            if route_start is not None:
                path_pts.append(route_start)
            path_pts.extend((float(w[0]), float(w[1])) for w in waypoints)
            path_pts.append((pad_target_x, plat.y - ROCKET_HALF_HEIGHT))
            trail_dev = polyline_deviation(detect_trail_points(sensor), path_pts)

        # --- Display render ---
        update_smoke(rocket, thrust_cmd, plat.y)
        if cam_active:
            draw_camera_scene(screen, cam_surface, rocket, thrust_cmd, go_around_active, pygame.time.get_ticks(), waypoints, pad_target_x, route_start, plat)
        else:
            hd_scene(screen, stars, rocket, thrust_cmd, go_around_active, wind_accel_x, wind_enabled, waypoints, pad_target_x, route_start, plat)
        if estimator_enabled and rocket["status"] == "FLYING":
            hd_reticle(screen, int(kf_x.pos), max(10, int(kf_y.pos)))

        phase_label = "GO-AROUND" if go_around_active else rocket["status"]
        mode_label = "AUTOPILOT (PID)" if autopilot else "MANUAL"
        vis_status = "LOCKED" if vision_detected else "SEARCH"
        if not camera_mode:
            mrk_status = "MRK: OFF"
        elif marker_locked:
            mrk_status = f"MRK: LOCK x={last_marker_x:.0f}"
        elif last_marker_x is not None:
            mrk_status = f"MRK: HOLD x={last_marker_x:.0f}"
        else:
            mrk_status = "MRK: NONE"
        hud = [
            f"Mode: {mode_label} | Phase: {phase_label} | CV: {vis_status} | KF: {'ON' if estimator_enabled else 'OFF'} | CAM: {'ON' if camera_mode else 'OFF'} | {mrk_status}",
            f"Flights: {flights} | Landed: {landed_count} | Crashed: {crashed_count} | {last_log_msg}",
            f"Pos: ({rocket['x'] - pad_target_x:6.1f}, {plat.y - ROCKET_HALF_HEIGHT - rocket['y']:5.1f}) | WindAx: {wind_accel_x if wind_enabled else 0.0:6.1f} | WP: {gate_idx}/{len(waypoints)} | DEV: {trail_dev[0]:4.1f}px",
            f"Vel: ({rocket['vx']:6.1f}, {rocket['vy']:6.1f}) | Angle: {math.degrees(rocket['angle']):5.1f} deg | GA:{rocket['go_arounds']}",
            f"[T]Auto [R]Reset [O]GA:{'ON' if go_around_enabled else 'OFF'} [V]CV:{'ON' if vision_guidance else 'OFF'} [E]KF:{'ON' if estimator_enabled else 'OFF'} [G]Gust [N]Wind:{'ON' if wind_enabled else 'OFF'} [S]Noise:{'ON' if sensor_noise else 'OFF'} [K]Cam",
        ]
        colors = []
        for i in range(len(hud)):
            if i == 0 and rocket["status"] == "LANDED":
                color = PAD_COLOR
            elif i == 0 and rocket["status"] == "CRASHED":
                color = RED
            elif i == 0 and go_around_active:
                color = AMBER
            elif i == 0:
                color = LIME if estimator_enabled else (MAGENTA if vision_guidance else CYAN)
            elif i == 2 and abs(wind_accel_x) > 1.0 and wind_enabled:
                color = AMBER
            elif i == 4:
                color = (150, 174, 204)
            else:
                color = WHITE
            colors.append(color)
        hd_hud(screen, font, font_small, hud, colors)
        hd_telemetry(screen, font_small, rocket, thrust_cmd, go_around_active)
        draw_counter_badge(screen, font_small, flights, landed_count)

        if placing:
            mx, my = pygame.mouse.get_pos()
            gx = max(40, min(WIDTH - 40, mx))
            gy = max(PAD_MIN_Y, min(GROUND_Y + 20, my))
            draw_platform(screen, Platform(gx, gy, place_width), ghost=True)
            draw_target_crosshair(screen, gx, gy, AMBER)
        hint = "PLACE: click to fix | wheel: size | right-click: cancel" if placing else \
            f"[P] Place platform  [U] Unfix  [Q] Quality: {'LOW' if QUALITY['low'] else 'HIGH'}"
        label = font_small.render(hint, True, WHITE, PANEL_BG)
        screen.blit(label, (WIDTH // 2 - label.get_width() // 2, HEIGHT - 20))

        pygame.display.flip()

        # Drop to low quality if drawing stays too slow (camera wait time excluded)
        work_ms = clock.get_rawtime() if not camera_mode else 0
        slow_frames = slow_frames + 1 if work_ms > 24 else 0
        if slow_frames > 180 and not QUALITY["low"]:
            QUALITY["low"], show_cv_window = True, False
            cv2.destroyAllWindows()

        if show_cv_window:
            cv2.imshow("OpenCV Tracker View", cv_debug)
            cv2.waitKey(1)

    if camera is not None:
        camera.close()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()
