# Desk Rocket Lander

A 2D rocket landing simulator in Python, with an optional camera overlay mode.
It shows guidance, navigation, and control (GNC) ideas in one small program:

- 2D point-mass flight physics with thrust, gravity, and wind gusts.
- Two PID controllers (one for horizontal position, one for vertical speed).
- OpenCV HSV tracking of the pad/marker and the rocket.
- A 1D Kalman filter on each axis to estimate position and speed.
- A smart go-around (wave-off) rule that aborts a bad landing approach.
- Waypoint routes with target locking, plus a trajectory check (trail vs route).
- CSV telemetry logging and a log analyzer.
- A pseudo-3D HUD and, in camera mode, a shaded rocket, flame glow, smoke
  puffs, and flight trails drawn on top of a live webcam frame.

The screen uses a pseudo-3D HUD. The computer vision tracker does not read the
HUD. It reads a separate off-screen image, so the display art never breaks the
tracking.

## Project structure

| File | Purpose |
| --- | --- |
| `main.py` | Game loop, physics, PIDs, Kalman filter, CV tracker, go-around logic, logging, rendering, camera overlay, waypoints, smoke, and trajectory check. |
| `analyze_log.py` | Reads `flight_log.csv` and prints landing rates and errors, grouped by KF, CV, and noise settings. |
| `tests/test_smoke.py` | Headless smoke tests (unittest, dummy SDL video driver). |
| `requirements.txt` | Pinned Python packages used by the project. |
| `LICENSE` | MIT License. |
| `.gitignore` | Keeps the virtual environment, caches, and flight log out of git. |
| `flight_log.csv` | Not in the repo. `main.py` creates it on the first landing or crash. |

## Requirements

- Python 3.10 or newer.
- Windows, Linux, or macOS with a display. The CV debug window needs OpenCV GUI
  support (included in `opencv-python`).
- Optional: a webcam for camera mode (built-in camera at index 0 by default).

Tested with Python 3.14.2 on Windows and these packages:

- `pygame-ce==2.5.9`
- `numpy==2.6.0`
- `opencv-python==5.1.0.95`

## Install and run on your own machine

1. Clone the repo and go into the folder:

   ```bash
   git clone https://github.com/yuvraj-sw/desk-rocket-lander.git
   cd desk-rocket-lander
   ```

2. Make a virtual environment and turn it on:

   Windows PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   Windows Command Prompt:

   ```bat
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   macOS or Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the simulator:

   ```bash
   python main.py
   ```

   To use another camera, or a video file as a fake camera:

   ```powershell
   $env:ROCKET_CAMERA = "1"          # webcam index
   $env:ROCKET_CAMERA = "demo.mp4"   # video file
   python main.py
   ```

   ```bash
   ROCKET_CAMERA=1 python main.py
   ```

5. Optional: after a few flights, summarize the log:

   ```bash
   python analyze_log.py
   ```

## Controls

| Key | Action |
| --- | --- |
| `T` | Toggle autopilot (PID) and manual mode. |
| `A` / `D` or `Left` / `Right` | Manual mode: turn the rocket. |
| `W` / `Up` / `Space` | Manual mode: full thrust. |
| `R` | Reset and start the next flight. |
| `V` | Toggle vision guidance (CV tracker) on or off. |
| `E` | Toggle the Kalman estimator on or off. |
| `O` | Toggle the go-around logic on or off. |
| `C` | Toggle the OpenCV tracker debug window. |
| `G` | Trigger a sudden wind gust. |
| `N` | Toggle wind on or off. |
| `S` | Toggle sensor noise on or off. |
| `M` | Toggle random start positions on or off. |
| `K` | Toggle camera overlay mode on or off. |
| Left click | Add a waypoint at the mouse position. |
| Right click | Remove the last waypoint. |
| `X` | Clear all waypoints. |

Close the game window or press the window close button to quit.

## How it works

### Architecture

`main.py` is one process and one loop, at 60 frames per second with a fixed
step of `DT = 1/60` s. Each frame runs these stages in order:

```
input events and keybinds (keys, mouse waypoints)
        |
camera read (camera mode only): fit frame -> marker detect -> lock target x
        |
wind model (random gusts + G key)
        |
Kalman predict (both axes, with the previous thrust as the input)
        |
measurement build (vision smoothed pixels, or raw state, plus noise)
        |
Kalman update (both axes, with the measurement noise setting)
        |
state select (KF estimate, or smoothed vision, or raw state)
        |
guidance: autopilot (waypoint route, go-around check, PID) or manual keys
        |
physics step + walls + ground contact + landing check + CSV log
        |
CV sensor image (off-screen surface) -> OpenCV tracker -> pixel smoothing
        |
trajectory check (camera mode): blue trail pixels vs the planned route
        |
display render (sim HUD scene, or camera view + overlay) -> flip
        |
optional OpenCV debug window
```

Key design points:

- **Two images, one state.** The CV tracker looks at a dedicated off-screen
  surface (`sensor`). The player sees a different, richer render (`screen`).
  This lets the HUD and the detailed rocket art change without moving the
  tracker.
- **CV-safe colors.** The CV rocket is bright white with low saturation, and
  the pad/marker is vivid green. The CV masks use exactly those ranges.
- **Cached art.** Background, pad, shadow, HUD panels, glow sprites, smoke
  puffs, and the rocket sprite are built once and reused every frame to keep
  the frame rate light.
- **Separate random streams.** Visual effects (flame flicker, embers, smoke)
  use a private `random.Random(1337)` generator. Physics, wind, and noise use
  the global `random` generator, so visuals never change a flight.

### Camera overlay mode

Press `K` to turn camera mode on or off. Press `K` again to return to the
simulated sky view. If the camera cannot be opened, the game stays in the
simulated view and the HUD shows `Camera not found - sim view`.

In camera mode:

- The webcam frame is letterboxed into the 800x600 window (no stretching).
- The same tracker runs on the camera frame plus the drawn trail and CV
  rocket. The robot does not read the HUD.
- **Pad marker locking:** put a green marker (tape, card, or paper) on the
  desk. The tracker finds the largest green contour and locks the landing
  target x to its center. If the marker leaves the frame, the last locked x is
  held. If there is no marker yet, the last waypoint is used, then the screen
  center.
- The display shows the real frame plus: the shaded rocket, flame glow, smoke
  puffs near the ground, blue past-flight trails (up to 60), the current
  trail, the red planned route, a cyan crosshair at the locked target, the
  HUD panels, and a `N TEST FLIGHTS / M LANDED` badge.
- The physics ground line is fixed at `GROUND_Y = 540`. Put the marker and
  the desk edge near the lower part of the camera view.

Note: camera mode was tested with synthetic frames (a fake desk, green
marker, and the CV rocket). It was not tested with real webcam hardware or
real lighting yet. Thresholds may need tuning on the real desk.

### Waypoints and target locking

- Left click adds a waypoint (x, y) in screen pixels: first click is the first
  gate, then the next, and so on. Right click removes the last one. `X`
  clears the list.
- In camera mode the last waypoint also acts as the pad target when no green
  marker is locked.
- With autopilot on, the rocket flies to each gate in order (`x` aims at the
  gate, the vertical loop keeps the normal descent rate) and moves to the
  next gate when it passes the gate height, or when it is inside a 16x22 px
  box around the gate. After the last gate it lands on the target.
- The HUD shows `WP: current/total`. The planned route is the red line from
  the flight start, through the gates, to the target.

### Trajectory detection

In camera mode, every fourth frame the tracker masks blue trail pixels
(HSV `98..115, 90..255, 120..255`) on the camera sensor image. It then
measures the distance from each detected trail point to the nearest segment
of the planned route and shows the mean in the HUD as `DEV: n.n px`.

### Physics

| Constant | Value | Meaning |
| --- | --- | --- |
| `WIDTH`, `HEIGHT` | 800, 600 | Window size in pixels. |
| `FPS`, `DT` | 60, 1/60 s | Fixed simulation step. |
| `GRAVITY` | 220 px/s^2 | Downward acceleration. |
| `MAIN_THRUST` | 500 px/s^2 | Full thrust acceleration. |
| `TURN_SPEED` | 2.6 rad/s | Max turn rate. |
| `ROCKET_HALF_HEIGHT` | 25 px | Half of the 50 px rocket body. |
| `GROUND_Y` | 540 px | Ground line. |
| `PAD_X`, `PAD_WIDTH` | 400, 140 px | Pad center and width. |
| `PAD_TOP_Y` | 533 px | Top of the pad deck. |

Each step applies:

- `ax = sin(angle) * thrust + wind_x`
- `ay = g - cos(angle) * thrust`
- Semi-implicit Euler: speed first, then position.
- Side walls at `x = 24` and `x = 776` with a bounce that keeps 30% of speed.
- Trail history of the last 90 positions.

### Landing rules

The rocket touches down when `y + 25 >= GROUND_Y`. The result is `LANDED` when
all three are true, otherwise `CRASHED`:

- On the pad: `|x - target x| <= 70`. The target x is `PAD_X` in the simulated
  view, or the locked camera marker / last waypoint in camera mode.
- Upright: `|angle| < 0.25` rad.
- Slow: `|vy| < 120` and `|vx| < 60` px/s.

The flight is logged once at touchdown.

### PID control (autopilot)

| Loop | Kp | Ki | Kd | Output range |
| --- | --- | --- | --- | --- |
| Horizontal (`x_pid`) | 0.0045 | 0.0002 | 0.0040 | -0.28 to 0.28 rad (target tilt) |
| Vertical (`y_pid`) | 0.0075 | 0.00025 | 0.0015 | -0.44 to 0.56 (thrust trim) |

- Horizontal error has a 4 px deadband.
- Target tilt is limited by altitude: 0.06 rad near the ground up to 0.28 rad.
- Desired descent speed is `20..110` px/s, from `0.25 * altitude`, and 85 px/s
  above 480 px altitude.
- Hover thrust is `GRAVITY / MAIN_THRUST = 0.44`. The vertical PID adds or
  subtracts trim around it.
- The turn rate is limited by `TURN_SPEED * DT` each frame.

### Smart go-around (wave-off)

When the autopilot is on, the go-around logic is on, no go-around is active,
and the cooldown is zero:

1. Predict the time to touch the pad from the pad gap and the vertical speed.
2. Project the horizontal position at that time, including wind.
3. Call the approach safe if the projected miss is within 56 px, `|vx| < 58`,
   and `|angle| < 0.24`.
4. If the gap is under 25 px and the approach is not safe and not improving,
   start a go-around. This is allowed at most 3 times per flight.
5. In a go-around, the rocket climbs at a target of -65 px/s (up) with thrust
   from 0.75 to 1.0. It returns to landing when altitude is above 165 px, the
   horizontal error is under 95 px, and `|vx| < 75`.

### Kalman filter

`AxisKalman1D` is a small constant-velocity filter with a 2-state vector
`[position, speed]`. It clamps speed to +/-350 px/s. Position and speed are
estimated on each axis with real acceleration as input:

- `predict(accel, dt)` projects the state and grows the covariance.
- `update(meas_pos, meas_noise_override)` corrects the state with a pixel
  measurement. The measurement noise is 6 px for clean vision, 16 px for noisy
  vision, 4 px for clean raw state, and 20 px for noisy raw state.

### Vision tracker

`detect_pad_and_rocket_cv` converts the camera image from RGB to HSV and finds:

- **Pad/marker:** green mask, HSV `(45..88, 75..255, 75..255)`, largest contour
  with area above 100 px. Pad center is the middle of its bounding box.
- **Rocket:** white mask, HSV `(0..180, 0..50, 210..255)`, with the top 145
  rows cleared (sky stars). Largest contour with area from 50 to 2500 px.

The tracker returns the pad center x, the rocket center, and a debug image with
boxes and a line from the rocket to the pad. The guidance side smooths the
result with an exponential filter (`alpha_pos = 0.30`, `alpha_vel = 0.20`) and
derives vertical speed from frame-to-frame pixel movement.

## Flight data

Every touchdown appends one row to `flight_log.csv` in the project folder.
The file is created with a header on the first write.

| Column | Meaning |
| --- | --- |
| `flight` | Flight number in the current session. |
| `status` | `LANDED` or `CRASHED`. |
| `go_arounds` | Number of go-arounds in this flight. |
| `autopilot` | 1 = autopilot on, 0 = manual. |
| `vision_guidance` | 1 = CV guidance on, 0 = off. |
| `estimator` | 1 = Kalman estimator on, 0 = off. |
| `wind_enabled` | 1 = wind on, 0 = off. |
| `sensor_noise` | 1 = sensor noise on, 0 = off. |
| `final_dx_from_pad` | Final x minus target x, in pixels. |
| `final_vx` | Final horizontal speed, px/s. |
| `final_vy` | Final vertical speed, px/s. |
| `final_angle_deg` | Final tilt in degrees. |
| `max_abs_wind_ax` | Largest wind acceleration seen in the flight, px/s^2. |

`analyze_log.py` reads the file and prints a summary for all flights and for
each setting group (KF on/off, CV on/off, noise on/off): flight count, landing
rate, average go-arounds, average and max pad error, and max speeds.

## Tests

`tests/test_smoke.py` checks the core logic with the Python standard
`unittest` library. It sets the SDL video driver to `dummy`, so no window
opens. It also uses a temporary log file, so your real `flight_log.csv` is
never touched.

Run the tests from the project root with the virtual environment active:

```bash
python -m unittest discover -s tests -v
```

The 24 tests cover:

- **PID** - proportional output, output clamp, integral clamp, and reset.
- **Kalman filter** - position converges to a constant measurement, speed
  stays inside the clamp.
- **Rocket reset** - fixed start state (position, speed, angle, trail, status).
- **Vision tracker** - the CV code locks the pad center and the rocket center
  on the camera image; the HUD render does not break the lock.
- **Camera mode** - letterbox fitting for 4:3 and wide frames, green marker
  detection, a full camera-frame pipeline run (marker + rocket locked), and a
  feed without a device returning `None`.
- **Trajectory** - route deviation math (zero on the path, known offsets,
  empty inputs), blue trail pixel detection, and no false trail on a dark
  frame.
- **Rendering** - rocket sprite builds with alpha, smoke spawns on low thrust
  and fully fades, route/crosshair/rocket draw, camera scene and flight badge
  draw.
- **Flight log** - header is written once, rows round-trip through CSV, and
  `analyze_log.summarize_rows` gives correct counts, win rate, and mean pad
  error.

The tests do not open the game window and do not run a full flight in real
time. For that, run `python main.py` and watch the HUD and the
`OpenCV Tracker View` window.

## Test evidence: 100 flights

A 100-flight test was run on the real `main.py` loop (headless) by
Buffy, the Freebuff coding agent, on the user's Windows laptop on
2027-01-01. The result was **96 landed, 4 crashed, 0 did not land**.
Full report and raw logs are on the `test/100-flights` branch, and in
[TEST_REPORT.md](TEST_REPORT.md):

- `test_logs/100_flights/flight_log_100.csv` - the log written by `main.py`.
- `test_logs/100_flights/results_100.csv` - outcome table from the driver.
- `test_logs/100_flights/run100.log` - console output of the run.
- `test_logs/100_flights/runner.py` - headless driver, so anyone can repeat it.

The 4 crashes: flight 11 (tilt -14.9 deg, past the upright limit),
flight 57 (vx 63.81 px/s, past the 60 px/s limit), and flights 13 and 82
(off the pad by 209 px and 165 px after all 3 go-arounds were used in wind).

## Test evidence: 60 flights by Claude (25 s cap)

A separate 60-flight test on the new version was run by Claude (Anthropic's
coding agent), with each flight capped at 25 s. The user asked for these
results to be included here. There are no raw logs for it in this repo.

| Autopilot test | Flights started | Landed | Crashed | Not down within 25 s |
| --- | --- | --- | --- | --- |
| New version | 60 | 50 | 0 | 10 |
| Old version | 38 | 26 | 4 | 8 |

- On the new version with the default pad, every flight that touched down
  landed safely (50 of 60).
- About 1 in 6 new-version flights had not touched down when the test reset
  them at 25 s. The cause was not checked yet.
- The two versions did not face the same wind, so do not read too much into
  the gap.
- Camera mode: 5 of 6 landed on a synthetic video, and 5 of 5 landed on
  platforms placed in the simulator. The real webcam was not tested.
- Left to do: find out why some flights take more than 25 s, then test with
  the real webcam.

More details are in [TEST_REPORT.md](TEST_REPORT.md).

## License

MIT License. See the [LICENSE](LICENSE) file for the full text.
