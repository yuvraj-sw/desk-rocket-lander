# 100-Flight Test Report

## Who ran this test

This test was run by **Buffy, the Freebuff coding agent**, on the user's own
Windows laptop on 2027-01-01, at the user's request.

I ran the real `main.py` game loop for 100 flights, collected the logs, and
wrote this report. I am stating this openly so nobody thinks the numbers were
typed in by hand. All raw files are in [`test_logs/100_flights/`](test_logs/100_flights/):

| File | What it is |
| --- | --- |
| [`flight_log_100.csv`](test_logs/100_flights/flight_log_100.csv) | The CSV written by `main.py` through its normal `append_flight_log` code, one row per flight. |
| [`results_100.csv`](test_logs/100_flights/results_100.csv) | The driver's own outcome table: flight number, `LANDED` / `CRASHED` / `DID_NOT_LAND`, frame count, and simulated seconds. |
| [`run100.log`](test_logs/100_flights/run100.log) | The console output of the run, one line per flight, with wall-clock time. |
| [`runner.py`](test_logs/100_flights/runner.py) | The small headless driver used for the run, so anyone can repeat it. |

## How the run was set up

- The driver starts `main.main()` from the project. The game loop, physics,
  wind, PIDs, Kalman filter, CV tracker, go-around logic, landing rules, and
  CSV logging are the real code in `main.py`. Nothing in the flight logic was
  patched.
- SDL video and audio use the `dummy` drivers, so no window opens.
- `ROCKET_LOW=1` is set, and the clock does not sleep, so the 100 flights
  finish faster than real time. The simulation step is still `DT = 1/60` s.
- Default flight settings for every flight: autopilot on, CV guidance on,
  Kalman estimator on, wind on, sensor noise off (the game defaults).
- After each flight the driver sends the `R` key to start the next flight, the
  same as a player pressing `R`.
- A flight ends when the rocket lands or crashes. If it has not touched down
  after 3600 frames (60 s of simulated time), the driver stops it and records
  `DID_NOT_LAND`. No flight reached the 60 s cap.
- The flight log was redirected with `main.LOG_PATH` to a temporary file, so
  the user's own `flight_log.csv` was not touched.
- OpenCV window calls (`imshow`, `waitKey`, `destroyAllWindows`) were replaced
  with no-ops because the run is headless.
- Hardware: user's Windows laptop, Python 3.14.2, `pygame-ce 2.5.9`,
  `numpy 2.6.0`, `opencv-python 5.1.0.95`.

Code revision: `main.py` at commit `e7af5d6` (`main` branch), plus the user's
local `main.py` at the same content.

## Result

```
total          100
LANDED          96   (96%)
CRASHED          4   (4%)
DID_NOT_LAND     0
```

Total wall time: 1672.8 s (about 27 min 53 s).
Total simulated flight time: 1506.1 s.

### Flight time

| Measure | Simulated seconds |
| --- | --- |
| Shortest | 7.88 |
| Average | 15.06 |
| Longest | 58.82 (flight 13, crashed) |

Flights longer than 30 s: 13 (CRASHED), 44 (LANDED), 46 (LANDED),
53 (LANDED), 77 (LANDED), 82 (CRASHED), 94 (LANDED), 100 (LANDED).

### Go-arounds

- 42 of the 96 landed flights used at least one go-around before landing.
- Total go-arounds across all 100 flights: 56.
- Maximum go-arounds in one flight: 3 (the limit in `main.py`).
- Largest pad error on a landed flight: 69.89 px (the landing limit is 70 px).

## The 4 crashed flights

These are the exact rows from `flight_log_100.csv`:

```
flight,status,go_arounds,autopilot,vision_guidance,estimator,wind_enabled,sensor_noise,final_dx_from_pad,final_vx,final_vy,final_angle_deg,max_abs_wind_ax
11,CRASHED,1,1,1,1,1,0,55.14,23.45,2.68,-14.9,58.18
13,CRASHED,3,1,1,1,1,1,0,-208.93,-35.17,22.3,3.44,87.48
57,CRASHED,0,1,1,1,1,0,-42.63,63.81,20.25,-2.21,87.53
82,CRASHED,3,1,1,1,1,0,164.69,-9.22,22.37,-3.44,94.55
```

For reference, the landing rules in `main.py` say a touchdown is `LANDED`
only when all of these are true:

- On the pad: `|final_dx_from_pad| <= 70` px.
- Upright: `|angle| < 0.25` rad (about 14.3 deg).
- Slow: `|vy| < 120` px/s and `|vx| < 60` px/s.

What went wrong in each case:

### Flight 11 - crashed because the rocket was tilted

- Simulated time: 7.95 s. Go-arounds: 1. Max wind: 58.18 px/s^2.
- Pad error +55.14 px (inside the 70 px pad limit).
- Vertical speed 2.68 px/s and horizontal speed 23.45 px/s (both inside limits).
- Final tilt was **-14.9 deg (-0.26 rad)**, just past the 0.25 rad upright
  limit. The rocket touched the pad at a lean, so the result is `CRASHED`.
- This is a near miss: it was on the pad and slow, and only the tilt check
  failed.

### Flight 13 - crashed off the pad after 3 go-arounds

- Simulated and recorded flight time: 58.82 s (the longest flight in the run).
  Go-arounds: 3 (the maximum allowed). Max wind: 87.48 px/s^2.
- Pad error **-208.93 px**, far outside the 70 px pad limit.
- Final speeds: vx -35.17 px/s, vy 22.3 px/s, tilt 3.44 deg (both speeds and
  tilt were fine; only the pad error failed).
- Strong wind kept pushing the rocket away. It used all 3 go-arounds trying to
  line up, then came down about 209 px left of the pad and hit the ground
  beside it.

### Flight 57 - crashed because the horizontal speed was too high

- Simulated time: 9.32 s. Go-arounds: 0. Max wind: 87.53 px/s^2.
- Pad error -42.63 px (inside the pad limit).
- Final vx was **63.81 px/s**, above the 60 px/s limit. Tilt was -2.21 deg
  and vy was 20.25 px/s (both fine).
- The rocket came down on the pad but sliding sideways a bit too fast. The
  go-around rule did not trigger on this flight.

### Flight 82 - crashed off the pad after 3 go-arounds

- Simulated time: 37.1 s. Go-arounds: 3 (the maximum allowed).
- Pad error **+164.69 px**, outside the pad limit. Max wind: 94.55 px/s^2
  (the run's highest was 94.98 px/s^2, on flight 55).
- Final speeds: vx -9.22 px/s, vy 22.37 px/s, tilt -3.44 deg (fine).
- Like flight 13, it used all 3 go-arounds and could not get back over the
  pad before touching down. It landed about 165 px right of the pad.

### Summary of the 4 crashes

| Flight | Main cause | Detail |
| --- | --- | --- |
| 11 | Tilt limit | On pad, slow, but tilted -14.9 deg (limit 14.3 deg). |
| 13 | Off pad | 3 go-arounds used, touched down 209 px left of pad. |
| 57 | Horizontal speed | On pad, but vx 63.81 px/s (limit 60). |
| 82 | Off pad | 3 go-arounds used, touched down 165 px right of pad under strong wind (94.55 px/s^2). |

So all 4 crashes are real failures of the landing checks under wind, not
setup errors: one tilt, one sideways speed, and two off-pad landings after the
go-around limit was reached.

## How to repeat this test

`test_logs/100_flights/runner.py` is the exact driver. Copy it into a folder,
set the `ROOT` path on line 17 to your project folder, set `FLIGHTS` (default
100), and run it with the project virtual environment:

```bash
python runner.py
```

It writes `flight_log_<N>.csv` and `results_<N>.csv` in its own folder and
does not touch your `flight_log.csv`.

## Separate test by Claude (25 s cap)

This section is from a different test, run by **Claude** (Anthropic's coding
agent), not by Buffy. The user asked for these numbers to be added here.
There are no raw logs for this test in this repo.

Claude first ran 13 flights, which was too few to answer the question, then
ran a bigger batch with each flight capped at 25 s:

| Autopilot test | Flights started | Landed | Crashed | Not down within 25 s |
| --- | --- | --- | --- | --- |
| New version | 60 | 50 | 0 | 10 |
| Old version | 38 | 26 | 4 | 8 |

- On the new version with the default pad, every flight that touched down
  landed safely (50 landed, 0 crashed).
- About 1 in 6 new-version flights (10 of 60) had not touched down when the
  test reset them at 25 s. The reason was not checked.
- The two versions did not face the same wind, so the gap between them is not
  a clean comparison.
- Camera mode: in an earlier run with a synthetic video, 5 of 6 landed and 1
  crashed. On 5 platforms placed in the simulator, all 5 landed. The real
  webcam was not tested.
- Left to do: find out why some flights take more than 25 s, then test with
  the real webcam.

How the landing works (from Claude's notes): one PID controller tilts the
rocket toward the pad, and another sets thrust to control descent speed. A
Kalman filter smooths position and speed. If the rocket is low and badly
lined up, it climbs and tries again, up to 3 times per flight. To touch down
safely it must hit the deck with tilt under about 14 deg, vertical speed
under 120 px/s, and sideways speed under 60 px/s.

Run `python analyze_log.py` after your own flights to get your landing rate.
