"""Headless driver for Desk Rocket Lander: run N flights, max 60 s each.

Each flight runs the real main.py loop. A flight ends when the rocket lands or
crashes, or when 3600 frames (60 s of simulation time) pass. Then the driver
presses R (new flight) and continues. Results go to results_<N>.csv.
"""
import csv
import os
import sys
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["ROCKET_LOW"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\yuvia\OneDrive\Desktop\desk-rocket-lander"
sys.path.insert(0, ROOT)

import cv2
import pygame
import main

TARGET = int(os.environ.get("FLIGHTS", "100"))
MAX_FRAMES = 60 * 60  # 60 s at 60 fps
OUT_LOG = os.path.join(HERE, f"flight_log_{TARGET}.csv")
OUT_RES = os.path.join(HERE, f"results_{TARGET}.csv")
if os.path.exists(OUT_LOG):
    os.remove(OUT_LOG)
main.LOG_PATH = OUT_LOG

# No OpenCV windows in the headless run.
cv2.imshow = lambda *a, **k: None
cv2.waitKey = lambda *a, **k: -1
cv2.destroyAllWindows = lambda *a, **k: None


class FastClock:
    """Same DT per frame, but no real-time sleep, so simulation runs faster."""

    def tick(self, fps=60):
        return 0

    def get_rawtime(self):
        return 0

    def get_time(self):
        return 0

    def get_fps(self):
        return 60.0


pygame.time.Clock = FastClock

state = {
    "frames": 0,
    "ended": False,
    "status": None,
    "results": [],
    "done": False,
    "t0": time.time(),
}

orig_append = main.append_flight_log


def append_hook(row):
    orig_append(row)
    state["ended"] = True
    state["status"] = row["status"]


main.append_flight_log = append_hook

orig_get = pygame.event.get


def get_hook(*a, **k):
    evs = orig_get(*a, **k)
    if state["done"]:
        return evs
    state["frames"] += 1
    if state["ended"] or state["frames"] >= MAX_FRAMES:
        if state["ended"]:
            outcome = state["status"]
        else:
            outcome = "DID_NOT_LAND"
        n = len(state["results"]) + 1
        state["results"].append((n, outcome, state["frames"]))
        print(
            f"flight {n:3d}: {outcome:12s} frames={state['frames']:4d} "
            f"sim_s={state['frames']/60.0:5.1f} wall_s={time.time()-state['t0']:6.1f}",
            flush=True,
        )
        state["frames"] = 0
        state["ended"] = False
        state["status"] = None
        if n >= TARGET:
            state["done"] = True
            evs.append(pygame.event.Event(pygame.QUIT))
        else:
            evs.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
    return evs


pygame.event.get = get_hook

main.main()

landed = sum(1 for _, o, _ in state["results"] if o == "LANDED")
crashed = sum(1 for _, o, _ in state["results"] if o == "CRASHED")
noland = sum(1 for _, o, _ in state["results"] if o == "DID_NOT_LAND")
with open(OUT_RES, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["flight", "outcome", "frames", "sim_seconds"])
    for n, o, fr in state["results"]:
        w.writerow([n, o, fr, round(fr / 60.0, 2)])
print(
    f"DONE total={len(state['results'])} landed={landed} crashed={crashed} "
    f"did_not_land={noland} wall_s={time.time()-state['t0']:.1f}",
    flush=True,
)
