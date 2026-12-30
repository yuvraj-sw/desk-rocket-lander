import csv
import math
import os


LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flight_log.csv")


def to_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def summarize_rows(rows):
    total = len(rows)
    if total == 0:
        return None

    landed = sum(1 for r in rows if r.get("status") == "LANDED")
    crashed = sum(1 for r in rows if r.get("status") == "CRASHED")
    total_ga = sum(to_float(r.get("go_arounds")) for r in rows)

    dx_vals = [abs(to_float(r.get("final_dx_from_pad"))) for r in rows]
    vx_vals = [abs(to_float(r.get("final_vx"))) for r in rows]
    vy_vals = [abs(to_float(r.get("final_vy"))) for r in rows]
    wind_vals = [abs(to_float(r.get("max_abs_wind_ax"))) for r in rows]

    return {
        "total": total,
        "landed": landed,
        "crashed": crashed,
        "win_rate": (landed / total) * 100.0,
        "avg_ga": total_ga / total,
        "avg_dx": sum(dx_vals) / total,
        "max_dx": max(dx_vals),
        "max_vx": max(vx_vals),
        "max_vy": max(vy_vals),
        "max_wind": max(wind_vals),
    }


def print_stats(label, stats):
    if not stats:
        print(f"{label}: no flights")
        return
    print(
        f"{label:<26} | Flights: {stats['total']:2d} | "
        f"Landed: {stats['landed']:2d} ({stats['win_rate']:5.1f}%) | "
        f"Avg GA: {stats['avg_ga']:4.2f} | "
        f"Avg |dx|: {stats['avg_dx']:5.1f}px | "
        f"Max |vx|: {stats['max_vx']:5.1f} | "
        f"Max |vy|: {stats['max_vy']:5.1f}"
    )


def main():
    if not os.path.exists(LOG_PATH):
        print(f"No log file found at: {LOG_PATH}")
        print("Run a few flights in main.py first so flight_log.csv is created.")
        return

    with open(LOG_PATH, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("flight_log.csv is empty.")
        return

    print("=== Desk Rocket Lander — Flight Log Summary ===")
    print_stats("ALL FLIGHTS", summarize_rows(rows))

    print("\n--- By Kalman Estimator (KF) ---")
    print_stats("KF = ON (estimator=1)", summarize_rows([r for r in rows if r.get("estimator") == "1"]))
    print_stats("KF = OFF (estimator=0)", summarize_rows([r for r in rows if r.get("estimator") == "0"]))

    print("\n--- By Vision Guidance (CV) ---")
    print_stats("CV = ON (vision=1)", summarize_rows([r for r in rows if r.get("vision_guidance") == "1"]))
    print_stats("CV = OFF (vision=0)", summarize_rows([r for r in rows if r.get("vision_guidance") == "0"]))

    print("\n--- By Sensor Noise ---")
    print_stats("Noise = ON (noise=1)", summarize_rows([r for r in rows if r.get("sensor_noise") == "1"]))
    print_stats("Noise = OFF (noise=0)", summarize_rows([r for r in rows if r.get("sensor_noise") == "0"]))


if __name__ == "__main__":
    main()