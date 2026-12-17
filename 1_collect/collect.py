"""
TinyML Gestures - Step 1: Save labeled gesture recordings from the ESP32.

Usage (close the Arduino Serial Monitor first - only one program can use the port):
    pip install pyserial
    python collect.py --port /dev/cu.usbserial-0001 --label wave --count 40

Each recording is saved as data/<label>/<label>_NNN.csv (75 rows x 6 columns).

Modes:
    default   : press Enter in this terminal to record (the ESP32 counts down 3-2-1 then GO)
    --button  : just listen; press the physical button on the breadboard to record
"""

import argparse
import os
import sys
import time

import serial  # pyserial

WINDOW_LEN = 75   # must match the ESP32 sketch
COLUMNS = 6


def next_index(folder, label):
    os.makedirs(folder, exist_ok=True)
    existing = [f for f in os.listdir(folder) if f.startswith(label + "_") and f.endswith(".csv")]
    nums = []
    for f in existing:
        try:
            nums.append(int(f[len(label) + 1:-4]))
        except ValueError:
            pass
    return max(nums, default=0) + 1


def read_window(ser, timeout_s=10):
    """Read lines until we get a full #START ... #END block. Returns list of rows or None."""
    rows, inside = [], False
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        line = ser.readline().decode(errors="ignore").strip()
        if not line:
            continue
        if line.startswith("#") and line not in ("#START", "#END"):
            print("  ESP32:", line)           # status / error messages
            continue
        if line == "#START":
            rows, inside = [], True
            continue
        if line == "#END":
            return rows if inside else None
        if inside and not line.startswith("ax"):
            parts = line.split(",")
            if len(parts) == COLUMNS:
                rows.append(parts)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True, help="e.g. /dev/cu.usbserial-0001 or COM3")
    p.add_argument("--label", required=True, help="gesture name, e.g. wave, punch, circle, idle")
    p.add_argument("--count", type=int, default=40, help="how many recordings to take")
    p.add_argument("--out", default="data", help="output folder")
    p.add_argument("--button", action="store_true", help="trigger with the breadboard button")
    args = p.parse_args()

    label = args.label.strip().lower()
    folder = os.path.join(args.out, label)

    ser = serial.Serial(args.port, 115200, timeout=1)
    print("Opening port - the ESP32 will restart, waiting 2 s...")
    time.sleep(2)
    ser.reset_input_buffer()

    saved = 0
    while saved < args.count:
        if args.button:
            print(f"[{saved + 1}/{args.count}] Press the button on the breadboard...")
            rows = read_window(ser, timeout_s=3600)
        else:
            cmd = input(f"[{saved + 1}/{args.count}] Enter = record '{label}', q = quit: ").strip().lower()
            if cmd == "q":
                break
            ser.write(b"r")
            rows = read_window(ser)

        if rows is None or len(rows) != WINDOW_LEN:
            print(f"  Bad recording ({0 if rows is None else len(rows)} rows) - try again")
            continue

        idx = next_index(folder, label)
        path = os.path.join(folder, f"{label}_{idx:03d}.csv")
        with open(path, "w") as f:
            f.write("ax,ay,az,gx,gy,gz\n")
            for r in rows:
                f.write(",".join(r) + "\n")
        saved += 1
        print(f"  Saved {path}")

    ser.close()
    print(f"Done - {saved} recordings saved for '{label}'.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
