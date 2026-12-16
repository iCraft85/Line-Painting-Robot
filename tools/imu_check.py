"""Check the IMU Arduino: sign, drift and calibration.

Usage:
    python tools/imu_check.py            # /dev/ttyACM0 on the Pi, COM3 on Windows
    python tools/imu_check.py COM5       # another port

Prints yaw in degrees. Turn the robot left: yaw should increase (flip YAW_SIGN in
firmware/imu/imu.ino if not). Leave it still and read the drift rate after a minute.
"""

import math
import sys
import time

import serial

port = sys.argv[1] if len(sys.argv) > 1 else ("COM3" if sys.platform == "win32" else "/dev/ttyACM0")
s = serial.Serial(port, 115200, timeout=0.2)
time.sleep(2.5)            # opening the port resets the Arduino
s.write(b"R\nS 20\nQ\n")

start_yaw = start_t = None
try:
    while True:
        line = s.readline().decode(errors="replace").strip()
        if line.startswith("#"):
            print(line)
        elif line.startswith("G "):
            parts = line.split()
            try:
                t, yaw = int(parts[1]) / 1000, math.degrees(float(parts[2]))
            except (IndexError, ValueError):
                continue   # line cut off by a reset
            if start_t is None:
                start_yaw, start_t = yaw, t
            elapsed = t - start_t
            drift = (yaw - start_yaw) / elapsed * 60 if elapsed > 5 else float("nan")
            print(f"\ryaw {yaw:+8.2f} deg   drift if still: {drift:+.2f} deg/min   ", end="")
except KeyboardInterrupt:
    print()
finally:
    s.close()
