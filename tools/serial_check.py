"""Quick check of the drivetrain Arduino. Usage: python tools/serial_check.py COM4"""
import sys
import time

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM4"
s = serial.Serial(port, 115200, timeout=0.1)
print(f"Opened {port}, waiting for Arduino reset...")
time.sleep(2.5)

print("Raw output after reset:")
print(s.read(s.in_waiting or 1).decode(errors="replace") or "(nothing)")

def send(cmd, seconds):
    print(f"\n>>> {cmd}")
    s.write((cmd + "\n").encode())
    end = time.time() + seconds
    got = False
    while time.time() < end:
        line = s.readline().decode(errors="replace").strip()
        if line:
            print(line)
            got = True
    if not got:
        print("(no reply)")

send("R", 0.5)
send("S 20", 1.5)
send("V 5 5", 2.0)
send("V 0 0", 0.5)
s.close()
