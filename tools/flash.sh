#!/usr/bin/env bash
# Compile and flash an Arduino sketch from the Pi (or any Linux machine).
#
#   bash tools/flash.sh firmware/<sketch folder>            # finds the Arduino by itself
#   bash tools/flash.sh firmware/<sketch folder> /dev/ttyACM0
#
# First run installs arduino-cli into ~/.local/bin plus the UNO R4 core and the libraries
# the sketches use. Close anything using the Arduino's port first (localization_test.py, main.py).
# Flashing replaces whatever the Arduino runs now: firmware/imu alone has no motor or encoder code.
set -euo pipefail

SKETCH=${1:?usage: bash tools/flash.sh <sketch folder> [port]}
PORT=${2:-}
[ -d "$SKETCH" ] || { echo "no sketch folder: $SKETCH"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"

if ! command -v arduino-cli >/dev/null; then
  echo "installing arduino-cli into ~/.local/bin"
  mkdir -p "$HOME/.local/bin"
  curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | BINDIR="$HOME/.local/bin" sh
fi

echo "checking the UNO R4 core and libraries (slow the first time)"
arduino-cli core update-index > /dev/null
arduino-cli core list | grep -q "arduino:renesas_uno" || arduino-cli core install arduino:renesas_uno
for lib in "Adafruit BNO055" "Adafruit Unified Sensor" "Adafruit Motor Shield V2 Library"; do
  arduino-cli lib install "$lib" > /dev/null
done

LIST=$(arduino-cli board list)
if [ -z "$PORT" ]; then
  PORT=$(echo "$LIST" | awk '/arduino:renesas_uno/ {print $1; exit}')
  [ -n "$PORT" ] || { echo "no UNO R4 found. Board list:"; echo "$LIST"; exit 1; }
fi
FQBN=$(echo "$LIST" | grep -F "$PORT" | grep -o 'arduino:renesas_uno:[a-z0-9_]*' | head -n 1)
FQBN=${FQBN:-arduino:renesas_uno:unor4wifi}

if command -v fuser > /dev/null && fuser "$PORT" > /dev/null 2>&1; then
  echo "$PORT is in use by another program (localization_test.py or main.py?). Close it and retry."
  exit 1
fi

echo "flashing $SKETCH to $FQBN on $PORT"
arduino-cli compile --upload -p "$PORT" -b "$FQBN" "$SKETCH"
echo "done. Keep the robot still for a few seconds while the gyro calibrates."
