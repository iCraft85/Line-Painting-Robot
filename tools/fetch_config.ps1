# Copy calibration results made on the Pi back into this project, so the next deploy keeps them.
#
#   powershell -ExecutionPolicy Bypass -File tools\fetch_config.ps1
#
# Copies config/camera_left.yaml, config/camera_right.yaml (lens calibration, tools/calibrate_web.py)
# and config/robot.yaml (camera mounts, tools/calibrate_mounts.py --write) over the laptop's copies.
# Run it after calibrating on the Pi and BEFORE the next deploy, which would overwrite them.

param([string]$Pi = "paint@192.168.16.246")

$Repo = Split-Path -Parent $PSScriptRoot
$Config = Join-Path $Repo "config"
scp "${Pi}:~/line-painting-robot/config/camera_left.yaml" "${Pi}:~/line-painting-robot/config/camera_right.yaml" "${Pi}:~/line-painting-robot/config/robot.yaml" "$Config"
Write-Host "Copied into $Config. Check the changes (git diff config) before deploying."
