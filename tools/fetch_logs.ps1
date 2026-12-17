# Copy the test logs from the Pi into logs\<date_time>\ in this project.
#
#   powershell -ExecutionPolicy Bypass -File tools\fetch_logs.ps1
#
# Copies run.csv, run_map.csv and tests.csv (whichever exist) from ~/line-painting-robot on the Pi,
# and Mason's drive logs (logs/drive_log_*.csv, one per waypoint of his arrow).
# Also main.py's logs (robot/logs/path_log_*.csv: one per path, with the pose and sprayer position
# every loop), since main.py is run from the robot/ folder.
# The deploy script wipes the Pi's copy of the project, so fetch logs before deploying.

param([string]$Pi = "paint@192.168.16.246")

$Repo = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Repo ("logs\" + (Get-Date -Format "yyyy-MM-dd_HHmm"))
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

# One scp call for both files, so the password is asked once. A missing file is reported and skipped.
scp "${Pi}:~/line-painting-robot/run.csv" "${Pi}:~/line-painting-robot/run_map.csv" "${Pi}:~/line-painting-robot/tests.csv" "${Pi}:~/line-painting-robot/logs/drive_log_*.csv" "${Pi}:~/line-painting-robot/robot/logs/*.csv" "$Dest"   # no trailing backslash: it would escape the quote
Write-Host "Logs in $Dest"
Get-ChildItem $Dest | ForEach-Object { Write-Host ("  " + $_.Name + "  " + $_.Length + " bytes") }
