# Copy the repo to the Pi at ~/line-painting-robot, replacing the old copy (its .venv is kept).
#
#   powershell -ExecutionPolicy Bypass -File tools\deploy.ps1           # copy code
#   powershell -ExecutionPolicy Bypass -File tools\deploy.ps1 -Setup    # copy, then create .venv and install requirements
#
# Then on the Pi:  cd ~/line-painting-robot && source .venv/bin/activate && cd robot && python main.py
# This replaces everything on the Pi, also calibration results in config/: copy those to the laptop first.

param(
    [string]$Pi = "paint@192.168.16.246",
    [switch]$Setup
)

$Repo = Split-Path -Parent $PSScriptRoot        # line-painting-robot folder
$Parent = Split-Path -Parent $Repo
$Archive = Join-Path $env:TEMP "lpr.tgz"

Write-Host "Packing $Repo"
tar --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=.git `
    --exclude="Claude outputs" --exclude=velocity_log.csv --exclude=logs `
    -czf $Archive -C $Parent line-painting-robot
if ($LASTEXITCODE) { exit 1 }

Write-Host "Copying to $Pi"
scp $Archive "${Pi}:~/lpr.tgz"
if ($LASTEXITCODE) { exit 1 }

# Delete everything in the old copy except .venv, so files removed locally are removed on the Pi too.
# Windows tar can pack folders read-only, and nothing in a read-only folder can be deleted, so make
# the old copy writable first and the new one writable after unpacking.
# Windows tar also lists some folders before files that go in them, so the Pi must not lock a folder
# until everything is unpacked (--delay-directory-restore). The warning flag hides harmless notes about
# Windows file flags.
$Remote = "mkdir -p ~/line-painting-robot && chmod -R u+rwX ~/line-painting-robot && " +
          "cd ~/line-painting-robot && " +
          "find . -mindepth 1 -maxdepth 1 ! -name .venv -exec rm -rf {} + && " +
          "cd ~ && tar --delay-directory-restore --warning=no-unknown-keyword -xzf lpr.tgz && rm lpr.tgz && chmod -R u+rwX ~/line-painting-robot"
if ($Setup) {
    $Remote += " && cd ~/line-painting-robot && " +
               "(test -d .venv || python3 -m venv .venv) && " +
               ".venv/bin/pip install --upgrade pip && .venv/bin/pip install -r requirements.txt"
}
Write-Host "Unpacking on the Pi"
ssh $Pi $Remote
if ($LASTEXITCODE) { exit 1 }
Write-Host "Done: ~/line-painting-robot on $Pi"
