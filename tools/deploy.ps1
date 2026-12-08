# Copy the repo to the Pi and unpack it at ~/line-painting-robot.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File tools\deploy.ps1

$Pi = "paint@192.168.16.246"
$Repo = Split-Path -Parent $PSScriptRoot        # line-painting-robot folder
$Parent = Split-Path -Parent $Repo
$Archive = Join-Path $env:TEMP "lpr.tgz"

Write-Host "Packing $Repo"
tar --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=.git `
    -czf $Archive -C $Parent line-painting-robot
if ($LASTEXITCODE) { exit 1 }

Write-Host "Copying to $Pi"
scp $Archive "${Pi}:~/lpr.tgz"
if ($LASTEXITCODE) { exit 1 }

Write-Host "Unpacking on the Pi"
ssh $Pi "cd ~ && tar -xzf lpr.tgz && rm lpr.tgz && echo done: ~/line-painting-robot"
