# Windows equivalent of `make run` (no make/Docker required).
# Native tools (pip, python) may print harmless notices on stderr; Windows
# PowerShell 5.1 turns those into fatal errors under "Stop", so native steps
# run under "Continue" and are checked by exit code instead.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv\Scripts\python.exe)) {
    $ErrorActionPreference = "Continue"
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Error "creating .venv failed (exit $LASTEXITCODE)"; exit 1 }
    .\.venv\Scripts\python.exe -m pip install --disable-pip-version-check --no-deps -r requirements.lock
    if ($LASTEXITCODE -ne 0) { Write-Error "installing requirements.lock failed (exit $LASTEXITCODE)"; exit 1 }
}
$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m voiceguard run @args
exit $LASTEXITCODE
