# Windows equivalent of `make run` (no make/Docker required).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv\Scripts\python.exe)) {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --no-deps -r requirements.lock
}
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m voiceguard run @args
