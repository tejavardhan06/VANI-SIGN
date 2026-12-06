$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'The project Python environment is missing. Complete setup first.'
}
$env:PYTHONDONTWRITEBYTECODE = '1'
& $projectPython desktop.py
