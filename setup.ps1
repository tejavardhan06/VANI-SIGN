$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$environmentPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $environmentPython) {
    & $environmentPython -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
    if ($LASTEXITCODE -ne 0) { throw 'The existing project environment is not usable Python 3.12. Close the app and repair the environment before continuing.' }
    Write-Host 'Using the existing Python 3.12 project environment.'
} elseif (Test-Path -LiteralPath $pythonPath) {
    & $pythonPath -m venv .venv
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -m venv .venv
} else {
    throw 'Python 3.12 was not found. Install it with: winget install --exact --id Python.Python.3.12 --scope user'
}
if ($LASTEXITCODE -ne 0) { throw 'Python could not create the project environment. See the error above.' }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Check your internet connection and share the error.' }
Write-Host 'Setup complete. Run: powershell -ExecutionPolicy Bypass -File .\start.ps1'
