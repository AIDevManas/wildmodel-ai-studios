$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3 bootstrap.py --check
}

$Py = ".\.venv\Scripts\python.exe"
& $Py packaging\generate_icons.py
& $Py -m pip show pyinstaller *> $null
if ($LASTEXITCODE -ne 0) {
    & $Py -m pip install pyinstaller
}

& $Py -m PyInstaller --noconfirm --clean packaging\wildmodel.spec

Write-Host "Built: $Root\dist\WildModel-AI-Studios.exe"
