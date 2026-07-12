# Lemurian 2.0 Studio - launcher
# Author: Vincent Ilagan
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Prefer the local venv created by install.bat; fall back to system python.
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (!(Test-Path $Py)) {
    $sys = (Get-Command python -ErrorAction SilentlyContinue)
    if ($sys) {
        $Py = $sys.Source
    } else {
        Write-Host "ERROR: No environment found."
        Write-Host "Run install.bat first (it creates .venv and installs dependencies)."
        exit 1
    }
}

& $Py (Join-Path $Root "run_lemurian2.py")
