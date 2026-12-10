$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    $projectPython = Join-Path $PSScriptRoot '..\..\work\.venv\Scripts\python.exe'
}
& $projectPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
& $projectPython -m src.experiments --config configs/cpu.yaml
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed.' }
& $projectPython -m src.stress_tests --config configs/cpu.yaml
if ($LASTEXITCODE -ne 0) { throw 'Stress tests failed.' }
