$ErrorActionPreference = 'Stop'
$ProjectDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectDir

$Python = Join-Path $ProjectDir '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Hearth is not installed yet. Run .\deploy\install-release.ps1 first.' }

$EnvPostgres = Join-Path $ProjectDir '.env.postgres'
$ComposeFile = Join-Path $ProjectDir 'compose.yaml'
if ((Test-Path $EnvPostgres) -and (Test-Path $ComposeFile) -and (Get-Command docker -ErrorAction SilentlyContinue)) {
    & docker compose --env-file $EnvPostgres -f $ComposeFile up -d --wait postgres
    if ($LASTEXITCODE -ne 0) { throw 'Could not start PostgreSQL via Docker Compose. Make sure Docker Desktop is running.' }
}

& $Python app.py
