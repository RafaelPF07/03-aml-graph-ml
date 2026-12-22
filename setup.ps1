# Idempotent setup for amlgraph on Windows (PowerShell).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed. Install it with:"
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    Write-Host "Then open a new PowerShell window and re-run .\setup.ps1"
    exit 1
}

Write-Host "Installing dependencies (CPU torch, PyG, SHAP; the first run downloads ~300 MB)..."
uv sync --all-extras
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

if (-not (Test-Path ".git")) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        git init | Out-Null
        git add -A
        git commit -m "chore: initial scaffold" | Out-Null
        Write-Host "Initialised git repository"
    } else {
        Write-Host "git not found; skipping git init"
    }
}

Write-Host "Running tests..."
uv run pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Setup done. Next steps:"
Write-Host "  uv run amlgraph download"
Write-Host "  uv run amlgraph describe --plot reports\class_balance.png"
