# ---------------------------------------------------------------------------
# Part 1 deliverable: Deployment script (PowerShell wrapper for Windows).
# Starts the Ollama inference server via Docker Compose and waits for the
# Gemma-3-1B model to be pulled.
# ---------------------------------------------------------------------------

$ErrorActionPreference = "Stop"

Write-Host "==> Bringing up Ollama via Docker Compose..." -ForegroundColor Cyan
docker compose up -d

Write-Host "==> Waiting for the model puller to finish (this may take a few minutes on first run)..." -ForegroundColor Cyan
docker compose logs -f ollama-puller

Write-Host ""
Write-Host "==> Ollama is ready. Endpoint: http://localhost:11434" -ForegroundColor Green
Write-Host "==> Run the verification:  python scripts/verify.py" -ForegroundColor Green
