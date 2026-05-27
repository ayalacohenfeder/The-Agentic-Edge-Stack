# ---------------------------------------------------------------------------
# Part 1 deliverable: Native (non-Docker) deployment script for Windows.
# Installs Ollama via winget if missing, starts the background service, and
# pulls the Gemma-3-1B model (4-bit quantization, ~815MB).
# ---------------------------------------------------------------------------

$ErrorActionPreference = "Stop"

function Test-Command($cmd) {
    return [bool](Get-Command $cmd -ErrorAction SilentlyContinue)
}

# 1. Install Ollama if missing
if (-not (Test-Command ollama)) {
    Write-Host "==> Ollama not found. Installing via winget..." -ForegroundColor Cyan
    winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
    # Refresh PATH for the current session so 'ollama' becomes available.
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path", "User")
} else {
    Write-Host "==> Ollama already installed: $(ollama --version)" -ForegroundColor Green
}

# 2. Make sure the background server is running on :11434
$listening = Get-NetTCPConnection -State Listen -LocalPort 11434 -ErrorAction SilentlyContinue
if (-not $listening) {
    Write-Host "==> Starting Ollama server in the background..." -ForegroundColor Cyan
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

# 3. Pull the model
Write-Host "==> Pulling gemma3:1b (this may take a few minutes the first time)..." -ForegroundColor Cyan
ollama pull gemma3:1b

Write-Host ""
Write-Host "==> Ollama is ready. Endpoint: http://localhost:11434" -ForegroundColor Green
Write-Host "==> Run the verification:  python scripts/verify.py" -ForegroundColor Green
