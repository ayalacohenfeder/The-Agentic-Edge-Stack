#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Part 1 deliverable: Deployment script (POSIX shell version).
# Starts the Ollama inference server via Docker Compose and waits for the
# Gemma-3-1B model to be pulled.
# ---------------------------------------------------------------------------
set -euo pipefail

echo "==> Bringing up Ollama via Docker Compose..."
docker compose up -d

echo "==> Waiting for the model puller to finish (this may take a few minutes on first run)..."
docker compose logs -f ollama-puller

echo ""
echo "==> Ollama is ready. Endpoint: http://localhost:11434"
echo "==> Run the verification:  python scripts/verify.py"
