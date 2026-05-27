# ---------------------------------------------------------------------------
# Bonus 3 deliverable: helper to deploy Qdrant on a local Kubernetes cluster
# and verify the FastAPI integration end-to-end.
#
# Assumptions:
#   * A local cluster is already running (kind / minikube / k3s).
#   * `kubectl` is on PATH.
#
# Usage:
#   pwsh ./bonus/k8s/deploy.ps1
# ---------------------------------------------------------------------------

$ErrorActionPreference = "Stop"

Write-Host "==> Applying Kustomization..." -ForegroundColor Cyan
kubectl apply -k bonus/k8s

Write-Host "==> Waiting for the qdrant StatefulSet to become ready..." -ForegroundColor Cyan
kubectl -n agentic-edge rollout status statefulset/qdrant --timeout=180s

Write-Host "==> Current state:" -ForegroundColor Cyan
kubectl -n agentic-edge get pods,svc,pvc

Write-Host ""
Write-Host "==> Port-forwarding svc/qdrant 6333:6333 (Ctrl+C to stop)" -ForegroundColor Green
Write-Host "    In another terminal, run the app with:" -ForegroundColor Green
Write-Host "       `$env:VECTOR_BACKEND='qdrant'" -ForegroundColor Green
Write-Host "       uvicorn app.main:app" -ForegroundColor Green
Write-Host ""
kubectl -n agentic-edge port-forward svc/qdrant 6333:6333
