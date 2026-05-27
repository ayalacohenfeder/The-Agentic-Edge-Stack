# Bonus 3 — Qdrant on Kubernetes

Production-grade vector store deployed on a local Kubernetes cluster.

## Manifests

| File                       | Kind                | Purpose |
|----------------------------|---------------------|---------|
| `namespace.yaml`           | Namespace           | Isolates everything under `agentic-edge`. |
| `qdrant-configmap.yaml`    | ConfigMap           | Custom `production.yaml` (logging, ports, telemetry-off). |
| `qdrant-service.yaml`      | Service × 2         | `qdrant` (ClusterIP) for app traffic, `qdrant-headless` for the StatefulSet's stable DNS. |
| `qdrant-statefulset.yaml`  | StatefulSet         | Single Qdrant replica with a 2 Gi PVC, liveness/readiness probes. |
| `kustomization.yaml`       | Kustomize entrypoint | Lets you `kubectl apply -k .` everything at once. |

## Deploy on kind / minikube / k3s

```bash
# 1. Make sure you have a local cluster
kind create cluster --name agentic-edge   # or:  minikube start  /  k3d cluster create

# 2. Apply everything
kubectl apply -k bonus/k8s

# 3. Wait for the StatefulSet to come up
kubectl -n agentic-edge rollout status statefulset/qdrant --timeout=120s

# 4. Verify
kubectl -n agentic-edge get pods,svc,pvc
```

## Talking to Qdrant from outside the cluster (dev only)

```bash
# Forward the HTTP API to localhost:6333
kubectl -n agentic-edge port-forward svc/qdrant 6333:6333

# In another terminal, exercise the API:
curl -s http://localhost:6333/readyz
curl -s http://localhost:6333/collections | python -m json.tool
```

## Talking to Qdrant from the FastAPI app

The app reads `VECTOR_BACKEND` and `QDRANT_URL` from the environment
(see `app/config.py`). To switch from in-memory FAISS to the K8s Qdrant:

```bash
$env:VECTOR_BACKEND = "qdrant"
$env:QDRANT_URL = "http://localhost:6333"   # when port-forwarded
uvicorn app.main:app
```

When the API itself is deployed inside the cluster it would instead use the
in-cluster DNS:

```
QDRANT_URL=http://qdrant.agentic-edge.svc.cluster.local:6333
```
