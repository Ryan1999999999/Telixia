# Telixia on Kubernetes (excellence option)

Target: the Kubernetes cluster built into **Docker Desktop** (Settings → Kubernetes → Enable Kubernetes).
The Docker Compose stack stays the reference deployment for the live demo; this folder shows the same
system described declaratively for a cluster.

| Object | Why |
|---|---|
| `Deployment` backend + `HPA` (1–3 pods, CPU 70 %) | stateless API, scaled horizontally; startup / readiness / liveness probes on `/health` |
| `Deployment` frontend (2 replicas) | stateless Next.js standalone server |
| `StatefulSet` qdrant / postgres + `PersistentVolumeClaim` | stable identity and storage that survives pod restarts |
| `Secret` (from `.env`, never committed) + `ConfigMap` | secrets separated from configuration |
| `Ingress` nginx | one entry point; `proxy-buffering: off` and long timeouts for SSE streaming |
| rootless pods (uid 10001, no privilege escalation, all capabilities dropped) | least privilege |

All commands below run in PowerShell from the `telixia` folder.

## 1. Cluster add-ons (once)

```powershell
kubectl config use-context docker-desktop

# Ingress controller (nginx)
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.12.1/deploy/static/provider/cloud/deploy.yaml

# Metrics server (CPU metrics for the HPA); Docker Desktop needs --kubelet-insecure-tls
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json --patch-file k8s/metrics-server-patch.json
```

## 2. Images

Docker Desktop's cluster uses the local Docker images (`imagePullPolicy: Never`).

```powershell
docker compose -f docker-compose.prod.yml build api
docker build -f frontend/Dockerfile.frontend --build-arg NEXT_PUBLIC_API_URL=http://telixia.localhost -t telixia-frontend:k8s frontend
```

The UI image is rebuilt because the browser calls the API through the ingress (`http://telixia.localhost`).

## 3. Namespace, secrets, init scripts, manifests

```powershell
kubectl create namespace telixia
kubectl create secret generic telixia-secrets -n telixia --from-env-file=.env
kubectl create configmap telixia-pg-init -n telixia --from-file=infra/postgres/init
kubectl apply -f k8s/telixia.yaml
```

`--from-env-file` reads `KEY=value` lines literally: keep `.env` free of inline comments after values and
of duplicate keys.

The backend mounts two host folders (Docker Desktop path of `C:\Users\sghai\...`): the Hugging Face cache
(models already downloaded) and `data/` (BM25 index, parent sections). If your user name differs, edit the
two `hostPath` entries in `telixia.yaml`.

## 4. Load the indexed data into the cluster (once)

The StatefulSets start empty. Copy the vectors and the document registry from the Compose stack
(it must be running: `docker compose -f docker-compose.prod.yml up -d qdrant db`).

**Qdrant: snapshot of the `telixia_docs` collection** (replace `<KEY>` by `QDRANT_API_KEY` from `.env`):

```powershell
curl.exe -X POST http://localhost:6333/collections/telixia_docs/snapshots -H "api-key: <KEY>"
# the answer contains "name": "<SNAPSHOT>"
curl.exe -o telixia_docs.snapshot http://localhost:6333/collections/telixia_docs/snapshots/<SNAPSHOT> -H "api-key: <KEY>"

# second terminal: kubectl port-forward -n telixia svc/qdrant 6335:6333
curl.exe -X POST "http://localhost:6335/collections/telixia_docs/snapshots/upload?priority=snapshot" -H "api-key: <KEY>" -F "snapshot=@telixia_docs.snapshot"
```

**PostgreSQL: documents registry** (the tables already exist from the init scripts, so data only):

```powershell
docker exec telixia-db sh -c 'pg_dump -U $POSTGRES_USER -d $POSTGRES_DB --data-only -n docs -f /tmp/docs.sql'
docker cp telixia-db:/tmp/docs.sql docs.sql
kubectl cp docs.sql telixia/postgres-0:/tmp/docs.sql
kubectl exec -n telixia postgres-0 -- sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB -f /tmp/docs.sql'
```

Delete `telixia_docs.snapshot` and `docs.sql` afterwards (they are data, not code).

## 5. Check

```powershell
kubectl get pods,svc,ingress,hpa -n telixia
kubectl describe hpa backend -n telixia
```

Then open http://telixia.localhost (`*.localhost` resolves to 127.0.0.1 without editing the hosts file).
The backend pod becomes ready after the model loading (startup probe, up to 6 minutes).

Stop the Compose `api` and `frontend` containers first if you want to free ports 8000 / 3000; the ingress
itself listens on port 80.

## Clean up

```powershell
kubectl delete namespace telixia
```
