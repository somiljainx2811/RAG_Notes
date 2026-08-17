# Module 55 — Containerization & Kubernetes for RAG Systems
*(This module goes beyond the source course's own lessons. Every module
before this one produced Python modules — correct architecture with
nowhere to run. This module builds the actual deployment substrate: real
Dockerfiles, real Kubernetes manifests, and the specific ways a RAG
system's resource profile — GPU-bound reranking, memory-bound vector
indexes, bursty agentic workloads — differs from a typical stateless web
service in ways that generic container/K8s tutorials don't cover.)*

## 1. Why RAG's container profile is not a typical web service's

A standard web service container is usually small, stateless, and
homogeneous — every replica is identical and cheap to scale. A RAG
system's components have genuinely different resource profiles that a
single generic container and deployment spec handle poorly: the **API/
orchestration layer** (Module 23's decision engine, routing logic) is
CPU-light and network-bound, scaling cheaply and horizontally. The
**embedding and reranking services** (Modules 2, 7, 25) are GPU-bound when
self-hosted, expensive per-replica, and benefit from batching (Module 19)
in ways that change how they should be scaled. The **vector index**
(Module 27) is memory-bound and, if self-hosted rather than a managed
service, is genuinely stateful — it cannot be treated as a disposable,
horizontally-scaled replica the way the API layer can. **This mismatch is
the first design decision**: a RAG deployment needs multiple, differently-
configured container and scaling specs, not one generic template applied
uniformly.

## 2. A multi-stage Dockerfile for the orchestration layer

```dockerfile
# FILE: docker/Dockerfile.api
# STATUS: new file (Module 55)

# Stage 1: build dependencies in a full image, so build tools never ship
# to production — this is the standard multi-stage pattern, applied here
# specifically because RAG dependency trees (transformers, tokenizers,
# vector DB clients) are large and slow to compile from source.
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --target=/build/deps -r requirements.txt

# Stage 2: the actual runtime image — copies ONLY the installed
# dependencies and application code, not the build toolchain, keeping the
# final image small and reducing the attack surface (Module 29's supply-
# chain security principle applies to the container image itself).
FROM python:3.11-slim AS runtime

# Run as a non-root user — a container running as root is a materially
# larger blast radius if the application is ever compromised, directly
# Module 28 section 5's least-privilege principle applied to the OS layer.
RUN useradd --create-home appuser
WORKDIR /app

COPY --from=builder /build/deps /usr/local/lib/python3.11/site-packages
COPY src/ ./src/
COPY config.py .

USER appuser
ENV PYTHONUNBUFFERED=1

# Liveness probe target — Module 20's health-check discipline expressed
# as an actual HTTP endpoint the orchestrator (section 4) polls.
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

## 3. A GPU-aware Dockerfile for the reranking/embedding service

```dockerfile
# FILE: docker/Dockerfile.reranker
# STATUS: new file (Module 55)

# A CUDA base image, not python:slim — the reranker (Module 7/25) and
# embedder (Module 2) need GPU driver compatibility the slim image doesn't
# provide. This is a DIFFERENT image from Dockerfile.api specifically
# because bundling GPU-capable dependencies into the lightweight API
# service image would bloat it for no benefit — the API layer never
# touches the GPU directly.
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04 AS runtime

RUN apt-get update && apt-get install -y python3.11 python3-pip && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home appuser
WORKDIR /app

COPY requirements-gpu.txt .
RUN pip install --no-cache-dir -r requirements-gpu.txt

# Model weights are baked into the image at build time for cold-start
# latency — downloading a reranker model on first request would violate
# Module 26 section 8's critical-path latency principle for every replica's
# first request after a scale-up event.
COPY --chown=appuser:appuser models/reranker/ /app/models/reranker/
COPY src/reranking_service.py .

USER appuser
EXPOSE 8001
CMD ["python3", "reranking_service.py"]
```

## 4. Kubernetes — separate deployments, separate scaling behavior

```yaml
# FILE: k8s/api-deployment.yaml
# STATUS: new file (Module 55)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-api
spec:
  replicas: 3
  selector:
    matchLabels: {app: rag-api}
  template:
    metadata:
      labels: {app: rag-api}
    spec:
      containers:
        - name: rag-api
          image: registry.internal/rag-api:v1.4.2   # NEVER :latest — Module 24's reproducibility
                                                        # tuple requires a pinned, traceable version
          ports: [{containerPort: 8000}]
          resources:
            requests: {cpu: "500m", memory: "512Mi"}
            limits: {cpu: "1000m", memory: "1Gi"}
          readinessProbe:
            httpGet: {path: /health, port: 8000}
            initialDelaySeconds: 5
            periodSeconds: 10
          envFrom:
            - secretRef: {name: rag-api-secrets}      # section 8 — never inline secrets in the manifest
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rag-api-hpa
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: rag-api}
  minReplicas: 3
  maxReplicas: 20
  metrics:
    - type: Resource
      resource: {name: cpu, target: {type: Utilization, averageUtilization: 65}}
```
```yaml
# FILE: k8s/reranker-deployment.yaml
# STATUS: new file (Module 55)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-reranker
spec:
  replicas: 2   # GPU replicas are expensive — start conservative, scale on real signal (below)
  selector:
    matchLabels: {app: rag-reranker}
  template:
    metadata:
      labels: {app: rag-reranker}
    spec:
      nodeSelector:
        cloud.provider/accelerator: nvidia-t4    # scheduled ONLY onto GPU node pool —
                                                    # never co-scheduled with the CPU-only API pods
      containers:
        - name: reranker
          image: registry.internal/rag-reranker:v1.4.2
          resources:
            requests: {cpu: "2000m", memory: "4Gi", nvidia.com/gpu: "1"}
            limits: {cpu: "4000m", memory: "8Gi", nvidia.com/gpu: "1"}
          ports: [{containerPort: 8001}]
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rag-reranker-hpa
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: rag-reranker}
  minReplicas: 2
  maxReplicas: 8   # capped LOW relative to the API layer — GPU replicas are Module 45's
                    # dominant cost line item; unbounded autoscaling here is a budget risk,
                    # not just a technical one
  metrics:
    - type: Pods
      pods:
        # Scale on QUEUE DEPTH, not CPU -- a GPU-bound batch-inference
        # service's bottleneck is request backlog, not CPU utilization,
        # which barely moves under GPU-bound load.
        metric: {name: reranker_queue_depth}
        target: {type: AverageValue, averageValue: "10"}
```
**Why these two deployments are deliberately separate, restated
explicitly**: co-locating GPU-bound and CPU-bound workloads in one
deployment spec forces every replica to request GPU resources, wasting
expensive GPU capacity on the API layer's cheap, high-volume traffic —
directly Module 45 §2's cost-taxonomy principle, now expressed as an
infrastructure decision rather than a cost-modeling one.

## 5. StatefulSets — why the vector index (if self-hosted) is not a Deployment

```yaml
# FILE: k8s/vector-db-statefulset.yaml
# STATUS: new file (Module 55)
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: vector-db
spec:
  serviceName: vector-db
  replicas: 3   # Module 27 section 10's sharding/replication, expressed as StatefulSet replicas
  selector:
    matchLabels: {app: vector-db}
  template:
    metadata:
      labels: {app: vector-db}
    spec:
      containers:
        - name: vector-db
          image: vector-db-vendor/server:v2.3.0
          ports: [{containerPort: 6333}]
          volumeMounts:
            - {name: index-storage, mountPath: /data}
  volumeClaimTemplates:
    - metadata: {name: index-storage}
      spec:
        accessModes: ["ReadWriteOnce"]
        resources: {requests: {storage: 200Gi}}
```
**Deployment vs. StatefulSet is not a style choice** — a `Deployment`'s
replicas are interchangeable and disposable, which is exactly wrong for a
vector index shard: each replica in a `StatefulSet` gets a **stable
network identity and its own persistent volume**, so a pod restart
reattaches to the *same* data rather than starting from an empty index.
Module 27 §11's delta-index and compaction discipline assumes exactly this
persistence — losing a shard's disk on every restart would mean rebuilding
from the main index on every pod recycle, which defeats the entire
incremental-indexing architecture Module 22 and Module 27 built.

## 6. CI/CD as an actual pipeline, implementing Module 15 and Module 32's gates

```yaml
# FILE: .github/workflows/rag-deploy.yaml
# STATUS: new file (Module 55)
name: rag-deploy
on:
  push:
    branches: [main]

jobs:
  regression-suite:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements.txt
      # This IS run_regression_suite.py (Module 15) — a real CI stage,
      # not a manual step someone remembers to run before shipping.
      - name: Run regression suite
        run: python src/run_regression_suite.py --gate-config config/deployment_gate.yaml

  security-eval:
    runs-on: ubuntu-latest
    needs: regression-suite
    steps:
      - uses: actions/checkout@v4
      # Module 29 section 15's security regression suite, gating the SAME
      # pipeline a quality regression would gate — a prompt/model change
      # that regresses injection resistance fails the build exactly like
      # a groundedness regression does.
      - name: Run security regression suite
        run: python src/run_security_eval.py --min-block-rate 0.98

  build-and-push:
    runs-on: ubuntu-latest
    needs: [regression-suite, security-eval]
    steps:
      - uses: actions/checkout@v4
      - name: Build and tag image
        run: |
          docker build -f docker/Dockerfile.api -t registry.internal/rag-api:${{ github.sha }} .
          docker push registry.internal/rag-api:${{ github.sha }}

  canary-deploy:
    runs-on: ubuntu-latest
    needs: build-and-push
    steps:
      # Module 23 section 4's admission-control ladder, expressed as an
      # actual rollout stage: 5% traffic first, not straight to 100%.
      - name: Deploy canary (5% traffic)
        run: kubectl set image deployment/rag-api-canary rag-api=registry.internal/rag-api:${{ github.sha }}
      - name: Wait and check canary health
        run: python src/canary_health_check.py --duration-minutes 15 --min-success-rate 0.99
      - name: Promote to full rollout
        run: kubectl set image deployment/rag-api rag-api=registry.internal/rag-api:${{ github.sha }}
```
**This pipeline is the concrete, executable form of Module 32 §10's
deployment gate and Module 33 §15's canary/kill-switch principles** — not
new ideas, but the actual CI/CD YAML that makes them load-bearing rather
than aspirational documentation.

## 7. Graceful degradation, expressed as actual K8s configuration

```yaml
# FILE: k8s/pod-disruption-budget.yaml
# STATUS: new file (Module 55)
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: rag-api-pdb
spec:
  minAvailable: 2   # never let a voluntary disruption (node drain, rolling update)
                      # take availability below Module 23 section 7's Level 1 floor
  selector:
    matchLabels: {app: rag-api}
```
```yaml
# FILE: k8s/reranker-priority-class.yaml
# STATUS: new file (Module 55)
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata: {name: rag-reranker-priority}
value: 100
globalDefault: false
description: >
  Under cluster resource pressure, GPU-bound reranker pods are preempted
  BEFORE the API layer -- directly Module 23 section 4's degradation ladder
  (skip reranker before skipping BM25/vector retrieval entirely), expressed
  as a scheduler-level priority rather than only an application-level
  fallback branch.
```

## 8. Secrets management — never in the manifest, never in the image

```yaml
# FILE: k8s/external-secret.yaml
# STATUS: new file (Module 55) — using the External Secrets Operator
# pattern, pulling from a cloud KMS/secrets manager rather than storing
# credentials as plain Kubernetes Secrets (which are only base64-encoded,
# not encrypted, by default)
apiVersion: external-secrets.io/v1beta1
kind: ExternalSecret
metadata: {name: rag-api-secrets}
spec:
  secretStoreRef: {name: cloud-secrets-manager, kind: ClusterSecretStore}
  target: {name: rag-api-secrets}
  data:
    - secretKey: OPENAI_API_KEY
      remoteRef: {key: prod/rag-api/openai-key}
    - secretKey: VECTOR_DB_PASSWORD
      remoteRef: {key: prod/rag-api/vector-db-password}
```
This is the operational implementation of Module 17's authorization
credentials and Module 29 §16's cache/log security principle: the API key
is never in the Dockerfile (§2), never in the K8s manifest (§4) as plain
text, and never in source control — it's pulled at deploy time from a
managed secrets store, with access to that store itself governed by the
cluster's own IAM/RBAC configuration.

## 9. What this module adds, precisely

Nothing in Modules 1–54 is replaced. This module gives every architectural
decision this course made a physical home: separate container images and
deployment specs for CPU-bound orchestration vs. GPU-bound reranking
(§2-§4) — because Module 45's cost taxonomy is real infrastructure, not
just a spreadsheet; a `StatefulSet`, not a `Deployment`, for a self-hosted
vector index (§5) — because Module 22 and Module 27's incremental-indexing
architecture assumes persistent, addressable storage; a CI/CD pipeline that
actually runs Module 15's regression suite and Module 29's security suite
as build-blocking stages (§6) — because a gate that isn't automated isn't
a gate; and secrets pulled from a managed store rather than baked into any
artifact (§8) — because Module 17's authorization model only holds if the
credentials backing it are handled with the same rigor as everything else
this course built.
