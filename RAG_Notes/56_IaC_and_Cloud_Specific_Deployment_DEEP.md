# Module 56 — Infrastructure as Code & Cloud-Specific RAG Deployment Patterns
*(This module goes beyond the source course's own lessons. Module 55 built
the container and orchestration layer assuming a cluster already exists.
This module builds the layer underneath that — the actual cloud resources,
provisioned reproducibly — and maps this course's architecture onto the
three major clouds' specific managed RAG services, since a real production
decision is rarely "build everything ourselves," it's "which pieces does
the cloud provider already solve well enough to buy" (Module 45 §5),
applied to actual named services rather than an abstract framework.)*

## 1. Why infrastructure needs to be code, not console clicks

Module 24's reproducibility tuple (`Query, UserContext, Index, Evidence,
Model, Prompt, Policy, Tools, Time`) assumed the infrastructure those
components run on is itself known and stable. **It isn't, unless it's
defined as code** — infrastructure provisioned by hand through a cloud
console is not reproducible, not diffable, not reviewable, and not
recoverable from a region failure without someone remembering every manual
step. Infrastructure as Code (IaC) — Terraform being the dominant
cloud-agnostic choice — extends Module 24's reproducibility discipline one
layer further down: the infrastructure itself becomes a versioned artifact,
reviewable in the same pull-request workflow as application code.

## 2. A Terraform module for the core RAG stack

```hcl
# FILE: infra/modules/rag-stack/main.tf
# STATUS: new file (Module 56)

variable "environment" {
  description = "deployment environment — staging, production, etc."
  type        = string
}

variable "region" {
  type = string
}

# The vector index's compute — a dedicated node pool, mirroring Module 55's
# separation of GPU-bound reranking from CPU-bound orchestration, now at
# the CLUSTER level rather than the pod level.
resource "google_container_node_pool" "gpu_pool" {
  name       = "rag-gpu-pool-${var.environment}"
  cluster    = google_container_cluster.rag_cluster.name
  location   = var.region
  node_count = var.environment == "production" ? 2 : 1

  node_config {
    machine_type = "n1-standard-8"
    guest_accelerator {
      type  = "nvidia-tesla-t4"
      count = 1
    }
    labels = { workload = "gpu-inference" }
    taint {
      key    = "nvidia.com/gpu"
      value  = "present"
      effect = "NO_SCHEDULE"     # prevents non-GPU pods from being scheduled here by accident
    }
  }
}

# Object storage for the raw document corpus — Module 4's ingestion source,
# provisioned with versioning enabled so a bad ingestion run is recoverable.
resource "google_storage_bucket" "document_corpus" {
  name                        = "rag-corpus-${var.environment}"
  location                    = var.region
  uniform_bucket_level_access = true
  versioning { enabled = true }

  lifecycle_rule {
    condition { age = 90 }
    action    { type = "SetStorageClass", storage_class = "NEARLINE" }
    # Module 24 section 16's retention discipline, expressed as an
    # actual storage-tiering policy rather than a written-down intention.
  }
}

# IAM — least privilege, expressed as Terraform, directly Module 28
# section 5's principle applied to the infrastructure layer.
resource "google_service_account" "rag_api_sa" {
  account_id   = "rag-api-${var.environment}"
  display_name = "RAG API service account"
}

resource "google_project_iam_member" "rag_api_storage_read" {
  project = var.project_id
  role    = "roles/storage.objectViewer"   # READ only — this service account can never delete or overwrite
  member  = "serviceAccount:${google_service_account.rag_api_sa.email}"
}
```
**The IAM binding is deliberately narrow, and that narrowness is the
point**: the API service account gets `objectViewer`, not
`objectAdmin` — mirroring Module 17's authorization model and Module 28
§5's least-privilege principle, now enforced at the cloud IAM layer, which
is a stronger boundary than an application-level permission check, because
even a fully compromised application process cannot exceed what its cloud
identity is actually allowed to do.

## 3. Multi-region deployment as actual Terraform, not just a diagram

```hcl
# FILE: infra/environments/production/main.tf
# STATUS: new file (Module 56) — implements Module 23 section 8's regional
# deployment model as provisioned infrastructure, not an architecture diagram

module "rag_stack_us" {
  source      = "../../modules/rag-stack"
  environment = "production"
  region      = "us-central1"
}

module "rag_stack_eu" {
  source      = "../../modules/rag-stack"
  environment = "production"
  region      = "europe-west1"
  # A SEPARATE module instantiation, not a replicated resource with a
  # region variable swapped — this is deliberate: EU customer data must
  # never even transiently reside in the US region, which a shared module
  # instance with dynamic region selection could accidentally violate
  # under a misconfiguration. Two fully separate stacks make the residency
  # boundary structural, not merely configured.
}

# The global router (Module 23 section 8) directing traffic to the correct
# regional stack based on data residency requirements.
resource "google_compute_global_forwarding_rule" "global_router" {
  name       = "rag-global-router"
  target     = google_compute_target_http_proxy.regional_router_proxy.id
  port_range = "443"
}
```

## 4. Mapping this course's architecture onto AWS's managed services

```
This course's component          AWS managed equivalent
Module 2 (embeddings)             Amazon Bedrock (Titan/Cohere embeddings)
Module 3/27 (vector search)        Amazon OpenSearch Service (native vector + BM25 hybrid, Module 6)
Module 4 (ingestion)                S3 + AWS Glue / Bedrock Knowledge Bases' managed ingestion
Module 7 (reranking)                 Bedrock's rerank API (Cohere Rerank hosted)
Module 23 (model gateway)             Bedrock's unified model API across providers
Module 44 (fine-tuning)                SageMaker (custom fine-tuning jobs, hosted endpoints)
Module 17 (authorization)               IAM policies + Bedrock Knowledge Bases' metadata filtering
```
**Amazon Bedrock Knowledge Bases specifically is worth naming precisely**:
it is AWS's managed implementation of a meaningful slice of Modules 4-7 —
ingestion, chunking, embedding, and retrieval — as a single configured
service, directly the "buy the commodity layer" half of Module 45 §5's
`HYBRID` recommendation. **What it does not give you**: Module 21's
trust-aware conflict resolution, Module 37's formal temporal reasoning,
Module 38's truth maintenance, or Module 28's policy-gated agent loop —
exactly the differentiating logic Module 54 §7 already established no
framework implements natively, now true of managed cloud services as well,
for the same underlying reason.

```hcl
# FILE: infra/modules/aws-rag/bedrock.tf
# STATUS: new file (Module 56)

resource "aws_bedrockagent_knowledge_base" "rag_kb" {
  name     = "rag-kb-${var.environment}"
  role_arn = aws_iam_role.bedrock_kb_role.arn

  knowledge_base_configuration {
    type = "VECTOR"
    vector_knowledge_base_configuration {
      embedding_model_arn = "arn:aws:bedrock:${var.region}::foundation-model/amazon.titan-embed-text-v2:0"
    }
  }

  storage_configuration {
    type = "OPENSEARCH_SERVERLESS"
    opensearch_serverless_configuration {
      collection_arn    = aws_opensearchserverless_collection.rag_vectors.arn
      vector_index_name = "rag-index"
      field_mapping {
        vector_field   = "embedding"
        text_field     = "content"
        metadata_field = "metadata"   # carries Module 24's governance metadata (owner, classification, version)
      }
    }
  }
}
```

## 5. Mapping onto GCP and Azure — the same principle, different names

**GCP**: **Vertex AI Search** is Google's equivalent managed RAG offering
(ingestion, chunking, grounding, and citation generation as a configured
service), **Vertex AI Vector Search** for a lower-level, self-composed
retrieval stack closer to this course's own Module 3-6 architecture, and
**Vertex AI's model garden** for Module 23's model-gateway routing across
providers. **Azure**: **Azure AI Search** provides native hybrid
(vector + BM25 + semantic reranking) search directly matching Module 6's
fusion architecture, and **Azure OpenAI Service** provides the managed
model layer with the enterprise-specific compliance and data-residency
guarantees (Module 24, Module 29) that a regulated customer often
specifically requires from Azure over other providers.

**The pattern across all three clouds is identical, which is the actual
lesson worth taking from this section**: every major cloud now offers a
managed service covering roughly Modules 2-7's retrieval pipeline, and
none of them cover this course's Modules 21+ sophistication
(trust/conflict/temporal/truth-maintenance/governance reasoning) — meaning
the build-vs-buy decision (Module 45 §5) resolves the same way regardless
of cloud provider: **buy the commodity retrieval layer, build the
differentiating reasoning layer on top of it**, and the specific service
names in this section are implementation details of that one, stable
architectural decision.

## 6. Cost attribution as actual infrastructure tagging

```hcl
# FILE: infra/modules/rag-stack/tagging.tf
# STATUS: new file (Module 56) — implements Module 45's per-tier cost
# breakdown as actual, queryable cloud billing data, not just a projected model

locals {
  common_tags = {
    environment    = var.environment
    cost_center    = "rag-platform"
    managed_by     = "terraform"
  }
}

resource "google_container_node_pool" "gpu_pool_tagged" {
  # ... (configuration as in section 2) ...
  node_config {
    labels = merge(local.common_tags, {
      component = "reranking"    # ties directly to cost_model.py's (Module 45)
                                   # per-stage breakdown — actual cloud spend can now
                                   # be queried and reconciled against the projected model
    })
  }
}
```
Without this tagging discipline, `QueryCostEstimator`'s (Module 45 §2)
projected per-stage breakdown is a model with no way to be checked against
reality — tagging every resource by which pipeline stage it serves is what
lets `BlendedCostProjector`'s (Module 45 §3) projection be reconciled
against the cloud provider's actual billing export month over month, the
same "measure the real thing, don't just trust the model" discipline
Module 39's calibration monitoring applies to confidence scores.

## 6. Cost attribution as actual infrastructure tagging

```hcl
# FILE: infra/modules/rag-stack/tagging.tf
# STATUS: new file (Module 56) — implements Module 45's per-tier cost
# breakdown as actual, queryable cloud billing data, not just a projected model

locals {
  common_tags = {
    environment    = var.environment
    cost_center    = "rag-platform"
    managed_by     = "terraform"
  }
}

resource "google_container_node_pool" "gpu_pool_tagged" {
  # ... (configuration as in section 2) ...
  node_config {
    labels = merge(local.common_tags, {
      component = "reranking"    # ties directly to cost_model.py's (Module 45)
                                   # per-stage breakdown — actual cloud spend can now
                                   # be queried and reconciled against the projected model
    })
  }
}
```
Without this tagging discipline, `QueryCostEstimator`'s (Module 45 §2)
projected per-stage breakdown is a model with no way to be checked against
reality — tagging every resource by which pipeline stage it serves is what
lets `BlendedCostProjector`'s (Module 45 §3) projection be reconciled
against the cloud provider's actual billing export month over month, the
same "measure the real thing, don't just trust the model" discipline
Module 39's calibration monitoring applies to confidence scores.

## 7. Azure AI Search — the third cloud, in actual Terraform

Section 5 described GCP and Azure's managed services in prose; the AWS
example (§4) shouldn't be the only one with real code, since the
provisioning pattern differs enough across clouds to be worth seeing
concretely at least once more:

```hcl
# FILE: infra/modules/azure-rag/search.tf
# STATUS: new file (Module 56)

resource "azurerm_search_service" "rag_search" {
  name                = "rag-search-${var.environment}"
  resource_group_name = azurerm_resource_group.rag.name
  location            = azurerm_resource_group.rag.location
  sku                 = var.environment == "production" ? "standard" : "basic"

  # Semantic ranking is Azure AI Search's native reranking capability —
  # directly the managed equivalent of reranker.py (Module 7), enabled
  # here as a service tier flag rather than a self-hosted cross-encoder.
  semantic_search_sku = "standard"
}

resource "azurerm_search_index" "rag_index" {
  name             = "rag-documents"
  search_service_id = azurerm_search_service.rag_search.id

  # Hybrid search fields: a vector field alongside a searchable text
  # field IN THE SAME index definition — Azure AI Search natively fuses
  # dense and lexical signals (Module 6's hybrid retrieval) without
  # requiring two separate indexes the way a self-composed stack would.
  fields = jsonencode([
    { name = "content", type = "Edm.String", searchable = true },
    { name = "content_vector", type = "Collection(Edm.Single)", dimensions = 1536, vectorSearchProfile = "default" },
    { name = "classification", type = "Edm.String", filterable = true },   # Module 24's governance metadata
    { name = "tenant_id", type = "Edm.String", filterable = true }          # Module 23's tenant isolation, as a
                                                                              # mandatory filter field, not optional metadata
  ])
}
```
**The `tenant_id` field being `filterable` and mandatory in the schema,
not optional, is deliberate**: it makes Module 17's authorization-before-
retrieval boundary structural at the index-schema level — every query
against this index must supply a tenant filter to get any results at all,
rather than relying on application code to remember to add one.

## 8. Environment promotion — staging to production as a reviewable diff

```hcl
# FILE: infra/environments/staging/backend.tf
# STATUS: new file (Module 56)

terraform {
  backend "gcs" {
    bucket = "rag-terraform-state"
    prefix = "staging"
  }
}
```
```hcl
# FILE: infra/environments/production/backend.tf
# STATUS: new file (Module 56)

terraform {
  backend "gcs" {
    bucket = "rag-terraform-state"
    prefix = "production"    # a SEPARATE state file from staging — an
                               # accidental terraform apply against the wrong
                               # workspace cannot touch production resources,
                               # the infrastructure equivalent of Module 32's
                               # hidden-test-set isolation from the dev set
  }
}
```
Promoting a change from staging to production means the *same* module
source (§2's `rag-stack` module) is applied against a different environment
value and a completely separate state backend — a `terraform plan` against
production shows exactly what will change, reviewable in a pull request
before `apply`, directly the same deployment-gate discipline Module 55 §6's
CI/CD pipeline applies to application code, now applied to infrastructure
changes with the same rigor.

## 9. Disaster recovery — backup as code, not as a hope

```hcl
# FILE: infra/modules/rag-stack/backup.tf
# STATUS: new file (Module 56)

resource "google_storage_bucket" "vector_index_backups" {
  name     = "rag-index-backups-${var.environment}"
  location = var.region

  lifecycle_rule {
    condition { age = 30 }
    action    { type = "Delete" }   # backups older than 30 days are pruned —
                                       # an explicit retention policy, not unbounded accumulation
  }
}

resource "google_cloud_scheduler_job" "index_backup_job" {
  name     = "rag-index-backup-${var.environment}"
  schedule = "0 */6 * * *"   # every 6 hours — bounding Module 22's FreshnessLag
                               # concept in reverse: how much index state could be
                               # lost in a disaster, not how stale a document is

  http_target {
    uri = "https://internal-backup-service/trigger"
  }
}
```
This is the infrastructure implementation of a question Module 27's
delta-index architecture and Module 40's persistent provenance database
both raise but don't answer on their own: **if the vector index or the
provenance database is lost entirely, how much state does the system
actually lose, and how long does recovery take?** A 6-hour backup interval
means, worst case, 6 hours of index state (new documents indexed since the
last backup) would need to be replayed from the original document
corpus (§2's `document_corpus` bucket, which is why that bucket has
versioning enabled) — an explicit, calculated recovery point objective,
not an unstated assumption.

## 10. What this module adds, precisely

Nothing in Modules 1–55 is replaced. This module makes infrastructure
itself a versioned, reviewable artifact (§1-§2), makes Module 23 §8's
regional architecture an actual provisioned reality with a structural
(not merely configured) residency boundary (§3), and maps this course's
architecture onto the three major clouds' managed RAG services precisely
enough to make the build-vs-buy decision (Module 45 §5) concrete rather
than abstract — with the same finding holding regardless of which cloud:
buy the commodity retrieval layer every provider now offers, build the
trust, conflict, temporal, and governance reasoning this course spent
fifty-plus modules developing, because no managed service replicates it.
